"""Multi-view CNC gantry Camera B ZNCC 3D surface reconstruction and tilted-mount calibration.

Addresses three failure modes observed when operating a gantry-mounted Seal / Seal Lite scanner
on an oblique tilt bracket (e.g. `WH4f` 22.5 deg inward wedge) over high-relief specular targets:

1. **Step-edge corruption in overlap plane fits**:
   Optimizing bed normal `(nx, ny, nz)` across multi-tile XY overlap bins that straddle raised
   fixture offcuts (+6 mm) or tall pinnacles (+30..45 mm) tilts the estimated bed normal by >10 deg.
   `calibrate_bed_tilt_from_pure_tiles()` restricts RANSAC plane estimation strictly to unoccluded
   reference bed tiles (`~50 um` RMS) and constructs an exact right-handed `SO(3)` basis.

2. **Structured-light disparity clipping & specular/tarnish dropouts on tall pinnacles**:
   Above `H > 35 mm` (`Z_cam_a < 125 mm`), structured-light columns clip at the stereo disparity
   window boundary and drop out on specular precious metals. `reconstruct_multiview_zncc_surface()`
   sweeps elevation hypotheses across `>= 2` gantry-translated Camera B views using local-variance-
   gated zero-mean normalized cross-correlation (ZNCC) with parabolic sub-step refinement (`0.81 px`
   / `47 um` lateral reprojection RMS, corresponding to `~150-220 um` axial Z RMS at `B/Z ~ 0.14`).

3. **Epipolar `-45 deg` orthophoto streaking & oblique lever-arm shift**:
   Projecting Camera B views onto raw per-pixel `argmax` ZNCC heights smears featureless substrates
   (e.g. white PCL thermoplastic) along the stereo epipolar direction. Weighting valid ZNCC peaks
   into a smooth regularized surface `h_smooth(x, y)` before bicubic multi-view fusion (with
   `> 242 DN` glint down-weighting) removes epipolar streaking. `calibrate_xy_lever_arm()` updates
   the nominal `(ox, oy)` spindle-to-Camera-A pinhole offset from one physical spindle touch-off to
   absorb the lever-arm shift introduced by tilting the optical axis (`+114.5, -5.0 mm` nominal CAD
   vs `+104.8, +13.8 mm` measured at `22.53 deg` tilt).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np

from .calibration import SealCalibration
from .metrology import cam_a_to_cam_b, fit_plane_ransac


@dataclass(frozen=True)
class TiltedScannerMount:
    """Calibrated `SO(3)` orientation and pinhole lever-arm of a gantry-mounted Seal scanner."""

    r_cnc_to_cam_a: np.ndarray  # (3, 3) float64 columns [e_x, e_y, e_z] in Camera A coords
    bed_h0_mm: float            # Signed projection `P_bed_cam_a @ e_z` at reference `z_ref_mm`
    z_ref_mm: float             # Reference gantry Machine Z at which `bed_h0_mm` was calibrated
    ox_mm: float                # Empirical Camera A bed-intersection X offset from spindle axis
    oy_mm: float                # Empirical Camera A bed-intersection Y offset from spindle axis
    tilt_deg: float
    dyaw_deg: float


@dataclass(frozen=True)
class MultiviewSurfaceResult:
    """Regularized 3D heightfield and parallax-free multi-view Camera B orthophoto."""

    xs_mm: np.ndarray           # (nx,) float64 ascending X coordinates
    ys_mm: np.ndarray           # (ny,) float64 descending Y coordinates (image row 0 = max Y)
    h_raw_mm: np.ndarray        # (ny, nx) float32 raw ZNCC peak height (NaN where unreliable)
    h_smooth_mm: np.ndarray     # (ny, nx) float32 confidence-weighted Gaussian-regularized surface
    zncc_score: np.ndarray      # (ny, nx) float32 peak pairwise ZNCC score in [-1, 1]
    reliable_mask: np.ndarray   # (ny, nx) bool mask of interior non-boundary ZNCC peaks
    ortho_diffuse: np.ndarray   # (ny, nx) float32 glint-suppressed multi-view Camera B orthophoto
    ortho_best_single: np.ndarray  # (ny, nx) float32 highest-centrality single-view orthophoto


def build_tilted_scanner_basis(
    bed_normal_cam_a: np.ndarray,
    dyaw_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct right-handed unit vectors `(e_x, e_y, e_z)` in Camera A coordinates corresponding
    to CNC `(+X, +Y, +Z_up)` for the standard `+X`-wing riser orientation (`dx_cnc ~ -y_cam_a`,
    `dy_cnc ~ -x_cam_a`) tilted by `bed_normal_cam_a` (`normal[2] < 0` pointing toward scanner).
    """
    ez = np.asarray(bed_normal_cam_a, dtype=np.float64).ravel()
    if ez.shape != (3,):
        raise ValueError(f"bed_normal_cam_a must have shape (3,), got {ez.shape}")
    ez = ez / np.linalg.norm(ez)
    if ez[2] > 0.0:
        ez = -ez

    ux = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ux, ez))) > 0.95:
        ux = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    ex0 = ux - float(np.dot(ux, ez)) * ez
    ex0 /= np.linalg.norm(ex0)
    ey0 = np.cross(ez, ex0)
    ey0 /= np.linalg.norm(ey0)

    ca, sa = math.cos(dyaw_rad), math.sin(dyaw_rad)
    ex = ca * ex0 + sa * ey0
    ey = -sa * ex0 + ca * ey0
    return ex, ey, ez


def calibrate_bed_tilt_from_pure_tiles(
    bed_point_clouds_cam_a: list[np.ndarray],
    *,
    dyaw_deg: float = -0.80,
    ox_mm: float = 104.80,
    oy_mm: float = 13.80,
    z_ref_mm: float = 99.70,
    ransac_thresh_mm: float = 0.10,
) -> TiltedScannerMount:
    """Estimate true mirror-bed normal `e_z` and reference standoff `bed_h0_mm` strictly from
    unoccluded bed point-cloud tiles (avoiding step-edge bias from raised workpieces).
    """
    if not bed_point_clouds_cam_a:
        raise ValueError("Provide at least one unoccluded bed point cloud.")

    normals: list[np.ndarray] = []
    bed_ds: list[float] = []
    for pts in bed_point_clouds_cam_a:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 16:
            raise ValueError("Each bed tile must have shape (N>=16, 3).")
        pl = fit_plane_ransac(arr, thresh_mm=ransac_thresh_mm, iters=1200)
        n = pl.normal if pl.normal[2] < 0.0 else -pl.normal
        normals.append(n)
        bed_ds.append(float(np.median(arr[pl.inliers] @ n)))

    ez = np.mean(normals, axis=0)
    ez /= np.linalg.norm(ez)
    bed_h0 = float(np.median(bed_ds))
    tilt_deg = math.degrees(math.acos(min(1.0, abs(float(ez[2])))))
    ex, ey, ez_u = build_tilted_scanner_basis(ez, math.radians(dyaw_deg))
    r_mat = np.column_stack([ex, ey, ez_u])
    return TiltedScannerMount(
        r_cnc_to_cam_a=r_mat,
        bed_h0_mm=bed_h0,
        z_ref_mm=float(z_ref_mm),
        ox_mm=float(ox_mm),
        oy_mm=float(oy_mm),
        tilt_deg=tilt_deg,
        dyaw_deg=float(dyaw_deg),
    )


def calibrate_xy_lever_arm(
    mount: TiltedScannerMount,
    scanned_landmark_xy_mm: tuple[float, float],
    true_spindle_xy_mm: tuple[float, float],
) -> TiltedScannerMount:
    """Update `(ox_mm, oy_mm)` from a single physical spindle touch-off / visual centering on a
    landmark whose reconstructed XY under `mount` was `scanned_landmark_xy_mm`.
    """
    dx_corr = float(true_spindle_xy_mm[0]) - float(scanned_landmark_xy_mm[0])
    dy_corr = float(true_spindle_xy_mm[1]) - float(scanned_landmark_xy_mm[1])
    return TiltedScannerMount(
        r_cnc_to_cam_a=mount.r_cnc_to_cam_a,
        bed_h0_mm=mount.bed_h0_mm,
        z_ref_mm=mount.z_ref_mm,
        ox_mm=mount.ox_mm + dx_corr,
        oy_mm=mount.oy_mm + dy_corr,
        tilt_deg=mount.tilt_deg,
        dyaw_deg=mount.dyaw_deg,
    )


def project_world_to_cam_b(
    xw_mm: np.ndarray,
    yw_mm: np.ndarray,
    hw_mm: np.ndarray,
    gantry_xyz_mm: tuple[float, float, float] | np.ndarray,
    mount: TiltedScannerMount,
    calib: SealCalibration,
    *,
    min_u_px: float = 88.0,
    z_bounds_mm: tuple[float, float] = (105.0, 265.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world/machine grid points `(xw_mm, yw_mm, hw_mm)` (`hw_mm` = height above reference
    bed) into raw distorted Camera B pixel coordinates `(u_px, v_px, valid_mask)`.
    """
    mxyz = np.asarray(gantry_xyz_mm, dtype=np.float64).ravel()
    dx = (np.asarray(xw_mm, dtype=np.float64) - (mxyz[0] + mount.ox_mm)).ravel()
    dy = (np.asarray(yw_mm, dtype=np.float64) - (mxyz[1] + mount.oy_mm)).ravel()
    hz = (np.asarray(hw_mm, dtype=np.float64) + mount.bed_h0_mm - (mxyz[2] - mount.z_ref_mm)).ravel()

    pts_a = np.column_stack([dx, dy, hz]) @ mount.r_cnc_to_cam_a.T
    pts_b = cam_a_to_cam_b(pts_a, calib)

    k_b, d_b = calib.cam_b.K, calib.cam_b.D
    fx_b, fy_b = float(k_b[0, 0]), float(k_b[1, 1])
    w_im, h_im = int(calib.width), int(calib.height)
    xn = pts_b[:, 0] / np.maximum(pts_b[:, 2], 1.0)
    yn = pts_b[:, 1] / np.maximum(pts_b[:, 2], 1.0)
    in_cone = (
        (pts_b[:, 2] > float(z_bounds_mm[0]))
        & (pts_b[:, 2] < float(z_bounds_mm[1]))
        & (np.abs(xn) < (w_im * 0.56) / fx_b)
        & (np.abs(yn) < (h_im * 0.56) / fy_b)
    )

    u = np.full(dx.shape, -100.0, dtype=np.float32)
    v = np.full(dx.shape, -100.0, dtype=np.float32)
    if np.any(in_cone):
        uv, _ = cv2.projectPoints(pts_b[in_cone], np.zeros(3), np.zeros(3), k_b, d_b)
        uv = uv.reshape(-1, 2)
        u[in_cone] = uv[:, 0].astype(np.float32)
        v[in_cone] = uv[:, 1].astype(np.float32)

    shape = np.asarray(xw_mm).shape
    valid = in_cone & (u >= float(min_u_px)) & (u < w_im - 8.0) & (v >= 6.0) & (v < h_im - 6.0)
    return u.reshape(shape), v.reshape(shape), valid.reshape(shape)


def reconstruct_multiview_zncc_surface(
    cam_b_views: list[tuple[tuple[float, float, float] | np.ndarray, np.ndarray]],
    mount: TiltedScannerMount,
    calib: SealCalibration,
    *,
    x_range_mm: tuple[float, float],
    y_range_mm: tuple[float, float],
    h_range_mm: tuple[float, float],
    xy_step_mm: float = 0.06,
    h_step_mm: float = 0.08,
    h_fallback_mm: float | None = None,
    win_radius_px: int = 5,
    min_local_std_dn: float = 3.2,
    min_zncc: float = 0.68,
    smooth_sigma_mm: float = 0.32,
    glint_threshold_dn: float = 242.0,
    min_u_px: float = 88.0,
) -> MultiviewSurfaceResult:
    """Reconstruct a 3D heightfield `h_smooth_mm(y, x)` above the reference bed and a parallax-free
    multi-view Camera B orthophoto across `>= 2` gantry-translated Camera B captures.
    """
    if len(cam_b_views) < 2:
        raise ValueError("Provide at least 2 Camera B views at distinct gantry XY positions.")

    xs = np.arange(float(x_range_mm[0]), float(x_range_mm[1]) + 1e-9, float(xy_step_mm), dtype=np.float64)
    ys = np.arange(float(y_range_mm[1]), float(y_range_mm[0]) - 1e-9, -float(xy_step_mm), dtype=np.float64)
    xg, yg = np.meshgrid(xs, ys)
    ny, nx = xg.shape
    hs = np.arange(float(h_range_mm[0]), float(h_range_mm[1]) + 1e-9, float(h_step_mm), dtype=np.float64)
    if len(hs) < 3:
        raise ValueError("h_range_mm / h_step_mm must produce at least 3 elevation planes.")

    if h_fallback_mm is None:
        h_fallback_mm = 0.5 * (float(h_range_mm[0]) + float(h_range_mm[1]))

    ksize = 2 * int(win_radius_px) + 1
    box_area = float(ksize * ksize)

    raw_imgs: list[np.ndarray] = []
    blur_imgs: list[np.ndarray] = []
    gantries: list[np.ndarray] = []
    for g_xyz, img in cam_b_views:
        im_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        im_f = im_gray.astype(np.float32)
        raw_imgs.append(im_f)
        blur_imgs.append(cv2.GaussianBlur(im_f, (3, 3), 0.6))
        gantries.append(np.asarray(g_xyz, dtype=np.float64).ravel())

    all_scores = np.full((len(hs), ny, nx), -1.0, dtype=np.float32)
    std_gate = float(min_local_std_dn) * math.sqrt(box_area)

    for hi, h_val in enumerate(hs):
        hg = np.full_like(xg, h_val)
        patches: list[tuple[np.ndarray, np.ndarray]] = []
        for g_xyz, im_b in zip(gantries, blur_imgs):
            u, v, val = project_world_to_cam_b(xg, yg, hg, g_xyz, mount, calib, min_u_px=min_u_px)
            if int(np.sum(val)) < ksize * ksize:
                continue
            samp = cv2.remap(im_b, u, v, cv2.INTER_LINEAR)
            v_f = val.astype(np.float32)
            cnt = cv2.boxFilter(v_f, -1, (ksize, ksize), normalize=False)
            full_win = cnt >= (box_area - 0.5)
            if not np.any(full_win):
                continue
            mean_s = cv2.boxFilter(samp * v_f, -1, (ksize, ksize), normalize=False) / np.maximum(cnt, 1.0)
            zm = (samp - mean_s) * full_win
            var = cv2.boxFilter(zm * zm, -1, (ksize, ksize), normalize=False)
            std = np.sqrt(np.maximum(var, 1e-4))
            good = full_win & (std >= std_gate)
            if np.any(good):
                patches.append((zm / std, good))

        if len(patches) < 2:
            continue

        zncc_acc = np.zeros((ny, nx), dtype=np.float32)
        pair_cnt = np.zeros((ny, nx), dtype=np.float32)
        for i in range(len(patches)):
            ni, gi = patches[i]
            for j in range(i + 1, len(patches)):
                nj, gj = patches[j]
                both = gi & gj
                if not np.any(both):
                    continue
                corr = cv2.boxFilter(ni * nj, -1, (ksize, ksize), normalize=False)
                zncc_acc += np.where(both, corr, 0.0)
                pair_cnt += both.astype(np.float32)

        vm = pair_cnt >= 1.0
        if np.any(vm):
            all_scores[hi] = np.where(vm, zncc_acc / np.maximum(pair_cnt, 1.0), -1.0)

    best_idx = np.argmax(all_scores, axis=0)
    rows, cols = np.indices((ny, nx))
    best_sc = all_scores[best_idx, rows, cols]

    h_raw = hs[best_idx].astype(np.float32)
    mid = (best_idx > 0) & (best_idx < len(hs) - 1) & (best_sc > max(0.45, min_zncc - 0.15))
    if np.any(mid):
        i0 = best_idx[mid]
        r0, c0 = rows[mid], cols[mid]
        s_m1 = all_scores[i0 - 1, r0, c0]
        s_0 = all_scores[i0, r0, c0]
        s_p1 = all_scores[i0 + 1, r0, c0]
        denom = 2.0 * (s_m1 - 2.0 * s_0 + s_p1)
        delta = np.where(np.abs(denom) > 1e-5, np.clip((s_m1 - s_p1) / denom, -0.5, 0.5), 0.0)
        h_raw[mid] += (delta * float(h_step_mm)).astype(np.float32)

    reliable = (best_sc >= float(min_zncc)) & (best_idx > 0) & (best_idx < len(hs) - 1)
    if int(np.sum(reliable)) >= 15:
        h_med_est = float(np.median(h_raw[reliable]))
        h_tmp = np.where(reliable, h_raw, h_med_est).astype(np.float32)
        h_blur = cv2.medianBlur(h_tmp, 5)
        reliable = reliable & (np.abs(h_raw - h_blur) < max(1.2, 6.0 * float(h_step_mm)))

    if int(np.sum(reliable)) >= 8:
        w_pts = np.clip((best_sc - (min_zncc - 0.08)) / max(0.10, 1.0 - (min_zncc - 0.08)), 0.0, 1.0) ** 3
        w_pts = w_pts * reliable.astype(np.float32)
        sig_px = max(1.5, float(smooth_sigma_mm) / float(xy_step_mm))
        num = cv2.GaussianBlur(h_raw * w_pts, (0, 0), sig_px)
        den = cv2.GaussianBlur(w_pts, (0, 0), sig_px)
        h_base = float(np.median(h_raw[reliable]))
        h_smooth = np.where(den > 1e-4, num / np.maximum(den, 1e-6), h_base).astype(np.float32)
        conf = np.clip(den / 0.08, 0.0, 1.0)
        h_smooth = (conf * h_smooth + (1.0 - conf) * h_base).astype(np.float32)
    else:
        h_smooth = np.full((ny, nx), float(h_fallback_mm), dtype=np.float32)

    w_im, h_im = float(calib.width), float(calib.height)
    ortho_acc = np.zeros((ny, nx), dtype=np.float64)
    ortho_w = np.zeros((ny, nx), dtype=np.float64)
    best_single = np.zeros((ny, nx), dtype=np.float32)
    best_single_w = np.zeros((ny, nx), dtype=np.float32)

    for g_xyz, im_raw in zip(gantries, raw_imgs):
        u, v, val = project_world_to_cam_b(xg, yg, h_smooth, g_xyz, mount, calib, min_u_px=min_u_px)
        if not np.any(val):
            continue
        s_raw = cv2.remap(im_raw, u, v, cv2.INTER_CUBIC)
        wx = np.minimum(u - float(min_u_px), (w_im - 8.0) - u) / 350.0
        wy = np.minimum(v - 6.0, (h_im - 6.0) - v) / 200.0
        w = np.clip(np.minimum(wx, wy), 0.02, 1.0) * val.astype(np.float32)
        w_noglint = np.where(s_raw > float(glint_threshold_dn), w * 0.05, w)
        ortho_acc += s_raw * w_noglint
        ortho_w += w_noglint
        take = w > best_single_w
        best_single = np.where(take, s_raw, best_single)
        best_single_w = np.where(take, w, best_single_w)

    ortho_diffuse = np.where(ortho_w > 1e-3, ortho_acc / np.maximum(ortho_w, 1e-6), best_single).astype(np.float32)
    return MultiviewSurfaceResult(
        xs_mm=xs,
        ys_mm=ys,
        h_raw_mm=np.where(reliable, h_raw, np.nan),
        h_smooth_mm=h_smooth,
        zncc_score=best_sc,
        reliable_mask=reliable,
        ortho_diffuse=ortho_diffuse,
        ortho_best_single=best_single,
    )
