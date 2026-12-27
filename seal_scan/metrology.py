"""Hybrid 3D-RANSAC-plane + undistorted Camera B subpixel metrology and CNC G54 registration."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibration import SealCalibration


@dataclass(frozen=True)
class PlaneModel:
    """
    3D plane `normal @ P + offset_d = 0` in Camera A coordinates (mm),
    with unit `normal` oriented toward the scanner (`normal[2] < 0`) so points
    standing proud toward the scanner have positive signed height `h > 0`.
    """

    normal: np.ndarray
    offset_d: float
    origin: np.ndarray
    e_u: np.ndarray
    e_v: np.ndarray
    inliers: np.ndarray
    rms_mm: float
    tilt_deg: float

    def signed_height(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        return arr @ self.normal + self.offset_d

    def to_uvh(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        single = arr.ndim == 1
        p2 = arr.reshape(1, 3) if single else arr
        dp = p2 - self.origin.reshape(1, 3)
        uvh = np.column_stack([dp @ self.e_u, dp @ self.e_v, dp @ self.normal])
        return uvh[0] if single else uvh

    def from_uvh(self, uvh: np.ndarray) -> np.ndarray:
        arr = np.asarray(uvh, dtype=np.float64)
        single = arr.ndim == 1
        u2 = arr.reshape(1, 3) if single else arr
        pts = (
            self.origin.reshape(1, 3)
            + np.outer(u2[:, 0], self.e_u)
            + np.outer(u2[:, 1], self.e_v)
            + np.outer(u2[:, 2], self.normal)
        )
        return pts[0] if single else pts


@dataclass(frozen=True)
class CircleMeasurement:
    center_uv_mm: tuple[float, float]
    center_3d_cam_a: np.ndarray
    diameter_mm: float
    radius_mm: float
    radial_rms_mm: float
    num_inliers: int
    edge_points_uv_mm: np.ndarray
    edge_points_3d_cam_a: np.ndarray


@dataclass(frozen=True)
class AnnulusMeasurement:
    inner: CircleMeasurement
    outer: CircleMeasurement
    concentricity_mm: float


@dataclass(frozen=True)
class HoleEllipse:
    center_px: tuple[float, float]
    axes_px: tuple[float, float]
    angle_deg: float
    area_px: float
    contour_rms_px: float


@dataclass(frozen=True)
class RectangleMeasurement:
    length_mm: float
    width_mm: float
    side_lengths_mm: tuple[float, float, float, float]
    corner_angles_deg: tuple[float, float, float, float]
    line_rms_mm: tuple[float, float, float, float]
    line_inlier_counts: tuple[int, int, int, int]
    corners_uv_mm: np.ndarray
    corners_3d_cam_a: np.ndarray
    center_3d_cam_a: np.ndarray


@dataclass(frozen=True)
class G54RegistrationResult:
    R_cam_a_to_g54: np.ndarray
    t_cam_a_to_g54: np.ndarray
    holes_3d_cam_a: np.ndarray
    holes_3d_g54_fit: np.ndarray
    per_hole_error_mm: np.ndarray
    residual_rms_mm: float

    def transform_points(self, pts_cam_a: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_cam_a, dtype=np.float64)
        single = arr.ndim == 1
        p2 = arr.reshape(1, 3) if single else arr
        out = (p2 @ self.R_cam_a_to_g54.T) + self.t_cam_a_to_g54.reshape(1, 3)
        return out[0] if single else out


def _make_plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, normal))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_u = ref - float(np.dot(ref, normal)) * normal
    e_u /= np.linalg.norm(e_u)
    e_v = np.cross(normal, e_u)
    e_v /= np.linalg.norm(e_v)
    return e_u, e_v


def fit_plane_ransac(
    pts: np.ndarray,
    *,
    thresh_mm: float = 0.25,
    iters: int = 1000,
    seed: int = 42,
) -> PlaneModel:
    """Fit a 3D plane `n . P + d = 0` via RANSAC + 2-stage SVD refinement on inliers."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 3:
        raise ValueError(f"fit_plane_ransac requires (N>=3, 3) points, got shape {arr.shape}")

    if len(arr) == 3:
        best_inliers = np.ones(3, dtype=bool)
    else:
        rng = np.random.default_rng(seed)
        best_inliers = np.zeros(len(arr), dtype=bool)
        for _ in range(iters):
            idx = rng.choice(len(arr), size=3, replace=False)
            p0, p1, p2 = arr[idx]
            n = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(n))
            if norm < 1e-8:
                continue
            n /= norm
            if n[2] > 0.0:
                n = -n
            d = -float(np.dot(n, p0))
            inl = np.abs(arr @ n + d) < thresh_mm
            if int(inl.sum()) > int(best_inliers.sum()):
                best_inliers = inl

    if int(best_inliers.sum()) < 3:
        raise RuntimeError("RANSAC failed to find 3 non-collinear plane inliers")

    inl_mask = best_inliers
    for _ in range(2):
        in_pts = arr[inl_mask]
        origin = in_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(in_pts - origin, full_matrices=False)
        n = vt[-1]
        if n[2] > 0.0:
            n = -n
        d = -float(np.dot(n, origin))
        new_inl = np.abs(arr @ n + d) < thresh_mm
        if int(new_inl.sum()) >= 3:
            inl_mask = new_inl

    in_pts = arr[inl_mask]
    origin = in_pts.mean(axis=0)
    d = -float(np.dot(n, origin))
    rms_mm = float(np.sqrt(np.mean((in_pts @ n + d) ** 2)))
    tilt_deg = float(np.degrees(np.arccos(np.clip(-n[2], -1.0, 1.0))))
    e_u, e_v = _make_plane_basis(n)
    return PlaneModel(
        normal=n,
        offset_d=d,
        origin=origin,
        e_u=e_u,
        e_v=e_v,
        inliers=inl_mask,
        rms_mm=rms_mm,
        tilt_deg=tilt_deg,
    )


def cam_a_to_cam_b(pts_a: np.ndarray, calib: SealCalibration) -> np.ndarray:
    """Transform 3D points from Camera A coordinates (mm) into Camera B coordinates (mm)."""
    arr = np.asarray(pts_a, dtype=np.float64)
    single = arr.ndim == 1
    p2 = arr.reshape(1, 3) if single else arr
    out = (p2 @ calib.cam_b.R.T) + calib.cam_b.tvec.reshape(1, 3)
    return out[0] if single else out


def cam_b_to_cam_a(pts_b: np.ndarray, calib: SealCalibration) -> np.ndarray:
    """Transform 3D points from Camera B coordinates (mm) into Camera A coordinates (mm)."""
    arr = np.asarray(pts_b, dtype=np.float64)
    single = arr.ndim == 1
    p2 = arr.reshape(1, 3) if single else arr
    out = (p2 - calib.cam_b.tvec.reshape(1, 3)) @ calib.cam_b.R
    return out[0] if single else out


def ray_plane_intersect_cam_b(
    uv_px: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    undistorted: bool = False,
    height_offset_mm: float = 0.0,
) -> np.ndarray:
    """
    Back-project Camera B pixel coordinates (distorted raw or already undistorted)
    onto the offset 3D plane `plane_cam_a.normal @ P_A + plane_cam_a.offset_d = height_offset_mm`
    and return 3D intersection points in Camera A coordinates (mm).
    """
    arr = np.asarray(uv_px, dtype=np.float64)
    single = arr.ndim == 1
    uv2 = arr.reshape(-1, 2)

    K = calib.cam_b.K
    if undistorted:
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        xn = (uv2[:, 0] - cx) / fx
        yn = (uv2[:, 1] - cy) / fy
    else:
        und = cv2.undistortPoints(uv2.reshape(-1, 1, 2), K, calib.cam_b.D).reshape(-1, 2)
        xn, yn = und[:, 0], und[:, 1]

    rays_b = np.column_stack([xn, yn, np.ones(len(uv2), dtype=np.float64)])
    rb_t = calib.cam_b.R.T
    tb = calib.cam_b.tvec.reshape(3)
    o_camb_in_a = -(rb_t @ tb)
    dirs_a = rays_b @ calib.cam_b.R  # (R_B^T @ ray_B^T)^T = ray_B @ R_B

    num = float(height_offset_mm) - (float(np.dot(plane_cam_a.normal, o_camb_in_a)) + plane_cam_a.offset_d)
    den = dirs_a @ plane_cam_a.normal
    if np.any(np.abs(den) < 1e-9):
        raise RuntimeError("Camera B ray is parallel to the target 3D plane")
    s = num / den
    pts_a = o_camb_in_a.reshape(1, 3) + s[:, None] * dirs_a
    return pts_a[0] if single else pts_a


def subpixel_gradient_peak(
    profile: np.ndarray,
    coords: np.ndarray,
    *,
    polarity: str = "abs",
    smooth_sigma_samples: float = 1.2,
) -> tuple[float, float]:
    """
    Locate the strongest 1D edge gradient extremum along `profile(coords)` with 3-point
    parabolic sub-sample refinement. Returns `(subpixel_coord, signed_grad_per_unit)`.
    `polarity` may be `'rising'`, `'falling'`, or `'abs'`/`'auto'`.
    """
    prof = np.asarray(profile, dtype=np.float64).ravel()
    xs = np.asarray(coords, dtype=np.float64).ravel()
    if len(prof) < 5 or len(prof) != len(xs):
        raise ValueError("profile and coords must have matching length >= 5")

    if smooth_sigma_samples > 0.0:
        ksize = int(2 * round(3.0 * smooth_sigma_samples) + 1)
        ksize = max(3, ksize | 1)
        prof_s = cv2.GaussianBlur(
            prof.astype(np.float32).reshape(1, -1), (ksize, 1), smooth_sigma_samples
        ).ravel().astype(np.float64)
    else:
        prof_s = prof

    ds = float(xs[1] - xs[0])
    grad = np.gradient(prof_s, ds)

    # Exclude 1-sample boundary endpoints so parabolic refinement always has neighbors
    inner = grad[1:-1]
    pol = polarity.lower()
    if pol == "rising":
        idx = 1 + int(np.argmax(inner))
        mag = grad
    elif pol == "falling":
        idx = 1 + int(np.argmin(inner))
        mag = -grad
    elif pol in ("abs", "auto"):
        idx = 1 + int(np.argmax(np.abs(inner)))
        mag = np.abs(grad)
    else:
        raise ValueError(f"Unsupported polarity '{polarity}'")

    y_m1, y_0, y_p1 = float(mag[idx - 1]), float(mag[idx]), float(mag[idx + 1])
    denom = y_m1 - 2.0 * y_0 + y_p1
    delta = 0.0
    if abs(denom) > 1e-9:
        delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))

    x_sub = float(xs[idx] + delta * ds)
    g_signed = float(grad[idx])
    return x_sub, g_signed


def fit_circle_huber(
    xy: np.ndarray,
    *,
    f_scale: float = 0.15,
) -> tuple[float, float, float, float, np.ndarray]:
    """Robust 2D circle fit (Kasa algebraic seed + soft-L1 Huber refinement)."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError(f"fit_circle_huber requires (N>=3, 2) points, got {pts.shape}")

    x, y = pts[:, 0], pts[:, 1]
    a_mat = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b_vec = x * x + y * y
    c_init, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    xc0, yc0 = float(c_init[0]), float(c_init[1])
    r0 = float(np.sqrt(max(c_init[2] + xc0 * xc0 + yc0 * yc0, 1e-6)))

    def res_fn(p: np.ndarray) -> np.ndarray:
        return np.hypot(x - p[0], y - p[1]) - p[2]

    sol = least_squares(res_fn, x0=np.array([xc0, yc0, r0]), loss="soft_l1", f_scale=f_scale)
    xc, yc, r = map(float, sol.x)
    resid = res_fn(sol.x)
    inl = np.abs(resid) <= max(3.0 * f_scale, 0.35)
    rms = float(np.sqrt(np.mean((resid[inl] if np.any(inl) else resid) ** 2)))
    return xc, yc, r, rms, resid


def fit_line_2d_ransac(
    uv: np.ndarray,
    *,
    thresh_mm: float = 0.12,
    iters: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """
    Fit 2D line `n_2d @ [u, v] + c = 0` (`||n_2d|| = 1`) via RANSAC + orthogonal SVD refinement.
    Returns `(n_2d, c, inlier_mask, rms_mm)`.
    """
    pts = np.asarray(uv, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError(f"fit_line_2d_ransac requires (N>=2, 2) points, got {pts.shape}")

    if len(pts) == 2:
        best_inl = np.ones(2, dtype=bool)
    else:
        rng = np.random.default_rng(seed)
        best_inl = np.zeros(len(pts), dtype=bool)
        for _ in range(iters):
            i0, i1 = rng.choice(len(pts), size=2, replace=False)
            dvec = pts[i1] - pts[i0]
            ln = float(np.linalg.norm(dvec))
            if ln < 1e-8:
                continue
            n2 = np.array([-dvec[1] / ln, dvec[0] / ln], dtype=np.float64)
            c2 = -float(np.dot(n2, pts[i0]))
            inl = np.abs(pts @ n2 + c2) < thresh_mm
            if int(inl.sum()) > int(best_inl.sum()):
                best_inl = inl

    if int(best_inl.sum()) < 2:
        raise RuntimeError("2D line RANSAC failed to find 2 distinct points")

    inl_mask = best_inl
    for _ in range(2):
        sub = pts[inl_mask]
        mean_uv = sub.mean(axis=0)
        _, _, vt = np.linalg.svd(sub - mean_uv, full_matrices=False)
        n2 = vt[-1]
        c2 = -float(np.dot(n2, mean_uv))
        new_inl = np.abs(pts @ n2 + c2) < thresh_mm
        if int(new_inl.sum()) >= 2:
            inl_mask = new_inl

    sub = pts[inl_mask]
    mean_uv = sub.mean(axis=0)
    _, _, vt = np.linalg.svd(sub - mean_uv, full_matrices=False)
    n2 = vt[-1]
    c2 = -float(np.dot(n2, mean_uv))
    rms = float(np.sqrt(np.mean((sub @ n2 + c2) ** 2)))
    return n2, c2, inl_mask, rms


def _project_uvh_to_cam_b(
    uvh: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    undistorted: bool = False,
) -> np.ndarray:
    pts_a = plane_cam_a.from_uvh(uvh)
    dist = np.zeros(5, dtype=np.float64) if undistorted else calib.cam_b.D
    uv_px, _ = cv2.projectPoints(
        pts_a, calib.cam_b.rvec, calib.cam_b.tvec, calib.cam_b.K, dist
    )
    return uv_px.reshape(-1, 2)


def _sample_circle_edge_rays(
    img_f: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    uc: float,
    vc: float,
    r_cur: float,
    hw: float,
    height_offset_mm: float,
    num_rays: int,
    step_mm: float,
    polarity: str,
    rim_mode: str,
    max_dn: int,
    min_grad_per_mm: float,
    undistorted: bool,
    o_camb_uvh: np.ndarray,
) -> np.ndarray:
    h_im, w_im = img_f.shape
    n_steps = max(9, int(round((2.0 * hw) / step_mm)) + 1)
    r_grid = np.linspace(max(0.2, r_cur - hw), r_cur + hw, n_steps)
    thetas = np.linspace(0.0, 2.0 * np.pi, num_rays, endpoint=False)
    tt, rr = np.meshgrid(thetas, r_grid, indexing="ij")

    uvh_g = np.column_stack(
        [
            uc + rr.ravel() * np.cos(tt.ravel()),
            vc + rr.ravel() * np.sin(tt.ravel()),
            np.full(tt.size, height_offset_mm, dtype=np.float64),
        ]
    )
    uv_px = _project_uvh_to_cam_b(uvh_g, plane_cam_a, calib, undistorted=undistorted)
    uv_px = uv_px.reshape(num_rays, n_steps, 2).astype(np.float32)

    in_fov = (
        (uv_px[:, :, 0] >= 4)
        & (uv_px[:, :, 0] < w_im - 4)
        & (uv_px[:, :, 1] >= 4)
        & (uv_px[:, :, 1] < h_im - 4)
    )
    prof = cv2.remap(img_f, uv_px[:, :, 0], uv_px[:, :, 1], cv2.INTER_CUBIC)

    pts_iter: list[tuple[float, float]] = []
    for i_th, th in enumerate(thetas):
        fov_mask = in_fov[i_th]
        if int(np.sum(fov_mask)) < 9:
            continue

        rx_u, ry_v = float(np.cos(th)), float(np.sin(th))
        dot_persp = ((uc + r_cur * rx_u) - o_camb_uvh[0]) * rx_u + (
            (vc + r_cur * ry_v) - o_camb_uvh[1]
        ) * ry_v
        if rim_mode == "outer_silhouette" and dot_persp <= 1.0:
            continue
        if rim_mode == "inner_bore" and dot_persp >= -1.0:
            continue

        p_ray = prof[i_th][fov_mask]
        r_sub_grid = r_grid[fov_mask]
        r_sub, g_val = subpixel_gradient_peak(p_ray, r_sub_grid, polarity=polarity)
        if abs(g_val) < min_grad_per_mm:
            continue

        # Reject specular clipping in the immediate neighborhood of the detected transition
        near_edge = np.abs(r_sub_grid - r_sub) <= 0.45
        if np.any(near_edge) and float(p_ray[near_edge].max()) > float(max_dn):
            continue

        pts_iter.append((uc + r_sub * rx_u, vc + r_sub * ry_v))

    return np.asarray(pts_iter, dtype=np.float64) if pts_iter else np.zeros((0, 2), dtype=np.float64)


def _fit_center_fixed_radius_huber(
    xy: np.ndarray,
    uc_init: float,
    vc_init: float,
    radius_fixed: float,
    *,
    f_scale: float = 0.15,
) -> tuple[float, float]:
    """Solve 2-DOF circle center `(uc, vc)` at fixed radius (well-conditioned even on <150-deg arcs)."""
    x, y = xy[:, 0], xy[:, 1]
    sol = least_squares(
        lambda p: np.hypot(x - p[0], y - p[1]) - radius_fixed,
        x0=np.array([uc_init, vc_init], dtype=np.float64),
        loss="soft_l1",
        f_scale=f_scale,
    )
    return float(sol.x[0]), float(sol.x[1])


def measure_planar_circle(
    img_cam_b: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    center_uv_guess: tuple[float, float],
    radius_guess_mm: float,
    search_half_width_mm: float = 1.6,
    height_offset_mm: float = 0.0,
    num_rays: int = 360,
    step_mm: float = 0.015,
    polarity: str = "auto",
    rim_mode: str = "none",
    max_dn: int = 246,
    min_grad_per_mm: float = 25.0,
    undistorted: bool = False,
    refine_iters: int = 2,
    lock_center: bool = False,
) -> CircleMeasurement:
    """
    Measure a circular edge on an oblique 3D plane (at `height_offset_mm`) using dense
    metric radial profiles sampled from Camera B via bicubic interpolation + Huber fitting.

    `rim_mode`:
      - `'none'`: use all 360-deg rays (coplanar features, grooves, flat holes/disks)
      - `'outer_silhouette'`: for a raised cylinder (`height_offset_mm > 0`), keep only rays where
        the front rim (`h = +height_offset_mm`) forms the true outer perspective silhouette
      - `'inner_bore'`: for a raised ring bore (`height_offset_mm > 0`), keep only rays where
        the front inner rim silhouettes directly against the lower baseplane without wall occlusion
    """
    gray = cv2.cvtColor(img_cam_b, cv2.COLOR_BGR2GRAY) if img_cam_b.ndim == 3 else img_cam_b
    img_f = gray.astype(np.float32)

    o_camb_a = -(calib.cam_b.R.T @ calib.cam_b.tvec.reshape(3))
    o_camb_uvh = plane_cam_a.to_uvh(o_camb_a)

    uc, vc = float(center_uv_guess[0]), float(center_uv_guess[1])
    r_cur = float(radius_guess_mm)
    edge_uv = np.zeros((0, 2), dtype=np.float64)
    resid = np.zeros(0, dtype=np.float64)
    rms = 0.0

    hw_schedule = np.linspace(
        search_half_width_mm, max(0.45, search_half_width_mm * 0.4), max(1, refine_iters)
    )
    for hw in hw_schedule:
        edge_uv = _sample_circle_edge_rays(
            img_f,
            plane_cam_a,
            calib,
            uc=uc,
            vc=vc,
            r_cur=r_cur,
            hw=float(hw),
            height_offset_mm=height_offset_mm,
            num_rays=num_rays,
            step_mm=step_mm,
            polarity=polarity,
            rim_mode=rim_mode,
            max_dn=max_dn,
            min_grad_per_mm=min_grad_per_mm,
            undistorted=undistorted,
            o_camb_uvh=o_camb_uvh,
        )
        if len(edge_uv) < 6:
            raise RuntimeError(
                f"measure_planar_circle found only {len(edge_uv)} valid edge rays (< 6)"
            )
        if lock_center:
            dists = np.hypot(edge_uv[:, 0] - uc, edge_uv[:, 1] - vc)
            r0 = float(np.median(dists))
            sol = least_squares(
                lambda p: dists - p[0], x0=np.array([r0]), loss="soft_l1", f_scale=0.15
            )
            r_cur = float(sol.x[0])
            resid = dists - r_cur
            inl = np.abs(resid) <= 0.35
            rms = float(np.sqrt(np.mean((resid[inl] if np.any(inl) else resid) ** 2)))
        else:
            uc, vc, r_cur, rms, resid = fit_circle_huber(edge_uv, f_scale=0.15)

    inl_mask = np.abs(resid) <= 0.35
    edge_3d = plane_cam_a.from_uvh(
        np.column_stack([edge_uv[:, 0], edge_uv[:, 1], np.full(len(edge_uv), height_offset_mm)])
    )
    center_3d = plane_cam_a.from_uvh(np.array([uc, vc, height_offset_mm], dtype=np.float64))
    return CircleMeasurement(
        center_uv_mm=(uc, vc),
        center_3d_cam_a=center_3d,
        diameter_mm=2.0 * r_cur,
        radius_mm=r_cur,
        radial_rms_mm=rms,
        num_inliers=int(np.sum(inl_mask)),
        edge_points_uv_mm=edge_uv,
        edge_points_3d_cam_a=edge_3d,
    )


def measure_planar_annulus(
    img_cam_b: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    center_uv_guess: tuple[float, float],
    inner_radius_guess_mm: float,
    outer_radius_guess_mm: float,
    search_half_width_mm: float = 1.4,
    height_offset_mm: float = 0.0,
    num_rays: int = 360,
    step_mm: float = 0.015,
    inner_polarity: str = "auto",
    outer_polarity: str = "auto",
    use_perspective_rim_gating: bool = False,
    shared_center: bool = True,
    max_dn: int = 246,
    min_grad_per_mm: float = 25.0,
    undistorted: bool = False,
    refine_iters: int = 3,
) -> AnnulusMeasurement:
    """
    Measure inner and outer diameters plus concentricity of a planar ring/bearing face.

    When `shared_center=True` (default), inner and outer radii are refined jointly via 4-DOF
    Huber least-squares `(uc, vc, r_in, r_out)` across both rims simultaneously. This prevents
    single-hemisphere center drift when `use_perspective_rim_gating=True` restricts the inner
    bore and outer silhouette to opposing perspective hemispheres.
    """
    if not shared_center:
        outer = measure_planar_circle(
            img_cam_b,
            plane_cam_a,
            calib,
            center_uv_guess=center_uv_guess,
            radius_guess_mm=outer_radius_guess_mm,
            search_half_width_mm=search_half_width_mm,
            height_offset_mm=height_offset_mm,
            num_rays=num_rays,
            step_mm=step_mm,
            polarity=outer_polarity,
            rim_mode="outer_silhouette" if use_perspective_rim_gating else "none",
            max_dn=max_dn,
            min_grad_per_mm=min_grad_per_mm,
            undistorted=undistorted,
            refine_iters=refine_iters,
        )
        inner = measure_planar_circle(
            img_cam_b,
            plane_cam_a,
            calib,
            center_uv_guess=outer.center_uv_mm,
            radius_guess_mm=inner_radius_guess_mm,
            search_half_width_mm=search_half_width_mm,
            height_offset_mm=height_offset_mm,
            num_rays=num_rays,
            step_mm=step_mm,
            polarity=inner_polarity,
            rim_mode="inner_bore" if use_perspective_rim_gating else "none",
            max_dn=max_dn,
            min_grad_per_mm=min_grad_per_mm,
            undistorted=undistorted,
            refine_iters=refine_iters,
        )
        conc = float(
            np.hypot(
                outer.center_uv_mm[0] - inner.center_uv_mm[0],
                outer.center_uv_mm[1] - inner.center_uv_mm[1],
            )
        )
        return AnnulusMeasurement(inner=inner, outer=outer, concentricity_mm=conc)

    gray = cv2.cvtColor(img_cam_b, cv2.COLOR_BGR2GRAY) if img_cam_b.ndim == 3 else img_cam_b
    img_f = gray.astype(np.float32)
    o_camb_a = -(calib.cam_b.R.T @ calib.cam_b.tvec.reshape(3))
    o_camb_uvh = plane_cam_a.to_uvh(o_camb_a)

    uc, vc = float(center_uv_guess[0]), float(center_uv_guess[1])
    r_in = float(inner_radius_guess_mm)
    r_out = float(outer_radius_guess_mm)
    in_uv = np.zeros((0, 2), dtype=np.float64)
    out_uv = np.zeros((0, 2), dtype=np.float64)

    hw_schedule = np.linspace(
        search_half_width_mm, max(0.45, search_half_width_mm * 0.4), max(1, refine_iters)
    )
    for hw in hw_schedule:
        in_uv = _sample_circle_edge_rays(
            img_f,
            plane_cam_a,
            calib,
            uc=uc,
            vc=vc,
            r_cur=r_in,
            hw=float(hw),
            height_offset_mm=height_offset_mm,
            num_rays=num_rays,
            step_mm=step_mm,
            polarity=inner_polarity,
            rim_mode="inner_bore" if use_perspective_rim_gating else "none",
            max_dn=max_dn,
            min_grad_per_mm=min_grad_per_mm,
            undistorted=undistorted,
            o_camb_uvh=o_camb_uvh,
        )
        out_uv = _sample_circle_edge_rays(
            img_f,
            plane_cam_a,
            calib,
            uc=uc,
            vc=vc,
            r_cur=r_out,
            hw=float(hw),
            height_offset_mm=height_offset_mm,
            num_rays=num_rays,
            step_mm=step_mm,
            polarity=outer_polarity,
            rim_mode="outer_silhouette" if use_perspective_rim_gating else "none",
            max_dn=max_dn,
            min_grad_per_mm=min_grad_per_mm,
            undistorted=undistorted,
            o_camb_uvh=o_camb_uvh,
        )
        if len(in_uv) < 6 or len(out_uv) < 6:
            raise RuntimeError(
                f"measure_planar_annulus found insufficient rays (inner={len(in_uv)}, outer={len(out_uv)})"
            )

        n_avg = 0.5 * (len(in_uv) + len(out_uv))
        w_in = float(np.sqrt(n_avg / len(in_uv)))
        w_out = float(np.sqrt(n_avg / len(out_uv)))

        def res_joint(p: np.ndarray) -> np.ndarray:
            res_i = (np.hypot(in_uv[:, 0] - p[0], in_uv[:, 1] - p[1]) - p[2]) * w_in
            res_o = (np.hypot(out_uv[:, 0] - p[0], out_uv[:, 1] - p[1]) - p[3]) * w_out
            return np.concatenate([res_i, res_o])

        sol = least_squares(
            res_joint,
            x0=np.array([uc, vc, r_in, r_out], dtype=np.float64),
            loss="soft_l1",
            f_scale=0.15,
        )
        uc, vc, r_in, r_out = map(float, sol.x)

    res_in = np.hypot(in_uv[:, 0] - uc, in_uv[:, 1] - vc) - r_in
    res_out = np.hypot(out_uv[:, 0] - uc, out_uv[:, 1] - vc) - r_out
    inl_in = np.abs(res_in) <= 0.35
    inl_out = np.abs(res_out) <= 0.35
    rms_in = float(np.sqrt(np.mean((res_in[inl_in] if np.any(inl_in) else res_in) ** 2)))
    rms_out = float(np.sqrt(np.mean((res_out[inl_out] if np.any(inl_out) else res_out) ** 2)))

    # Estimate independent bore vs OD center eccentricity without single-arc radius degeneracy
    if not use_perspective_rim_gating:
        uc_in, vc_in, _, _, _ = fit_circle_huber(in_uv, f_scale=0.15)
        uc_out, vc_out, _, _, _ = fit_circle_huber(out_uv, f_scale=0.15)
    else:
        uc_in, vc_in = _fit_center_fixed_radius_huber(in_uv, uc, vc, r_in, f_scale=0.15)
        uc_out, vc_out = _fit_center_fixed_radius_huber(out_uv, uc, vc, r_out, f_scale=0.15)
    conc = float(np.hypot(uc_out - uc_in, vc_out - vc_in))

    in_3d = plane_cam_a.from_uvh(
        np.column_stack([in_uv[:, 0], in_uv[:, 1], np.full(len(in_uv), height_offset_mm)])
    )
    out_3d = plane_cam_a.from_uvh(
        np.column_stack([out_uv[:, 0], out_uv[:, 1], np.full(len(out_uv), height_offset_mm)])
    )
    c_in_3d = plane_cam_a.from_uvh(np.array([uc_in, vc_in, height_offset_mm], dtype=np.float64))
    c_out_3d = plane_cam_a.from_uvh(np.array([uc_out, vc_out, height_offset_mm], dtype=np.float64))

    inner_meas = CircleMeasurement(
        center_uv_mm=(uc_in, vc_in),
        center_3d_cam_a=c_in_3d,
        diameter_mm=2.0 * r_in,
        radius_mm=r_in,
        radial_rms_mm=rms_in,
        num_inliers=int(np.sum(inl_in)),
        edge_points_uv_mm=in_uv,
        edge_points_3d_cam_a=in_3d,
    )
    outer_meas = CircleMeasurement(
        center_uv_mm=(uc_out, vc_out),
        center_3d_cam_a=c_out_3d,
        diameter_mm=2.0 * r_out,
        radius_mm=r_out,
        radial_rms_mm=rms_out,
        num_inliers=int(np.sum(inl_out)),
        edge_points_uv_mm=out_uv,
        edge_points_3d_cam_a=out_3d,
    )
    return AnnulusMeasurement(inner=inner_meas, outer=outer_meas, concentricity_mm=conc)


def _intersect_2d_lines(n1: np.ndarray, c1: float, n2: np.ndarray, c2: float) -> np.ndarray:
    a = np.vstack([n1, n2])
    b = -np.array([c1, c2], dtype=np.float64)
    return np.linalg.solve(a, b)


def measure_planar_rectangle(
    img_cam_b: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    corners_cam_b_px: np.ndarray | None = None,
    seed_pts_cam_a: np.ndarray | None = None,
    search_half_width_mm: float = 2.2,
    height_offset_mm: float = 0.0,
    num_samples_per_side: int = 80,
    trim_corner_fraction: float = 0.12,
    step_mm: float = 0.015,
    side_polarities: tuple[str, str, str, str] = ("auto", "auto", "auto", "auto"),
    min_grad_per_mm: float = 18.0,
    ransac_thresh_mm: float = 0.12,
    undistorted: bool = False,
) -> RectangleMeasurement:
    """
    Measure true 3D metric length, width, corner angles, and straightness RMS of a rectangular
    part (e.g. PCB, flat stock, LiPo cell) lying on an oblique 3D plane (`plane_cam_a`).

    Initialize from either 4 approximate Camera B pixel corners `corners_cam_b_px` (`(4, 2)`
    ordered around the perimeter) or `seed_pts_cam_a` (`(N, 3)` interior 3D points).
    """
    gray = cv2.cvtColor(img_cam_b, cv2.COLOR_BGR2GRAY) if img_cam_b.ndim == 3 else img_cam_b
    img_f = gray.astype(np.float32)
    h_im, w_im = img_f.shape

    if corners_cam_b_px is not None:
        c_px = np.asarray(corners_cam_b_px, dtype=np.float64).reshape(4, 2)
        c_3d_init = ray_plane_intersect_cam_b(
            c_px, plane_cam_a, calib, undistorted=undistorted, height_offset_mm=height_offset_mm
        )
        init_uv = plane_cam_a.to_uvh(c_3d_init)[:, :2]
    elif seed_pts_cam_a is not None:
        uv_seed = plane_cam_a.to_uvh(np.asarray(seed_pts_cam_a, dtype=np.float64))[:, :2].astype(
            np.float32
        )
        rect = cv2.minAreaRect(uv_seed)
        init_uv = cv2.boxPoints(rect).astype(np.float64)
    else:
        raise ValueError("Provide either corners_cam_b_px (4, 2) or seed_pts_cam_a (N, 3)")

    # Ensure consistent counter-clockwise ordering in (u, v) plane coordinates
    cent_init = init_uv.mean(axis=0)
    angs = np.arctan2(init_uv[:, 1] - cent_init[1], init_uv[:, 0] - cent_init[0])
    init_uv = init_uv[np.argsort(angs)]

    n_steps = max(9, int(round((2.0 * search_half_width_mm) / step_mm)) + 1)
    s_grid = np.linspace(-search_half_width_mm, search_half_width_mm, n_steps)

    line_normals: list[np.ndarray] = []
    line_offsets: list[float] = []
    line_rms_list: list[float] = []
    line_counts: list[int] = []

    for side_idx in range(4):
        p0 = init_uv[side_idx]
        p1 = init_uv[(side_idx + 1) % 4]
        edge_vec = p1 - p0
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len < 1e-3:
            raise ValueError(f"Degenerate initial rectangle side {side_idx}")
        t_hat = edge_vec / edge_len
        # Outward normal for CCW polygon in (u, v): (t_y, -t_x)
        n_out = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
        if float(np.dot(n_out, 0.5 * (p0 + p1) - cent_init)) < 0.0:
            n_out = -n_out

        ts = np.linspace(
            trim_corner_fraction, 1.0 - trim_corner_fraction, num_samples_per_side
        )
        base_pts = p0[None, :] + ts[:, None] * edge_vec[None, :]  # (M, 2)
        sample_uv = (
            base_pts[:, None, :] + s_grid[None, :, None] * n_out[None, None, :]
        )  # (M, S, 2)
        uvh_flat = np.column_stack(
            [
                sample_uv[:, :, 0].ravel(),
                sample_uv[:, :, 1].ravel(),
                np.full(sample_uv.shape[0] * n_steps, height_offset_mm, dtype=np.float64),
            ]
        )
        px_flat = _project_uvh_to_cam_b(uvh_flat, plane_cam_a, calib, undistorted=undistorted)
        px_grid = px_flat.reshape(num_samples_per_side, n_steps, 2).astype(np.float32)

        in_fov = (
            (px_grid[:, :, 0] >= 3)
            & (px_grid[:, :, 0] < w_im - 3)
            & (px_grid[:, :, 1] >= 3)
            & (px_grid[:, :, 1] < h_im - 3)
        )
        prof = cv2.remap(img_f, px_grid[:, :, 0], px_grid[:, :, 1], cv2.INTER_CUBIC)

        edge_pts_side: list[np.ndarray] = []
        pol = side_polarities[side_idx]
        for k in range(num_samples_per_side):
            fov_mask = in_fov[k]
            if int(np.sum(fov_mask)) < 9:
                continue
            s_sub, g_val = subpixel_gradient_peak(prof[k][fov_mask], s_grid[fov_mask], polarity=pol)
            if abs(g_val) >= min_grad_per_mm:
                edge_pts_side.append(base_pts[k] + s_sub * n_out)

        if len(edge_pts_side) < 4:
            raise RuntimeError(
                f"Side {side_idx} of rectangle yielded only {len(edge_pts_side)} valid edge samples (< 4)"
            )
        n2, c2, inl_side, rms_side = fit_line_2d_ransac(
            np.asarray(edge_pts_side), thresh_mm=ransac_thresh_mm
        )
        # Orient line normal outward from center
        if float(np.dot(n2, cent_init) + c2) > 0.0:
            n2 = -n2
            c2 = -c2
        line_normals.append(n2)
        line_offsets.append(c2)
        line_rms_list.append(rms_side)
        line_counts.append(int(np.sum(inl_side)))

    # Intersect adjacent fitted lines (3&0 -> corner0, 0&1 -> corner1, 1&2 -> corner2, 2&3 -> corner3)
    corners_uv = np.zeros((4, 2), dtype=np.float64)
    for i in range(4):
        prev_i = (i - 1) % 4
        corners_uv[i] = _intersect_2d_lines(
            line_normals[prev_i], line_offsets[prev_i], line_normals[i], line_offsets[i]
        )

    side_lens = tuple(
        float(np.linalg.norm(corners_uv[(i + 1) % 4] - corners_uv[i])) for i in range(4)
    )
    # Centerline perpendicular distances between opposing line pairs (0 vs 2, and 1 vs 3)
    mid0 = 0.5 * (corners_uv[0] + corners_uv[1])
    mid2 = 0.5 * (corners_uv[2] + corners_uv[3])
    mid1 = 0.5 * (corners_uv[1] + corners_uv[2])
    mid3 = 0.5 * (corners_uv[3] + corners_uv[0])

    d_pair_02 = 0.5 * (
        abs(float(np.dot(line_normals[2], mid0) + line_offsets[2]))
        + abs(float(np.dot(line_normals[0], mid2) + line_offsets[0]))
    )
    d_pair_13 = 0.5 * (
        abs(float(np.dot(line_normals[3], mid1) + line_offsets[3]))
        + abs(float(np.dot(line_normals[1], mid3) + line_offsets[1]))
    )
    length_mm = float(max(d_pair_02, d_pair_13))
    width_mm = float(min(d_pair_02, d_pair_13))

    angles: list[float] = []
    for i in range(4):
        v_prev = corners_uv[(i - 1) % 4] - corners_uv[i]
        v_next = corners_uv[(i + 1) % 4] - corners_uv[i]
        cos_a = float(
            np.dot(v_prev, v_next)
            / max(np.linalg.norm(v_prev) * np.linalg.norm(v_next), 1e-12)
        )
        angles.append(float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))))

    corners_3d = plane_cam_a.from_uvh(
        np.column_stack([corners_uv[:, 0], corners_uv[:, 1], np.full(4, height_offset_mm)])
    )
    center_uv = corners_uv.mean(axis=0)
    center_3d = plane_cam_a.from_uvh(
        np.array([center_uv[0], center_uv[1], height_offset_mm], dtype=np.float64)
    )

    return RectangleMeasurement(
        length_mm=length_mm,
        width_mm=width_mm,
        side_lengths_mm=(side_lens[0], side_lens[1], side_lens[2], side_lens[3]),
        corner_angles_deg=(angles[0], angles[1], angles[2], angles[3]),
        line_rms_mm=(
            line_rms_list[0],
            line_rms_list[1],
            line_rms_list[2],
            line_rms_list[3],
        ),
        line_inlier_counts=(line_counts[0], line_counts[1], line_counts[2], line_counts[3]),
        corners_uv_mm=corners_uv,
        corners_3d_cam_a=corners_3d,
        center_3d_cam_a=center_3d,
    )


def detect_hole_ellipses_cam_b(
    img_cam_b: np.ndarray,
    *,
    dark_holes: bool = True,
    min_area_px: float = 16.0,
    max_area_px: float = 20000.0,
    min_circularity: float = 0.55,
    min_inertia_ratio: float = 0.35,
    num_edge_rays: int = 36,
) -> list[HoleEllipse]:
    """
    Detect circular/elliptical holes in Camera B and refine each hole to a subpixel 2D ellipse:
      - Uses `SimpleBlobDetector` to find candidate hole blobs across oblique tilt ratios.
      - For holes >= 7 px diameter, samples radial 1D intensity profiles across the rim and fits
        a subpixel ellipse (`cv2.fitEllipse`); for smaller holes (e.g. 1 mm Veroboard holes),
        falls back to background-subtracted intensity-weighted moments.
    """
    gray = cv2.cvtColor(img_cam_b, cv2.COLOR_BGR2GRAY) if img_cam_b.ndim == 3 else img_cam_b
    work = (255 - gray) if dark_holes else gray.copy()
    work_f = work.astype(np.float32)

    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 255
    params.filterByArea = True
    params.minArea = float(min_area_px)
    params.maxArea = float(max_area_px)
    params.filterByCircularity = True
    params.minCircularity = float(min_circularity)
    params.filterByInertia = True
    params.minInertiaRatio = float(min_inertia_ratio)
    params.filterByConvexity = False

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(work)
    if not keypoints:
        return []

    h_im, w_im = work.shape
    ellipses: list[HoleEllipse] = []
    thetas = np.linspace(0.0, 2.0 * np.pi, num_edge_rays, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for kp in keypoints:
        ux, vy = float(kp.pt[0]), float(kp.pt[1])
        r_est = max(2.0, 0.5 * float(kp.size))
        hw = max(4, int(round(kp.size * 0.80)))
        ix, iy = int(round(ux)), int(round(vy))
        if ix - hw < 2 or ix + hw >= w_im - 2 or iy - hw < 2 or iy + hw >= h_im - 2:
            continue

        # Moment seed inside local window
        patch = work[iy - hw : iy + hw + 1, ix - hw : ix + hw + 1].astype(np.float64)
        bg = float(np.percentile(patch, 25))
        weights = np.maximum(patch - bg, 0.0)
        w_tot = float(weights.sum())
        if w_tot < 20.0:
            continue
        yy, xx = np.mgrid[iy - hw : iy + hw + 1, ix - hw : ix + hw + 1]
        cx0 = float((weights * xx).sum() / w_tot)
        cy0 = float((weights * yy).sum() / w_tot)

        if kp.size >= 7.0:
            # Subpixel radial edge refinement around hole perimeter (`work` is bright inside hole -> falling outward)
            r_min = max(1.0, 0.45 * r_est)
            r_max = min(float(hw), 1.65 * r_est)
            n_r = max(11, int(round((r_max - r_min) / 0.20)) + 1)
            r_grid = np.linspace(r_min, r_max, n_r)
            px_x = (cx0 + np.outer(cos_t, r_grid)).astype(np.float32)
            px_y = (cy0 + np.outer(sin_t, r_grid)).astype(np.float32)
            in_b = (px_x >= 2) & (px_x < w_im - 2) & (px_y >= 2) & (px_y < h_im - 2)
            prof = cv2.remap(work_f, px_x, px_y, cv2.INTER_CUBIC)

            rim_pts: list[tuple[float, float]] = []
            for k in range(num_edge_rays):
                if not np.all(in_b[k]):
                    continue
                r_sub, g_val = subpixel_gradient_peak(
                    prof[k], r_grid, polarity="falling", smooth_sigma_samples=1.0
                )
                if g_val < -4.0:
                    rim_pts.append((cx0 + r_sub * float(cos_t[k]), cy0 + r_sub * float(sin_t[k])))

            if len(rim_pts) >= max(8, num_edge_rays // 3):
                pts_arr = np.asarray(rim_pts, dtype=np.float32)
                (ecx, ecy), (ax1, ax2), ang = cv2.fitEllipse(pts_arr)
                if (
                    abs(ecx - cx0) <= 0.6 * r_est
                    and abs(ecy - cy0) <= 0.6 * r_est
                    and min(ax1, ax2) >= 2.0
                ):
                    major_px = float(max(ax1, ax2))
                    minor_px = float(min(ax1, ax2))
                    angle_deg = float(ang if ax1 >= ax2 else (ang + 90.0) % 180.0)
                    # Algebraic radial residual check in pixels
                    th_rad = np.radians(angle_deg)
                    dx = pts_arr[:, 0] - ecx
                    dy = pts_arr[:, 1] - ecy
                    u_e = dx * np.cos(th_rad) + dy * np.sin(th_rad)
                    v_e = -dx * np.sin(th_rad) + dy * np.cos(th_rad)
                    r_norm = np.hypot(u_e / max(0.5 * major_px, 1e-6), v_e / max(0.5 * minor_px, 1e-6))
                    rms_px = float(
                        np.sqrt(np.mean(((r_norm - 1.0) * 0.25 * (major_px + minor_px)) ** 2))
                    )
                    ellipses.append(
                        HoleEllipse(
                            center_px=(float(ecx), float(ecy)),
                            axes_px=(major_px, minor_px),
                            angle_deg=angle_deg,
                            area_px=float(0.25 * np.pi * major_px * minor_px),
                            contour_rms_px=rms_px,
                        )
                    )
                    continue

        # Second-moment covariance axes for compact holes (< 7 px diameter)
        dx_m = xx - cx0
        dy_m = yy - cy0
        cxx = float((weights * dx_m * dx_m).sum() / w_tot)
        cyy = float((weights * dy_m * dy_m).sum() / w_tot)
        cxy = float((weights * dx_m * dy_m).sum() / w_tot)
        eigvals, eigvecs = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64))
        # Uniform disk has E[x^2] = R^2 / 4 => D = 4 * sqrt(lambda)
        major_px = float(4.0 * np.sqrt(max(eigvals[1], 0.25)))
        minor_px = float(4.0 * np.sqrt(max(eigvals[0], 0.25)))
        angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1])) % 180.0)
        ellipses.append(
            HoleEllipse(
                center_px=(cx0, cy0),
                axes_px=(major_px, minor_px),
                angle_deg=angle_deg,
                area_px=float(0.25 * np.pi * major_px * minor_px),
                contour_rms_px=0.0,
            )
        )

    return ellipses


def detect_subpixel_holes_cam_b(
    img_cam_b: np.ndarray,
    *,
    dark_holes: bool = True,
    min_area_px: float = 16.0,
    max_area_px: float = 20000.0,
    min_circularity: float = 0.55,
    min_inertia_ratio: float = 0.35,
) -> np.ndarray:
    """
    Detect circular/elliptical holes in a Camera B image and return `(M, 2)` subpixel `(u, v)` centers.
    """
    ellipses = detect_hole_ellipses_cam_b(
        img_cam_b,
        dark_holes=dark_holes,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        min_circularity=min_circularity,
        min_inertia_ratio=min_inertia_ratio,
    )
    if not ellipses:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray([e.center_px for e in ellipses], dtype=np.float64)


def _ellipse_true_3d_center_on_plane(
    el: HoleEllipse,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    undistorted: bool = False,
    height_offset_mm: float = 0.0,
    num_samples: int = 36,
) -> np.ndarray:
    """
    Back-project perimeter points of a 2D Camera B hole ellipse onto `plane_cam_a` and fit the
    exact 3D circle center on the plane, removing perspective-foreshortening eccentricity bias.
    """
    ang = np.linspace(0.0, 2.0 * np.pi, num_samples, endpoint=False)
    a = 0.5 * el.axes_px[0]
    b = 0.5 * el.axes_px[1]
    phi = np.radians(el.angle_deg)
    u_loc = a * np.cos(ang)
    v_loc = b * np.sin(ang)
    px = el.center_px[0] + u_loc * np.cos(phi) - v_loc * np.sin(phi)
    py = el.center_px[1] + u_loc * np.sin(phi) + v_loc * np.cos(phi)
    pts_3d = ray_plane_intersect_cam_b(
        np.column_stack([px, py]),
        plane_cam_a,
        calib,
        undistorted=undistorted,
        height_offset_mm=height_offset_mm,
    )
    uv_p = plane_cam_a.to_uvh(pts_3d)[:, :2]
    uc, vc, _, _, _ = fit_circle_huber(uv_p, f_scale=0.10)
    return plane_cam_a.from_uvh(np.array([uc, vc, height_offset_mm], dtype=np.float64))


def register_g54_from_fixture_holes(
    hole_uv_cam_b: np.ndarray | None,
    g54_holes_mm: np.ndarray,
    plane_cam_a: PlaneModel,
    calib: SealCalibration,
    *,
    hole_ellipses_cam_b: list[HoleEllipse] | tuple[HoleEllipse, ...] | None = None,
    undistorted: bool = False,
    height_offset_mm: float = 0.0,
) -> G54RegistrationResult:
    """
    Solve the 6-DOF rigid transform `(R_cam_a_to_g54, t_cam_a_to_g54)` mapping Camera A 3D
    points (mm) into CNC `G54` work coordinates (mm) from `M >= 3` non-collinear fixture holes:
      1. Intersects subpixel Camera B hole ellipses (`hole_ellipses_cam_b`, projectively exact for
         large oblique bores) or hole centers (`hole_uv_cam_b`, `(M, 2)`) with `plane_cam_a`.
      2. Aligns the resulting 3D hole centers to `g54_holes_mm` (`(M, 2)` at `Z_g54 = 0` or `(M, 3)`),
         locking `+Z_g54 = (0, 0, 1)` to `plane_cam_a.normal` for coplanar bed grids so rank-2
         planar point sets have zero SVD reflection/sign ambiguity (`det(R) == +1`).
    """
    if hole_ellipses_cam_b is not None:
        if len(hole_ellipses_cam_b) < 3:
            raise ValueError(f"hole_ellipses_cam_b must have >= 3 ellipses, got {len(hole_ellipses_cam_b)}")
        n_holes = len(hole_ellipses_cam_b)
        holes_a = np.vstack(
            [
                _ellipse_true_3d_center_on_plane(
                    el,
                    plane_cam_a,
                    calib,
                    undistorted=undistorted,
                    height_offset_mm=height_offset_mm,
                )
                for el in hole_ellipses_cam_b
            ]
        )
    elif hole_uv_cam_b is not None:
        uv_b = np.asarray(hole_uv_cam_b, dtype=np.float64)
        if uv_b.ndim != 2 or uv_b.shape[1] != 2 or len(uv_b) < 3:
            raise ValueError(f"hole_uv_cam_b must have shape (M>=3, 2), got {uv_b.shape}")
        n_holes = len(uv_b)
        holes_a = ray_plane_intersect_cam_b(
            uv_b, plane_cam_a, calib, undistorted=undistorted, height_offset_mm=height_offset_mm
        )
    else:
        raise ValueError("Provide either hole_uv_cam_b or hole_ellipses_cam_b")

    g54_in = np.asarray(g54_holes_mm, dtype=np.float64)
    if g54_in.ndim == 2 and g54_in.shape == (n_holes, 2):
        g54_3d = np.column_stack([g54_in, np.zeros(n_holes, dtype=np.float64)])
    elif g54_in.ndim == 2 and g54_in.shape == (n_holes, 3):
        g54_3d = g54_in
    else:
        raise ValueError(
            f"g54_holes_mm must have shape ({n_holes}, 2) or ({n_holes}, 3), got {g54_in.shape}"
        )

    is_coplanar_g54 = float(np.std(g54_3d[:, 2])) < 1e-4
    if is_coplanar_g54:
        # Express 3D Camera A holes in the plane's right-handed (u, v) basis (where e_u x e_v = normal -> +Z_g54)
        uv_plane = plane_cam_a.to_uvh(holes_a)[:, :2]
        c_uv = uv_plane.mean(axis=0)
        c_xy = g54_3d[:, :2].mean(axis=0)
        duv = uv_plane - c_uv
        dxy = g54_3d[:, :2] - c_xy

        # Check non-collinearity in 2D
        s_vals = np.linalg.svd(dxy, compute_uv=False)
        if len(s_vals) < 2 or s_vals[1] < 1e-3:
            raise ValueError("Fixture holes are collinear; provide >= 3 non-collinear holes")

        h_2d = duv.T @ dxy
        u_m, _, vt_m = np.linalg.svd(h_2d)
        d_det = float(np.linalg.det(vt_m.T @ u_m.T))
        r_2d = vt_m.T @ np.diag([1.0, 1.0 if d_det >= 0.0 else -1.0]) @ u_m.T

        # Build full 3x3 R_cam_a_to_g54:
        # Basis B_plane = [e_u, e_v, normal] (columns) maps plane coords -> Cam A.
        # In G54, plane (u, v, h) maps to [r_2d @ [u, v]^T; +h], so R = [[r_2d, 0], [0, 0, 1]] @ B_plane^T.
        b_plane = np.column_stack([plane_cam_a.e_u, plane_cam_a.e_v, plane_cam_a.normal])
        r_plane_to_g54 = np.eye(3, dtype=np.float64)
        r_plane_to_g54[:2, :2] = r_2d
        R = r_plane_to_g54 @ b_plane.T
        t = g54_3d.mean(axis=0) - (R @ holes_a.mean(axis=0))
    else:
        ca = holes_a.mean(axis=0)
        cg = g54_3d.mean(axis=0)
        da = holes_a - ca
        dg = g54_3d - cg
        h_3d = da.T @ dg
        u_m, _, vt_m = np.linalg.svd(h_3d)
        d_det = float(np.linalg.det(vt_m.T @ u_m.T))
        R = vt_m.T @ np.diag([1.0, 1.0, 1.0 if d_det >= 0.0 else -1.0]) @ u_m.T
        t = cg - (R @ ca)

    fit_g54 = (holes_a @ R.T) + t.reshape(1, 3)
    errs = np.linalg.norm(fit_g54 - g54_3d, axis=1)
    rms = float(np.sqrt(np.mean(errs ** 2)))
    return G54RegistrationResult(
        R_cam_a_to_g54=R,
        t_cam_a_to_g54=t,
        holes_3d_cam_a=holes_a,
        holes_3d_g54_fit=fit_g54,
        per_hole_error_mm=errs,
        residual_rms_mm=rms,
    )
