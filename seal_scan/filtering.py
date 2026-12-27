"""Multi-stage false-point and outlier rejection for structured-light grids and 3D point clouds.

Targets the dominant empirical error mechanisms of the 3DMakerpro Seal / Seal Lite:
1. Un-coded 1..3 column filaments and defocused background patches whose 3-bit horizontal
   triplets alias onto wrong projector columns (+/- 40..116 mm depth ghosts).
2. Pitch-black MJPG 8x8 DCT sensor noise (1..3 DN, -I_xx ~ 0.05) bridged onto valid components
   by downward flood-fill and vertical DP smoothing.
3. Edge-straddling Steger mixed pixels and saturated glare spikes (local 2nd-difference jumps).
4. Unreferenced 0-triangle silhouette "veil" vertices left behind after mesh step-edge pruning.
5. Trifocal Camera B field-of-view violations and multi-view free-space multipath ray carving.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .decoder import SealOneShotDecoder


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for structured-light grid and 3D surface outlier rejection."""

    min_peak_dn: int = 4
    min_snr: float = 0.12
    min_prominence_dn: float = 1.5
    max_laplacian_mm: float = 0.85
    min_comp_size: int = 25
    min_col_span: int = 4
    min_triplets: int = 12
    min_runs4: int = 4
    min_code_match: float = 0.76
    max_grazing_deg: float = 84.0
    min_incident_faces: int = 1
    check_cam_b_fov: bool = False
    cam_b_fov_max_comp: int = 250
    sor_k: int = 12
    sor_std_ratio: float = 3.2


HDR_FILTER_CONFIG = FilterConfig(
    min_peak_dn=1,
    min_snr=0.05,
    min_prominence_dn=0.0,
    max_laplacian_mm=1.25,
    min_comp_size=25,
    min_col_span=4,
    min_triplets=12,
    min_runs4=4,
    min_code_match=0.76,
    max_grazing_deg=86.0,
    min_incident_faces=1,
    check_cam_b_fov=False,
    sor_k=12,
    sor_std_ratio=3.5,
)


def prune_weak_grid_components(
    rc: np.ndarray,
    *,
    num_rows: int,
    num_cols: int,
    min_comp_size: int = 25,
    min_col_span: int = 4,
    min_triplets: int = 12,
    min_runs4: int = 4,
    bit_match: np.ndarray | None = None,
    min_code_match: float = 0.76,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask of grid nodes belonging to 4-connected components with sufficient spatial code support."""
    rc_arr = np.asarray(rc, dtype=np.int32)
    n_in = len(rc_arr)
    keep = (
        np.asarray(active_mask, dtype=bool).copy()
        if active_mask is not None
        else np.ones(n_in, dtype=bool)
    )
    active_idx = np.nonzero(keep)[0]
    if len(active_idx) == 0:
        return keep

    g_idx = np.full((num_rows, num_cols), -1, dtype=np.int32)
    g_idx[rc_arr[active_idx, 0], rc_arr[active_idx, 1]] = active_idx

    visited = np.zeros(n_in, dtype=bool)
    for seed in active_idx:
        if visited[seed]:
            continue
        stack = [int(seed)]
        visited[seed] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            ru, cu = int(rc_arr[u, 0]), int(rc_arr[u, 1])
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rn, cn = ru + dr, cu + dc
                if 0 <= rn < num_rows and 0 <= cn < num_cols:
                    v = int(g_idx[rn, cn])
                    if v >= 0 and not visited[v]:
                        visited[v] = True
                        stack.append(v)

        comp_arr = np.asarray(comp, dtype=np.int32)
        cols_c = rc_arr[comp_arr, 1]
        col_span = int(cols_c.max() - cols_c.min() + 1)

        comp_cells = {(int(rc_arr[u, 0]), int(rc_arr[u, 1])) for u in comp}
        n_triplets = sum(
            1
            for (r_i, c_i) in comp_cells
            if (r_i, c_i + 1) in comp_cells and (r_i, c_i + 2) in comp_cells
        )
        n_runs4 = sum(
            1
            for (r_i, c_i) in comp_cells
            if (r_i, c_i + 1) in comp_cells
            and (r_i, c_i + 2) in comp_cells
            and (r_i, c_i + 3) in comp_cells
        )

        drop_comp = (
            len(comp) < int(min_comp_size)
            or col_span < int(min_col_span)
            or n_triplets < int(min_triplets)
            or n_runs4 < int(min_runs4)
        )
        if not drop_comp and bit_match is not None and min_code_match > 0.0:
            match_frac = float(np.mean(np.asarray(bit_match)[comp_arr] > 0))
            if match_frac < float(min_code_match):
                drop_comp = True

        if drop_comp:
            keep[comp_arr] = False

    return keep


def _compact_faces(faces: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """Filter triangles to vertices where keep_mask is True and re-index vertices compactly."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    valid_tri = keep_mask[faces[:, 0]] & keep_mask[faces[:, 1]] & keep_mask[faces[:, 2]]
    if not np.any(valid_tri):
        return np.zeros((0, 3), dtype=np.int32)
    remap = np.full(len(keep_mask), -1, dtype=np.int32)
    remap[keep_mask] = np.arange(int(np.sum(keep_mask)), dtype=np.int32)
    return remap[faces[valid_tri]].astype(np.int32)


def filter_point_cloud_3d(
    xyz: np.ndarray,
    rgb: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    *,
    sor_k: int = 16,
    sor_std_ratio: float = 2.2,
    radius_mm: float | None = None,
    min_radius_neighbors: int = 4,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Apply 3D k-NN Statistical Outlier Removal (SOR) and optional radius outlier filtering.

    Returns `(xyz_clean, rgb_clean, faces_clean, keep_mask)`.
    """
    pts = np.asarray(xyz, dtype=np.float32)
    n_pts = len(pts)
    f_arr = (
        np.asarray(faces, dtype=np.int32)
        if (faces is not None and len(faces) > 0)
        else np.zeros((0, 3), dtype=np.int32)
    )
    if n_pts == 0:
        rgb_out = rgb.copy() if rgb is not None else None
        return pts.copy(), rgb_out, f_arr, np.zeros(0, dtype=bool)

    keep = np.ones(n_pts, dtype=bool)
    tree: cKDTree | None = None

    if sor_k > 0 and sor_std_ratio > 0.0 and n_pts > sor_k + 2:
        tree = cKDTree(pts)
        k_q = min(int(sor_k) + 1, n_pts)
        dists, _ = tree.query(pts, k=k_q)
        mean_d = np.mean(dists[:, 1:], axis=1)
        med = float(np.median(mean_d))
        mad_sigma = 1.4826 * float(np.median(np.abs(mean_d - med)))
        sigma = mad_sigma if mad_sigma > 1e-6 else float(np.std(mean_d))
        # Preserve sharp 90-deg planar sheet corners (~1.45x interior k-NN spacing) when MAD ~ 0
        thresh = med + max(0.25, 0.65 * med, float(sor_std_ratio) * sigma)
        keep &= mean_d <= thresh

    if radius_mm is not None and radius_mm > 0.0 and min_radius_neighbors > 0 and n_pts > min_radius_neighbors:
        if tree is None:
            tree = cKDTree(pts)
        counts = tree.query_ball_point(pts, r=float(radius_mm), return_length=True)
        # query_ball_point includes self (+1)
        keep &= np.asarray(counts, dtype=np.int32) >= (int(min_radius_neighbors) + 1)

    xyz_out = pts[keep].copy()
    rgb_out = rgb[keep].copy() if rgb is not None else None
    faces_out = _compact_faces(f_arr, keep)
    return xyz_out, rgb_out, faces_out, keep


def filter_grid_outliers(
    xyz: np.ndarray,
    rc: np.ndarray,
    *,
    decoder: SealOneShotDecoder,
    snr: np.ndarray | None = None,
    peak_dn: np.ndarray | None = None,
    bit_match: np.ndarray | None = None,
    prominence_dn: np.ndarray | None = None,
    rect_xy: np.ndarray | None = None,
    config: FilterConfig | None = None,
    max_edge_over_z: float = 0.018,
    max_aspect: float = 10.0,
    build_mesh: bool = True,
) -> dict[str, Any]:
    """Filter structured-light (row, col) decoded vertices and return a clean manifold mesh."""
    cfg = config if config is not None else FilterConfig()
    c = decoder.calib
    pts = np.asarray(xyz, dtype=np.float32)
    rc_arr = np.asarray(rc, dtype=np.int32)
    n_in = len(pts)

    if n_in == 0:
        return {
            "xyz": pts.copy(),
            "rc": rc_arr.copy(),
            "faces": np.zeros((0, 3), dtype=np.int32),
            "keep_mask": np.zeros(0, dtype=bool),
            "breakdown": {
                "radiometric": 0,
                "grid_spike": 0,
                "component": 0,
                "cam_b_fov": 0,
                "grazing_or_veil": 0,
                "sor_3d": 0,
            },
        }

    keep = np.ones(n_in, dtype=bool)
    breakdown: dict[str, int] = {}

    # Stage 1: Radiometric floor (dark MJPG noise & zero-prominence background ripple)
    rad_ok = np.ones(n_in, dtype=bool)
    if peak_dn is not None and cfg.min_peak_dn > 0:
        rad_ok &= np.asarray(peak_dn) >= int(cfg.min_peak_dn)
    if snr is not None and cfg.min_snr > 0.0:
        rad_ok &= np.asarray(snr) >= float(cfg.min_snr)
    if prominence_dn is not None and cfg.min_prominence_dn > 0.0:
        rad_ok &= np.asarray(prominence_dn) >= float(cfg.min_prominence_dn)
    breakdown["radiometric"] = int(np.sum(keep & ~rad_ok))
    keep &= rad_ok

    # Stage 2: Grid 2nd-difference (Laplacian) & 1-sided linear-extrapolation boundary spike filter
    # (catches edge mixed pixels & glare spikes while having zero bias on steep tilted planes)
    n_before_spike = int(np.sum(keep))
    if cfg.max_laplacian_mm > 0.0 and n_before_spike > 0:
        gz = np.full((c.num_rows, c.num_cols), np.nan, dtype=np.float32)
        active_idx = np.nonzero(keep)[0]
        gz[rc_arr[active_idx, 0], rc_arr[active_idx, 1]] = pts[active_idx, 2]
        lap_lim = float(cfg.max_laplacian_mm)
        extrap_lim = 2.2 * lap_lim
        for idx in active_idx:
            r, col = int(rc_arr[idx, 0]), int(rc_arr[idx, 1])
            z0 = float(pts[idx, 2])
            has_l = col > 0 and not np.isnan(float(gz[r, col - 1]))
            has_r = col < c.num_cols - 1 and not np.isnan(float(gz[r, col + 1]))
            if has_l and has_r:
                if abs(z0 - 0.5 * (float(gz[r, col - 1]) + float(gz[r, col + 1]))) > lap_lim:
                    keep[idx] = False
                    continue
            elif has_r and col + 2 < c.num_cols and not np.isnan(float(gz[r, col + 2])):
                if abs(z0 - (2.0 * float(gz[r, col + 1]) - float(gz[r, col + 2]))) > extrap_lim:
                    keep[idx] = False
                    continue
            elif has_l and col - 2 >= 0 and not np.isnan(float(gz[r, col - 2])):
                if abs(z0 - (2.0 * float(gz[r, col - 1]) - float(gz[r, col - 2]))) > extrap_lim:
                    keep[idx] = False
                    continue

            has_u = r > 0 and not np.isnan(float(gz[r - 1, col]))
            has_d = r < c.num_rows - 1 and not np.isnan(float(gz[r + 1, col]))
            if has_u and has_d:
                if abs(z0 - 0.5 * (float(gz[r - 1, col]) + float(gz[r + 1, col]))) > lap_lim:
                    keep[idx] = False
                    continue
            elif has_d and r + 2 < c.num_rows and not np.isnan(float(gz[r + 2, col])):
                if abs(z0 - (2.0 * float(gz[r + 1, col]) - float(gz[r + 2, col]))) > extrap_lim:
                    keep[idx] = False
                    continue
            elif has_u and r - 2 >= 0 and not np.isnan(float(gz[r - 2, col])):
                if abs(z0 - (2.0 * float(gz[r - 1, col]) - float(gz[r - 2, col]))) > extrap_lim:
                    keep[idx] = False
                    continue
    breakdown["grid_spike"] = n_before_spike - int(np.sum(keep))

    # Stage 3: 4-connected (row, col) component code support, column span & Cam B FOV check
    n_before_comp = int(np.sum(keep))
    n_cam_b_dropped = 0
    if n_before_comp > 0:
        keep = prune_weak_grid_components(
            rc_arr,
            num_rows=c.num_rows,
            num_cols=c.num_cols,
            min_comp_size=cfg.min_comp_size,
            min_col_span=cfg.min_col_span,
            min_triplets=cfg.min_triplets,
            min_runs4=cfg.min_runs4,
            bit_match=bit_match,
            min_code_match=cfg.min_code_match,
            active_mask=keep,
        )
        if cfg.check_cam_b_fov and np.any(keep):
            active_idx = np.nonzero(keep)[0]
            g_idx = np.full((c.num_rows, c.num_cols), -1, dtype=np.int32)
            g_idx[rc_arr[active_idx, 0], rc_arr[active_idx, 1]] = active_idx
            uv_proj, _ = cv2.projectPoints(
                pts.astype(np.float64),
                c.cam_b.rvec,
                c.cam_b.tvec,
                c.cam_b.K,
                c.cam_b.D,
            )
            uv_b_all = uv_proj.reshape(-1, 2)
            visited = np.zeros(n_in, dtype=bool)
            for seed in active_idx:
                if visited[seed]:
                    continue
                stack = [int(seed)]
                visited[seed] = True
                comp: list[int] = []
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    ru, cu = int(rc_arr[u, 0]), int(rc_arr[u, 1])
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        rn, cn = ru + dr, cu + dc
                        if 0 <= rn < c.num_rows and 0 <= cn < c.num_cols:
                            v = int(g_idx[rn, cn])
                            if v >= 0 and not visited[v]:
                                visited[v] = True
                                stack.append(v)
                if len(comp) <= int(cfg.cam_b_fov_max_comp):
                    comp_arr = np.asarray(comp, dtype=np.int32)
                    uv_c = uv_b_all[comp_arr]
                    z_c = pts[comp_arr, 2]
                    in_fov = (
                        (z_c > 80.0)
                        & (uv_c[:, 0] >= 0.0)
                        & (uv_c[:, 0] < float(c.width))
                        & (uv_c[:, 1] >= 0.0)
                        & (uv_c[:, 1] < float(c.height))
                    )
                    if float(np.mean(in_fov)) < 0.25:
                        keep[comp_arr] = False
                        n_cam_b_dropped += len(comp)

    breakdown["cam_b_fov"] = n_cam_b_dropped
    breakdown["component"] = (n_before_comp - int(np.sum(keep))) - n_cam_b_dropped

    # Stage 4: Grazing-angle triangle pruning + unreferenced ("flying veil") vertex removal
    n_before_veil = int(np.sum(keep))
    surv_idx = np.nonzero(keep)[0]
    if len(surv_idx) >= 3:
        faces_sub = decoder.triangulate_grid(
            pts[surv_idx],
            rc_arr[surv_idx],
            max_edge_over_z=max_edge_over_z,
            max_aspect=max_aspect,
        )
        if len(faces_sub) > 0 and cfg.max_grazing_deg < 89.5:
            p0 = pts[surv_idx[faces_sub[:, 0]]].astype(np.float64)
            p1 = pts[surv_idx[faces_sub[:, 1]]].astype(np.float64)
            p2 = pts[surv_idx[faces_sub[:, 2]]].astype(np.float64)
            nrm = np.cross(p1 - p0, p2 - p0)
            nrm_len = np.linalg.norm(nrm, axis=1)
            cent = (p0 + p1 + p2) / 3.0
            view_len = np.linalg.norm(cent, axis=1)
            cos_min = float(np.cos(np.radians(cfg.max_grazing_deg)))
            cos_ang = np.abs(np.sum(nrm * cent, axis=1)) / np.maximum(nrm_len * view_len, 1e-12)
            faces_sub = faces_sub[(nrm_len > 1e-9) & (cos_ang >= cos_min)]

        if cfg.min_incident_faces > 0:
            deg = (
                np.bincount(faces_sub.ravel(), minlength=len(surv_idx))
                if len(faces_sub) > 0
                else np.zeros(len(surv_idx), dtype=np.int32)
            )
            drop_sub = deg < int(cfg.min_incident_faces)
            if np.any(drop_sub):
                keep[surv_idx[drop_sub]] = False
    elif cfg.min_incident_faces > 0:
        keep[:] = False
    breakdown["grazing_or_veil"] = n_before_veil - int(np.sum(keep))

    # Stage 5: 3D k-NN Statistical Outlier Removal on surviving vertices
    n_before_sor = int(np.sum(keep))
    surv_idx = np.nonzero(keep)[0]
    if cfg.sor_k > 0 and cfg.sor_std_ratio > 0.0 and len(surv_idx) > cfg.sor_k + 4:
        _, _, _, sor_keep = filter_point_cloud_3d(
            pts[surv_idx],
            sor_k=cfg.sor_k,
            sor_std_ratio=cfg.sor_std_ratio,
        )
        if not np.all(sor_keep):
            keep[surv_idx[~sor_keep]] = False
            # Re-prune any newly isolated 0-face vertices
            surv_idx = np.nonzero(keep)[0]
            if cfg.min_incident_faces > 0 and len(surv_idx) >= 3:
                faces_chk = decoder.triangulate_grid(
                    pts[surv_idx],
                    rc_arr[surv_idx],
                    max_edge_over_z=max_edge_over_z,
                    max_aspect=max_aspect,
                )
                deg_chk = (
                    np.bincount(faces_chk.ravel(), minlength=len(surv_idx))
                    if len(faces_chk) > 0
                    else np.zeros(len(surv_idx), dtype=np.int32)
                )
                keep[surv_idx[deg_chk < int(cfg.min_incident_faces)]] = False
    breakdown["sor_3d"] = n_before_sor - int(np.sum(keep))

    xyz_out = pts[keep].copy()
    rc_out = rc_arr[keep].copy()
    faces_out = (
        decoder.triangulate_grid(
            xyz_out,
            rc_out,
            max_edge_over_z=max_edge_over_z,
            max_aspect=max_aspect,
        )
        if (build_mesh and len(xyz_out) >= 3)
        else np.zeros((0, 3), dtype=np.int32)
    )

    out: dict[str, Any] = {
        "xyz": xyz_out,
        "rc": rc_out,
        "faces": faces_out,
        "keep_mask": keep,
        "breakdown": breakdown,
    }
    if snr is not None:
        out["snr"] = np.asarray(snr)[keep].copy()
    if peak_dn is not None:
        out["peak_dn"] = np.asarray(peak_dn)[keep].copy()
    if bit_match is not None:
        out["bit_match"] = np.asarray(bit_match)[keep].copy()
    if prominence_dn is not None:
        out["prominence_dn"] = np.asarray(prominence_dn)[keep].copy()
    if rect_xy is not None:
        out["rect_xy"] = np.asarray(rect_xy)[keep].copy()
    return out


def carve_multiview_free_space(
    views: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    camera_k: np.ndarray,
    image_size: tuple[int, int],
    *,
    camera_d: np.ndarray | None = None,
    free_space_margin_mm: float = 3.0,
    splat_radius_px: int = 8,
    max_violations: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Remove multipath reflection and column-alias floaters across registered multi-view scans.

    Each element of `views` is `(xyz_world, r_world_to_cam, t_world_to_cam)`.
    If View `j` observes a real surface at depth `Z_obs` and a point from View `i` projects onto
    that pixel at `Z_test < Z_obs - free_space_margin_mm`, View `j`'s line of sight passed through
    empty space where View `i` placed the point, marking it as a free-space violation.
    """
    w_im, h_im = int(image_size[0]), int(image_size[1])
    k_mat = np.asarray(camera_k, dtype=np.float64)
    d_vec = (
        np.asarray(camera_d, dtype=np.float64)
        if camera_d is not None
        else np.zeros(5, dtype=np.float64)
    )
    ksize = 2 * max(0, int(splat_radius_px)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)) if ksize > 1 else None

    # Build a minimum-depth Z-buffer for every view
    z_buffers: list[np.ndarray] = []
    poses: list[tuple[np.ndarray, np.ndarray]] = []
    clouds: list[np.ndarray] = []

    for xyz_w, r_wc, t_wc in views:
        pts_w = np.asarray(xyz_w, dtype=np.float64)
        r_m = np.asarray(r_wc, dtype=np.float64).reshape(3, 3)
        t_v = np.asarray(t_wc, dtype=np.float64).reshape(3)
        clouds.append(np.asarray(xyz_w, dtype=np.float32))
        poses.append((r_m, t_v))

        zbuf = np.full((h_im, w_im), np.inf, dtype=np.float32)
        if len(pts_w) > 0:
            pts_c = pts_w @ r_m.T + t_v[None, :]
            in_front = pts_c[:, 2] > 1.0
            if np.any(in_front):
                uv, _ = cv2.projectPoints(
                    pts_c[in_front], np.zeros(3), np.zeros(3), k_mat, d_vec
                )
                uv = uv.reshape(-1, 2)
                ui = np.rint(uv[:, 0]).astype(np.int32)
                vi = np.rint(uv[:, 1]).astype(np.int32)
                zc = pts_c[in_front, 2].astype(np.float32)
                valid = (ui >= 0) & (ui < w_im) & (vi >= 0) & (vi < h_im)
                np.minimum.at(zbuf, (vi[valid], ui[valid]), zc[valid])

        if kernel is not None and np.any(np.isfinite(zbuf)):
            # Erode finite depth values to bridge discrete point spacing without expanding across infinity
            finite = np.isfinite(zbuf)
            fill_val = float(np.max(zbuf[finite])) + 1e4
            z_filled = np.where(finite, zbuf, fill_val)
            z_eroded = cv2.erode(z_filled, kernel)
            cov = cv2.dilate(finite.astype(np.uint8), kernel) > 0
            zbuf = np.where(cov, z_eroded, np.inf)
        z_buffers.append(zbuf)

    carved: list[np.ndarray] = []
    keep_masks: list[np.ndarray] = []

    for i, pts_f32 in enumerate(clouds):
        n_pts = len(pts_f32)
        if n_pts == 0:
            carved.append(pts_f32.copy())
            keep_masks.append(np.zeros(0, dtype=bool))
            continue

        pts_w = pts_f32.astype(np.float64)
        violations = np.zeros(n_pts, dtype=np.int32)
        for j, ((r_j, t_j), zbuf_j) in enumerate(zip(poses, z_buffers)):
            if i == j:
                continue
            pts_cj = pts_w @ r_j.T + t_j[None, :]
            front_idx = np.nonzero(pts_cj[:, 2] > 1.0)[0]
            if len(front_idx) == 0:
                continue
            uv, _ = cv2.projectPoints(
                pts_cj[front_idx], np.zeros(3), np.zeros(3), k_mat, d_vec
            )
            uv = uv.reshape(-1, 2)
            ui = np.rint(uv[:, 0]).astype(np.int32)
            vi = np.rint(uv[:, 1]).astype(np.int32)
            in_im = (ui >= 0) & (ui < w_im) & (vi >= 0) & (vi < h_im)
            if not np.any(in_im):
                continue
            chk_idx = front_idx[in_im]
            z_obs = zbuf_j[vi[in_im], ui[in_im]]
            z_test = pts_cj[chk_idx, 2].astype(np.float32)
            bad = np.isfinite(z_obs) & (z_test < (z_obs - float(free_space_margin_mm)))
            violations[chk_idx[bad]] += 1

        keep = violations <= int(max_violations)
        keep_masks.append(keep)
        carved.append(pts_f32[keep].copy())

    return carved, keep_masks
