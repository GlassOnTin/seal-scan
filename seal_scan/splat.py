"""3D Gaussian Splatting (3DGS / 2DGS) analytic surface-splat and multi-view dataset export.

Provides two workflows for generating Gaussian Splat outputs from `seal-scan`:
1. **Direct analytic surface splats** (`mesh_to_gaussian_splats`, `point_cloud_to_gaussian_splats`,
   `multiview_surface_to_gaussian_splats`): converts a structured-light triangle mesh (with optional
   `K^2` barycentric subdivision and subpixel Camera B texture projection), unstructured 3D point
   cloud, or multi-view ZNCC heightfield directly into anisotropic surface-aligned 3D Gaussians and
   writes standard Inria/gsplat/SuperSplat `.ply` or compact 32-byte WebGL `.splat` files.
2. **Multi-view photometric training dataset export** (`export_gsplat_dataset`): exports posed
   Camera B views (e.g. projector-off CNC gantry captures) + metric 3D seed points into Nerfstudio
   `transforms.json` + `points3D.ply` and COLMAP text (`cameras.txt`, `images.txt`, `points3D.txt`)
   so `gsplat`, `ns-train splatfacto`, or `2d-gaussian-splatting` can optimize degree-3 Spherical
   Harmonics without running COLMAP SfM.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .calibration import SealCalibration
from .decoder import FAST_30HZ_HEIGHT, FAST_30HZ_SCALE, FAST_30HZ_WIDTH
from .multiview import MultiviewSurfaceResult, TiltedScannerMount
from .ply import write_ply


# 0th-order Spherical Harmonic constant Y_0^0 = 0.5 * sqrt(1 / pi)
SH_C0 = 0.28209479177387814


@dataclass(frozen=True)
class GaussianSplatCloud:
    """Anisotropic 3D Gaussian Splat attributes following the standard 3DGS convention."""

    xyz: np.ndarray        # (N, 3) float32 positions
    normals: np.ndarray    # (N, 3) float32 unit surface normals
    f_dc: np.ndarray       # (N, 3) float32 0th-order SH color: (rgb/255 - 0.5) / SH_C0
    opacities: np.ndarray  # (N,) float32 pre-sigmoid logit opacity: ln(a / (1 - a))
    scales: np.ndarray     # (N, 3) float32 log-scales: ln(sigma_x), ln(sigma_y), ln(sigma_z)
    quats: np.ndarray      # (N, 4) float32 unit quaternions (w, x, y, z) = (rot_0..rot_3)
    f_rest: np.ndarray | None = None  # Optional (N, 3*(deg+1)^2 - 3) higher-order SH coefficients


def rgb_to_sh0(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB in [0, 255] to 0th-order SH coefficients f_dc."""
    rgb_01 = np.clip(np.asarray(rgb_u8, dtype=np.float32) / 255.0, 0.0, 1.0)
    return ((rgb_01 - 0.5) / SH_C0).astype(np.float32)


def sh0_to_rgb(f_dc: np.ndarray) -> np.ndarray:
    """Convert 0th-order SH coefficients f_dc back to uint8 RGB in [0, 255]."""
    rgb_01 = np.clip(0.5 + SH_C0 * np.asarray(f_dc, dtype=np.float32), 0.0, 1.0)
    return np.rint(rgb_01 * 255.0).astype(np.uint8)


def _logit_opacity(alpha: float) -> float:
    a = min(max(float(alpha), 1e-4), 1.0 - 1e-4)
    return math.log(a / (1.0 - a))


def _rotation_matrices_to_wxyz_quats(rot_mats: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) proper rotation matrices (det=+1) to canonical (w>=0, x, y, z) quaternions."""
    if len(rot_mats) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    q_xyzw = Rotation.from_matrix(rot_mats).as_quat()  # SciPy convention: (x, y, z, w)
    quats = np.column_stack([q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]])
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    quats = np.where(quats[:, :1] < 0.0, -quats, quats)
    return quats.astype(np.float32)


def _wxyz_quats_to_rotation_matrices(quats: np.ndarray) -> np.ndarray:
    """Convert (N, 4) (w, x, y, z) quaternions to (N, 3, 3) active rotation matrices."""
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q_xyzw = np.column_stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]])
    return Rotation.from_quat(q_xyzw).as_matrix()


def _subdivide_triangles_barycentric(subdivide: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(b0, b1, b2)` arrays of shape `(K^2, 3)` giving the 3 corner barycentric weights
    of each congruent sub-triangle in a `K`-way uniform subdivision of a reference triangle.
    """
    k = max(1, int(subdivide))
    if k == 1:
        b0 = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        b1 = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
        b2 = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        return b0, b1, b2

    inv_k = 1.0 / float(k)
    c0_list: list[tuple[float, float, float]] = []
    c1_list: list[tuple[float, float, float]] = []
    c2_list: list[tuple[float, float, float]] = []

    def bary(iu: int, iv: int) -> tuple[float, float, float]:
        u = iu * inv_k
        v = iv * inv_k
        return (1.0 - u - v, u, v)

    # Upward sub-triangles: K*(K+1)/2
    for i in range(k):
        for j in range(k - i):
            c0_list.append(bary(i, j))
            c1_list.append(bary(i + 1, j))
            c2_list.append(bary(i, j + 1))

    # Downward inverted sub-triangles: (K-1)*K/2
    for i in range(k - 1):
        for j in range(k - 1 - i):
            c0_list.append(bary(i + 1, j))
            c1_list.append(bary(i + 1, j + 1))
            c2_list.append(bary(i, j + 1))

    return (
        np.asarray(c0_list, dtype=np.float64),
        np.asarray(c1_list, dtype=np.float64),
        np.asarray(c2_list, dtype=np.float64),
    )


def _sample_cam_b_bicubic(
    xyz: np.ndarray,
    bgr_b: np.ndarray,
    calib: SealCalibration,
    fallback_rgb: np.ndarray,
) -> np.ndarray:
    """Sample subpixel bicubic RGB from Camera B onto 3D Camera-A coordinates (mm)."""
    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    img_b = cv2.cvtColor(bgr_b, cv2.COLOR_GRAY2BGR) if bgr_b.ndim == 2 else bgr_b
    hb, wb = img_b.shape[:2]

    uv_b, _ = cv2.projectPoints(
        xyz.astype(np.float64),
        calib.cam_b.rvec,
        calib.cam_b.tvec,
        calib.cam_b.K,
        calib.cam_b.D,
    )
    uv_b = uv_b.reshape(-1, 2)
    if (wb, hb) == (FAST_30HZ_WIDTH, FAST_30HZ_HEIGHT):
        uv_b = (uv_b + 0.5) * FAST_30HZ_SCALE - 0.5
    elif (wb, hb) != (calib.width, calib.height):
        sx = wb / float(calib.width)
        sy = hb / float(calib.height)
        uv_b[:, 0] = (uv_b[:, 0] + 0.5) * sx - 0.5
        uv_b[:, 1] = (uv_b[:, 1] + 0.5) * sy - 0.5

    valid = (
        (xyz[:, 2] > 20.0)
        & (uv_b[:, 0] >= 1.0)
        & (uv_b[:, 0] < wb - 2.0)
        & (uv_b[:, 1] >= 1.0)
        & (uv_b[:, 1] < hb - 2.0)
    )
    rgb_out = fallback_rgb.copy()
    if np.any(valid):
        valid_idx = np.nonzero(valid)[0]
        ux = uv_b[valid_idx, 0].astype(np.float32)
        uy = uv_b[valid_idx, 1].astype(np.float32)
        # Chunk below OpenCV imgwarp's SHRT_MAX (32767) dimension assertion
        chunk = 16384
        for start in range(0, len(valid_idx), chunk):
            stop = min(start + chunk, len(valid_idx))
            mx = ux[start:stop].reshape(-1, 1)
            my = uy[start:stop].reshape(-1, 1)
            sampled_bgr = cv2.remap(img_b, mx, my, cv2.INTER_CUBIC).reshape(-1, 3)
            rgb_out[valid_idx[start:stop]] = sampled_bgr[:, ::-1]
    return rgb_out


def mesh_to_gaussian_splats(
    xyz: np.ndarray,
    faces: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    subdivide: int = 3,
    bgr_b: np.ndarray | None = None,
    calib: SealCalibration | None = None,
    scale_factor: float = 0.85,
    normal_thickness_ratio: float = 0.05,
    opacity: float = 0.96,
    unit_scale: float = 1.0,
) -> GaussianSplatCloud:
    """Convert a triangulated 3D mesh (mm) into surface-aligned pancake 3D Gaussian Splats.

    When `faces` is empty, automatically falls back to `point_cloud_to_gaussian_splats`.
    When `subdivide > 1` and `(bgr_b, calib)` are supplied, subdivides each mesh triangle into
    `subdivide^2` sub-triangles and bicubic-samples `bgr_b` so fine `1280x720` Camera B texture
    detail is preserved on the 3D splat surface.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    n_verts = len(pts)
    rgb_v = (
        np.asarray(rgb, dtype=np.uint8)
        if rgb is not None
        else np.full((n_verts, 3), 200, dtype=np.uint8)
    )
    f_arr = np.asarray(faces, dtype=np.int32) if faces is not None else np.zeros((0, 3), dtype=np.int32)

    if n_verts == 0:
        return GaussianSplatCloud(
            xyz=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            f_dc=np.zeros((0, 3), dtype=np.float32),
            opacities=np.zeros(0, dtype=np.float32),
            scales=np.zeros((0, 3), dtype=np.float32),
            quats=np.zeros((0, 4), dtype=np.float32),
        )
    if len(f_arr) == 0:
        return point_cloud_to_gaussian_splats(
            pts.astype(np.float32),
            rgb_v,
            bgr_b=bgr_b,
            calib=calib,
            scale_factor=scale_factor,
            normal_thickness_ratio=normal_thickness_ratio,
            opacity=opacity,
            unit_scale=unit_scale,
        )

    va = pts[f_arr[:, 0]]  # (F, 3)
    vb = pts[f_arr[:, 1]]
    vc = pts[f_arr[:, 2]]
    ra = rgb_v[f_arr[:, 0]].astype(np.float64)
    rb = rgb_v[f_arr[:, 1]].astype(np.float64)
    rc_col = rgb_v[f_arr[:, 2]].astype(np.float64)

    b0, b1, b2 = _subdivide_triangles_barycentric(subdivide)  # each (S, 3)
    # Broadcast (F, 1, 3) with (1, S, 1) -> (F, S, 3) -> (F*S, 3)
    p0 = (
        va[:, None, :] * b0[None, :, 0:1]
        + vb[:, None, :] * b0[None, :, 1:2]
        + vc[:, None, :] * b0[None, :, 2:3]
    ).reshape(-1, 3)
    p1 = (
        va[:, None, :] * b1[None, :, 0:1]
        + vb[:, None, :] * b1[None, :, 1:2]
        + vc[:, None, :] * b1[None, :, 2:3]
    ).reshape(-1, 3)
    p2 = (
        va[:, None, :] * b2[None, :, 0:1]
        + vb[:, None, :] * b2[None, :, 1:2]
        + vc[:, None, :] * b2[None, :, 2:3]
    ).reshape(-1, 3)

    bc_cent = (b0 + b1 + b2) / 3.0  # (S, 3)
    rgb_interp = np.clip(
        np.rint(
            ra[:, None, :] * bc_cent[None, :, 0:1]
            + rb[:, None, :] * bc_cent[None, :, 1:2]
            + rc_col[:, None, :] * bc_cent[None, :, 2:3]
        ),
        0,
        255,
    ).astype(np.uint8).reshape(-1, 3)

    centers = (p0 + p1 + p2) / 3.0  # (M, 3)
    e01 = p1 - p0
    e02 = p2 - p0
    n_raw = np.cross(e01, e02)
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    valid = (n_len[:, 0] > 1e-11)
    if not np.all(valid):
        p0, p1, p2 = p0[valid], p1[valid], p2[valid]
        centers = centers[valid]
        e01 = e01[valid]
        n_raw = n_raw[valid]
        n_len = n_len[valid]
        rgb_interp = rgb_interp[valid]

    normals = n_raw / np.maximum(n_len, 1e-12)
    # Orient surface normals toward Camera A origin (dot(n, center) < 0, i.e. n_z < 0)
    flip = np.sum(normals * centers, axis=1, keepdims=True) > 0.0
    normals = np.where(flip, -normals, normals)

    # Local 2D orthonormal frame (u0, v0) inside each sub-triangle's plane
    u0 = e01 / np.maximum(np.linalg.norm(e01, axis=1, keepdims=True), 1e-12)
    v0 = np.cross(normals, u0)
    v0 /= np.maximum(np.linalg.norm(v0, axis=1, keepdims=True), 1e-12)

    # 2x2 vertex moment matrix M_2d = [[m_uu, m_uv], [m_uv, m_vv]] (Steiner ellipse axes)
    d0 = p0 - centers
    d1 = p1 - centers
    d2 = p2 - centers
    d0u, d0v = np.sum(d0 * u0, axis=1), np.sum(d0 * v0, axis=1)
    d1u, d1v = np.sum(d1 * u0, axis=1), np.sum(d1 * v0, axis=1)
    d2u, d2v = np.sum(d2 * u0, axis=1), np.sum(d2 * v0, axis=1)

    m_uu = (d0u * d0u + d1u * d1u + d2u * d2u) / 3.0
    m_vv = (d0v * d0v + d1v * d1v + d2v * d2v) / 3.0
    m_uv = (d0u * d0v + d1u * d1v + d2u * d2v) / 3.0

    half_tr = 0.5 * (m_uu + m_vv)
    half_diff = 0.5 * (m_uu - m_vv)
    disc = np.sqrt(np.maximum(half_diff * half_diff + m_uv * m_uv, 0.0))
    lam0 = np.maximum(half_tr + disc, 1e-10)
    lam1 = np.maximum(half_tr - disc, 1e-10)

    theta = 0.5 * np.arctan2(2.0 * m_uv, m_uu - m_vv)
    ct = np.cos(theta)[:, None]
    st = np.sin(theta)[:, None]
    t0 = ct * u0 + st * v0
    t1 = -st * u0 + ct * v0
    # Guarantee exact right-handed SO(3) columns [t0, t1, normals]
    rot_mats = np.stack([t0, t1, normals], axis=-1)
    quats = _rotation_matrices_to_wxyz_quats(rot_mats)

    us = float(unit_scale)
    sig0 = np.maximum(float(scale_factor) * np.sqrt(lam0) * us, 1e-6)
    sig1 = np.maximum(float(scale_factor) * np.sqrt(lam1) * us, 1e-6)
    sig2 = np.maximum(float(normal_thickness_ratio) * 0.5 * (sig0 + sig1), 1e-7)
    log_scales = np.log(np.column_stack([sig0, sig1, sig2])).astype(np.float32)

    if bgr_b is not None and calib is not None:
        rgb_surf = _sample_cam_b_bicubic(centers, bgr_b, calib, rgb_interp)
    else:
        rgb_surf = rgb_interp

    m_pts = len(centers)
    opac = np.full(m_pts, _logit_opacity(opacity), dtype=np.float32)
    return GaussianSplatCloud(
        xyz=(centers * us).astype(np.float32),
        normals=normals.astype(np.float32),
        f_dc=rgb_to_sh0(rgb_surf),
        opacities=opac,
        scales=log_scales,
        quats=quats,
    )


def point_cloud_to_gaussian_splats(
    xyz: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    bgr_b: np.ndarray | None = None,
    calib: SealCalibration | None = None,
    k_neighbors: int = 12,
    scale_factor: float = 0.65,
    normal_thickness_ratio: float = 0.05,
    opacity: float = 0.95,
    unit_scale: float = 1.0,
) -> GaussianSplatCloud:
    """Convert an unstructured 3D point cloud into local-PCA surface-aligned Gaussian Splats."""
    pts = np.asarray(xyz, dtype=np.float64)
    n_pts = len(pts)
    rgb_v = (
        np.asarray(rgb, dtype=np.uint8)
        if rgb is not None
        else np.full((n_pts, 3), 200, dtype=np.uint8)
    )
    if n_pts == 0:
        return GaussianSplatCloud(
            xyz=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            f_dc=np.zeros((0, 3), dtype=np.float32),
            opacities=np.zeros(0, dtype=np.float32),
            scales=np.zeros((0, 3), dtype=np.float32),
            quats=np.zeros((0, 4), dtype=np.float32),
        )

    us = float(unit_scale)
    if n_pts < 4:
        sig = np.full((n_pts, 3), math.log(0.5 * us), dtype=np.float32)
        nrm = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (n_pts, 1))
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_pts, 1))
        return GaussianSplatCloud(
            xyz=(pts * us).astype(np.float32),
            normals=nrm,
            f_dc=rgb_to_sh0(rgb_v),
            opacities=np.full(n_pts, _logit_opacity(opacity), dtype=np.float32),
            scales=sig,
            quats=quats,
        )

    tree = cKDTree(pts)
    kq = min(max(4, int(k_neighbors) + 1), n_pts)
    dists, idx = tree.query(pts, k=kq)
    nb = pts[idx[:, 1:]]  # (N, K, 3)
    centered = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / float(kq - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending eigenvalues [0=normal, 1=minor, 2=major]

    t0 = eigvecs[:, :, 2]
    t1 = eigvecs[:, :, 1]
    normals = np.cross(t0, t1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # Orient normal toward origin / -Z
    flip = np.sum(normals * pts, axis=1) > 0.0
    if np.any(flip):
        normals[flip] = -normals[flip]
        t1[flip] = -t1[flip]

    rot_mats = np.stack([t0, t1, normals], axis=-1)
    quats = _rotation_matrices_to_wxyz_quats(rot_mats)

    # Scale tangent axes from 3 nearest-neighbor spacing modulated by PCA anisotropy
    nn_step = np.mean(dists[:, 1 : min(4, kq)], axis=1)
    aniso = np.sqrt(np.clip(eigvals[:, 1] / np.maximum(eigvals[:, 2], 1e-9), 0.25, 1.0))
    sig0 = np.maximum(float(scale_factor) * nn_step * us, 1e-6)
    sig1 = np.maximum(sig0 * aniso, 1e-6)
    sig2 = np.maximum(float(normal_thickness_ratio) * 0.5 * (sig0 + sig1), 1e-7)
    log_scales = np.log(np.column_stack([sig0, sig1, sig2])).astype(np.float32)

    if bgr_b is not None and calib is not None:
        rgb_out = _sample_cam_b_bicubic(pts, bgr_b, calib, rgb_v)
    else:
        rgb_out = rgb_v

    return GaussianSplatCloud(
        xyz=(pts * us).astype(np.float32),
        normals=normals.astype(np.float32),
        f_dc=rgb_to_sh0(rgb_out),
        opacities=np.full(n_pts, _logit_opacity(opacity), dtype=np.float32),
        scales=log_scales,
        quats=quats,
    )


def multiview_surface_to_gaussian_splats(
    result: MultiviewSurfaceResult,
    *,
    stride: int = 1,
    reliable_only: bool = False,
    scale_factor: float = 0.68,
    normal_thickness_ratio: float = 0.05,
    opacity: float = 0.96,
    unit_scale: float = 1.0,
) -> GaussianSplatCloud:
    """Convert a `MultiviewSurfaceResult` heightfield + glint-free orthophoto into 3DGS surfels."""
    st = max(1, int(stride))
    xs = np.asarray(result.xs_mm, dtype=np.float64)[::st]
    ys = np.asarray(result.ys_mm, dtype=np.float64)[::st]
    h_grid = np.asarray(result.h_smooth_mm, dtype=np.float64)[::st, ::st]
    ortho = np.asarray(result.ortho_diffuse, dtype=np.float64)[::st, ::st]
    rel = np.asarray(result.reliable_mask, dtype=bool)[::st, ::st]

    dx = abs(float(xs[1] - xs[0])) if len(xs) > 1 else 0.08
    dy = abs(float(ys[1] - ys[0])) if len(ys) > 1 else 0.08
    # Note: ys is descending (row 0 = max Y), so dh/dy = -(dh/d_row) / dy
    dh_drow, dh_dcol = np.gradient(h_grid)
    dh_dx = dh_dcol / max(dx, 1e-9)
    dh_dy = -dh_drow / max(dy, 1e-9)

    xg, yg = np.meshgrid(xs, ys)
    mask = (rel & np.isfinite(h_grid)) if reliable_only else np.isfinite(h_grid)

    xw = xg[mask]
    yw = yg[mask]
    zw = h_grid[mask]
    hx = dh_dx[mask]
    hy = dh_dy[mask]

    n_pts = len(xw)
    if n_pts == 0:
        return GaussianSplatCloud(
            xyz=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            f_dc=np.zeros((0, 3), dtype=np.float32),
            opacities=np.zeros(0, dtype=np.float32),
            scales=np.zeros((0, 3), dtype=np.float32),
            quats=np.zeros((0, 4), dtype=np.float32),
        )

    # Tangent vectors dP/dx = (1, 0, hx), dP/dy = (0, 1, hy); outward +Z normal = (-hx, -hy, 1)
    tx = np.column_stack([np.ones(n_pts), np.zeros(n_pts), hx])
    tx_len = np.linalg.norm(tx, axis=1, keepdims=True)
    t0 = tx / np.maximum(tx_len, 1e-12)

    nrm = np.column_stack([-hx, -hy, np.ones(n_pts)])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    t1 = np.cross(nrm, t0)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)

    rot_mats = np.stack([t0, t1, nrm], axis=-1)
    quats = _rotation_matrices_to_wxyz_quats(rot_mats)

    us = float(unit_scale)
    # Foreshortening stretch on sloped cells: length along x is dx * sqrt(1 + hx^2)
    sig0 = np.maximum(float(scale_factor) * dx * np.sqrt(1.0 + hx * hx) * us, 1e-6)
    sig1 = np.maximum(float(scale_factor) * dy * np.sqrt(1.0 + hy * hy) * us, 1e-6)
    sig2 = np.maximum(float(normal_thickness_ratio) * 0.5 * (sig0 + sig1), 1e-7)
    log_scales = np.log(np.column_stack([sig0, sig1, sig2])).astype(np.float32)

    gray_u8 = np.clip(np.rint(ortho[mask]), 0, 255).astype(np.uint8)
    rgb = np.column_stack([gray_u8, gray_u8, gray_u8])
    pts_w = np.column_stack([xw, yw, zw]) * us

    return GaussianSplatCloud(
        xyz=pts_w.astype(np.float32),
        normals=nrm.astype(np.float32),
        f_dc=rgb_to_sh0(rgb),
        opacities=np.full(n_pts, _logit_opacity(opacity), dtype=np.float32),
        scales=log_scales,
        quats=quats,
    )


def write_gaussian_splat_ply(path: Path, splats: GaussianSplatCloud) -> None:
    """Write a binary little-endian 3D Gaussian Splat `.ply` (Inria / SuperSplat / gsplat schema)."""
    n_pts = len(splats.xyz)
    n_rest = splats.f_rest.shape[1] if (splats.f_rest is not None and splats.f_rest.ndim == 2) else 0

    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment Exported by seal-scan 3D Gaussian Splatting writer",
        f"element vertex {n_pts}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    for i in range(n_rest):
        header.append(f"property float f_rest_{i}")
    header += [
        "property float opacity",
        "property float scale_0",
        "property float scale_1",
        "property float scale_2",
        "property float rot_0",
        "property float rot_1",
        "property float rot_2",
        "property float rot_3",
        "end_header\n",
    ]

    fields: list[tuple[str, str]] = [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
    ]
    for i in range(n_rest):
        fields.append((f"f_rest_{i}", "<f4"))
    fields += [
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ]
    arr = np.empty(n_pts, dtype=np.dtype(fields))
    arr["x"], arr["y"], arr["z"] = splats.xyz[:, 0], splats.xyz[:, 1], splats.xyz[:, 2]
    arr["nx"], arr["ny"], arr["nz"] = splats.normals[:, 0], splats.normals[:, 1], splats.normals[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = splats.f_dc[:, 0], splats.f_dc[:, 1], splats.f_dc[:, 2]
    if n_rest > 0 and splats.f_rest is not None:
        for i in range(n_rest):
            arr[f"f_rest_{i}"] = splats.f_rest[:, i]
    arr["opacity"] = splats.opacities
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = (
        splats.scales[:, 0],
        splats.scales[:, 1],
        splats.scales[:, 2],
    )
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        splats.quats[:, 0],
        splats.quats[:, 1],
        splats.quats[:, 2],
        splats.quats[:, 3],
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write("\n".join(header).encode("ascii"))
        fp.write(arr.tobytes())


def read_gaussian_splat_ply(path: Path) -> GaussianSplatCloud:
    """Read a binary little-endian 3D Gaussian Splat `.ply` into a `GaussianSplatCloud`."""
    raw = path.read_bytes()
    marker = b"end_header\n"
    end_hdr = raw.index(marker) + len(marker)
    hdr_lines = raw[:end_hdr].decode("ascii").splitlines()

    n_verts = 0
    props: list[str] = []
    for ln in hdr_lines:
        if ln.startswith("element vertex "):
            n_verts = int(ln.split()[2])
        elif ln.startswith("property float "):
            props.append(ln.split()[2])

    dt = np.dtype([(p, "<f4") for p in props])
    arr = np.frombuffer(raw, dtype=dt, count=n_verts, offset=end_hdr)

    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
    if "nx" in props:
        normals = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32)
    else:
        normals = np.zeros_like(xyz)
    f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    opacities = arr["opacity"].astype(np.float32).copy()
    scales = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
    quats = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(
        np.float32
    )

    rest_cols = [p for p in props if p.startswith("f_rest_")]
    rest_cols.sort(key=lambda s: int(s.split("_")[-1]))
    f_rest = (
        np.column_stack([arr[p] for p in rest_cols]).astype(np.float32) if rest_cols else None
    )
    return GaussianSplatCloud(
        xyz=xyz,
        normals=normals,
        f_dc=f_dc,
        opacities=opacities,
        scales=scales,
        quats=quats,
        f_rest=f_rest,
    )


def write_antimatter15_splat(path: Path, splats: GaussianSplatCloud) -> None:
    """Write compact 32-byte-per-splat WebGL `.splat` binary format (sorted by size*opacity)."""
    n_pts = len(splats.xyz)
    dt = np.dtype(
        [
            ("xyz", "<f4", (3,)),
            ("scale_lin", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("quat_u8", "u1", (4,)),
        ]
    )
    if n_pts == 0:
        path.write_bytes(b"")
        return

    scale_lin = np.exp(splats.scales).astype(np.float32)
    alpha_01 = 1.0 / (1.0 + np.exp(-splats.opacities.astype(np.float64)))
    importance = np.prod(scale_lin, axis=1) * alpha_01
    order = np.argsort(-importance)

    rgb = sh0_to_rgb(splats.f_dc[order])
    alpha_u8 = np.clip(np.rint(alpha_01[order] * 255.0), 0, 255).astype(np.uint8)
    q = splats.quats[order].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q_u8 = np.clip(np.rint(q * 128.0 + 128.0), 0, 255).astype(np.uint8)

    buf = np.empty(n_pts, dtype=dt)
    buf["xyz"] = splats.xyz[order]
    buf["scale_lin"] = scale_lin[order]
    buf["rgba"][:, :3] = rgb
    buf["rgba"][:, 3] = alpha_u8
    buf["quat_u8"] = q_u8

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def read_antimatter15_splat(path: Path) -> GaussianSplatCloud:
    """Read a 32-byte-per-splat WebGL `.splat` file back into a `GaussianSplatCloud`."""
    raw = path.read_bytes()
    dt = np.dtype(
        [
            ("xyz", "<f4", (3,)),
            ("scale_lin", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("quat_u8", "u1", (4,)),
        ]
    )
    arr = np.frombuffer(raw, dtype=dt)
    n_pts = len(arr)
    if n_pts == 0:
        return GaussianSplatCloud(
            xyz=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            f_dc=np.zeros((0, 3), dtype=np.float32),
            opacities=np.zeros(0, dtype=np.float32),
            scales=np.zeros((0, 3), dtype=np.float32),
            quats=np.zeros((0, 4), dtype=np.float32),
        )

    xyz = arr["xyz"].astype(np.float32).copy()
    scales = np.log(np.maximum(arr["scale_lin"].astype(np.float32), 1e-8))
    f_dc = rgb_to_sh0(arr["rgba"][:, :3])
    alpha = np.clip(arr["rgba"][:, 3].astype(np.float64) / 255.0, 1e-4, 1.0 - 1e-4)
    opacities = np.log(alpha / (1.0 - alpha)).astype(np.float32)
    q = (arr["quat_u8"].astype(np.float64) - 128.0) / 128.0
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    rot_mats = _wxyz_quats_to_rotation_matrices(q)
    normals = rot_mats[:, :, 2].astype(np.float32)
    return GaussianSplatCloud(
        xyz=xyz,
        normals=normals,
        f_dc=f_dc,
        opacities=opacities,
        scales=scales,
        quats=q.astype(np.float32),
    )


def render_splats_pinhole(
    splats: GaussianSplatCloud,
    *,
    r_world_to_cam: np.ndarray,
    t_world_to_cam: np.ndarray,
    camera_k: np.ndarray,
    image_size: tuple[int, int],
    bg_rgb: tuple[int, int, int] = (0, 0, 0),
    z_near: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Software EWA perspective 3D Gaussian Splat renderer for geometric & photometric verification.

    Returns `(rgb_uint8 [H, W, 3], alpha_float32 [H, W])`.
    """
    w_im, h_im = int(image_size[0]), int(image_size[1])
    bg = np.asarray(bg_rgb, dtype=np.float32) / 255.0
    if len(splats.xyz) == 0:
        out_rgb = np.broadcast_to(np.asarray(bg_rgb, dtype=np.uint8), (h_im, w_im, 3)).copy()
        return out_rgb, np.zeros((h_im, w_im), dtype=np.float32)

    r_wc = np.asarray(r_world_to_cam, dtype=np.float64).reshape(3, 3)
    t_wc = np.asarray(t_world_to_cam, dtype=np.float64).reshape(3)
    k_m = np.asarray(camera_k, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(k_m[0, 0]), float(k_m[1, 1]), float(k_m[0, 2]), float(k_m[1, 2])

    pts_c = splats.xyz.astype(np.float64) @ r_wc.T + t_wc[None, :]
    in_front = pts_c[:, 2] > float(z_near)
    if not np.any(in_front):
        out_rgb = np.broadcast_to(np.asarray(bg_rgb, dtype=np.uint8), (h_im, w_im, 3)).copy()
        return out_rgb, np.zeros((h_im, w_im), dtype=np.float32)

    idx_f = np.nonzero(in_front)[0]
    pts_c = pts_c[idx_f]
    inv_z = 1.0 / pts_c[:, 2]
    uc = fx * pts_c[:, 0] * inv_z + cx
    vc = fy * pts_c[:, 1] * inv_z + cy

    # Compute 3D covariances in camera space: Sigma_c = (R_wc @ R_q) @ diag(sigma^2) @ (R_wc @ R_q)^T
    rot_w = _wxyz_quats_to_rotation_matrices(splats.quats[idx_f])
    rot_c = np.einsum("ij,njk->nik", r_wc, rot_w)
    var = np.exp(2.0 * np.clip(splats.scales[idx_f].astype(np.float64), -20.0, 10.0))
    cov_c = np.einsum("nij,nj,nkj->nik", rot_c, var, rot_c)

    # EWA perspective Jacobian J (N, 2, 3) -> Sigma_2d = J @ cov_c @ J^T + 0.3 * I
    inv_z2 = inv_z * inv_z
    j00 = fx * inv_z
    j02 = -fx * pts_c[:, 0] * inv_z2
    j11 = fy * inv_z
    j12 = -fy * pts_c[:, 1] * inv_z2

    s00 = j00 * (cov_c[:, 0, 0] * j00 + cov_c[:, 0, 2] * j02) + j02 * (
        cov_c[:, 2, 0] * j00 + cov_c[:, 2, 2] * j02
    ) + 0.3
    s01 = j00 * (cov_c[:, 0, 1] * j11 + cov_c[:, 0, 2] * j12) + j02 * (
        cov_c[:, 2, 1] * j11 + cov_c[:, 2, 2] * j12
    )
    s11 = j11 * (cov_c[:, 1, 1] * j11 + cov_c[:, 1, 2] * j12) + j12 * (
        cov_c[:, 2, 1] * j11 + cov_c[:, 2, 2] * j12
    ) + 0.3

    det = s00 * s11 - s01 * s01
    valid_cov = det > 1e-9
    half_tr = 0.5 * (s00 + s11)
    lam_max = half_tr + np.sqrt(np.maximum(0.25 * (s00 - s11) ** 2 + s01 * s01, 0.0))
    radii = np.ceil(3.0 * np.sqrt(np.maximum(lam_max, 0.1))).astype(np.int32)

    in_screen = (
        valid_cov
        & (uc + radii >= 0)
        & (uc - radii < w_im)
        & (vc + radii >= 0)
        & (vc - radii < h_im)
    )
    if not np.any(in_screen):
        out_rgb = np.broadcast_to(np.asarray(bg_rgb, dtype=np.uint8), (h_im, w_im, 3)).copy()
        return out_rgb, np.zeros((h_im, w_im), dtype=np.float32)

    vis = np.nonzero(in_screen)[0]
    order = vis[np.argsort(pts_c[vis, 2])]  # Front-to-back depth sort

    inv_det = 1.0 / det[order]
    cxx = (s11[order] * inv_det).astype(np.float32)
    cxy = (-s01[order] * inv_det).astype(np.float32)
    cyy = (s00[order] * inv_det).astype(np.float32)
    uc_o = uc[order].astype(np.float32)
    vc_o = vc[order].astype(np.float32)
    rad_o = np.minimum(radii[order], max(w_im, h_im))

    rgb_01 = np.clip(0.5 + SH_C0 * splats.f_dc[idx_f[order]].astype(np.float32), 0.0, 1.0)
    alpha_0 = (1.0 / (1.0 + np.exp(-splats.opacities[idx_f[order]].astype(np.float32)))).astype(
        np.float32
    )

    trans = np.ones((h_im, w_im), dtype=np.float32)
    accum = np.zeros((h_im, w_im, 3), dtype=np.float32)

    for k in range(len(order)):
        r_px = int(rad_o[k])
        u0_f = float(uc_o[k])
        v0_f = float(vc_o[k])
        x0 = max(0, int(math.floor(u0_f - r_px)))
        x1 = min(w_im, int(math.ceil(u0_f + r_px)) + 1)
        y0 = max(0, int(math.floor(v0_f - r_px)))
        y1 = min(h_im, int(math.ceil(v0_f + r_px)) + 1)
        if x0 >= x1 or y0 >= y1:
            continue

        t_patch = trans[y0:y1, x0:x1]
        if float(t_patch.max()) < 1e-3:
            continue

        dx = np.arange(x0, x1, dtype=np.float32)[None, :] - u0_f
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - v0_f
        pwr = -0.5 * (cxx[k] * dx * dx + 2.0 * cxy[k] * dx * dy + cyy[k] * dy * dy)
        if float(pwr.max()) < -11.0:
            continue
        a = np.minimum(0.99, alpha_0[k] * np.exp(np.maximum(pwr, -20.0)))
        a = np.where((pwr <= 0.0) & (a >= (1.0 / 255.0)), a, 0.0)
        w = t_patch * a
        accum[y0:y1, x0:x1] += w[:, :, None] * rgb_01[k][None, None, :]
        trans[y0:y1, x0:x1] = t_patch * (1.0 - a)

    alpha_out = (1.0 - trans).astype(np.float32)
    comp = accum + trans[:, :, None] * bg[None, None, :]
    rgb_u8 = np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8)
    return rgb_u8, alpha_out


def export_gsplat_dataset(
    output_dir: Path,
    *,
    cam_b_views: Sequence[tuple[tuple[float, float, float] | np.ndarray, np.ndarray]],
    mount: TiltedScannerMount,
    calib: SealCalibration,
    seed_xyz_world: np.ndarray,
    seed_rgb: np.ndarray | None = None,
    undistort_images: bool = True,
) -> dict[str, Any]:
    """Export gantry-posed Camera B frames and metric 3D seed points for `gsplat` / Nerfstudio / 2DGS.

    Writes:
      - `images/frame_XXXX.png` (undistorted pinhole images by default so standard 3DGS rasterizers
        without radial distortion shaders work directly)
      - `points3D.ply` (metric seed point cloud in CNC world `mm` coordinates)
      - `transforms.json` (Nerfstudio / `splatfacto` schema with OpenGL `c2w` `transform_matrix`
        and `ply_file_path`)
      - `colmap/sparse/0/{cameras.txt, images.txt, points3D.txt}` (COLMAP text model for Inria 3DGS,
        `gsplat` simple_trainer, and `2d-gaussian-splatting`)
    """
    if len(cam_b_views) == 0:
        raise ValueError("cam_b_views must contain at least 1 posed Camera B frame")

    out = Path(output_dir)
    img_dir = out / "images"
    colmap_dir = out / "colmap" / "sparse" / "0"
    img_dir.mkdir(parents=True, exist_ok=True)
    colmap_dir.mkdir(parents=True, exist_ok=True)

    pts_seed = np.asarray(seed_xyz_world, dtype=np.float32)
    rgb_seed = (
        np.asarray(seed_rgb, dtype=np.uint8)
        if seed_rgb is not None
        else np.full((len(pts_seed), 3), 200, dtype=np.uint8)
    )
    ply_seed_path = out / "points3D.ply"
    write_ply(ply_seed_path, pts_seed, rgb_seed, None)

    w_im, h_im = int(calib.width), int(calib.height)
    k_b = calib.cam_b.K
    d_b = calib.cam_b.D
    fx, fy, cx, cy = float(k_b[0, 0]), float(k_b[1, 1]), float(k_b[0, 2]), float(k_b[1, 2])

    map1_u: np.ndarray | None = None
    map2_u: np.ndarray | None = None
    if undistort_images:
        map1_u, map2_u = cv2.initUndistortRectifyMap(
            k_b, d_b, np.eye(3), k_b, (w_im, h_im), cv2.CV_32FC1
        )

    # World-to-Camera-B OpenCV transform for gantry pose g = (gx, gy, gz):
    # P_a = mount.r_cnc_to_cam_a @ (P_w - o_gantry)
    # P_b = R_b @ P_a + t_b = (R_b @ mount.r_cnc_to_cam_a) @ P_w + (t_b - R_w2c @ o_gantry)
    r_w2c = calib.cam_b.R @ mount.r_cnc_to_cam_a
    r_c2w_cv = r_w2c.T
    q_w2c = _rotation_matrices_to_wxyz_quats(r_w2c[None, :, :])[0]  # (qw, qx, qy, qz)
    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])

    ns_frames: list[dict[str, Any]] = []
    colmap_image_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]

    for idx, (g_xyz, img_raw) in enumerate(cam_b_views):
        g = np.asarray(g_xyz, dtype=np.float64).ravel()
        o_gantry = np.array(
            [
                g[0] + mount.ox_mm,
                g[1] + mount.oy_mm,
                (g[2] - mount.z_ref_mm) - mount.bed_h0_mm,
            ],
            dtype=np.float64,
        )
        t_w2c = calib.cam_b.tvec - (r_w2c @ o_gantry)
        t_c2w = -r_c2w_cv @ t_w2c

        c2w_cv = np.eye(4, dtype=np.float64)
        c2w_cv[:3, :3] = r_c2w_cv
        c2w_cv[:3, 3] = t_c2w
        c2w_gl = c2w_cv @ cv_to_gl

        im_bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR) if img_raw.ndim == 2 else img_raw
        if undistort_images and map1_u is not None and map2_u is not None:
            im_out = cv2.remap(im_bgr, map1_u, map2_u, cv2.INTER_CUBIC)
        else:
            im_out = im_bgr

        fname = f"frame_{idx:04d}.png"
        cv2.imwrite(str(img_dir / fname), im_out)

        ns_frames.append(
            {
                "file_path": f"images/{fname}",
                "transform_matrix": c2w_gl.tolist(),
            }
        )
        img_id = idx + 1
        colmap_image_lines.append(
            f"{img_id} {q_w2c[0]:.9f} {q_w2c[1]:.9f} {q_w2c[2]:.9f} {q_w2c[3]:.9f} "
            f"{t_w2c[0]:.6f} {t_w2c[1]:.6f} {t_w2c[2]:.6f} 1 {fname}"
        )
        colmap_image_lines.append("")

    tf_doc: dict[str, Any] = {
        "camera_model": "PINHOLE" if undistort_images else "OPENCV",
        "fl_x": fx,
        "fl_y": fy,
        "cx": cx,
        "cy": cy,
        "w": w_im,
        "h": h_im,
        "ply_file_path": "points3D.ply",
        "frames": ns_frames,
    }
    if not undistort_images:
        d_flat = d_b.ravel()
        tf_doc["k1"] = float(d_flat[0])
        tf_doc["k2"] = float(d_flat[1])
        tf_doc["p1"] = float(d_flat[2])
        tf_doc["p2"] = float(d_flat[3])

    (out / "transforms.json").write_text(json.dumps(tf_doc, indent=2) + "\n", encoding="utf-8")

    # Write COLMAP text model
    if undistort_images:
        cam_line = f"1 PINHOLE {w_im} {h_im} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}"
    else:
        df = d_b.ravel()
        cam_line = (
            f"1 OPENCV {w_im} {h_im} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f} "
            f"{df[0]:.8f} {df[1]:.8f} {df[2]:.8f} {df[3]:.8f}"
        )
    (colmap_dir / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"{cam_line}\n",
        encoding="utf-8",
    )
    (colmap_dir / "images.txt").write_text(
        "\n".join(colmap_image_lines) + "\n",
        encoding="utf-8",
    )
    pt_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    for pid, ((px, py, pz), (pr, pg, pb)) in enumerate(zip(pts_seed, rgb_seed), start=1):
        pt_lines.append(f"{pid} {px:.5f} {py:.5f} {pz:.5f} {int(pr)} {int(pg)} {int(pb)} 0.05")
    (colmap_dir / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

    return {
        "output_dir": str(out),
        "num_frames": len(ns_frames),
        "num_seed_points": len(pts_seed),
        "undistorted": undistort_images,
    }
