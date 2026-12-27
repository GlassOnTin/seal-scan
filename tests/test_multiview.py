from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from seal_scan import (
    calibrate_bed_tilt_from_pure_tiles,
    calibrate_xy_lever_arm,
    cam_b_to_cam_a,
    load_calibration,
    project_world_to_cam_b,
    reconstruct_multiview_zncc_surface,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_PATH = FIXTURES / "calib_JMS1001508.txt"


def test_pure_bed_tilt_calibration_and_lever_arm_update():
    rng = np.random.default_rng(42)
    tilt_rad = math.radians(22.53)
    # Bed normal in Camera A pointing toward scanner (nz < 0)
    n_true = np.array([math.sin(tilt_rad) * 0.72, math.sin(tilt_rad) * 0.694, -math.cos(tilt_rad)], dtype=np.float64)
    n_true /= np.linalg.norm(n_true)
    p0 = np.array([0.0, 0.0, 212.0], dtype=np.float64)

    # Orthogonal tangent vectors on the simulated mirror bed
    e1 = np.array([1.0, 0.0, -n_true[0] / n_true[2]], dtype=np.float64)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_true, e1)

    tiles = []
    for _ in range(4):
        u = rng.uniform(-35.0, 35.0, size=400)
        v = rng.uniform(-25.0, 25.0, size=400)
        noise = rng.normal(0.0, 0.035, size=400)
        pts = p0 + np.outer(u, e1) + np.outer(v, e2) + np.outer(noise, n_true)
        tiles.append(pts)

    mount = calibrate_bed_tilt_from_pure_tiles(tiles, dyaw_deg=-0.80, ox_mm=114.5, oy_mm=-5.0, z_ref_mm=99.70)
    assert abs(mount.tilt_deg - 22.53) < 0.08
    assert abs(np.linalg.det(mount.r_cnc_to_cam_a) - 1.0) < 1e-12
    assert np.allclose(mount.r_cnc_to_cam_a.T @ mount.r_cnc_to_cam_a, np.eye(3), atol=1e-12)

    updated = calibrate_xy_lever_arm(mount, scanned_landmark_xy_mm=(177.03, 131.59), true_spindle_xy_mm=(167.33, 150.39))
    assert math.isclose(updated.ox_mm, 104.80, abs_tol=0.02)
    assert math.isclose(updated.oy_mm, 13.80, abs_tol=0.02)


def test_multiview_zncc_dome_reconstruction_and_streak_free_ortho():
    calib = load_calibration(CALIB_PATH)
    tilt_rad = math.radians(22.50)
    n_true = np.array([0.0, -math.sin(tilt_rad), -math.cos(tilt_rad)], dtype=np.float64)
    p0 = np.array([0.0, 0.0, 215.0], dtype=np.float64)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = np.cross(n_true, e1)
    rng = np.random.default_rng(7)
    u_b = rng.uniform(-30.0, 30.0, size=500)
    v_b = rng.uniform(-25.0, 25.0, size=500)
    bed_pts = p0 + np.outer(u_b, e1) + np.outer(v_b, e2)

    mount = calibrate_bed_tilt_from_pure_tiles([bed_pts], dyaw_deg=-0.80, ox_mm=104.8, oy_mm=13.8, z_ref_mm=99.70)

    # Synthetic 3D cabochon dome centered at (119.0, 163.0) with H_peak = 30.85 mm surrounded by featureless white PCL
    cx_t, cy_t = 119.0, 163.0
    tex_grid = cv2.GaussianBlur(rng.uniform(45.0, 215.0, (400, 400)).astype(np.float32), (0, 0), 1.6)

    def true_height_mm(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r2 = (x - cx_t) ** 2 + (y - cy_t) ** 2
        return np.where(r2 <= 16.0, 30.85 - 0.12 * (x - cx_t) - 0.06 * r2, 29.20)

    def surface_albedo_dn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r2 = (x - cx_t) ** 2 + (y - cy_t) ** 2
        fx = np.clip((x - (cx_t - 5.0)) / 0.025, 0.0, 399.0).astype(np.float32).reshape(h_im, w_im)
        fy = np.clip((y - (cy_t - 5.0)) / 0.025, 0.0, 399.0).astype(np.float32).reshape(h_im, w_im)
        grain = cv2.remap(tex_grid, fx, fy, cv2.INTER_CUBIC).reshape(x.shape)
        # Featureless uniform white PCL surround (212 DN) outside R = 3.5 mm
        return np.where(r2 <= 3.5 ** 2, grain, 212.0)

    # Render 5 synthetic 1280x720 Camera B views by forward-splatting a fine 0.03 mm 3D surface mesh,
    # or exact inverse ray marching onto true_height_mm(x, y)
    w_im, h_im = calib.width, calib.height
    uu, vv = np.meshgrid(np.arange(w_im, dtype=np.float64), np.arange(h_im, dtype=np.float64))
    pts_undist = cv2.undistortPoints(
        np.column_stack([uu.ravel(), vv.ravel()]).reshape(-1, 1, 2),
        calib.cam_b.K,
        calib.cam_b.D,
    ).reshape(-1, 2)
    rays_b = np.column_stack([pts_undist[:, 0], pts_undist[:, 1], np.ones(len(pts_undist))])
    rays_b /= np.linalg.norm(rays_b, axis=1, keepdims=True)
    orig_b_in_a = cam_b_to_cam_a(np.zeros((1, 3)), calib)[0]
    dir_b_in_a = cam_b_to_cam_a(rays_b, calib) - orig_b_in_a.reshape(1, 3)

    r_mat = mount.r_cnc_to_cam_a
    orig_cnc_rel = orig_b_in_a @ r_mat
    dir_cnc = dir_b_in_a @ r_mat

    # Center the 5 gantry translations around the exact Camera B optical-axis ray intersection with (cx_t, cy_t, 30.85)
    p_a_mid = cam_b_to_cam_a(np.array([[0.0, 0.0, 182.0]]), calib)[0]
    d_mid = p_a_mid @ r_mat
    gz_mid = 99.70 + (30.85 + mount.bed_h0_mm - d_mid[2])
    gx0 = cx_t - mount.ox_mm - d_mid[0]
    gy0 = cy_t - mount.oy_mm - d_mid[1]
    gantry_poses = [
        (gx0 - 11.0, gy0 - 7.0, gz_mid),
        (gx0, gy0 - 7.0, gz_mid),
        (gx0 + 11.0, gy0 - 7.0, gz_mid),
        (gx0 - 6.0, gy0 + 8.0, gz_mid),
        (gx0 + 6.0, gy0 + 8.0, gz_mid),
    ]
    views = []
    for gx, gy, gz in gantry_poses:
        # World point along ray t:
        # X(t) = gx + ox + orig_cnc_rel[0] + t * dir_cnc[:, 0]
        # Y(t) = gy + oy + orig_cnc_rel[1] + t * dir_cnc[:, 1]
        # H(t) = orig_cnc_rel[2] + t * dir_cnc[:, 2] - bed_h0 + (gz - z_ref)
        h0_ray = orig_cnc_rel[2] - mount.bed_h0_mm + (gz - mount.z_ref_mm)
        t_cur = (30.0 - h0_ray) / dir_cnc[:, 2]
        for _ in range(7):
            xw = gx + mount.ox_mm + orig_cnc_rel[0] + t_cur * dir_cnc[:, 0]
            yw = gy + mount.oy_mm + orig_cnc_rel[1] + t_cur * dir_cnc[:, 1]
            ht = true_height_mm(xw, yw)
            t_cur = (ht - h0_ray) / dir_cnc[:, 2]
        xw = gx + mount.ox_mm + orig_cnc_rel[0] + t_cur * dir_cnc[:, 0]
        yw = gy + mount.oy_mm + orig_cnc_rel[1] + t_cur * dir_cnc[:, 1]
        dn = np.clip(surface_albedo_dn(xw, yw), 0, 255).reshape(h_im, w_im).astype(np.uint8)
        views.append(((gx, gy, gz), dn))

    # Inject a saturated 254 DN specular glint in view 0 away from center (cx_t + 1.2, cy_t) to verify glint suppression
    u_c, v_c, val_c = project_world_to_cam_b(
        np.array([[cx_t + 1.2]]), np.array([[cy_t]]), np.array([[true_height_mm(np.array(cx_t + 1.2), np.array(cy_t))]]),
        gantry_poses[0], mount, calib,
    )
    assert bool(val_c[0, 0])
    cv2.circle(views[0][1], (int(round(float(u_c[0, 0]))), int(round(float(v_c[0, 0])))), 4, 254, -1)

    res = reconstruct_multiview_zncc_surface(
        views,
        mount,
        calib,
        x_range_mm=(cx_t - 4.5, cx_t + 4.5),
        y_range_mm=(cy_t - 4.5, cy_t + 4.5),
        h_range_mm=(28.8, 31.5),
        xy_step_mm=0.08,
        h_step_mm=0.08,
        smooth_sigma_mm=0.22,
    )

    xg, yg = np.meshgrid(res.xs_mm, res.ys_mm)
    in_dome = ((xg - cx_t) ** 2 + (yg - cy_t) ** 2) <= 2.4 ** 2
    assert int(np.sum(res.reliable_mask & in_dome)) > 150
    err_mm = res.h_smooth_mm[in_dome] - true_height_mm(xg[in_dome], yg[in_dome])
    rms_um = float(np.sqrt(np.mean(err_mm ** 2))) * 1000.0
    # At B/Z ~ 22/182 = 0.121, < 180 um axial Z RMS corresponds to < 22 um (< 0.34 px) subpixel disparity accuracy
    assert rms_um < 180.0, f"Expected < 180 um axial Z RMS at B/Z=0.12, got {rms_um:.2f} um"

    # Verify featureless PCL surround has zero ZNCC false positives and smooth streak-free ortho (~212 DN)
    out_pcl = ((xg - cx_t) ** 2 + (yg - cy_t) ** 2) >= 4.1 ** 2
    assert int(np.sum(res.reliable_mask & out_pcl)) == 0
    assert float(np.std(res.ortho_diffuse[out_pcl])) < 1.5

    # Verify 254 DN single-view glint at (cx_t + 1.2, cy_t) was suppressed in ortho_diffuse (< 205 DN)
    c_glint = int(round((cx_t + 1.2 - res.xs_mm[0]) / 0.08))
    r_glint = len(res.ys_mm) // 2
    assert float(res.ortho_diffuse[r_glint, c_glint]) < 205.0
