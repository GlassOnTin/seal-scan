from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from seal_scan import (
    MultiviewSurfaceResult,
    SealOneShotDecoder,
    calibrate_bed_tilt_from_pure_tiles,
    load_calibration,
    project_world_to_cam_b,
)
from seal_scan.cli import main as cli_main
from seal_scan.splat import (
    SH_C0,
    export_gsplat_dataset,
    mesh_to_gaussian_splats,
    multiview_surface_to_gaussian_splats,
    point_cloud_to_gaussian_splats,
    read_antimatter15_splat,
    read_gaussian_splat_ply,
    render_splats_pinhole,
    write_antimatter15_splat,
    write_gaussian_splat_ply,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_PATH = FIXTURES / "calib_JMS1001508.txt"
CELL_FRAME_PATH = FIXTURES / "cell210_b6_camA.jpg"


def test_analytic_mesh_to_gaussian_splats_io_and_pinhole_render(tmp_path: Path) -> None:
    gray_a = cv2.imread(str(CELL_FRAME_PATH), cv2.IMREAD_GRAYSCALE)
    assert gray_a is not None
    calib = load_calibration(CALIB_PATH)
    dec = SealOneShotDecoder(calib)

    res = dec.decode(gray_a, reject_saturated=True, filter_outliers=True)
    xyz = res["xyz"]
    faces = res["faces"]
    assert len(faces) > 2000

    # Synthesize a sharp high-contrast 1280x720 Camera B texture (fine sinusoid + checker bands)
    uu, vv = np.meshgrid(
        np.arange(calib.width, dtype=np.float32),
        np.arange(calib.height, dtype=np.float32),
    )
    pat_r = np.clip(130.0 + 85.0 * np.sin(uu / 9.0) * np.cos(vv / 11.0), 15, 245).astype(np.uint8)
    pat_g = np.clip(125.0 + 80.0 * np.cos(vv / 8.0), 15, 245).astype(np.uint8)
    pat_b = np.clip(120.0 + 75.0 * np.sin((uu + vv) / 12.0), 15, 245).astype(np.uint8)
    bgr_b = np.dstack([pat_b, pat_g, pat_r])

    splats = mesh_to_gaussian_splats(
        xyz,
        faces,
        res["rgb"],
        subdivide=4,
        bgr_b=bgr_b,
        calib=calib,
        opacity=0.96,
    )
    # subdivide=4 splits each triangle into 4^2 = 16 sub-triangles (> 35,000 splats, exceeding OpenCV SHRT_MAX=32767)
    assert len(splats.xyz) == 16 * len(faces)
    assert len(splats.xyz) > 35000

    # Verify quaternion unit norm, pancake anisotropy (normal thickness << tangent scale), and SH encoding
    q_norm = np.linalg.norm(splats.quats, axis=1)
    np.testing.assert_allclose(q_norm, 1.0, atol=1e-5)
    sigmas = np.exp(splats.scales)
    assert float(np.median(sigmas[:, 2] / np.minimum(sigmas[:, 0], sigmas[:, 1]))) < 0.20
    assert np.all(splats.normals[:, 2] < 0.0)
    alpha = 1.0 / (1.0 + np.exp(-splats.opacities))
    np.testing.assert_allclose(alpha, 0.96, atol=1e-4)

    # Verify 3DGS .ply round-trip (standard Inria / SuperSplat / gsplat schema, zero face elements)
    ply_path = tmp_path / "cell_3dgs.ply"
    write_gaussian_splat_ply(ply_path, splats)
    hdr_head = ply_path.read_bytes()[:600].decode("ascii", errors="ignore")
    assert "property float f_dc_0" in hdr_head
    assert "property float scale_0" in hdr_head
    assert "property float rot_0" in hdr_head
    assert "element face" not in hdr_head

    splats_rt = read_gaussian_splat_ply(ply_path)
    np.testing.assert_allclose(splats_rt.xyz, splats.xyz, atol=1e-5)
    np.testing.assert_allclose(splats_rt.f_dc, splats.f_dc, atol=1e-5)
    np.testing.assert_allclose(splats_rt.scales, splats.scales, atol=1e-5)
    np.testing.assert_allclose(splats_rt.quats, splats.quats, atol=1e-5)

    # Verify compact 32-byte WebGL .splat round-trip
    splat_bin = tmp_path / "cell.splat"
    write_antimatter15_splat(splat_bin, splats)
    assert splat_bin.stat().st_size == 32 * len(splats.xyz)
    splats_web = read_antimatter15_splat(splat_bin)
    assert len(splats_web.xyz) == len(splats.xyz)
    rgb_orig = np.clip((0.5 + SH_C0 * splats.f_dc) * 255.0, 0.0, 255.0)
    rgb_web = np.clip((0.5 + SH_C0 * splats_web.f_dc) * 255.0, 0.0, 255.0)
    # Sorting reorders splats front-to-back, so compare mean/quantiles
    np.testing.assert_allclose(rgb_web.mean(axis=0), rgb_orig.mean(axis=0), atol=1.5)

    # Empirically verify rendered appearance & watertightness from Camera B at 1/4 resolution (320x180)
    scale_render = 0.25
    w_r, h_r = int(calib.width * scale_render), int(calib.height * scale_render)
    k_r = calib.cam_b.K.copy()
    k_r[0, 0] *= scale_render
    k_r[1, 1] *= scale_render
    k_r[0, 2] = (k_r[0, 2] + 0.5) * scale_render - 0.5
    k_r[1, 2] = (k_r[1, 2] + 0.5) * scale_render - 0.5

    # Undistort ground-truth bgr_b to match pinhole k_r
    bgr_b_undist = cv2.undistort(bgr_b, calib.cam_b.K, calib.cam_b.D)
    gt_rgb_small = cv2.cvtColor(
        cv2.resize(bgr_b_undist, (w_r, h_r), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    )

    rgb_ren, alpha_ren = render_splats_pinhole(
        splats_rt,
        r_world_to_cam=calib.cam_b.R,
        t_world_to_cam=calib.cam_b.tvec,
        camera_k=k_r,
        image_size=(w_r, h_r),
    )
    # Erode silhouette by 3 px to measure interior watertightness and photometric error
    sil = (alpha_ren > 0.5).astype(np.uint8)
    interior = cv2.erode(sil, np.ones((7, 7), dtype=np.uint8)) > 0
    assert int(np.sum(interior)) > 400
    assert float(np.median(alpha_ren[interior])) > 0.94
    mae_dn = float(np.mean(np.abs(rgb_ren[interior].astype(np.float32) - gt_rgb_small[interior].astype(np.float32))))
    assert mae_dn < 14.0

    # Verify CLI --splat-ply and --splat offline export
    cam_b_img_path = tmp_path / "camB.png"
    cli_mesh_ply = tmp_path / "mesh.ply"
    cli_gs_ply = tmp_path / "gs.ply"
    cli_web_splat = tmp_path / "gs.splat"
    cv2.imwrite(str(cam_b_img_path), bgr_b)
    rc = cli_main(
        [
            "--input-cam-a",
            str(CELL_FRAME_PATH),
            "--input-cam-b",
            str(cam_b_img_path),
            "--calib",
            str(CALIB_PATH),
            "--clean",
            "--splat-ply",
            str(cli_gs_ply),
            "--splat",
            str(cli_web_splat),
            "--splat-subdivide",
            "2",
            "-o",
            str(cli_mesh_ply),
        ]
    )
    assert rc == 0
    assert cli_gs_ply.exists()
    assert cli_web_splat.exists()
    gs_cli = read_gaussian_splat_ply(cli_gs_ply)
    assert len(gs_cli.xyz) == 4 * len(faces)


def test_point_cloud_pca_splats_and_multiview_zncc_surface_splats() -> None:
    # 1. Unstructured 3D tilted plane -> PCA tangent-frame splats
    n_true = np.array([0.28, -0.19, -0.9408], dtype=np.float64)
    n_true /= np.linalg.norm(n_true)
    e1 = np.array([1.0, 0.0, 0.0]) - n_true[0] * n_true
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_true, e1)

    u, v = np.meshgrid(np.linspace(-10.0, 10.0, 20), np.linspace(-10.0, 10.0, 20))
    pts = (
        np.array([0.0, 0.0, 210.0])[None, :]
        + np.outer(u.ravel(), e1)
        + np.outer(v.ravel(), e2)
    ).astype(np.float32)
    rgb = np.full((len(pts), 3), 175, dtype=np.uint8)

    pc_splats = point_cloud_to_gaussian_splats(pts, rgb, k_neighbors=12)
    assert len(pc_splats.xyz) == len(pts)
    cos_align = np.abs(pc_splats.normals @ n_true.astype(np.float32))
    assert float(np.median(cos_align)) > 0.998
    assert np.all(pc_splats.normals[:, 2] < 0.0)

    # 2. MultiviewSurfaceResult -> G54 world surface splats
    xs = np.linspace(100.0, 104.0, 41)
    ys = np.linspace(154.0, 150.0, 41)  # descending Y matching MultiviewSurfaceResult
    xg, yg = np.meshgrid(xs, ys)
    h_smooth = (30.0 + 0.25 * np.sin(xg - 100.0) * np.cos(yg - 150.0)).astype(np.float32)
    ortho = np.clip(140.0 + 50.0 * np.cos((xg - 100.0) * 2.0), 0.0, 255.0).astype(np.float32)
    rel = np.ones_like(h_smooth, dtype=bool)
    mv_res = MultiviewSurfaceResult(
        xs_mm=xs,
        ys_mm=ys,
        h_raw_mm=h_smooth.copy(),
        h_smooth_mm=h_smooth,
        zncc_score=np.full_like(h_smooth, 0.92),
        reliable_mask=rel,
        ortho_diffuse=ortho,
        ortho_best_single=ortho.copy(),
    )
    mv_splats = multiview_surface_to_gaussian_splats(mv_res, stride=1)
    assert len(mv_splats.xyz) == 41 * 41
    assert float(mv_splats.xyz[:, 0].min()) == pytest.approx(100.0, abs=1e-4)
    assert float(mv_splats.xyz[:, 2].mean()) == pytest.approx(30.0, abs=0.2)
    np.testing.assert_allclose(np.linalg.norm(mv_splats.quats, axis=1), 1.0, atol=1e-5)


def test_export_gsplat_dataset_nerfstudio_and_colmap_pose_consistency(tmp_path: Path) -> None:
    calib = load_calibration(CALIB_PATH)
    tilt_rad = math.radians(22.5)
    n_true = np.array([0.0, -math.sin(tilt_rad), -math.cos(tilt_rad)], dtype=np.float64)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = np.cross(n_true, e1)
    rng = np.random.default_rng(11)
    bed_pts = (
        np.array([0.0, 0.0, 215.0])
        + np.outer(rng.uniform(-25.0, 25.0, 300), e1)
        + np.outer(rng.uniform(-20.0, 20.0, 300), e2)
    )
    mount = calibrate_bed_tilt_from_pure_tiles(
        [bed_pts], dyaw_deg=-0.80, ox_mm=104.8, oy_mm=13.8, z_ref_mm=99.7
    )

    # Landmark in CNC world coordinates (X, Y, H above bed)
    lm_world = np.array([[120.0, 160.0, 25.0]], dtype=np.float64)
    # Center gantry around Camera B optical axis hitting lm_world
    from seal_scan import cam_b_to_cam_a

    d_mid = cam_b_to_cam_a(np.array([[0.0, 0.0, 190.0]]), calib)[0] @ mount.r_cnc_to_cam_a
    gz = 99.7 + (25.0 + mount.bed_h0_mm - d_mid[2])
    gx0 = 120.0 - mount.ox_mm - d_mid[0]
    gy0 = 160.0 - mount.oy_mm - d_mid[1]

    gantry_poses = [
        (gx0 - 8.0, gy0 - 5.0, gz),
        (gx0 + 8.0, gy0 - 5.0, gz),
        (gx0, gy0 + 6.0, gz),
    ]
    views = []
    expected_undist_uv = []
    for gp in gantry_poses:
        img = np.full((calib.height, calib.width, 3), 40, dtype=np.uint8)
        u_d, v_d, val = project_world_to_cam_b(
            lm_world[:, 0], lm_world[:, 1], lm_world[:, 2], gp, mount, calib
        )
        assert bool(val[0])
        cv2.circle(img, (int(round(float(u_d[0]))), int(round(float(v_d[0])))), 6, (240, 240, 240), -1)
        views.append((gp, img))

        # Compute exact undistorted pixel coordinate for cross-checking exported poses
        pt_dist = np.array([[[float(u_d[0]), float(v_d[0])]]], dtype=np.float64)
        pt_und = cv2.undistortPoints(pt_dist, calib.cam_b.K, calib.cam_b.D, P=calib.cam_b.K).reshape(2)
        expected_undist_uv.append(pt_und)

    seed_xyz = np.vstack(
        [
            lm_world,
            lm_world + np.array([[2.0, -1.5, 0.5]]),
            lm_world + np.array([[-1.5, 2.5, -0.4]]),
        ]
    ).astype(np.float32)
    seed_rgb = np.full((len(seed_xyz), 3), 220, dtype=np.uint8)

    ds_dir = tmp_path / "gsplat_ds"
    meta = export_gsplat_dataset(
        ds_dir,
        cam_b_views=views,
        mount=mount,
        calib=calib,
        seed_xyz_world=seed_xyz,
        seed_rgb=seed_rgb,
        undistort_images=True,
    )
    assert (ds_dir / "transforms.json").exists()
    assert (ds_dir / "points3D.ply").exists()
    assert (ds_dir / "colmap" / "sparse" / "0" / "cameras.txt").exists()
    assert (ds_dir / "colmap" / "sparse" / "0" / "images.txt").exists()
    assert (ds_dir / "colmap" / "sparse" / "0" / "points3D.txt").exists()
    assert meta["num_frames"] == 3

    tf = json.loads((ds_dir / "transforms.json").read_text(encoding="utf-8"))
    assert tf["ply_file_path"] == "points3D.ply"
    assert len(tf["frames"]) == 3

    fx, fy, cx, cy = tf["fl_x"], tf["fl_y"], tf["cx"], tf["cy"]
    # Verify Nerfstudio/OpenGL c2w transform_matrix (+X right, +Y up, -Z forward) projects
    # lm_world back onto the exact undistorted pixel coordinate (< 0.25 px error) in every frame!
    opengl_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0])
    p_hom = np.array([120.0, 160.0, 25.0, 1.0], dtype=np.float64)
    for frame, uv_gt in zip(tf["frames"], expected_undist_uv):
        c2w_gl = np.asarray(frame["transform_matrix"], dtype=np.float64)
        assert c2w_gl.shape == (4, 4)
        assert np.linalg.det(c2w_gl[:3, :3]) == pytest.approx(1.0, abs=1e-6)
        c2w_cv = c2w_gl @ opengl_to_opencv
        w2c_cv = np.linalg.inv(c2w_cv)
        p_cam = (w2c_cv @ p_hom)[:3]
        assert p_cam[2] > 50.0
        u_pred = fx * (p_cam[0] / p_cam[2]) + cx
        v_pred = fy * (p_cam[1] / p_cam[2]) + cy
        assert math.hypot(u_pred - uv_gt[0], v_pred - uv_gt[1]) < 0.25
