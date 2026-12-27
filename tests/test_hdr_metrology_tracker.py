from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.optimize import least_squares

from seal_scan import (
    DEFAULT_HDR_BRACKET,
    FAST_30HZ_HEIGHT,
    FAST_30HZ_WIDTH,
    PatchShiftTracker,
    PlaneModel,
    SealCalibration,
    SealOneShotDecoder,
    cam_a_to_cam_b,
    cam_b_to_cam_a,
    detect_hole_ellipses_cam_b,
    detect_subpixel_holes_cam_b,
    fit_plane_ransac,
    fuse_hdr_frames,
    load_calibration,
    measure_planar_annulus,
    measure_planar_circle,
    measure_planar_rectangle,
    parse_hdr_bracket,
    ray_plane_intersect_cam_b,
    read_ply,
    register_g54_from_fixture_holes,
    write_shift_csv,
)
from seal_scan.cli import main as cli_main


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_PATH = FIXTURES / "calib_JMS1001508.txt"
CELL_FRAME_PATH = FIXTURES / "cell210_b6_camA.jpg"


def _render_supersampled_cam_b(
    calib: SealCalibration,
    plane: PlaneModel,
    eval_intensity_uv,
    *,
    height_offset_mm: float = 0.0,
    ss: int = 3,
    undistorted: bool = False,
) -> np.ndarray:
    """Render an anti-aliased synthetic 1280x720 Camera B image of a pattern on an oblique 3D plane."""
    w, h = calib.width, calib.height
    xs = (np.arange(w * ss, dtype=np.float64) + 0.5) / ss - 0.5
    ys = (np.arange(h * ss, dtype=np.float64) + 0.5) / ss - 0.5
    gx, gy = np.meshgrid(xs, ys)
    uv_px = np.column_stack([gx.ravel(), gy.ravel()])

    pts_3d = ray_plane_intersect_cam_b(
        uv_px, plane, calib, undistorted=undistorted, height_offset_mm=height_offset_mm
    )
    uv_plane = plane.to_uvh(pts_3d)[:, :2]
    vals = eval_intensity_uv(uv_plane[:, 0], uv_plane[:, 1]).reshape(h * ss, w * ss)
    # Box-average ss x ss subpixels
    img = vals.reshape(h, ss, w, ss).mean(axis=(1, 3))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _make_oblique_test_plane() -> PlaneModel:
    # ~23.5 deg oblique plane centered near Camera B optical field at Z = 215 mm
    rng = np.random.default_rng(7)
    u = rng.uniform(-45.0, 45.0, 600)
    v = rng.uniform(-35.0, 35.0, 600)
    n_true = np.array([0.34, -0.21, -0.9165], dtype=np.float64)
    n_true /= np.linalg.norm(n_true)
    p0 = np.array([15.0, -5.0, 215.0], dtype=np.float64)
    # Build two spanning vectors orthogonal to n_true
    e1 = np.array([1.0, 0.0, 0.0]) - n_true[0] * n_true
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_true, e1)
    inliers = p0[None, :] + np.outer(u, e1) + np.outer(v, e2)
    # Add 80 gross 3D outliers (+12..-18 mm off-plane)
    outliers = inliers[:80] + np.outer(rng.choice([-18.0, 14.0], size=80), n_true)
    pts = np.vstack([inliers, outliers])
    return fit_plane_ransac(pts, thresh_mm=0.20)


def test_parse_hdr_bracket() -> None:
    assert parse_hdr_bracket(None) == DEFAULT_HDR_BRACKET
    assert parse_hdr_bracket("") == DEFAULT_HDR_BRACKET
    b_presets = parse_hdr_bracket("b1,b3,b6,b9")
    assert len(b_presets) == 4
    assert b_presets[0][0] < b_presets[-1][0]

    b_pairs = parse_hdr_bracket("25:10, 156:60:156:15")
    assert b_pairs[0][:2] == (25, 10)
    assert b_pairs[1] == (156, 60, 156, 15)

    with pytest.raises(ValueError):
        parse_hdr_bracket("b99")


def test_saturation_rejection_and_hdr_grid_fusion(tmp_path: Path) -> None:
    gray = cv2.imread(str(CELL_FRAME_PATH), cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    dec = SealOneShotDecoder(CALIB_PATH)

    # Stop 0: dim unsaturated exposure everywhere
    stop_low = np.clip(np.rint(gray.astype(np.float32) * 0.52), 0, 220).astype(np.uint8)
    # Stop 1: full SNR on left half, heavily clipped (>=245 DN flat-top) on right half (x >= 640)
    stop_high = gray.copy()
    stop_high[:, 640:] = np.clip(
        np.rint(stop_high[:, 640:].astype(np.float32) * 2.8), 0, 255
    ).astype(np.uint8)

    single_sat = dec.decode(stop_high, reject_saturated=True, sat_thresh=240)
    assert single_sat["stats"]["saturated_rejected"] > 400
    assert int(single_sat["peak_dn"].max()) < 240

    # Synthetic Camera B bracket where stop 1 clips highlights >= 250 on right side
    cam_b_low = np.full((720, 1280, 3), 95, dtype=np.uint8)
    cam_b_high = np.full((720, 1280, 3), 140, dtype=np.uint8)
    cam_b_high[:, 640:] = 254

    fused = fuse_hdr_frames(dec, [stop_low, stop_high], [cam_b_low, cam_b_high], sat_thresh=240)
    assert fused["stats"]["vertices"] >= 2100
    assert fused["stats"]["faces"] >= 3500
    assert int(fused["peak_dn"].max()) < 240
    # Both stops must contribute winning vertices (stop 0 rescues saturated right half, stop 1 wins left half)
    winners = fused["stats"]["winning_vertices_per_stop"]
    assert winners[0] > 400
    assert winners[1] > 400
    # Guarantee strict 1-vertex-per-(row, col) uniqueness and valid face indices
    assert len(np.unique(fused["rc"], axis=0)) == len(fused["xyz"])
    assert int(fused["faces"].min()) >= 0
    assert int(fused["faces"].max()) < len(fused["xyz"])
    # HDR Camera B fusion must suppress clipped 254 DN highlight region back near well-exposed stop
    assert fused["hdr_cam_b"] is not None
    assert float(fused["hdr_cam_b"][:, 700:].mean()) < 140.0

    # Verify offline CLI --hdr multi-image fusion
    p0 = tmp_path / "s0.png"
    p1 = tmp_path / "s1.png"
    out_ply = tmp_path / "hdr_out.ply"
    cv2.imwrite(str(p0), stop_low)
    cv2.imwrite(str(p1), stop_high)
    rc = cli_main(
        [
            "--hdr",
            "--input-cam-a",
            f"{p0},{p1}",
            "--calib",
            str(CALIB_PATH),
            "-o",
            str(out_ply),
        ]
    )
    assert rc == 0
    xyz_ply, _, faces_ply = read_ply(out_ply)
    assert len(xyz_ply) == fused["stats"]["vertices"]
    assert len(faces_ply) == fused["stats"]["faces"]


def test_plane_ransac_and_cam_b_ray_plane_intersection() -> None:
    calib = load_calibration(CALIB_PATH)
    plane = _make_oblique_test_plane()
    assert plane.normal[2] < 0.0
    assert plane.rms_mm < 1e-6
    assert 22.0 < plane.tilt_deg < 25.5
    assert int(plane.inliers.sum()) == 600

    # Test uvh round-trip
    uvh_test = np.array([[12.5, -8.2, 3.4], [-20.0, 14.0, 0.0]], dtype=np.float64)
    pts_a = plane.from_uvh(uvh_test)
    np.testing.assert_allclose(plane.to_uvh(pts_a), uvh_test, atol=1e-9)
    np.testing.assert_allclose(plane.signed_height(pts_a), uvh_test[:, 2], atol=1e-9)

    # Test cam_a_to_cam_b / cam_b_to_cam_a exact inverse
    pts_b = cam_a_to_cam_b(pts_a, calib)
    np.testing.assert_allclose(cam_b_to_cam_a(pts_b, calib), pts_a, atol=1e-9)
    np.testing.assert_allclose(
        cam_b_to_cam_a(cam_a_to_cam_b(pts_a[0], calib), calib), pts_a[0], atol=1e-9
    )

    # Test ray_plane_intersect_cam_b for both distorted and undistorted Camera B pixels
    uvh_elev = np.array([[5.0, -4.0, 4.25], [-12.0, 9.5, 4.25], [18.0, 11.0, 4.25]])
    gt_3d = plane.from_uvh(uvh_elev)
    px_dist, _ = cv2.projectPoints(
        gt_3d, calib.cam_b.rvec, calib.cam_b.tvec, calib.cam_b.K, calib.cam_b.D
    )
    px_undist, _ = cv2.projectPoints(
        gt_3d, calib.cam_b.rvec, calib.cam_b.tvec, calib.cam_b.K, np.zeros(5)
    )

    rec_dist = ray_plane_intersect_cam_b(
        px_dist.reshape(-1, 2), plane, calib, undistorted=False, height_offset_mm=4.25
    )
    rec_undist = ray_plane_intersect_cam_b(
        px_undist.reshape(-1, 2), plane, calib, undistorted=True, height_offset_mm=4.25
    )
    np.testing.assert_allclose(rec_dist, gt_3d, atol=1e-3)
    np.testing.assert_allclose(rec_undist, gt_3d, atol=1e-6)


def test_subpixel_rectangle_circle_and_annulus_on_oblique_plane() -> None:
    calib = load_calibration(CALIB_PATH)
    plane = _make_oblique_test_plane()

    # 1. Rotated 50.000 x 15.000 mm rectangle (YG-06 dimensions) tilted 23.5 deg in 3D + rotated 28 deg in-plane
    theta = np.radians(28.0)
    c_rect = np.array([2.0, -1.5])
    ct, st = np.cos(theta), np.sin(theta)

    def rect_pattern(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        du = u - c_rect[0]
        dv = v - c_rect[1]
        xr = du * ct + dv * st
        yr = -du * st + dv * ct
        inside = (np.abs(xr) <= 25.000) & (np.abs(yr) <= 7.500)
        return np.where(inside, 35.0, 195.0)

    img_rect = _render_supersampled_cam_b(calib, plane, rect_pattern, ss=4)
    # Perturb initial Camera B corner seeds by +/- 0.8 mm on the plane
    gt_local = np.array([[-25.0, -7.5], [25.0, -7.5], [25.0, 7.5], [-25.0, 7.5]])
    rot_m = np.array([[ct, -st], [st, ct]])
    seed_uv = (gt_local @ rot_m.T) + c_rect + np.array([[0.6, -0.5], [-0.4, 0.7], [0.5, 0.4], [-0.7, -0.3]])
    seed_3d = plane.from_uvh(np.column_stack([seed_uv, np.zeros(4)]))
    seed_px, _ = cv2.projectPoints(
        seed_3d, calib.cam_b.rvec, calib.cam_b.tvec, calib.cam_b.K, calib.cam_b.D
    )

    rect_meas = measure_planar_rectangle(
        img_rect, plane, calib, corners_cam_b_px=seed_px.reshape(4, 2)
    )
    assert rect_meas.length_mm == pytest.approx(50.000, abs=0.04)
    assert rect_meas.width_mm == pytest.approx(15.000, abs=0.04)
    for ang in rect_meas.corner_angles_deg:
        assert ang == pytest.approx(90.0, abs=0.25)

    # 2. Annulus (18.000 mm ID x 30.000 mm OD) with deliberate 0.400 mm bore eccentricity on oblique plane
    c_out = np.array([-3.0, 2.0])
    c_in = np.array([-2.6, 2.0])  # +0.400 mm offset in u

    def annulus_pattern(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        r_out = np.hypot(u - c_out[0], v - c_out[1])
        r_in = np.hypot(u - c_in[0], v - c_in[1])
        on_ring = (r_out <= 15.000) & (r_in >= 9.000)
        return np.where(on_ring, 45.0, 190.0)

    img_ann = _render_supersampled_cam_b(calib, plane, annulus_pattern, ss=4)
    circ_od = measure_planar_circle(
        img_ann,
        plane,
        calib,
        center_uv_guess=(-2.5, 2.4),
        radius_guess_mm=15.3,
        polarity="rising",
    )
    assert circ_od.diameter_mm == pytest.approx(30.000, abs=0.04)

    ann_meas = measure_planar_annulus(
        img_ann,
        plane,
        calib,
        center_uv_guess=(-2.5, 2.4),
        inner_radius_guess_mm=8.8,
        outer_radius_guess_mm=15.2,
        inner_polarity="falling",
        outer_polarity="rising",
        shared_center=True,
    )
    assert ann_meas.inner.diameter_mm == pytest.approx(18.000, abs=0.05)
    assert ann_meas.outer.diameter_mm == pytest.approx(30.000, abs=0.05)
    assert ann_meas.concentricity_mm == pytest.approx(0.400, abs=0.05)


def test_g54_fixture_hole_ellipse_registration_on_oblique_plane() -> None:
    calib = load_calibration(CALIB_PATH)
    plane = _make_oblique_test_plane()

    # Define a 6-hole CNC bed grid (20 mm pitch, 4.5 mm diameter dark bores) rotated 33 deg in G54
    yaw = np.radians(33.0)
    cy, sy = np.cos(yaw), np.sin(yaw)
    g54_xy = np.array(
        [
            [0.0, 0.0],
            [20.0, 0.0],
            [40.0, 0.0],
            [0.0, 20.0],
            [20.0, 20.0],
            [40.0, 20.0],
        ],
        dtype=np.float64,
    )
    origin_uv = np.array([-16.0, -8.0])
    rot_g54_to_uv = np.array([[cy, -sy], [sy, cy]])
    holes_uv_gt = (g54_xy @ rot_g54_to_uv.T) + origin_uv

    def holes_pattern(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.full_like(u, 195.0)
        for hu, hv in holes_uv_gt:
            in_hole = np.hypot(u - hu, v - hv) <= 2.25  # 4.50 mm bore diameter
            out = np.where(in_hole, 28.0, out)
        return out

    img_holes = _render_supersampled_cam_b(calib, plane, holes_pattern, ss=4)
    ellipses = detect_hole_ellipses_cam_b(img_holes, dark_holes=True, min_area_px=30.0)
    assert len(ellipses) == 6
    centers_px = detect_subpixel_holes_cam_b(img_holes, dark_holes=True, min_area_px=30.0)
    assert centers_px.shape == (6, 2)

    # Associate detected ellipses to their ground-truth projected centers for deterministic ordering
    gt_3d = plane.from_uvh(np.column_stack([holes_uv_gt, np.zeros(6)]))
    gt_px, _ = cv2.projectPoints(
        gt_3d, calib.cam_b.rvec, calib.cam_b.tvec, calib.cam_b.K, calib.cam_b.D
    )
    gt_px = gt_px.reshape(6, 2)

    ordered_ellipses = []
    for p_gt in gt_px:
        dists = [np.hypot(e.center_px[0] - p_gt[0], e.center_px[1] - p_gt[1]) for e in ellipses]
        best_i = int(np.argmin(dists))
        assert dists[best_i] < 1.5
        ordered_ellipses.append(ellipses[best_i])

    reg = register_g54_from_fixture_holes(
        None, g54_xy, plane, calib, hole_ellipses_cam_b=ordered_ellipses
    )
    assert np.linalg.det(reg.R_cam_a_to_g54) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(
        reg.R_cam_a_to_g54 @ reg.R_cam_a_to_g54.T, np.eye(3), atol=1e-9
    )
    assert reg.residual_rms_mm < 0.030

    # Verify a 3D point standing +12.500 mm proud above G54=(20.0, 20.0) maps to (20.0, 20.0, +12.5)
    uv_proud = (np.array([20.0, 20.0]) @ rot_g54_to_uv.T) + origin_uv
    pt_proud_cam_a = plane.from_uvh(np.array([uv_proud[0], uv_proud[1], 12.500]))
    pt_g54 = reg.transform_points(pt_proud_cam_a)
    np.testing.assert_allclose(pt_g54, np.array([20.0, 20.0, 12.5]), atol=0.035)


def test_fast_30hz_1024x576_decode_and_patch_shift_tracker(tmp_path: Path) -> None:
    gray_720p = cv2.imread(str(CELL_FRAME_PATH), cv2.IMREAD_GRAYSCALE)
    assert gray_720p is not None
    dec = SealOneShotDecoder(CALIB_PATH)

    # Simulate Sonix SN9C2855 0.80x ISP downscale (1280x720 -> 1024x576)
    gray_30hz = cv2.resize(
        gray_720p, (FAST_30HZ_WIDTH, FAST_30HZ_HEIGHT), interpolation=cv2.INTER_AREA
    )
    res_720 = dec.decode(gray_720p)
    res_30hz = dec.decode(gray_30hz)

    assert res_30hz["stats"]["vertices"] >= 2000
    assert res_30hz["stats"]["faces"] >= 3400

    # Compare matched-(row, col) 3D coordinates between 1280x720 and 1024x576 fast mode
    rc_720 = res_720["rc"]
    rc_30hz = res_30hz["rc"]
    grid_720 = np.full((dec.calib.num_rows, dec.calib.num_cols, 3), np.nan, dtype=np.float64)
    grid_720[rc_720[:, 0], rc_720[:, 1]] = res_720["xyz"]
    ref_matched = grid_720[rc_30hz[:, 0], rc_30hz[:, 1]]
    valid = ~np.isnan(ref_matched[:, 0])
    assert int(np.sum(valid)) >= 1900
    diff_mm = np.linalg.norm(res_30hz["xyz"][valid] - ref_matched[valid], axis=1)
    assert float(np.median(diff_mm)) < 0.08

    # Verify wrapped 21700 cell cylinder diameter from 1024x576 fast decode matches 21.22 +/- 0.25 mm
    pts = res_30hz["xyz"].astype(np.float64)
    c0 = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c0, full_matrices=False)
    axis0 = vt[0] if vt[0, 1] >= 0 else -vt[0]

    def cyl_res(params: np.ndarray) -> np.ndarray:
        cx, cz, tx, tz, r_cyl = params
        d = np.array([tx, 1.0, tz], dtype=np.float64)
        d /= np.linalg.norm(d)
        p0 = np.array([cx, c0[1], cz], dtype=np.float64)
        v = pts - p0
        perp = v - np.outer(v @ d, d)
        return np.linalg.norm(perp, axis=1) - r_cyl

    p_init = np.array([c0[0], c0[2] + 10.5, axis0[0] / axis0[1], axis0[2] / axis0[1], 10.6])
    fit = least_squares(cyl_res, p_init, loss="soft_l1", f_scale=0.15)
    assert 2.0 * float(fit.x[4]) == pytest.approx(21.22, abs=0.25)

    # Verify end-to-end PatchShiftTracker.process_frame() on actual 1024x576 image frames (0.000 um self-shift)
    img_tracker = PatchShiftTracker(dec, ref_frames=2)
    assert img_tracker.process_frame(gray_30hz, timestamp_s=0.0) is None
    assert img_tracker.process_frame(gray_30hz, timestamp_s=0.033) is None
    s_zero = img_tracker.process_frame(gray_30hz, timestamp_s=0.066)
    assert s_zero is not None
    assert 1700 <= s_zero.n_matched < res_30hz["stats"]["vertices"]
    assert s_zero.norm_um == pytest.approx(0.0, abs=1e-6)

    # Verify PatchShiftTracker micron displacement/drift recovery + 1.3 mm column-jump outlier rejection
    rng = np.random.default_rng(123)
    tracker = PatchShiftTracker(dec, ref_frames=3)
    base_xyz = res_30hz["xyz"].astype(np.float64)

    for k in range(3):
        noisy_ref = base_xyz + rng.normal(0.0, 0.0015, size=base_xyz.shape)  # 1.5 um noise
        assert (
            tracker.update_from_decoded(
                {"xyz": noisy_ref, "rc": rc_30hz}, timestamp_s=k / 30.25
            )
            is None
        )
    assert tracker.is_ready

    true_rate_um_s = np.array([15.0, -25.0, 40.0], dtype=np.float64)
    for fi in range(30):
        t_s = fi / 30.25
        shift_mm = (true_rate_um_s * t_s) / 1000.0
        cur_xyz = base_xyz + shift_mm[None, :] + rng.normal(0.0, 0.002, size=base_xyz.shape)
        # Inject gross 1.3 mm column-jump outliers on 40 random vertices
        bad_idx = rng.choice(len(cur_xyz), size=40, replace=False)
        cur_xyz[bad_idx, 2] += 1.35
        sample = tracker.update_from_decoded(
            {"xyz": cur_xyz, "rc": rc_30hz}, timestamp_s=1.0 + t_s
        )
        assert sample is not None
        assert sample.dx_um == pytest.approx(true_rate_um_s[0] * t_s, abs=1.0)
        assert sample.dy_um == pytest.approx(true_rate_um_s[1] * t_s, abs=1.0)
        assert sample.dz_um == pytest.approx(true_rate_um_s[2] * t_s, abs=1.0)

    summary = tracker.summarize()
    assert summary.fps_measured == pytest.approx(30.25, abs=0.05)
    np.testing.assert_allclose(summary.drift_rate_um_per_s, true_rate_um_s, atol=1.2)

    csv_path = tmp_path / "shift.csv"
    write_shift_csv(csv_path, summary)
    with csv_path.open("r", encoding="utf-8") as f:
        rows_csv = list(csv.DictReader(f))
    assert len(rows_csv) == 30
    assert float(rows_csv[-1]["dz_um"]) == pytest.approx(true_rate_um_s[2] * (29 / 30.25), abs=1.0)
