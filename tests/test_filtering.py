from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.optimize import least_squares

from seal_scan import (
    SealOneShotDecoder,
    fuse_hdr_frames,
    load_calibration,
    read_ply,
)
from seal_scan.cli import main as cli_main
from seal_scan.filtering import (
    FilterConfig,
    carve_multiview_free_space,
    filter_grid_outliers,
    filter_point_cloud_3d,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_PATH = FIXTURES / "calib_JMS1001508.txt"
CELL_FRAME_PATH = FIXTURES / "cell210_b6_camA.jpg"


def _fit_reference_21700_cylinder(pts_core: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a 5-DOF reference cylinder to high-SNR unsaturated core vertices."""
    c0 = pts_core.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_core - c0, full_matrices=False)
    ax0 = vt[0] if vt[0, 1] >= 0 else -vt[0]

    def res_fn(params: np.ndarray) -> np.ndarray:
        cx, cz, tx, tz, rad = params
        d = np.array([tx, 1.0, tz], dtype=np.float64)
        d /= np.linalg.norm(d)
        v = pts_core - np.array([cx, c0[1], cz], dtype=np.float64)
        return np.linalg.norm(v - np.outer(v @ d, d), axis=1) - rad

    p0 = np.array([c0[0], c0[2] + 10.5, ax0[0] / ax0[1], ax0[2] / ax0[1], 10.6])
    fit = least_squares(res_fn, p0, loss="soft_l1", f_scale=0.08)
    return fit.x, c0


def _cylinder_radial_errors(pts: np.ndarray, params: np.ndarray, c0: np.ndarray) -> np.ndarray:
    cx, cz, tx, tz, rad = params
    d = np.array([tx, 1.0, tz], dtype=np.float64)
    d /= np.linalg.norm(d)
    v = pts.astype(np.float64) - np.array([cx, c0[1], cz], dtype=np.float64)
    return np.linalg.norm(v - np.outer(v @ d, d), axis=1) - rad


def test_single_shot_outlier_filtering_eliminates_ghosts_and_veil_vertices(tmp_path: Path) -> None:
    gray = cv2.imread(str(CELL_FRAME_PATH), cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    dec = SealOneShotDecoder(CALIB_PATH)

    # Raw vendor-oracle mode must preserve exact 2204-vertex parity
    raw_300 = dec.decode(gray, min_comp_size=300, filter_outliers=False)
    assert raw_300["stats"]["vertices"] == 2204
    assert "bit_match" in raw_300
    assert "prominence_dn" in raw_300
    assert float(np.mean(raw_300["bit_match"])) > 0.88

    core_mask = (
        (raw_300["peak_dn"] >= 35)
        & (raw_300["peak_dn"] < 235)
        & (raw_300["snr"] >= 1.0)
    )
    cyl_params, c0 = _fit_reference_21700_cylinder(raw_300["xyz"][core_mask].astype(np.float64))

    # At min_comp_size=15 without filtering, real hardware frame has >70 ghost points (~96 mm error)
    raw_15 = dec.decode(gray, min_comp_size=15, filter_outliers=False)
    err_raw_15 = _cylinder_radial_errors(raw_15["xyz"], cyl_params, c0)
    assert float(np.abs(err_raw_15).max()) > 40.0

    # With filter_outliers=True, all 96 mm ghost filaments, 0-face veil points, and glare spikes vanish
    clean_15 = dec.decode(
        gray,
        min_comp_size=15,
        reject_saturated=True,
        filter_outliers=True,
    )
    xyz_c = clean_15["xyz"]
    faces_c = clean_15["faces"]
    assert len(xyz_c) >= 1450
    assert len(faces_c) >= 2200

    # Every emitted vertex must belong to at least 1 valid mesh triangle (no 0-face flying veil points)
    deg_c = np.bincount(faces_c.ravel(), minlength=len(xyz_c))
    assert int(deg_c.min()) >= 1

    err_clean = _cylinder_radial_errors(xyz_c, cyl_params, c0)
    rms_clean = float(np.sqrt(np.mean(err_clean**2)))
    assert rms_clean < 0.25
    # Max deviation drops from 96.58 mm (ghosts) & 3.44 mm (dark/glare spikes) down to the
    # real ~1.3 mm end-cap crimp indentation of the 21700 cell at row 143..144 (peak=191, snr=5.7)
    assert float(np.abs(err_clean).max()) < 1.40
    assert clean_15["stats"]["outliers_removed"] > 100

    # CLI --clean flag writes filtered mesh cleanly
    out_clean = tmp_path / "clean.ply"
    rc = cli_main(
        [
            "--input-cam-a",
            str(CELL_FRAME_PATH),
            "--calib",
            str(CALIB_PATH),
            "--min-component",
            "15",
            "--clean",
            "-o",
            str(out_clean),
        ]
    )
    assert rc == 0
    xyz_ply, _, faces_ply = read_ply(out_clean)
    assert len(xyz_ply) == len(xyz_c)
    assert len(faces_ply) == len(faces_c)


def test_hdr_fusion_removes_ghost_filaments_and_resolves_cross_stop_disagreement() -> None:
    gray = cv2.imread(str(CELL_FRAME_PATH), cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    dec = SealOneShotDecoder(CALIB_PATH)

    stop_low = np.clip(np.rint(gray.astype(np.float32) * 0.52), 0, 220).astype(np.uint8)
    stop_mid = np.clip(np.rint(gray.astype(np.float32) * 0.78), 0, 235).astype(np.uint8)
    stop_high = gray.copy()
    stop_high[:, 640:] = np.clip(
        np.rint(stop_high[:, 640:].astype(np.float32) * 2.8), 0, 255
    ).astype(np.uint8)

    fused = fuse_hdr_frames(dec, [stop_low, stop_mid, stop_high], sat_thresh=240)
    xyz = fused["xyz"]
    faces = fused["faces"]

    # Preserves full cylinder coverage (>= 2100 vertices, >= 3500 faces) while eliminating
    # all 5 ghost components at Z = 115..190 mm that previously polluted raw HDR fusion
    assert len(xyz) >= 2100
    assert len(faces) >= 3500
    assert float(xyz[:, 2].min()) > 202.0
    assert float(xyz[:, 2].max()) < 222.0
    deg = np.bincount(faces.ravel(), minlength=len(xyz))
    assert int(deg.min()) >= 1


def test_cam_b_fov_veto_and_3d_sor_filtering() -> None:
    calib = load_calibration(CALIB_PATH)
    dec = SealOneShotDecoder(calib)

    # Build a synthetic valid 10x10 patch at Z = 212 mm, X = +10..+20 mm (well inside Cam B FOV)
    # plus an aliased 6x4 ghost patch at Z = 101 mm, X = -15 mm (outside Cam B left sensor edge)
    rows_v, cols_v = np.meshgrid(np.arange(70, 80), np.arange(80, 90), indexing="ij")
    rc_valid = np.column_stack([rows_v.ravel(), cols_v.ravel()]).astype(np.int32)
    xyz_valid = np.column_stack(
        [
            10.0 + (rc_valid[:, 1] - 80) * 0.8,
            -5.0 + (rc_valid[:, 0] - 70) * 0.8,
            np.full(len(rc_valid), 212.0),
        ]
    ).astype(np.float32)

    rows_g, cols_g = np.meshgrid(np.arange(98, 104), np.arange(71, 75), indexing="ij")
    rc_ghost = np.column_stack([rows_g.ravel(), cols_g.ravel()]).astype(np.int32)
    xyz_ghost = np.column_stack(
        [
            -15.0 + (rc_ghost[:, 1] - 71) * 0.5,
            1.2 + (rc_ghost[:, 0] - 98) * 0.2,
            np.full(len(rc_ghost), 101.2),
        ]
    ).astype(np.float32)

    xyz_all = np.vstack([xyz_valid, xyz_ghost])
    rc_all = np.vstack([rc_valid, rc_ghost])
    snr_all = np.full(len(xyz_all), 3.0, dtype=np.float32)
    peak_all = np.full(len(xyz_all), 90, dtype=np.uint8)

    cfg = FilterConfig(
        min_comp_size=10,
        min_col_span=3,
        min_triplets=4,
        check_cam_b_fov=True,
    )
    filtered = filter_grid_outliers(
        xyz_all,
        rc_all,
        decoder=dec,
        snr=snr_all,
        peak_dn=peak_all,
        config=cfg,
    )
    assert len(filtered["xyz"]) == len(xyz_valid)
    assert float(filtered["xyz"][:, 2].min()) > 200.0

    # Inject 12 sparse 3D scatter outliers (+6..+15 mm off-plane) and verify 3D SOR removes all 12
    rng = np.random.default_rng(99)
    scatter = np.column_stack(
        [
            rng.uniform(10.0, 18.0, 12),
            rng.uniform(-5.0, 3.0, 12),
            rng.choice([194.0, 229.0], size=12),
        ]
    ).astype(np.float32)
    rgb_in = np.full((len(xyz_valid) + 12, 3), 180, dtype=np.uint8)
    xyz_sor, rgb_sor, faces_sor, keep_mask = filter_point_cloud_3d(
        np.vstack([xyz_valid, scatter]),
        rgb_in,
        filtered["faces"],
        sor_k=12,
        sor_std_ratio=2.0,
        radius_mm=2.2,
        min_radius_neighbors=4,
    )
    assert len(xyz_sor) == len(xyz_valid)
    assert len(rgb_sor) == len(xyz_valid)
    assert not np.any(keep_mask[len(xyz_valid) :])
    assert int(faces_sor.max()) < len(xyz_sor)


def test_multiview_free_space_ray_carving_removes_multipath_ghost_sheet() -> None:
    calib = load_calibration(CALIB_PATH)
    k_a = calib.cam_a.K

    # True planar surface at world Z = 215 mm spanning X, Y in [-20, 20] mm
    gx, gy = np.meshgrid(np.linspace(-18.0, 18.0, 35), np.linspace(-18.0, 18.0, 35))
    true_surface = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 215.0)]).astype(
        np.float32
    )

    # View 0 (at origin) sees true_surface PLUS a 40-point multipath reflection ghost sheet
    # hovering in free space at Z = 188 mm (27 mm in front of the true surface!)
    ghost_x, ghost_y = np.meshgrid(np.linspace(-6.0, 6.0, 8), np.linspace(-5.0, 5.0, 5))
    ghost_sheet = np.column_stack(
        [ghost_x.ravel(), ghost_y.ravel(), np.full(ghost_x.size, 188.0)]
    ).astype(np.float32)
    pts_view0 = np.vstack([true_surface, ghost_sheet])

    # View 1 translated +28 mm along X (looking slightly inward so its rays pass right through
    # the Z=188 mm ghost volume and observe the unobstructed Z=215 mm true surface behind it)
    r_v0 = np.eye(3, dtype=np.float64)
    t_v0 = np.zeros(3, dtype=np.float64)
    yaw = -0.12
    cy, sy = np.cos(yaw), np.sin(yaw)
    r_v1 = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    t_v1 = -r_v1 @ np.array([28.0, 0.0, 0.0], dtype=np.float64)

    carved_clouds, keep_masks = carve_multiview_free_space(
        [
            (pts_view0, r_v0, t_v0),
            (true_surface.copy(), r_v1, t_v1),
        ],
        k_a,
        (calib.width, calib.height),
        free_space_margin_mm=3.0,
        splat_radius_px=8,
    )

    # All 40 multipath ghost points in View 0 must be carved away; true surface points survive
    keep0 = keep_masks[0]
    assert int(np.sum(keep0[: len(true_surface)])) == len(true_surface)
    assert int(np.sum(keep0[len(true_surface) :])) == 0
    assert len(carved_clouds[0]) == len(true_surface)
