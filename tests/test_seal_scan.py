from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.optimize import least_squares

from seal_scan import (
    SealOneShotDecoder,
    classify_device_from_serial,
    cloud_sign,
    find_scanner_v4l2_devices,
    load_calibration,
    read_ply,
    write_ply,
)
from seal_scan.cli import main as cli_main


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CALIB_PATH = FIXTURES / "calib_JMS1001508.txt"
CELL_FRAME_PATH = FIXTURES / "cell210_b6_camA.jpg"


def test_cloud_sign_double_md5() -> None:
    salt = "kPpdCtfbdhVaoZpbAwNPQFapfprpUOZOia9eBlwo6Gk="
    h1 = hashlib.md5(("JMS1001508" + salt).encode("utf-8")).hexdigest()
    expected = hashlib.md5(h1.encode("utf-8")).hexdigest()
    assert cloud_sign("JMS1001508") == expected
    assert len(cloud_sign("1")) == 32


def test_serial_prefix_classification() -> None:
    assert classify_device_from_serial("JMS1001508") == ("3DMakerpro Seal Lite", False, False)
    assert classify_device_from_serial("JMS2000123") == ("3DMakerpro Seal", True, False)
    assert classify_device_from_serial("JMM4000456") == ("3DMakerpro Moose Lite", True, True)


def test_sysfs_v4l2_discovery(tmp_path: Path) -> None:
    v4l = tmp_path / "video4linux"
    v4l.mkdir()
    usb_a = tmp_path / "usb" / "12-1.2.1"
    iface_a = usb_a / "12-1.2.1:1.0"
    iface_a.mkdir(parents=True)
    (usb_a / "idVendor").write_text("0c45\n")
    (usb_a / "idProduct").write_text("636a\n")

    usb_b = tmp_path / "usb" / "12-1.2.2"
    iface_b = usb_b / "12-1.2.2:1.0"
    iface_b.mkdir(parents=True)
    (usb_b / "idVendor").write_text("0c45\n")
    (usb_b / "idProduct").write_text("636b\n")

    # video0: Cam A primary (index 0); video1: Cam A metadata (index 1, must be skipped)
    for name, idx, target in (
        ("video0", "0", iface_a),
        ("video1", "1", iface_a),
        ("video2", "0", iface_b),
    ):
        node = v4l / name
        node.mkdir()
        (node / "index").write_text(f"{idx}\n")
        (node / "device").symlink_to(target)

    cam_a, cam_b = find_scanner_v4l2_devices(v4l)
    assert cam_a == "/dev/video0"
    assert cam_b == "/dev/video2"


def test_vendor_golden_rectification_and_lut() -> None:
    calib = load_calibration(CALIB_PATH)
    assert (calib.width, calib.height) == (1280, 720)
    assert (calib.num_rows, calib.num_cols) == (162, 140)
    assert calib.code_mat.shape == (6, 140)
    assert "".join(map(str, calib.code_mat[0, :10])) == "1111000000"

    dec = SealOneShotDecoder(calib)
    # Golden rectification and projector LUT values verified against reference output
    assert dec.Q[0, 3] == pytest.approx(-996.0216, abs=5e-4)
    assert dec.Q[1, 3] == pytest.approx(-412.5557, abs=5e-4)
    assert dec.Q[2, 3] == pytest.approx(2398.1718, abs=5e-4)
    assert dec.Q[3, 2] == pytest.approx(-0.035227, abs=1e-6)
    assert dec.Q[3, 3] == pytest.approx(11.1506, abs=5e-4)
    assert dec.proj_lut[0, 360] == pytest.approx(-79.8993, abs=5e-4)
    assert dec.proj_lut[70, 360] == pytest.approx(638.1317, abs=5e-4)


def test_real_21700_cell_reconstruction_and_ply_roundtrip(tmp_path: Path) -> None:
    gray = cv2.imread(str(CELL_FRAME_PATH), cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    dec = SealOneShotDecoder(CALIB_PATH)
    res = dec.decode(gray)

    assert res["stats"]["vertices"] == 2204
    assert res["stats"]["faces"] > 3750

    pts = res["xyz"].astype(np.float64)
    assert 208.0 < pts[:, 2].min() < 209.0
    assert 216.5 < pts[:, 2].max() < 218.5

    # Fit unconstrained 5-DOF 3D cylinder and verify wrapped 21700 diameter (21.22 +/- 0.20 mm)
    c0 = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c0, full_matrices=False)
    axis0 = vt[0] if vt[0, 1] >= 0 else -vt[0]

    def residuals(params: np.ndarray) -> np.ndarray:
        cx, cz, tx, tz, r_cyl = params
        d = np.array([tx, 1.0, tz], dtype=np.float64)
        d /= np.linalg.norm(d)
        p0 = np.array([cx, c0[1], cz], dtype=np.float64)
        v = pts - p0
        perp = v - np.outer(v @ d, d)
        return np.linalg.norm(perp, axis=1) - r_cyl

    p_init = np.array([c0[0], c0[2] + 10.5, axis0[0] / axis0[1], axis0[2] / axis0[1], 10.6])
    fit = least_squares(residuals, p_init, loss="soft_l1", f_scale=0.15)
    diameter_mm = 2.0 * float(fit.x[4])
    inliers = np.abs(residuals(fit.x)) < 0.35
    radial_rms = float(np.sqrt(np.mean(residuals(fit.x)[inliers] ** 2)))

    assert diameter_mm == pytest.approx(21.22, abs=0.20)
    assert radial_rms < 0.20

    # Verify both binary and ASCII PLY round-trip
    bin_ply = tmp_path / "cell_bin.ply"
    asc_ply = tmp_path / "cell_asc.ply"
    write_ply(bin_ply, res["xyz"], res["rgb"], res["faces"], ascii_fmt=False)
    write_ply(asc_ply, res["xyz"], res["rgb"], res["faces"], ascii_fmt=True)

    xyz_b, rgb_b, faces_b = read_ply(bin_ply)
    xyz_a, rgb_a, faces_a = read_ply(asc_ply)
    np.testing.assert_allclose(xyz_b, res["xyz"], atol=1e-6)
    np.testing.assert_allclose(xyz_a, res["xyz"], atol=1e-3)
    np.testing.assert_array_equal(rgb_b, res["rgb"])
    np.testing.assert_array_equal(faces_b, res["faces"])
    np.testing.assert_array_equal(faces_a, res["faces"])

    # Verify CLI offline execution path
    cli_out = tmp_path / "cli_out.ply"
    rc = cli_main(
        [
            "--input-cam-a",
            str(CELL_FRAME_PATH),
            "--calib",
            str(CALIB_PATH),
            "-o",
            str(cli_out),
        ]
    )
    assert rc == 0
    assert cli_out.exists()
