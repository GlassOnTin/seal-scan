"""Calibration parser, cloud calibration fetch, and custom stereo rectification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import urllib.request

import cv2
import numpy as np


CLOUD_SALT = "kPpdCtfbdhVaoZpbAwNPQFapfprpUOZOia9eBlwo6Gk="
CLOUD_FIND_URL = "https://sw.3dyunzhan.com/v2/swift/calibration/find"


@dataclass(frozen=True)
class CameraCalibration:
    K: np.ndarray
    D: np.ndarray
    rvec: np.ndarray
    R: np.ndarray
    tvec: np.ndarray


@dataclass(frozen=True)
class SealCalibration:
    width: int
    height: int
    pitch_x: float
    pitch_y: float
    num_rows: int
    num_cols: int
    row_phase_off: int
    col_code_off: int
    cam_a: CameraCalibration
    cam_b: CameraCalibration
    projector: CameraCalibration
    line_ids: np.ndarray
    line_slopes: np.ndarray
    line_intercepts: np.ndarray
    code_mat: np.ndarray


def cloud_sign(token: str) -> str:
    """Compute double-MD5 hex signature used by sw.3dyunzhan.com calibration endpoints."""
    h1 = hashlib.md5((token + CLOUD_SALT).encode("utf-8")).hexdigest()
    return hashlib.md5(h1.encode("utf-8")).hexdigest()


def default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "seal-scan"


def ensure_calibration_file(sn: str, search_dirs: list[Path] | None = None) -> Path:
    """Locate cached calib_<SN>.txt or download it from the vendor calibration service."""
    fname = f"calib_{sn}.txt"
    explicit_dirs = [d for d in (search_dirs or []) if d is not None]
    lookup_dirs = [*explicit_dirs, Path.cwd(), default_cache_dir()]

    for d in lookup_dirs:
        cand = d / fname
        if cand.exists() and cand.stat().st_size > 1000:
            return cand

    target_dir = explicit_dirs[0] if explicit_dirs else default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    calib_path = target_dir / fname

    body = json.dumps({"sn": sn}).encode("utf-8")
    req1 = urllib.request.Request(
        CLOUD_FIND_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "sn": sn,
            "sign": cloud_sign(sn),
            "User-Agent": "JMStudio/2.6.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req1, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    upload_url = (payload.get("data") or {}).get("uploadUrl")
    if not upload_url:
        raise RuntimeError(f"Cloud calibration lookup failed for {sn}: {payload}")

    req2 = urllib.request.Request(
        upload_url,
        headers={"sn": "1", "sign": cloud_sign("1"), "User-Agent": "JMStudio/2.6.0"},
        method="GET",
    )
    with urllib.request.urlopen(req2, timeout=20) as resp2:
        calib_bytes = resp2.read()
    if len(calib_bytes) < 1000:
        raise RuntimeError(f"Downloaded calibration for {sn} appears truncated ({len(calib_bytes)} B)")
    calib_path.write_bytes(calib_bytes)
    return calib_path


def _parse_camera_line(ln: str) -> CameraCalibration:
    v = list(map(float, ln.split()))
    if len(v) != 15:
        raise ValueError(f"Expected 15 floats in camera calibration line, got {len(v)}")
    K = np.array([[v[0], 0.0, v[2]], [0.0, v[1], v[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array(v[4:9], dtype=np.float64)
    rvec = np.array(v[9:12], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    tvec = np.array(v[12:15], dtype=np.float64)
    return CameraCalibration(K=K, D=D, rvec=rvec, R=R, tvec=tvec)


def load_calibration(calib_path: Path) -> SealCalibration:
    """Parse ASCII calib_<SN>.txt into structured intrinsics, extrinsics, scanlines, and M-array."""
    lines = [
        ln.strip()
        for ln in calib_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith("***")
    ]
    width, height = map(int, lines[0].split())
    pitch_x, pitch_y = map(float, lines[1].split())
    num_rows, num_cols = map(int, lines[2].split())
    row_phase_off, col_code_off = map(int, lines[3].split())

    cam_a = _parse_camera_line(lines[4])
    cam_b = _parse_camera_line(lines[5])
    projector = _parse_camera_line(lines[6])

    n_lines = int(lines[7])
    line_ids = np.zeros(n_lines, dtype=np.int32)
    line_slopes = np.zeros(n_lines, dtype=np.float32)
    line_intercepts = np.zeros(n_lines, dtype=np.float32)
    for i in range(n_lines):
        parts = lines[8 + i].split()
        line_ids[i] = int(parts[0])
        line_slopes[i] = float(parts[1])
        line_intercepts[i] = float(parts[2])

    idx_seq = 8 + n_lines
    n_seq = int(lines[idx_seq])
    raw_seq = np.zeros((6, n_seq), dtype=np.uint8)
    for j in range(n_seq):
        vals = list(map(int, lines[idx_seq + 1 + j].split()))
        for p in range(6):
            raw_seq[p, j] = (vals[p] - 1) & 1

    c0 = -col_code_off
    code_mat = np.ascontiguousarray(raw_seq[:, c0 : c0 + num_cols], dtype=np.uint8)

    return SealCalibration(
        width=width,
        height=height,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        num_rows=num_rows,
        num_cols=num_cols,
        row_phase_off=row_phase_off,
        col_code_off=col_code_off,
        cam_a=cam_a,
        cam_b=cam_b,
        projector=projector,
        line_ids=line_ids,
        line_slopes=line_slopes,
        line_intercepts=line_intercepts,
        code_mat=code_mat,
    )


def seal_stereo_rectify(
    K1: np.ndarray,
    D1: np.ndarray,
    K2: np.ndarray,
    D2: np.ndarray,
    size: tuple[int, int],
    R: np.ndarray,
    T: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    OpenCV-2.4-style Bouguet stereo rectification matching factory scanline calibration:
      - Rectified focal length uses fc = min(f1, f2) with k1 < 0 radial adjustment
        (differs by ~5.3% from OpenCV 4 cv::stereoRectify's 0.5*(f1+f2)).
      - Principal points (cx1, cx2, cy) are centered from the mean of the 4 image corners.
    """
    w, h = size
    rvec, _ = cv2.Rodrigues(R)
    r_r, _ = cv2.Rodrigues(-0.5 * rvec)
    t = r_r @ T.reshape(3, 1)
    idx = 0 if abs(t[0, 0]) > abs(t[1, 0]) else 1
    c = float(t[idx, 0])
    nt = float(np.linalg.norm(t))
    uu = np.zeros(3, dtype=np.float64)
    uu[idx] = 1.0 if c > 0 else -1.0
    ww = np.cross(t.ravel(), uu)
    nw = float(np.linalg.norm(ww))
    if nw > 0.0:
        ww = ww * (np.arccos(abs(c) / nt) / nw)
    R_w, _ = cv2.Rodrigues(ww)
    R1 = R_w @ r_r.T
    R2 = R_w @ r_r
    t_rect = R2 @ T.reshape(3, 1)

    comp = 1 - idx
    f1 = float(K1[comp, comp])
    if D1[0] < 0.0:
        f1 *= 1.0 + D1[0] * (w * w + h * h) / (4.0 * f1 * f1)
    f2 = float(K2[comp, comp])
    if D2[0] < 0.0:
        f2 *= 1.0 + D2[0] * (w * w + h * h) / (4.0 * f2 * f2)
    fc = min(f1, f2)

    corners = np.array(
        [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float64
    ).reshape(-1, 1, 2)
    K_tmp = np.array([[fc, 0.0, 0.0], [0.0, fc, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cc: list[tuple[float, float]] = []
    for Kk, Dk, Rk in ((K1, D1, R1), (K2, D2, R2)):
        und = cv2.undistortPoints(corners, Kk, Dk)
        pts3 = np.concatenate([und.reshape(4, 2), np.ones((4, 1))], axis=1)
        proj, _ = cv2.projectPoints(pts3, Rk, np.zeros(3), K_tmp, np.zeros(5))
        m = proj.reshape(4, 2).mean(axis=0)
        cc.append(((w - 1) * 0.5 - float(m[0]), (h - 1) * 0.5 - float(m[1])))

    cx1, cx2 = cc[0][0], cc[1][0]
    cy = 0.5 * (cc[0][1] + cc[1][1])
    tx = float(t_rect[0, 0])
    P1 = np.array([[fc, 0.0, cx1, 0.0], [0.0, fc, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    P2 = np.array(
        [[fc, 0.0, cx2, fc * tx], [0.0, fc, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64
    )
    Q = np.array(
        [
            [1.0, 0.0, 0.0, -cx1],
            [0.0, 1.0, 0.0, -cy],
            [0.0, 0.0, 0.0, fc],
            [0.0, 0.0, -1.0 / tx, (cx1 - cx2) / tx],
        ],
        dtype=np.float64,
    )
    return R1, R2, P1, P2, Q
