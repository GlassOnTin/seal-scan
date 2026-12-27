"""Python wrapper for libseal_oneshot.so C++ structured-light 3D decoder."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
from typing import Any

import cv2
import numpy as np

from .calibration import SealCalibration, load_calibration, seal_stereo_rectify
from .filtering import FilterConfig, filter_grid_outliers


FAST_30HZ_WIDTH = 1024
FAST_30HZ_HEIGHT = 576
FAST_30HZ_SCALE = 0.8


def ensure_native_library(lib_path: Path | None = None) -> Path:
    """Locate libseal_oneshot.so, compiling csrc/seal_oneshot.cpp automatically if needed."""
    pkg_dir = Path(__file__).resolve().parent
    so_path = lib_path if lib_path is not None else (pkg_dir / "libseal_oneshot.so")
    if so_path.exists():
        return so_path

    csrc = pkg_dir.parent / "csrc" / "seal_oneshot.cpp"
    if not csrc.exists():
        raise RuntimeError(
            f"Native library {so_path} not found and C++ source {csrc} is unavailable. "
            "Run `make` in the repository root."
        )
    subprocess.run(
        [
            "g++",
            "-O3",
            "-Wall",
            "-Wextra",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(csrc),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return so_path


class SealOneShotDecoder:
    """Single-frame 2D M-array structured-light decoder and mesh triangulator."""

    def __init__(
        self,
        calib: SealCalibration | Path,
        lib_path: Path | None = None,
    ) -> None:
        self.calib = load_calibration(calib) if isinstance(calib, Path) else calib
        self.lib = ctypes.CDLL(str(ensure_native_library(lib_path)))

        c = self.calib
        self.width = c.width
        self.height = c.height

        self.R1, self.R2, self.P1, self.P2, self.Q = seal_stereo_rectify(
            c.cam_a.K,
            c.cam_a.D,
            c.projector.K,
            c.projector.D,
            (c.width, c.height),
            c.projector.R,
            c.projector.tvec,
        )
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            c.cam_a.K, c.cam_a.D, self.R1, self.P1, (c.width, c.height), cv2.CV_32FC1
        )
        # Single-step remap tables from 1024x576 (0.80x Sonix ISP downscale @ 30.25 Hz)
        # directly into 1280x720 stereo-rectified coordinates.
        self.map1_fast_30hz = ((self.map1 + 0.5) * FAST_30HZ_SCALE - 0.5).astype(np.float32)
        self.map2_fast_30hz = ((self.map2 + 0.5) * FAST_30HZ_SCALE - 0.5).astype(np.float32)

        self.R1_inv = np.ascontiguousarray(np.linalg.inv(self.R1), dtype=np.float64)
        self.Q_c = np.ascontiguousarray(self.Q, dtype=np.float64)

        ys_prj = np.arange(0, c.height, dtype=np.float64)
        proj_lut = np.zeros((c.num_cols, c.height), dtype=np.float64)
        for col in range(c.num_cols):
            pts = np.stack([np.full_like(ys_prj, col * c.pitch_x), ys_prj], axis=-1).reshape(
                -1, 1, 2
            )
            und = cv2.undistortPoints(
                pts, c.projector.K, c.projector.D, R=self.R2, P=self.P2
            ).reshape(-1, 2)
            poly = np.polyfit(und[:, 1], und[:, 0], 5)
            proj_lut[col, :] = np.polyval(poly, ys_prj)
        self.proj_lut = np.ascontiguousarray(proj_lut, dtype=np.float64)
        self._kernel_3x3 = np.ones((3, 3), dtype=np.uint8)

    def triangulate_grid(
        self,
        xyz: np.ndarray,
        rc: np.ndarray,
        *,
        max_edge_over_z: float = 0.018,
        max_aspect: float = 10.0,
    ) -> np.ndarray:
        """Build a manifold triangle mesh over an arbitrary (row, col) subset of 3D grid vertices."""
        c = self.calib
        n_pts = len(xyz)
        if n_pts < 3:
            return np.zeros((0, 3), dtype=np.int32)

        xyz_c = np.ascontiguousarray(xyz, dtype=np.float32)
        grid_vid = np.full(c.num_rows * c.num_cols, -1, dtype=np.int32)
        rows = rc[:, 0].astype(np.int32)
        cols = rc[:, 1].astype(np.int32)
        valid = (rows >= 0) & (rows < c.num_rows) & (cols >= 0) & (cols < c.num_cols)
        idx = np.nonzero(valid)[0].astype(np.int32)
        grid_vid[rows[valid] * c.num_cols + cols[valid]] = idx

        max_faces = c.num_rows * c.num_cols * 2
        out_faces = np.zeros((max_faces, 3), dtype=np.int32)
        n_faces = int(
            self.lib.seal_triangulate_grid(
                xyz_c.ctypes.data_as(ctypes.c_void_p),
                grid_vid.ctypes.data_as(ctypes.c_void_p),
                c.num_rows,
                c.num_cols,
                ctypes.c_float(max_edge_over_z),
                ctypes.c_float(max_aspect),
                out_faces.ctypes.data_as(ctypes.c_void_p),
                max_faces,
            )
        )
        return out_faces[:n_faces].copy()

    def sample_cam_b_colors(self, xyz: np.ndarray, bgr_b: np.ndarray | None) -> np.ndarray:
        """Project Camera A 3D points (mm) into Camera B (1280x720 or 1024x576) to sample RGB."""
        n_pts = len(xyz)
        rgb = np.full((n_pts, 3), 200, dtype=np.uint8)
        if n_pts == 0 or bgr_b is None:
            return rgb

        c = self.calib
        if bgr_b.ndim == 2:
            bgr_b = cv2.cvtColor(bgr_b, cv2.COLOR_GRAY2BGR)
        hb, wb = bgr_b.shape[:2]

        uv_b, _ = cv2.projectPoints(
            xyz.astype(np.float64),
            c.cam_b.rvec,
            c.cam_b.tvec,
            c.cam_b.K,
            c.cam_b.D,
        )
        uv_b = uv_b.reshape(-1, 2)
        if (wb, hb) == (FAST_30HZ_WIDTH, FAST_30HZ_HEIGHT):
            uv_b = (uv_b + 0.5) * FAST_30HZ_SCALE - 0.5
        elif (wb, hb) != (c.width, c.height):
            sx = wb / float(c.width)
            sy = hb / float(c.height)
            uv_b[:, 0] = (uv_b[:, 0] + 0.5) * sx - 0.5
            uv_b[:, 1] = (uv_b[:, 1] + 0.5) * sy - 0.5

        ui = np.rint(uv_b[:, 0]).astype(np.int32)
        vi = np.rint(uv_b[:, 1]).astype(np.int32)
        valid = (ui >= 0) & (ui < wb) & (vi >= 0) & (vi < hb)
        sampled_bgr = bgr_b[vi[valid], ui[valid]]
        rgb[valid] = sampled_bgr[:, ::-1]
        return rgb

    def decode(
        self,
        gray_a: np.ndarray,
        bgr_b: np.ndarray | None = None,
        *,
        z_min: float = 90.0,
        z_max: float = 320.0,
        min_comp_size: int = 300,
        sigma: float = 2.0,
        rcc_thresh: float = -0.05,
        smooth_bonus: int = 5,
        max_edge_over_z: float = 0.018,
        max_aspect: float = 10.0,
        build_mesh: bool = True,
        reject_saturated: bool = False,
        sat_thresh: int = 240,
        filter_outliers: bool = False,
        filter_config: FilterConfig | None = None,
    ) -> dict[str, Any]:
        c = self.calib
        if gray_a.ndim == 3:
            gray_a = cv2.cvtColor(gray_a, cv2.COLOR_BGR2GRAY)

        h_in, w_in = gray_a.shape
        is_fast_30hz = (w_in, h_in) == (FAST_30HZ_WIDTH, FAST_30HZ_HEIGHT)
        if not is_fast_30hz and (w_in, h_in) != (c.width, c.height):
            raise ValueError(
                f"Expected {c.width}x{c.height} or {FAST_30HZ_WIDTH}x{FAST_30HZ_HEIGHT} grayscale image, "
                f"got {w_in}x{h_in}"
            )
        if z_min <= 0.0 or z_max <= z_min:
            raise ValueError(
                f"Invalid depth bounds z_min={z_min}, z_max={z_max} (require 0 < z_min < z_max)"
            )

        if is_fast_30hz:
            m1, m2 = self.map1_fast_30hz, self.map2_fast_30hz
            rect_img = np.ascontiguousarray(
                cv2.remap(gray_a, m1, m2, cv2.INTER_CUBIC), dtype=np.uint8
            )
        else:
            m1, m2 = self.map1, self.map2
            rect_img = np.ascontiguousarray(
                cv2.remap(gray_a, m1, m2, cv2.INTER_LINEAR), dtype=np.uint8
            )

        max_pts = c.num_rows * c.num_cols
        max_faces = max_pts * 2
        out_xyz = np.zeros((max_pts, 3), dtype=np.float32)
        out_rc = np.zeros((max_pts, 2), dtype=np.int32)
        out_snr = np.zeros(max_pts, dtype=np.float32)
        out_rect_xy = np.zeros((max_pts, 2), dtype=np.int32)
        out_bit_match = np.zeros(max_pts, dtype=np.uint8)
        out_prominence = np.zeros(max_pts, dtype=np.float32)
        build_cpp_faces = build_mesh and not reject_saturated and not filter_outliers
        out_faces = np.zeros((max_faces, 3), dtype=np.int32) if build_cpp_faces else None
        out_stats = np.zeros(5, dtype=np.int32)

        n_pts = int(
            self.lib.seal_oneshot_decode_v2(
                rect_img.ctypes.data_as(ctypes.c_void_p),
                c.width,
                c.height,
                c.num_rows,
                c.num_cols,
                c.row_phase_off,
                len(c.line_ids),
                c.line_ids.ctypes.data_as(ctypes.c_void_p),
                c.line_slopes.ctypes.data_as(ctypes.c_void_p),
                c.line_intercepts.ctypes.data_as(ctypes.c_void_p),
                c.code_mat.ctypes.data_as(ctypes.c_void_p),
                self.proj_lut.ctypes.data_as(ctypes.c_void_p),
                self.Q_c.ctypes.data_as(ctypes.c_void_p),
                self.R1_inv.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_float(sigma),
                ctypes.c_float(rcc_thresh),
                int(smooth_bonus),
                ctypes.c_float(z_min),
                ctypes.c_float(z_max),
                int(min_comp_size),
                ctypes.c_float(max_edge_over_z),
                ctypes.c_float(max_aspect),
                out_xyz.ctypes.data_as(ctypes.c_void_p),
                out_rc.ctypes.data_as(ctypes.c_void_p),
                out_snr.ctypes.data_as(ctypes.c_void_p),
                out_rect_xy.ctypes.data_as(ctypes.c_void_p),
                out_bit_match.ctypes.data_as(ctypes.c_void_p),
                out_prominence.ctypes.data_as(ctypes.c_void_p),
                max_pts,
                out_faces.ctypes.data_as(ctypes.c_void_p)
                if out_faces is not None
                else ctypes.c_void_p(0),
                max_faces if out_faces is not None else 0,
                out_stats.ctypes.data_as(ctypes.c_void_p),
            )
        )

        xyz = out_xyz[:n_pts].copy()
        rc = out_rc[:n_pts].copy()
        snr = out_snr[:n_pts].copy()
        rect_xy = out_rect_xy[:n_pts].copy()
        bit_match = out_bit_match[:n_pts].copy()
        prominence_dn = out_prominence[:n_pts].copy()

        # Compute 3x3 peak DN in both raw Camera A and stereo-rectified Camera A space
        if n_pts > 0:
            raw_max3 = cv2.dilate(gray_a, self._kernel_3x3)
            rect_max3 = cv2.dilate(rect_img, self._kernel_3x3)
            px = np.clip(rect_xy[:, 0], 0, c.width - 1)
            py = np.clip(rect_xy[:, 1], 0, c.height - 1)
            u_raw = np.clip(np.rint(m1[py, px]).astype(np.int32), 0, w_in - 1)
            v_raw = np.clip(np.rint(m2[py, px]).astype(np.int32), 0, h_in - 1)
            peak_dn = np.maximum(raw_max3[v_raw, u_raw], rect_max3[py, px]).astype(np.uint8)
        else:
            peak_dn = np.zeros(0, dtype=np.uint8)

        n_sat_rejected = 0
        if reject_saturated and n_pts > 0:
            unsat = peak_dn < int(sat_thresh)
            n_sat_rejected = int(np.sum(~unsat))
            xyz = xyz[unsat]
            rc = rc[unsat]
            snr = snr[unsat]
            rect_xy = rect_xy[unsat]
            peak_dn = peak_dn[unsat]
            bit_match = bit_match[unsat]
            prominence_dn = prominence_dn[unsat]

        n_outliers_removed = 0
        outlier_breakdown: dict[str, int] = {}
        if filter_outliers and len(xyz) > 0:
            n_pre_filter = len(xyz)
            f_res = filter_grid_outliers(
                xyz,
                rc,
                decoder=self,
                snr=snr,
                peak_dn=peak_dn,
                bit_match=bit_match,
                prominence_dn=prominence_dn,
                rect_xy=rect_xy,
                config=filter_config,
                max_edge_over_z=max_edge_over_z,
                max_aspect=max_aspect,
                build_mesh=build_mesh,
            )
            xyz = f_res["xyz"]
            rc = f_res["rc"]
            snr = f_res["snr"]
            rect_xy = f_res["rect_xy"]
            peak_dn = f_res["peak_dn"]
            bit_match = f_res["bit_match"]
            prominence_dn = f_res["prominence_dn"]
            faces = f_res["faces"]
            n_outliers_removed = n_pre_filter - len(xyz)
            outlier_breakdown = f_res["breakdown"]
        elif reject_saturated:
            faces = (
                self.triangulate_grid(
                    xyz, rc, max_edge_over_z=max_edge_over_z, max_aspect=max_aspect
                )
                if build_mesh
                else np.zeros((0, 3), dtype=np.int32)
            )
        else:
            faces = (
                out_faces[: int(out_stats[4])].copy()
                if (out_faces is not None and out_stats[4] > 0)
                else np.zeros((0, 3), dtype=np.int32)
            )

        rgb = self.sample_cam_b_colors(xyz, bgr_b)

        return {
            "xyz": xyz,
            "rgb": rgb,
            "faces": faces,
            "rc": rc,
            "snr": snr,
            "rect_xy": rect_xy,
            "peak_dn": peak_dn,
            "bit_match": bit_match,
            "prominence_dn": prominence_dn,
            "stats": {
                "dots": int(out_stats[0]),
                "chains": int(out_stats[1]),
                "largest_comp": int(out_stats[2]),
                "vertices": len(xyz),
                "faces": len(faces),
                "saturated_rejected": n_sat_rejected,
                "outliers_removed": n_outliers_removed,
                "outlier_breakdown": outlier_breakdown,
            },
        }
