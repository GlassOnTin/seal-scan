"""30.25 Hz 1024x576 fast-mode streaming and matched-(row, col) micron displacement tracker."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .decoder import FAST_30HZ_HEIGHT, FAST_30HZ_WIDTH, SealOneShotDecoder
from .hardware import (
    KYT_EXPOSURE_TABLE,
    configure_v4l2_exposure,
    find_scanner_v4l2_devices,
)


@dataclass(frozen=True)
class ShiftSample:
    frame_index: int
    timestamp_s: float
    n_matched: int
    dx_um: float
    dy_um: float
    dz_um: float
    norm_um: float
    median_dx_um: float
    median_dy_um: float
    median_dz_um: float
    node_rms_um: tuple[float, float, float]


@dataclass(frozen=True)
class PatchShiftSummary:
    samples: list[ShiftSample]
    fps_measured: float
    duration_s: float
    mean_matched_nodes: float
    std_um: tuple[float, float, float]
    max_excursion_um: float
    net_drift_um: tuple[float, float, float]
    drift_rate_um_per_s: tuple[float, float, float]


class PatchShiftTracker:
    """
    Track 3D micron-scale rigid displacement / thermal drift of a scanned surface patch
    by differencing identical structured-light `(row, col)` topological grid nodes across frames.

    Comparing each `(row, col)` node strictly against its own reference 3D coordinate cancels
    spatial surface curvature and per-stripe calibration systematics, achieving ~1-4 um
    patch-mean repeatability at 30.25 Hz (1024x576 MJPG 0.80x Sonix ISP downscale mode).
    """

    def __init__(
        self,
        decoder: SealOneShotDecoder,
        *,
        ref_frames: int = 3,
        z_min: float = 90.0,
        z_max: float = 320.0,
        min_comp_size: int = 50,
        reject_saturated: bool = True,
        sat_thresh: int = 240,
        roi_rc: tuple[int, int, int, int] | None = None,
        outlier_mad_scale: float = 3.5,
        min_outlier_gate_um: float = 45.0,
    ) -> None:
        if ref_frames < 1:
            raise ValueError(f"ref_frames must be >= 1, got {ref_frames}")
        self.decoder = decoder
        self.ref_frames = int(ref_frames)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.min_comp_size = int(min_comp_size)
        self.reject_saturated = bool(reject_saturated)
        self.sat_thresh = int(sat_thresh)
        self.roi_rc = roi_rc
        self.outlier_mad_scale = float(outlier_mad_scale)
        self.min_outlier_gate_um = float(min_outlier_gate_um)

        shape_rc = (decoder.calib.num_rows, decoder.calib.num_cols)
        self._ref_sum = np.zeros((*shape_rc, 3), dtype=np.float64)
        self._ref_count = np.zeros(shape_rc, dtype=np.int32)
        self._ref_ingested = 0
        self._ref_grid: np.ndarray | None = None
        self._ref_valid: np.ndarray | None = None
        self._t0: float | None = None
        self.samples: list[ShiftSample] = []

    @property
    def is_ready(self) -> bool:
        return self._ref_grid is not None

    def _filter_decoded(
        self, decoded: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xyz = np.asarray(decoded["xyz"], dtype=np.float64)
        if "rc" in decoded:
            rc = np.asarray(decoded["rc"], dtype=np.int32).reshape(-1, 2)
            rows = rc[:, 0]
            cols = rc[:, 1]
        else:
            rows = np.asarray(decoded["row"], dtype=np.int32)
            cols = np.asarray(decoded["col"], dtype=np.int32)
        if len(xyz) == 0:
            return xyz, rows, cols

        keep = (
            (xyz[:, 2] >= self.z_min)
            & (xyz[:, 2] <= self.z_max)
            & (rows >= 0)
            & (rows < self.decoder.calib.num_rows)
            & (cols >= 0)
            & (cols < self.decoder.calib.num_cols)
        )
        if self.reject_saturated and "peak_dn" in decoded:
            keep &= np.asarray(decoded["peak_dn"]) < self.sat_thresh
        if self.roi_rc is not None:
            r0, r1, c0, c1 = self.roi_rc
            keep &= (rows >= r0) & (rows <= r1) & (cols >= c0) & (cols <= c1)
        return xyz[keep], rows[keep], cols[keep]

    def update_from_decoded(
        self,
        decoded: dict[str, Any],
        *,
        timestamp_s: float | None = None,
    ) -> ShiftSample | None:
        """
        Ingest one decoded frame dict (`xyz`, `row`, `col`).
        Returns `None` while accumulating the initial `ref_frames` reference average,
        and returns a `ShiftSample` on every subsequent frame.
        """
        now = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        xyz, rows, cols = self._filter_decoded(decoded)

        if not self.is_ready:
            if len(xyz) > 0:
                np.add.at(self._ref_sum, (rows, cols), xyz)
                np.add.at(self._ref_count, (rows, cols), 1)
            self._ref_ingested += 1
            if self._ref_ingested >= self.ref_frames:
                valid = self._ref_count > 0
                if not np.any(valid):
                    raise RuntimeError("Reference frames contained 0 valid 3D grid vertices")
                grid = np.zeros_like(self._ref_sum)
                grid[valid] = self._ref_sum[valid] / self._ref_count[valid, None]
                self._ref_grid = grid
                self._ref_valid = valid
            return None

        assert self._ref_grid is not None and self._ref_valid is not None
        if self._t0 is None:
            self._t0 = now
        rel_t = now - self._t0
        idx = len(self.samples)

        if len(xyz) == 0:
            sample = ShiftSample(
                frame_index=idx,
                timestamp_s=rel_t,
                n_matched=0,
                dx_um=float("nan"),
                dy_um=float("nan"),
                dz_um=float("nan"),
                norm_um=float("nan"),
                median_dx_um=float("nan"),
                median_dy_um=float("nan"),
                median_dz_um=float("nan"),
                node_rms_um=(float("nan"), float("nan"), float("nan")),
            )
            self.samples.append(sample)
            return sample

        matched_mask = self._ref_valid[rows, cols]
        if not np.any(matched_mask):
            sample = ShiftSample(
                frame_index=idx,
                timestamp_s=rel_t,
                n_matched=0,
                dx_um=float("nan"),
                dy_um=float("nan"),
                dz_um=float("nan"),
                norm_um=float("nan"),
                median_dx_um=float("nan"),
                median_dy_um=float("nan"),
                median_dz_um=float("nan"),
                node_rms_um=(float("nan"), float("nan"), float("nan")),
            )
            self.samples.append(sample)
            return sample

        cur_pts = xyz[matched_mask]
        ref_pts = self._ref_grid[rows[matched_mask], cols[matched_mask]]
        # Convert mm -> um
        deltas_um = (cur_pts - ref_pts) * 1000.0

        med = np.median(deltas_um, axis=0)
        dev = np.linalg.norm(deltas_um - med[None, :], axis=1)
        mad = float(np.median(dev)) * 1.4826
        gate_um = max(self.min_outlier_gate_um, self.outlier_mad_scale * mad)
        inl = dev <= gate_um
        if int(np.sum(inl)) < 3:
            inl = np.ones(len(deltas_um), dtype=bool)

        clean = deltas_um[inl]
        mean_d = clean.mean(axis=0)
        med_d = np.median(clean, axis=0)
        resid_std = clean.std(axis=0)
        dx, dy, dz = float(mean_d[0]), float(mean_d[1]), float(mean_d[2])

        sample = ShiftSample(
            frame_index=idx,
            timestamp_s=rel_t,
            n_matched=int(len(clean)),
            dx_um=dx,
            dy_um=dy,
            dz_um=dz,
            norm_um=float(np.sqrt(dx * dx + dy * dy + dz * dz)),
            median_dx_um=float(med_d[0]),
            median_dy_um=float(med_d[1]),
            median_dz_um=float(med_d[2]),
            node_rms_um=(float(resid_std[0]), float(resid_std[1]), float(resid_std[2])),
        )
        self.samples.append(sample)
        return sample

    def process_frame(
        self,
        gray_a: np.ndarray,
        *,
        timestamp_s: float | None = None,
    ) -> ShiftSample | None:
        """Decode a 1024x576 (30.25 Hz) or 1280x720 (10 Hz) Camera A frame and update shift state."""
        decoded = self.decoder.decode(
            gray_a,
            min_comp_size=self.min_comp_size,
            build_mesh=False,
            reject_saturated=self.reject_saturated,
            sat_thresh=self.sat_thresh,
        )
        return self.update_from_decoded(decoded, timestamp_s=timestamp_s)

    def summarize(self) -> PatchShiftSummary:
        valid = [s for s in self.samples if s.n_matched > 0 and np.isfinite(s.dx_um)]
        if not valid:
            return PatchShiftSummary(
                samples=list(self.samples),
                fps_measured=0.0,
                duration_s=0.0,
                mean_matched_nodes=0.0,
                std_um=(0.0, 0.0, 0.0),
                max_excursion_um=0.0,
                net_drift_um=(0.0, 0.0, 0.0),
                drift_rate_um_per_s=(0.0, 0.0, 0.0),
            )

        ts = np.array([s.timestamp_s for s in valid], dtype=np.float64)
        dxyz = np.array([[s.dx_um, s.dy_um, s.dz_um] for s in valid], dtype=np.float64)
        norms = np.array([s.norm_um for s in valid], dtype=np.float64)
        counts = np.array([s.n_matched for s in valid], dtype=np.float64)

        dur = float(ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        fps = float((len(ts) - 1) / dur) if dur > 1e-6 else 0.0
        std_xyz = dxyz.std(axis=0)

        if len(ts) >= 2 and dur > 1e-6:
            t_centered = ts - ts.mean()
            denom = float(np.dot(t_centered, t_centered))
            rates = (t_centered @ dxyz) / max(denom, 1e-12)
            net_drift = rates * dur
        else:
            rates = np.zeros(3, dtype=np.float64)
            net_drift = dxyz[-1] - dxyz[0]

        return PatchShiftSummary(
            samples=list(self.samples),
            fps_measured=fps,
            duration_s=dur,
            mean_matched_nodes=float(counts.mean()),
            std_um=(float(std_xyz[0]), float(std_xyz[1]), float(std_xyz[2])),
            max_excursion_um=float(norms.max()),
            net_drift_um=(float(net_drift[0]), float(net_drift[1]), float(net_drift[2])),
            drift_rate_um_per_s=(float(rates[0]), float(rates[1]), float(rates[2])),
        )


def write_shift_csv(path: Path | str, summary: PatchShiftSummary) -> None:
    """Write per-frame micron shift telemetry to a CSV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame_index",
                "timestamp_s",
                "n_matched",
                "dx_um",
                "dy_um",
                "dz_um",
                "norm_um",
                "median_dx_um",
                "median_dy_um",
                "median_dz_um",
                "node_rms_x_um",
                "node_rms_y_um",
                "node_rms_z_um",
            ]
        )
        for s in summary.samples:
            writer.writerow(
                [
                    s.frame_index,
                    f"{s.timestamp_s:.6f}",
                    s.n_matched,
                    f"{s.dx_um:.3f}",
                    f"{s.dy_um:.3f}",
                    f"{s.dz_um:.3f}",
                    f"{s.norm_um:.3f}",
                    f"{s.median_dx_um:.3f}",
                    f"{s.median_dy_um:.3f}",
                    f"{s.median_dz_um:.3f}",
                    f"{s.node_rms_um[0]:.3f}",
                    f"{s.node_rms_um[1]:.3f}",
                    f"{s.node_rms_um[2]:.3f}",
                ]
            )


def track_patch_shift(
    decoder: SealOneShotDecoder,
    *,
    num_frames: int = 60,
    fast_30hz: bool = True,
    brightness: int = 6,
    exposure: int | None = None,
    gain: int | None = None,
    cam_a: str | None = None,
    flip_a: bool = False,
    ref_frames: int = 3,
    warmup_frames: int = 4,
    z_min: float = 90.0,
    z_max: float = 320.0,
    min_comp_size: int = 50,
    reject_saturated: bool = True,
    sat_thresh: int = 240,
    roi_rc: tuple[int, int, int, int] | None = None,
) -> PatchShiftSummary:
    """
    Stream live Camera A frames (at 30.25 Hz 1024x576 when `fast_30hz=True`, or 10 Hz 1280x720)
    and measure micron-level 3D displacement / drift across `num_frames` frames.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")

    if cam_a is None:
        cam_a, _ = find_scanner_v4l2_devices()

    exp_a, gain_a, _, _ = KYT_EXPOSURE_TABLE[brightness]
    if exposure is not None:
        exp_a = exposure
    if gain is not None:
        gain_a = gain

    req_w = FAST_30HZ_WIDTH if fast_30hz else decoder.width
    req_h = FAST_30HZ_HEIGHT if fast_30hz else decoder.height
    req_fps = 30 if fast_30hz else 10

    configure_v4l2_exposure(cam_a, exp_a, gain_a)
    cap_a = cv2.VideoCapture(cam_a, cv2.CAP_V4L2)
    if not cap_a.isOpened():
        raise RuntimeError(f"Failed to open Camera A V4L2 device {cam_a}")

    raw_frames: list[tuple[float, np.ndarray]] = []
    try:
        cap_a.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap_a.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap_a.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        cap_a.set(cv2.CAP_PROP_FPS, req_fps)
        cap_a.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        configure_v4l2_exposure(cam_a, exp_a, gain_a)

        for _ in range(max(1, warmup_frames)):
            cap_a.grab()

        total_reads = ref_frames + num_frames
        for _ in range(total_reads):
            ok, frame = cap_a.read()
            t_frame = time.perf_counter()
            if not ok or frame is None:
                raise RuntimeError("Failed to read frame from Camera A during shift tracking")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if flip_a:
                gray = cv2.flip(gray, -1)
            raw_frames.append((t_frame, gray))
    finally:
        cap_a.release()

    # Decode after continuous capture so V4L2 30.25 Hz frame pacing has zero jitter/dropouts
    # (note: C++ decode takes ~7 ms/frame, so real-time online process_frame() also sustains >30 Hz)
    tracker = PatchShiftTracker(
        decoder,
        ref_frames=ref_frames,
        z_min=z_min,
        z_max=z_max,
        min_comp_size=min_comp_size,
        reject_saturated=reject_saturated,
        sat_thresh=sat_thresh,
        roi_rc=roi_rc,
    )
    for t_frame, gray in raw_frames:
        tracker.process_frame(gray, timestamp_s=t_frame)

    return tracker.summarize()
