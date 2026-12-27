"""Single-stream multi-exposure HDR V4L2 capture and unsaturated (row, col) grid fusion."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

import cv2
import numpy as np

from .decoder import FAST_30HZ_HEIGHT, FAST_30HZ_WIDTH, SealOneShotDecoder
from .filtering import (
    HDR_FILTER_CONFIG,
    FilterConfig,
    filter_grid_outliers,
    prune_weak_grid_components,
)
from .hardware import (
    KYT_EXPOSURE_TABLE,
    configure_v4l2_exposure,
    find_scanner_v4l2_devices,
)


# 4-stop wide-dynamic-range bracket spanning shiny bare steel / silver LiPo foil
# (2.5 ms, gain 10) up to matte black FR-4 PCB / dark polymers (31.2 ms, gain 90).
# Tuple format: (camA_exp, camA_gain, camB_exp, camB_gain)
DEFAULT_HDR_BRACKET: tuple[tuple[int, int, int, int], ...] = (
    (25, 10, 39, 0),
    (78, 30, 78, 10),
    (156, 60, 156, 15),
    (312, 90, 312, 40),
)


def parse_hdr_bracket(spec: str | None) -> tuple[tuple[int, int, int, int], ...]:
    """
    Parse an optional HDR bracket specification string into (expA, gainA, expB, gainB) stops.
    Accepts comma-separated presets (`b1,b3,b6,b9`) or explicit `exp:gain` pairs
    (`25:10,78:30,156:60,312:90`) or `expA:gainA:expB:gainB` quads.
    """
    if not spec or not spec.strip():
        return DEFAULT_HDR_BRACKET

    stops: list[tuple[int, int, int, int]] = []
    for raw_tok in spec.split(","):
        tok = raw_tok.strip().lower()
        if not tok:
            continue
        if tok.startswith("b") and tok[1:].isdigit():
            lvl = int(tok[1:])
            if lvl not in KYT_EXPOSURE_TABLE:
                raise ValueError(f"Brightness preset out of range 1..9: {raw_tok}")
            stops.append(KYT_EXPOSURE_TABLE[lvl])
        else:
            parts = [int(p) for p in tok.split(":")]
            if len(parts) == 2:
                ea, ga = parts
                eb = max(20, min(312, ea))
                gb = max(0, min(50, ga // 2))
                stops.append((ea, ga, eb, gb))
            elif len(parts) == 4:
                stops.append((parts[0], parts[1], parts[2], parts[3]))
            else:
                raise ValueError(
                    f"Invalid HDR stop '{raw_tok}'; expected 'b1..b9', 'exp:gain', or 'expA:gainA:expB:gainB'"
                )
    if not stops:
        raise ValueError("HDR bracket must contain at least 1 stop")
    return tuple(stops)


def fuse_hdr_cam_b(frames_b: Sequence[np.ndarray]) -> np.ndarray | None:
    """
    Exposure-fuse a bracket of Camera B frames (Mertens well-exposedness + local contrast)
    into a single 8-bit BGR image without highlight clipping or shadow crushing.
    """
    valid_frames = [f for f in frames_b if f is not None]
    if not valid_frames:
        return None
    if len(valid_frames) == 1:
        f0 = valid_frames[0]
        return cv2.cvtColor(f0, cv2.COLOR_GRAY2BGR) if f0.ndim == 2 else f0.copy()

    bgr_list = [
        cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) if f.ndim == 2 else f for f in valid_frames
    ]
    acc = np.zeros_like(bgr_list[0], dtype=np.float32)
    w_sum = np.zeros(bgr_list[0].shape[:2], dtype=np.float32)

    for bgr in bgr_list:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Gaussian well-exposedness centered at 132 DN, hard-suppressing clipped pixels >= 246
        w_exp = np.exp(-0.5 * ((gray - 132.0) / 55.0) ** 2)
        w_exp = np.where(gray >= 246.0, w_exp * 0.01, w_exp)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        w = (w_exp * (1.0 + 0.05 * lap) + 1e-4).astype(np.float32)
        acc += bgr.astype(np.float32) * w[:, :, None]
        w_sum += w

    fused = np.clip(np.rint(acc / w_sum[:, :, None]), 0, 255).astype(np.uint8)
    return fused


def fuse_hdr_frames(
    decoder: SealOneShotDecoder,
    frames_a: Sequence[np.ndarray],
    frames_b: Sequence[np.ndarray | None] | None = None,
    *,
    sat_thresh: int = 240,
    min_comp_size: int = 15,
    z_min: float = 90.0,
    z_max: float = 320.0,
    sigma: float = 2.0,
    rcc_thresh: float = -0.05,
    smooth_bonus: int = 5,
    max_edge_over_z: float = 0.022,
    max_aspect: float = 10.0,
    build_mesh: bool = True,
    filter_outliers: bool = True,
    filter_config: FilterConfig | None = None,
    max_cross_stop_dz_mm: float = 0.85,
) -> dict[str, Any]:
    """
    Decode a multi-exposure Camera A bracket, discard any stripe peak with 3x3 DN >= sat_thresh
    (eliminating flat-top centroid bias on bare steel / silver foil), resolve cross-stop depth
    consensus per-(row, col) grid node, prune ghost/veil outliers, and build a manifold PLY mesh.
    """
    if not frames_a:
        raise ValueError("frames_a must contain at least one image")

    c = decoder.calib
    n_rows, n_cols = c.num_rows, c.num_cols
    n_stops = len(frames_a)

    stop_snr = np.full((n_stops, n_rows, n_cols), -1.0, dtype=np.float32)
    stop_xyz = np.zeros((n_stops, n_rows, n_cols, 3), dtype=np.float32)
    stop_peak = np.zeros((n_stops, n_rows, n_cols), dtype=np.uint8)
    stop_bmatch = np.zeros((n_stops, n_rows, n_cols), dtype=np.uint8)
    stop_prom = np.zeros((n_stops, n_rows, n_cols), dtype=np.float32)

    per_stop_stats: list[dict[str, Any]] = []
    total_sat_rejected = 0

    for stop_idx, img_a in enumerate(frames_a):
        res = decoder.decode(
            img_a,
            None,
            z_min=z_min,
            z_max=z_max,
            min_comp_size=min_comp_size,
            sigma=sigma,
            rcc_thresh=rcc_thresh,
            smooth_bonus=smooth_bonus,
            max_edge_over_z=max_edge_over_z,
            max_aspect=max_aspect,
            build_mesh=False,
            reject_saturated=False,
            sat_thresh=sat_thresh,
            filter_outliers=False,
        )
        rc_all = res["rc"]
        peak_all = res["peak_dn"]
        unsat = peak_all < int(sat_thresh)
        n_sat_stop = int(np.sum(~unsat))
        st = dict(res["stats"])
        st["saturated_rejected"] = n_sat_stop
        st["vertices"] = int(np.sum(unsat))
        st["stop_index"] = stop_idx
        per_stop_stats.append(st)
        total_sat_rejected += n_sat_stop

        if len(rc_all) == 0 or not np.any(unsat):
            continue
        if filter_outliers:
            # Evaluate component codeword/column-span support on the full pre-saturation
            # decoded grid so narrow unsaturated rims flanking a specular highlight retain
            # their parent component's full topological support while isolated 1..3-col
            # ghost islands are discarded before cross-stop grid merging.
            cfg_s = filter_config if filter_config is not None else HDR_FILTER_CONFIG
            comp_ok = prune_weak_grid_components(
                rc_all,
                num_rows=n_rows,
                num_cols=n_cols,
                min_comp_size=max(int(min_comp_size), int(cfg_s.min_comp_size)),
                min_col_span=cfg_s.min_col_span,
                min_triplets=cfg_s.min_triplets,
                min_runs4=cfg_s.min_runs4,
                bit_match=res["bit_match"],
                min_code_match=cfg_s.min_code_match,
            )
            keep_s = unsat & comp_ok
        else:
            keep_s = unsat

        if not np.any(keep_s):
            continue
        rows = rc_all[keep_s, 0]
        cols = rc_all[keep_s, 1]
        stop_snr[stop_idx, rows, cols] = res["snr"][keep_s]
        stop_xyz[stop_idx, rows, cols] = res["xyz"][keep_s]
        stop_peak[stop_idx, rows, cols] = peak_all[keep_s]
        stop_bmatch[stop_idx, rows, cols] = res["bit_match"][keep_s]
        stop_prom[stop_idx, rows, cols] = res["prominence_dn"][keep_s]

    valid_obs = stop_snr > 0.0
    obs_count = np.sum(valid_obs, axis=0)
    occ_r, occ_c = np.nonzero(obs_count > 0)
    n_verts = len(occ_r)

    n_cross_stop_resolved = 0
    if n_verts > 0:
        cand_snr = stop_snr[:, occ_r, occ_c]  # (S, N)
        cand_z = stop_xyz[:, occ_r, occ_c, 2]  # (S, N)
        best_s = np.argmax(cand_snr, axis=0)

        # When >= 2 stops decode the same (row, col), favor the highest-total-SNR depth cluster
        # agreeing within max_cross_stop_dz_mm over an isolated single-stop column-alias glitch.
        if n_stops >= 2 and max_cross_stop_dz_mm > 0.0:
            multi = np.nonzero(obs_count[occ_r, occ_c] >= 2)[0]
            if len(multi) > 0:
                s_m = cand_snr[:, multi]  # (S, M)
                z_m = cand_z[:, multi]  # (S, M)
                v_m = s_m > 0.0
                # Pairwise agreement matrix (S, S, M)
                dz_pair = np.abs(z_m[:, None, :] - z_m[None, :, :]) <= float(max_cross_stop_dz_mm)
                valid_pair = v_m[:, None, :] & v_m[None, :, :] & dz_pair
                cluster_snr = np.sum(
                    np.where(valid_pair, np.maximum(s_m[None, :, :], 0.0), 0.0), axis=1
                )
                # Break ties within an agreeing depth cluster in favor of highest individual stop SNR
                cluster_snr = np.where(
                    v_m, cluster_snr + 1e-3 * np.maximum(s_m, 0.0), -1.0
                )
                consensus_s = np.argmax(cluster_snr, axis=0)
                n_cross_stop_resolved = int(np.sum(consensus_s != best_s[multi]))
                best_s[multi] = consensus_s

        idx_n = np.arange(n_verts)
        xyz = stop_xyz[best_s, occ_r, occ_c].copy()
        rc = np.column_stack([occ_r, occ_c]).astype(np.int32)
        snr_out = cand_snr[best_s, idx_n].copy()
        peak_out = stop_peak[best_s, occ_r, occ_c].copy()
        bmatch_out = stop_bmatch[best_s, occ_r, occ_c].copy()
        prom_out = stop_prom[best_s, occ_r, occ_c].copy()
        stop_out = best_s.astype(np.int32)

        n_outliers_removed = 0
        outlier_breakdown: dict[str, int] = {}
        if filter_outliers:
            n_pre = len(xyz)
            cfg = filter_config if filter_config is not None else HDR_FILTER_CONFIG
            f_res = filter_grid_outliers(
                xyz,
                rc,
                decoder=decoder,
                snr=snr_out,
                peak_dn=peak_out,
                bit_match=bmatch_out,
                prominence_dn=prom_out,
                config=cfg,
                max_edge_over_z=max_edge_over_z,
                max_aspect=max_aspect,
                build_mesh=build_mesh,
            )
            keep = f_res["keep_mask"]
            xyz = f_res["xyz"]
            rc = f_res["rc"]
            snr_out = f_res["snr"]
            peak_out = f_res["peak_dn"]
            bmatch_out = f_res["bit_match"]
            prom_out = f_res["prominence_dn"]
            stop_out = stop_out[keep]
            faces = f_res["faces"]
            n_outliers_removed = n_pre - len(xyz)
            outlier_breakdown = f_res["breakdown"]
        else:
            faces = (
                decoder.triangulate_grid(
                    xyz, rc, max_edge_over_z=max_edge_over_z, max_aspect=max_aspect
                )
                if build_mesh
                else np.zeros((0, 3), dtype=np.int32)
            )
    else:
        xyz = np.zeros((0, 3), dtype=np.float32)
        rc = np.zeros((0, 2), dtype=np.int32)
        snr_out = np.zeros(0, dtype=np.float32)
        peak_out = np.zeros(0, dtype=np.uint8)
        bmatch_out = np.zeros(0, dtype=np.uint8)
        prom_out = np.zeros(0, dtype=np.float32)
        stop_out = np.zeros(0, dtype=np.int32)
        faces = np.zeros((0, 3), dtype=np.int32)
        n_outliers_removed = 0
        outlier_breakdown = {}

    hdr_cam_b = fuse_hdr_cam_b(frames_b) if frames_b is not None else None
    rgb = decoder.sample_cam_b_colors(xyz, hdr_cam_b)

    stop_counts = {
        i: int(np.sum(stop_out == i)) for i in range(len(frames_a))
    }

    return {
        "xyz": xyz,
        "rgb": rgb,
        "faces": faces,
        "rc": rc,
        "snr": snr_out,
        "peak_dn": peak_out,
        "bit_match": bmatch_out,
        "prominence_dn": prom_out,
        "source_stop": stop_out,
        "hdr_cam_b": hdr_cam_b,
        "per_stop_stats": per_stop_stats,
        "stats": {
            "stops": len(frames_a),
            "vertices": len(xyz),
            "faces": len(faces),
            "saturated_rejected_total": total_sat_rejected,
            "cross_stop_conflicts_resolved": n_cross_stop_resolved,
            "outliers_removed": n_outliers_removed,
            "outlier_breakdown": outlier_breakdown,
            "winning_vertices_per_stop": stop_counts,
        },
    }


def _open_uvc_stream(dev: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open V4L2 device {dev}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def capture_hdr(
    decoder: SealOneShotDecoder,
    *,
    cam_a: str | None = None,
    cam_b: str | None = None,
    flip_a: bool = False,
    flip_b: bool = False,
    bracket: Sequence[tuple[int, int, int, int]] = DEFAULT_HDR_BRACKET,
    fast_30hz: bool = False,
    sat_thresh: int = 240,
    min_comp_size: int = 15,
    z_min: float = 90.0,
    z_max: float = 320.0,
    max_edge_over_z: float = 0.022,
    max_aspect: float = 10.0,
    build_mesh: bool = True,
    flush_frames: int = 2,
    filter_outliers: bool = True,
    filter_config: FilterConfig | None = None,
) -> dict[str, Any]:
    """
    Capture a single-stream multi-exposure HDR bracket without closing V4L2 or cycling
    the structured-light laser, pipelining VIDIOC_S_CTRL changes across stops so a 4-stop
    1280x720 sweep completes in <1 s (~0.95 s at 10 Hz, ~0.35 s at 30 Hz fast mode).
    """
    if not bracket:
        raise ValueError("HDR bracket cannot be empty")
    if cam_a is None:
        cam_a, auto_b = find_scanner_v4l2_devices()
        if cam_b is None:
            cam_b = auto_b

    req_w = FAST_30HZ_WIDTH if fast_30hz else decoder.width
    req_h = FAST_30HZ_HEIGHT if fast_30hz else decoder.height
    req_fps = 30 if fast_30hz else 10

    # Pre-configure Stop 0 exposure/gain before STREAMON so initial sensor frames integrate at Stop 0
    ea0, ga0, eb0, gb0 = bracket[0]
    configure_v4l2_exposure(cam_a, ea0, ga0)
    if cam_b is not None:
        configure_v4l2_exposure(cam_b, eb0, gb0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_open_uvc_stream, cam_a, req_w, req_h, req_fps)
        fut_b = pool.submit(_open_uvc_stream, cam_b, req_w, req_h, req_fps) if cam_b else None
        cap_a = fut_a.result()
        cap_b = None
        if fut_b is not None:
            try:
                cap_b = fut_b.result()
            except RuntimeError:
                cap_b = None

    def _sweep_camera(
        dev: str,
        cap: cv2.VideoCapture,
        cam_stops: list[tuple[int, int]],
        flip_180: bool,
        to_gray: bool,
    ) -> tuple[list[np.ndarray], float]:
        # 1 warmup frame after STREAMON (Stop 0 was already armed prior to STREAMON)
        cap.read()

        collected: list[np.ndarray] = []
        t0 = time.monotonic()
        for idx, _ in enumerate(cam_stops):
            if idx + 1 < len(cam_stops):
                # Pipeline NEXT stop's VIDIOC_S_CTRL immediately before reading CURRENT
                # stop's already-integrated frame (empirically verified 0% cross-bleed).
                configure_v4l2_exposure(dev, cam_stops[idx + 1][0], cam_stops[idx + 1][1])

            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame from {dev} at HDR stop {idx}")
            if flip_180:
                frame = cv2.flip(frame, -1)
            collected.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if to_gray else frame)

            if idx + 1 < len(cam_stops):
                for _ in range(flush_frames):
                    cap.grab()
        return collected, (time.monotonic() - t0)

    stops_a = [(s[0], s[1]) for s in bracket]
    stops_b: list[tuple[int, int]] = []
    for s in bracket:
        sb = (s[2], s[3])
        if not stops_b or stops_b[-1] != sb:
            stops_b.append(sb)
    if len(stops_b) > 3:
        stops_b = [stops_b[0], stops_b[len(stops_b) // 2], stops_b[-1]]

    need_seq_cam_b = False
    frames_b: list[np.ndarray | None] = []
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(_sweep_camera, cam_a, cap_a, stops_a, flip_a, True)
            fut_b = (
                pool.submit(_sweep_camera, cam_b, cap_b, stops_b, flip_b, False)
                if (cam_b is not None and cap_b is not None)
                else None
            )
            frames_a, elapsed_a = fut_a.result()
            elapsed_b = 0.0
            if fut_b is not None:
                try:
                    frames_b_raw, elapsed_b = fut_b.result()
                    frames_b = list(frames_b_raw)
                except RuntimeError:
                    # Shared USB 2.0 hub (e.g. alongside a live UVC webcam) lacked periodic
                    # isochronous bandwidth for simultaneous Cam A + Cam B altsetting 3:
                    # sweep Cam B sequentially right after Cam A releases its USB 2.0 stream.
                    need_seq_cam_b = True
            elif cam_b is not None:
                need_seq_cam_b = True
            sweep_elapsed_s = max(elapsed_a, elapsed_b)
    finally:
        cap_a.release()
        if cap_b is not None:
            cap_b.release()

    if need_seq_cam_b and cam_b is not None:
        cap_b_seq: cv2.VideoCapture | None = None
        try:
            configure_v4l2_exposure(cam_b, eb0, gb0)
            cap_b_seq = _open_uvc_stream(cam_b, req_w, req_h, req_fps)
            frames_b_raw, elapsed_b_seq = _sweep_camera(cam_b, cap_b_seq, stops_b, flip_b, False)
            frames_b = list(frames_b_raw)
            sweep_elapsed_s = elapsed_a + elapsed_b_seq
        except RuntimeError:
            frames_b = []
        finally:
            if cap_b_seq is not None:
                cap_b_seq.release()

    fused = fuse_hdr_frames(
        decoder,
        frames_a,
        frames_b if cam_b is not None else None,
        sat_thresh=sat_thresh,
        min_comp_size=min_comp_size,
        z_min=z_min,
        z_max=z_max,
        max_edge_over_z=max_edge_over_z,
        max_aspect=max_aspect,
        build_mesh=build_mesh,
        filter_outliers=filter_outliers,
        filter_config=filter_config,
    )
    fused["frames_a"] = frames_a
    fused["frames_b"] = frames_b
    fused["bracket"] = list(bracket)
    fused["capture_elapsed_s"] = sweep_elapsed_s
    return fused
