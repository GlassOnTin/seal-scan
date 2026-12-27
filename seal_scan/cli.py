"""CLI entry point for seal-scan."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from .calibration import ensure_calibration_file
from .decoder import FAST_30HZ_HEIGHT, FAST_30HZ_WIDTH, SealOneShotDecoder
from .hardware import (
    KYT_EXPOSURE_TABLE,
    classify_device_from_serial,
    configure_v4l2_exposure,
    find_scanner_v4l2_devices,
    read_factory_serial,
)
from .hdr import capture_hdr, fuse_hdr_frames, parse_hdr_bracket
from .ply import write_ply
from .splat import (
    mesh_to_gaussian_splats,
    write_antimatter15_splat,
    write_gaussian_splat_ply,
)
from .tracker import track_patch_shift, write_shift_csv


def _parse_path_list(items: list[str] | None) -> list[Path]:
    if not items:
        return []
    out: list[Path] = []
    for item in items:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(Path(s))
    return out


def _parse_roi_rc(spec: str | None) -> tuple[int, int, int, int] | None:
    if not spec:
        return None
    parts = [int(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--track-roi expects R0,R1,C0,C1 (4 integers), got '{spec}'")
    return (parts[0], parts[1], parts[2], parts[3])


def _load_gray_a(path: Path, width: int, height: int, flip_a: bool) -> np.ndarray:
    if path.suffix.lower() == ".raw":
        gray_a = np.fromfile(path, dtype=np.uint8).reshape(height, width)
    else:
        gray_a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray_a is None:
            raise RuntimeError(f"Failed to read {path}")
    if flip_a:
        gray_a = cv2.flip(gray_a, -1)
    return gray_a


def _load_color_b(path: Path, flip_b: bool) -> np.ndarray:
    frame_b = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame_b is None:
        raise RuntimeError(f"Failed to read {path}")
    if flip_b:
        frame_b = cv2.flip(frame_b, -1)
    return frame_b


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="seal-scan",
        description="Capture 3D .ply point clouds and triangle meshes from 3DMakerpro Seal / Seal Lite",
    )
    ap.add_argument("-o", "--output", type=Path, default=Path("scan.ply"), help="Output .ply path")
    ap.add_argument(
        "--info",
        action="store_true",
        help="Probe USB devices, read SPI flash serial number, verify calibration file, and exit",
    )
    ap.add_argument(
        "-b",
        "--brightness",
        type=int,
        choices=range(1, 10),
        default=6,
        help="KYT brightness preset 1..9 (default: 6 -> exp=156 [15.6 ms], gain=60)",
    )
    ap.add_argument(
        "--exposure",
        type=int,
        default=None,
        help="Override Camera A V4L2 exposure_time_absolute (100 us units)",
    )
    ap.add_argument(
        "--gain",
        type=int,
        default=None,
        help="Override Camera A V4L2 gain (0..100)",
    )
    ap.add_argument(
        "--hdr",
        action="store_true",
        help="Single-stream multi-exposure HDR sweep (<1 s) with unsaturated highest-SNR grid fusion",
    )
    ap.add_argument(
        "--hdr-stops",
        type=str,
        default=None,
        help="Optional HDR bracket stops, e.g. 'b1,b3,b6,b9' or '25:10,78:30,156:60,312:90'",
    )
    ap.add_argument(
        "--reject-saturated",
        action="store_true",
        help="Reject 3x3 Camera A stripe peaks >= --sat-thresh (always active in --hdr)",
    )
    ap.add_argument(
        "--sat-thresh",
        type=int,
        default=240,
        help="Camera A 3x3 peak DN saturation rejection threshold (default: 240)",
    )
    ap.add_argument(
        "--clean",
        dest="clean",
        action="store_true",
        default=None,
        help="Enable multi-stage false-point and veil-vertex outlier filtering (default in --hdr)",
    )
    ap.add_argument(
        "--no-clean",
        dest="clean",
        action="store_false",
        help="Disable multi-stage false-point outlier filtering (raw vendor-parity decode)",
    )
    ap.add_argument(
        "--fast-30hz",
        action="store_true",
        help="Stream at 1024x576 MJPG 0.80x ISP downscale (30.25 Hz) instead of 1280x720 (10 Hz)",
    )
    ap.add_argument(
        "--track-shift",
        type=int,
        default=None,
        metavar="FRAMES",
        help="Track matched-(row, col) micron 3D shift/drift over FRAMES frames (combine with --fast-30hz for 30.25 Hz)",
    )
    ap.add_argument(
        "--track-ref-frames",
        type=int,
        default=3,
        help="Initial reference frames averaged before tracking micron shift (default: 3)",
    )
    ap.add_argument(
        "--track-roi",
        type=str,
        default=None,
        help="Optional structured-light grid crop R0,R1,C0,C1 for --track-shift",
    )
    ap.add_argument(
        "--track-csv",
        type=Path,
        default=None,
        help="Optional CSV path to save per-frame micron shift telemetry from --track-shift",
    )
    ap.add_argument(
        "--z-min",
        type=float,
        default=90.0,
        help="Minimum depth in mm (default: 90; sharp optical focus is 180..280 mm)",
    )
    ap.add_argument(
        "--z-max",
        type=float,
        default=320.0,
        help="Maximum depth in mm (default: 320)",
    )
    ap.add_argument(
        "--min-component",
        type=int,
        default=None,
        help="Minimum connected grid component size (default: 300 single-shot, 20 in --hdr, 50 in --track-shift)",
    )
    ap.add_argument(
        "--frames",
        type=int,
        default=1,
        help="Number of frames to capture and accumulate (default: 1)",
    )
    ap.add_argument(
        "--no-mesh",
        action="store_true",
        help="Export point cloud vertices only (omit triangle faces)",
    )
    ap.add_argument(
        "--ascii",
        action="store_true",
        help="Write ASCII PLY instead of binary_little_endian",
    )
    ap.add_argument(
        "--calib",
        type=Path,
        default=None,
        help="Explicit calib_<SN>.txt path (auto-fetched by serial number if omitted)",
    )
    ap.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory to cache downloaded calib_<SN>.txt files (default: ~/.cache/seal-scan)",
    )
    ap.add_argument(
        "--sn",
        type=str,
        default=None,
        help="Explicit serial number for offline image decode (e.g. JMS1001508)",
    )
    ap.add_argument(
        "--input-cam-a",
        type=str,
        nargs="+",
        default=None,
        help="Decode offline from saved Camera A image(s) (.jpg/.png/.raw; pass multiple or comma-separated for --hdr)",
    )
    ap.add_argument(
        "--input-cam-b",
        type=str,
        nargs="+",
        default=None,
        help="Optional saved Camera B image(s) for offline vertex color / HDR texture",
    )
    ap.add_argument(
        "--save-images",
        type=Path,
        default=None,
        help="Optional path prefix to save captured Camera A / Camera B frames (and _hdr_camB.jpg in --hdr)",
    )
    ap.add_argument(
        "--splat-ply",
        type=Path,
        default=None,
        help="Optional path to write a 3D Gaussian Splatting .ply (Inria / SuperSplat / gsplat format)",
    )
    ap.add_argument(
        "--splat",
        type=Path,
        default=None,
        help="Optional path to write a compact 32-byte WebGL .splat file",
    )
    ap.add_argument(
        "--splat-subdivide",
        type=int,
        default=3,
        help="Mesh triangle subdivision factor for analytic Gaussian Splat export (default: 3 -> 9x surfels)",
    )
    return ap


def _maybe_export_splats(
    args: argparse.Namespace,
    xyz: np.ndarray,
    rgb: np.ndarray,
    faces: np.ndarray | None,
    *,
    bgr_b: np.ndarray | None = None,
    calib=None,
) -> None:
    if (args.splat_ply is None and args.splat is None) or len(xyz) == 0:
        return
    f_arr = faces if (faces is not None and len(faces) > 0) else np.zeros((0, 3), dtype=np.int32)
    splats = mesh_to_gaussian_splats(
        xyz,
        f_arr,
        rgb,
        subdivide=max(1, int(args.splat_subdivide)),
        bgr_b=bgr_b,
        calib=calib,
    )
    if args.splat_ply is not None:
        write_gaussian_splat_ply(args.splat_ply, splats)
        print(f"Saved {len(splats.xyz)} 3D Gaussian Splats to {args.splat_ply}")
    if args.splat is not None:
        write_antimatter15_splat(args.splat, splats)
        print(f"Saved {len(splats.xyz)} WebGL Gaussian Splats to {args.splat}")


def _save_ply_and_report(
    output: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    faces: np.ndarray | None,
    *,
    ascii_fmt: bool,
) -> int:
    if len(xyz) == 0:
        print(
            "Warning: 0 3D points passed filtering. Place a target 180..280 mm from the scanner "
            "window, or lower --min-component (e.g. --min-component 50) for narrow parts.",
            file=sys.stderr,
        )
        return 2

    faces_out = faces if (faces is not None and len(faces) > 0) else None
    write_ply(output, xyz, rgb, faces_out, ascii_fmt=ascii_fmt)
    print(
        f"Saved {len(xyz)} vertices"
        + (f" and {len(faces_out)} faces" if faces_out is not None else "")
        + f" to {output} "
        f"(X=[{xyz[:,0].min():.1f}, {xyz[:,0].max():.1f}], "
        f"Y=[{xyz[:,1].min():.1f}, {xyz[:,1].max():.1f}], "
        f"Z=[{xyz[:,2].min():.1f}, {xyz[:,2].max():.1f}] mm)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    search_dirs = [args.calib_dir] if args.calib_dir is not None else []
    input_a_paths = _parse_path_list(args.input_cam_a)
    input_b_paths = _parse_path_list(args.input_cam_b)

    if input_a_paths:
        if args.calib is not None:
            calib_path = args.calib
            sn = args.sn or calib_path.stem.replace("calib_", "")
        elif args.sn:
            sn = args.sn
            calib_path = ensure_calibration_file(sn, search_dirs)
        else:
            raise RuntimeError("Offline mode (--input-cam-a) requires --calib or --sn")

        model_name, flip_a, flip_b = classify_device_from_serial(sn)
        print(f"Scanner:     {model_name} (SN: {sn}) [offline decode]")
        print(f"Calibration: {calib_path}")

        decoder = SealOneShotDecoder(calib_path)
        if args.hdr or len(input_a_paths) > 1:
            min_comp = args.min_component if args.min_component is not None else 20
            frames_a = [
                _load_gray_a(p, decoder.width, decoder.height, flip_a) for p in input_a_paths
            ]
            frames_b = [_load_color_b(p, flip_b) for p in input_b_paths] if input_b_paths else None
            t0 = time.monotonic()
            res = fuse_hdr_frames(
                decoder,
                frames_a,
                frames_b,
                sat_thresh=args.sat_thresh,
                min_comp_size=min_comp,
                z_min=args.z_min,
                z_max=args.z_max,
                build_mesh=(not args.no_mesh),
                filter_outliers=(True if args.clean is None else bool(args.clean)),
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            st = res["stats"]
            print(
                f"HDR Fused {st['stops']} stops ({dt_ms:.1f} ms): "
                f"sat_rejected={st['saturated_rejected_total']} "
                f"winners={st['winning_vertices_per_stop']} "
                f"-> vertices={st['vertices']} faces={st['faces']}"
            )
            if args.save_images is not None and res["hdr_cam_b"] is not None:
                cv2.imwrite(f"{args.save_images}_hdr_camB.jpg", res["hdr_cam_b"])
            _maybe_export_splats(
                args,
                res["xyz"],
                res["rgb"],
                res["faces"],
                bgr_b=res["hdr_cam_b"],
                calib=decoder.calib,
            )
            return _save_ply_and_report(
                args.output, res["xyz"], res["rgb"], res["faces"], ascii_fmt=args.ascii
            )

        min_comp = args.min_component if args.min_component is not None else 300
        gray_a = _load_gray_a(input_a_paths[0], decoder.width, decoder.height, flip_a)
        frame_b = _load_color_b(input_b_paths[0], flip_b) if input_b_paths else None

        use_clean = bool(args.clean) if args.clean is not None else False
        t0 = time.monotonic()
        res = decoder.decode(
            gray_a,
            frame_b,
            z_min=args.z_min,
            z_max=args.z_max,
            min_comp_size=min_comp,
            build_mesh=(not args.no_mesh),
            reject_saturated=(args.reject_saturated or use_clean),
            sat_thresh=args.sat_thresh,
            filter_outliers=use_clean,
        )
        dt_ms = (time.monotonic() - t0) * 1000.0
        st = res["stats"]
        print(
            f"Decoded ({dt_ms:.1f} ms): dots={st['dots']} chains={st['chains']} "
            f"largest_comp={st['largest_comp']} -> vertices={st['vertices']} faces={st['faces']}"
        )
        _maybe_export_splats(
            args,
            res["xyz"],
            res["rgb"],
            res["faces"],
            bgr_b=frame_b,
            calib=decoder.calib,
        )
        return _save_ply_and_report(
            args.output, res["xyz"], res["rgb"], res["faces"], ascii_fmt=args.ascii
        )

    cam_a, cam_b = find_scanner_v4l2_devices()
    sn = read_factory_serial(cam_a)
    model_name, flip_a, flip_b = classify_device_from_serial(sn)
    calib_path = (
        args.calib if args.calib is not None else ensure_calibration_file(sn, search_dirs)
    )

    print(f"Scanner:     {model_name} (SN: {sn})")
    print(f"Devices:     Camera A = {cam_a}, Camera B = {cam_b or 'none'}")
    print(f"Calibration: {calib_path}")
    if args.info:
        return 0

    decoder = SealOneShotDecoder(calib_path)

    if args.track_shift is not None:
        min_comp = args.min_component if args.min_component is not None else 50
        roi_rc = _parse_roi_rc(args.track_roi)
        mode_str = "1024x576 @ 30.25 Hz" if args.fast_30hz else "1280x720 @ 10 Hz"
        print(
            f"Tracking:    {args.track_shift} frames ({mode_str}, ref={args.track_ref_frames}, "
            f"sat_thresh={args.sat_thresh})"
        )
        summary = track_patch_shift(
            decoder,
            num_frames=args.track_shift,
            fast_30hz=args.fast_30hz,
            brightness=args.brightness,
            exposure=args.exposure,
            gain=args.gain,
            cam_a=cam_a,
            flip_a=flip_a,
            ref_frames=args.track_ref_frames,
            z_min=args.z_min,
            z_max=args.z_max,
            min_comp_size=min_comp,
            reject_saturated=True,
            sat_thresh=args.sat_thresh,
            roi_rc=roi_rc,
        )
        if args.track_csv is not None:
            write_shift_csv(args.track_csv, summary)
            print(f"Saved CSV:   {args.track_csv} ({len(summary.samples)} samples)")
        sx, sy, sz = summary.std_um
        vx, vy, vz = summary.drift_rate_um_per_s
        nx, ny, nz = summary.net_drift_um
        print(
            f"Shift Stats: fps={summary.fps_measured:.2f} Hz | duration={summary.duration_s:.2f} s | "
            f"matched_nodes={summary.mean_matched_nodes:.0f}\n"
            f"  Jitter std:    (dX={sx:.2f}, dY={sy:.2f}, dZ={sz:.2f}) um | "
            f"max_excursion={summary.max_excursion_um:.2f} um\n"
            f"  Linear drift:  ({vx:+.2f}, {vy:+.2f}, {vz:+.2f}) um/s "
            f"[net ({nx:+.2f}, {ny:+.2f}, {nz:+.2f}) um]"
        )
        return 0 if summary.mean_matched_nodes > 0 else 2

    if args.hdr:
        bracket = parse_hdr_bracket(args.hdr_stops)
        min_comp = args.min_component if args.min_component is not None else 20
        res = capture_hdr(
            decoder,
            cam_a=cam_a,
            cam_b=cam_b,
            flip_a=flip_a,
            flip_b=flip_b,
            bracket=bracket,
            fast_30hz=args.fast_30hz,
            sat_thresh=args.sat_thresh,
            min_comp_size=min_comp,
            z_min=args.z_min,
            z_max=args.z_max,
            build_mesh=(not args.no_mesh),
            filter_outliers=(True if args.clean is None else bool(args.clean)),
        )
        st = res["stats"]
        print(
            f"HDR Sweep ({res['capture_elapsed_s']*1000.0:.1f} ms across {st['stops']} stops): "
            f"sat_rejected={st['saturated_rejected_total']} "
            f"winners={st['winning_vertices_per_stop']} "
            f"-> vertices={st['vertices']} faces={st['faces']}"
        )
        if args.save_images is not None:
            for idx, fa in enumerate(res["frames_a"]):
                cv2.imwrite(f"{args.save_images}_stop{idx}_camA.jpg", fa)
            if res["hdr_cam_b"] is not None:
                cv2.imwrite(f"{args.save_images}_hdr_camB.jpg", res["hdr_cam_b"])
        _maybe_export_splats(
            args,
            res["xyz"],
            res["rgb"],
            res["faces"],
            bgr_b=res["hdr_cam_b"],
            calib=decoder.calib,
        )
        return _save_ply_and_report(
            args.output, res["xyz"], res["rgb"], res["faces"], ascii_fmt=args.ascii
        )

    min_comp = args.min_component if args.min_component is not None else 300
    exp_a, gain_a, exp_b, gain_b = KYT_EXPOSURE_TABLE[args.brightness]
    if args.exposure is not None:
        exp_a = args.exposure
    if args.gain is not None:
        gain_a = args.gain

    req_w = FAST_30HZ_WIDTH if args.fast_30hz else decoder.width
    req_h = FAST_30HZ_HEIGHT if args.fast_30hz else decoder.height
    req_fps = 30 if args.fast_30hz else 10

    cap_a = cv2.VideoCapture(cam_a, cv2.CAP_V4L2)
    if not cap_a.isOpened():
        raise RuntimeError(f"Failed to open {cam_a}")
    cap_a.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap_a.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
    cap_a.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
    cap_a.set(cv2.CAP_PROP_FPS, req_fps)

    cap_b = None
    if cam_b is not None:
        cap_b = cv2.VideoCapture(cam_b, cv2.CAP_V4L2)
        if cap_b.isOpened():
            cap_b.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap_b.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap_b.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap_b.set(cv2.CAP_PROP_FPS, req_fps)
        else:
            cap_b = None

    try:
        configure_v4l2_exposure(cam_a, exp_a, gain_a)
        if cam_b is not None and cap_b is not None:
            configure_v4l2_exposure(cam_b, exp_b, gain_b)
        print(
            f"Exposure:    Brightness {args.brightness} -> CamA exp={exp_a} ({exp_a*0.1:.1f} ms), "
            f"gain={gain_a} [{req_w}x{req_h}]"
        )

        for _ in range(6):
            cap_a.grab()
            if cap_b is not None:
                cap_b.grab()
            cap_a.retrieve()
            if cap_b is not None:
                cap_b.retrieve()

        all_xyz: list[np.ndarray] = []
        all_rgb: list[np.ndarray] = []
        all_faces: list[np.ndarray] = []
        vert_offset = 0

        for fi in range(args.frames):
            t0 = time.monotonic()
            cap_a.grab()
            if cap_b is not None:
                cap_b.grab()
            ok_a, frame_a = cap_a.retrieve()
            ok_b, frame_b = cap_b.retrieve() if cap_b is not None else (False, None)
            if not ok_a or frame_a is None:
                raise RuntimeError("Failed to capture frame from Camera A")
            if flip_a:
                frame_a = cv2.flip(frame_a, -1)
            if ok_b and frame_b is not None and flip_b:
                frame_b = cv2.flip(frame_b, -1)

            if args.save_images is not None and fi == 0:
                cv2.imwrite(f"{args.save_images}_camA.jpg", frame_a)
                if ok_b and frame_b is not None:
                    cv2.imwrite(f"{args.save_images}_camB.jpg", frame_b)

            use_clean = bool(args.clean) if args.clean is not None else False
            gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
            res = decoder.decode(
                gray_a,
                frame_b if ok_b else None,
                z_min=args.z_min,
                z_max=args.z_max,
                min_comp_size=min_comp,
                build_mesh=(not args.no_mesh),
                reject_saturated=(args.reject_saturated or use_clean),
                sat_thresh=args.sat_thresh,
                filter_outliers=use_clean,
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            st = res["stats"]
            xyz = res["xyz"]
            print(
                f"Frame {fi+1}/{args.frames} ({dt_ms:.1f} ms): "
                f"dots={st['dots']} chains={st['chains']} largest_comp={st['largest_comp']} "
                f"-> vertices={st['vertices']} faces={st['faces']}"
            )
            if len(xyz) > 0:
                all_xyz.append(xyz)
                all_rgb.append(res["rgb"])
                if len(res["faces"]) > 0:
                    all_faces.append(res["faces"] + vert_offset)
                vert_offset += len(xyz)
    finally:
        cap_a.release()
        if cap_b is not None:
            cap_b.release()

    if not all_xyz:
        return _save_ply_and_report(
            args.output,
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            None,
            ascii_fmt=args.ascii,
        )

    xyz_cat = np.concatenate(all_xyz, axis=0)
    rgb_cat = np.concatenate(all_rgb, axis=0)
    faces_cat = np.concatenate(all_faces, axis=0) if all_faces else None
    _maybe_export_splats(
        args,
        xyz_cat,
        rgb_cat,
        faces_cat,
        bgr_b=(frame_b if (args.frames == 1 and ok_b) else None),
        calib=decoder.calib,
    )
    return _save_ply_and_report(args.output, xyz_cat, rgb_cat, faces_cat, ascii_fmt=args.ascii)
