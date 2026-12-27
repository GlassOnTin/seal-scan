# seal-scan

Linux V4L2 command-line capture tool, C++ structured-light decoder, multi-exposure HDR fusion, Camera B subpixel metrology library, and 3D Gaussian Splat exporter for the 3DMakerpro Seal and Seal Lite 3D scanners (`0c45:636a` + `0c45:636b`).

## Hardware and cabling

The scanner uses a split Y-cable from its single USB-C port:

1. USB-C power tail: power-only, requires a 20 V USB-PD supply (`20 V 2 A` rating on the housing). Without 20 V PD power, the internal USB 2.0 hub (`1a40:0101`) and cameras do not enumerate.
2. USB-A data tail: USB 2.0 High-Speed (480 Mbit/s) to the Linux host.

Opening and streaming MJPG (`1280×720` at `10 Hz`, or `1024×576` at `30.25 Hz`) on Camera A (`0c45:636a`) turns on the blue structured-light projector in hardware; closing the stream turns it off. The fixed-focus optics are sharp between `180 mm` and `280 mm`, with Camera A and Camera B optical axes crossing near `211 mm`.

The scanner drops off USB after `3,000.5 s` (`50.0 min`) of idle power-on time. Unplugging and reconnecting the USB-C plug wakes it back up.

## Build and install

Requires `g++` (C++17), Python 3.10+, `numpy`, `opencv-python`, and `scipy` (`pytest` for the test suite).

```bash
make          # builds seal_scan/libseal_oneshot.so
make test     # runs the 20-test pytest suite
```

Run `./bin/seal-scan` directly from the checkout, or install the console script into an environment:

```bash
pip install -e .
```

If your user account lacks access to `/dev/video*`, copy `udev/99-3dmakerpro-seal.rules` to `/etc/udev/rules.d/` and reload `udevadm`.

## Usage

On first run against a connected scanner, `seal-scan` finds the `0c45:636a` and `0c45:636b` capture nodes via `/sys/class/video4linux`, reads the 10-byte factory serial number from Camera A SPI flash (`0x1F100`) over Sonix UVC Extension Unit 3, downloads `calib_<SN>.txt` into `~/.cache/seal-scan/`, sets manual V4L2 exposure and gain, and writes a `.ply` mesh (millimetres, binary little-endian by default).

```bash
# Probe connected scanner, read SPI flash serial, and ensure calibration is cached
./bin/seal-scan --info

# Single-shot capture at ~210 mm working distance (Brightness 6: 15.6 ms, gain 60)
./bin/seal-scan --clean -o scan.ply

# Single-stream 4-stop HDR capture (<1.0 s at 1280x720, ~0.33 s with --fast-30hz)
# Rejects saturated 3x3 Camera A peaks (DN >= 240), resolves cross-stop Z consensus, and prunes ghost filaments
./bin/seal-scan --hdr --save-images capture -o scan_hdr.ply

# Export analytic 3D Gaussian Splats (.ply for SuperSplat/gsplat, .splat for WebGL viewers)
./bin/seal-scan --hdr --splat-ply scan_3dgs.ply --splat scan_web.splat --splat-subdivide 4 -o scan_hdr.ply

# Custom HDR stops (presets b1..b9 or explicit exp:gain / expA:gainA:expB:gainB)
./bin/seal-scan --hdr --hdr-stops 25:10,78:30,156:60,312:90 -o custom_hdr.ply

# 30.25 Hz 1024x576 fast mode capture and matched-(row, col) micron displacement tracking
./bin/seal-scan --fast-30hz --clean -o fast.ply
./bin/seal-scan --fast-30hz --track-shift 60 --track-csv shift.csv

# Offline single-frame or multi-exposure HDR decode from saved images
./bin/seal-scan --input-cam-a tests/fixtures/cell210_b6_camA.jpg \
                --calib tests/fixtures/calib_JMS1001508.txt \
                --clean -o offline.ply
./bin/seal-scan --hdr --input-cam-a stop0_camA.jpg,stop1_camA.jpg,stop2_camA.jpg \
                --input-cam-b stop0_camB.jpg,stop1_camB.jpg \
                --sn JMS1001508 -o offline_hdr.ply
```

## False-point filtering and 3D Gaussian Splatting (`seal_scan.filtering`, `seal_scan.splat`)

Single-frame 3-bit M-array structured light produces false depth patches when `1..3` column filaments lack overlapping horizontal codewords, when dark MJPG block noise (`1..3 DN`) bridges onto valid chains, or when silhouette step-edges leave unreferenced `0`-face veil vertices.

- `filter_grid_outliers` (`--clean` in single-shot mode, active by default in `--hdr`, disabled with `--no-clean`) enforces radiometric/prominence floors, curvature-aware 2nd-difference spike rejection, `>= 4`-column M-array codeword agreement (`>= 76%` bit match), optional Camera B FOV overlap checks, `0`-face veil pruning, and 3D `cKDTree` Statistical Outlier Removal.
- `carve_multiview_free_space` and `filter_point_cloud_3d` remove multipath reflection sheets and 3D scatter across registered multi-view point clouds.
- `mesh_to_gaussian_splats`, `point_cloud_to_gaussian_splats`, and `multiview_surface_to_gaussian_splats` build surface-aligned pancake 3D Gaussians with `K²` triangle subdivision and bicubic Camera B texture sampling, writing standard 3DGS `.ply` or compact `32 B/splat` WebGL `.splat` files.
- `export_gsplat_dataset` exports posed projector-off Camera B views and metric 3D seed points into Nerfstudio `transforms.json` + `points3D.ply` and COLMAP text format for GPU optimization in `gsplat` or 2DGS.

## Hybrid 3D-plane and Camera B subpixel metrology (`seal_scan.metrology`)

Structured-light columns have roughly `0.6–1.3 mm` lateral spacing at `Z ≈ 210 mm`, which under-reads outer planar edges while interior 3D points fit planes to `~100 µm` RMS. `seal_scan.metrology` combines 3D RANSAC planes from Camera A with subpixel radial/normal edge profiles and hole ellipses in Camera B:

- `fit_plane_ransac`: 3D RANSAC + 2-stage SVD plane fit (`PlaneModel` with `to_uvh` / `from_uvh` tangent-plane basis and `normal[2] < 0`).
- `cam_a_to_cam_b`, `cam_b_to_cam_a`, `ray_plane_intersect_cam_b`: rigid stereo transforms and Camera B pixel back-projection (raw distorted or undistorted) onto an arbitrary height-offset 3D plane.
- `measure_planar_circle`, `measure_planar_annulus`, `measure_planar_rectangle`: bicubic Camera B edge profiling and Huber circle / RANSAC line intersection on tilted 3D planes.
- `detect_hole_ellipses_cam_b`, `detect_subpixel_holes_cam_b`, `register_g54_from_fixture_holes`: 6-DOF `G54` CNC work-coordinate registration (`det(R) == +1`) from 3+ fixture holes on an oblique bed plane.

## Multi-view gantry Camera B ZNCC reconstruction (`seal_scan.multiview`)

When the scanner is mounted on a CNC spindle tilt wedge (such as a `22.5°` bracket for bed reach and specular glare rejection), tall features (`> 35 mm` above the bed, `Z_cam_a < 125 mm`) can clip at the structured-light disparity boundary or drop out on specular metal, while step edges bias overlap plane fits:

- `calibrate_bed_tilt_from_pure_tiles`, `build_tilted_scanner_basis`: fits the reference bed normal (`52.6 µm` RANSAC RMS across 5 mirror-bed tiles at `22.53°` tilt) on unoccluded bed tiles and builds a right-handed `SO(3)` Camera-A-to-CNC basis.
- `calibrate_xy_lever_arm`: calibrates the oblique optical lever-arm shift between nominal CAD geometry and actual tilted Camera A bed intersection from a single spindle touch-off.
- `project_world_to_cam_b`, `reconstruct_multiview_zncc_surface`: local-variance-gated multi-view Camera B ZNCC plane sweep with parabolic sub-step height refinement (`0.81 px` / `47 µm` 5-view lateral reprojection RMS and `~0.15–0.22 mm` axial `Z` RMS at `B/Z ≈ 0.14`), regularized onto a smooth heightfield `h_smooth` with `> 242 DN` glint down-weighting.
- `seal_scan/hdr.py` falls back to sequential Camera A then Camera B V4L2 sweeps when a shared USB 2.0 hub lacks periodic isochronous bandwidth for simultaneous dual-stream capture.

## Measured performance (`JMS1001508`)

- Synthetic plane parity against reference decoder across `10,735` vertices: `0.811 µm` median (`1.320 µm` mean) 3D difference.
- Bare `21700` Li-Ion cell (`Ø 21.20–21.25 mm` wrapped) at `Z ≈ 212 mm`:
  - `1280×720` Brightness 6 (`2,204` raw vertices): 5-DOF cylinder fit measures `Ø 21.22 mm` (`0.157 mm` inlier radial RMS), within `6.64 µm` median 3D difference of reference output.
  - `1024×576` `0.80×` ISP fast mode: matches `1280×720` within `< 80 µm` median 3D difference across `> 1,900` matched `(row, col)` vertices.
  - 4-stop HDR (`b2, b4, b6, b8`) with false-point filtering: eliminates `121/121` gross ghost points (`> 5 mm`, up to `116.3 mm` raw) and `94/94` `0`-face veil vertices, reducing full-cloud radial RMS from `18.844 mm` to `0.276 mm` across `2,279` vertices (`3,963` faces).
  - Analytic 3D Gaussian Splatting (`subdivide=4` on 4-stop HDR): builds `63,408` surface splats in `40.6 ms` on CPU, rendering back into `640×360` Camera B at `29.92 dB` PSNR (`5.15 DN` MAE, `1.000` median interior alpha) against the fused HDR Camera B photograph.
- Single-stream 4-stop HDR live sweep (`2.5 ms / gain 10` up to `31.2 ms / gain 90`) on mixed silver LiPo foil and matte black `YG-06` FR-4 PCB: `988.5 ms` at `1280×720` and `328.8 ms` at `1024×576` without closing V4L2.
- Hybrid 3D-plane + Camera B subpixel metrology:
  - `15.000 mm` wide `YG-06` black FR-4 PCB tilted `24°–34°` in 3D (`110 µm` 3D plane RMS): measures `14.992–15.036 mm` width (`20–35 µm` edge straightness RMS, `90.0° ± 0.3°` corners).
  - `61711-EU` thin-section bearing (`55.000 mm ID × 68.000 mm OD × 7.000 mm`) on `2.540 mm` pitch FR-4 Veroboard: `55.125 mm ID` and `68.016 mm OD` after Veroboard pitch scale check; `213`-hole `G54` registration gives `20.0 µm` 3D RMS residual.
- Stationary `30.25 Hz` (`1024×576`) matched-`(row, col)` patch-shift tracking (`60` frames, `839` matched nodes at `Z ≈ 210 mm`): `(dX = 0.63, dY = 0.37, dZ = 4.68) µm` temporal jitter std.

## Limitations

- Single-view capture, single-stream HDR bracket, gantry multi-view ZNCC, and quasi-static matched-`(row, col)` micron shift tracking only. Handheld freehand SLAM / TSDF fusion is not implemented.
- Matched-`(row, col)` shift tracking requires the surface to remain within the same structured-light stripe correspondences (sub-millimetre slip, deflection, or thermal drift). Multi-millimetre motion requires point-cloud registration.
- Verified physically on `JMS1001508` (Seal Lite, monochrome Camera B). Native Gaussian Splats from Seal Lite units carry grayscale colors (`R=G=B`) unless paired with an external RGB camera. Image-flip and RGB rules for `JMS2xxxxxx` (Seal) and `JMM4xxxxxx` (Moose Lite) have not been tested on physical units.
- Sonix XU Selector 3 flash access in `seal_scan/hardware.py` is read-only (`0x80` bit set). Do not send flash write commands (`bit 7 = 0`).

## Repository layout

- `csrc/seal_oneshot.cpp`: C++17 Steger Gaussian ridge extractor, Koenderink Hessian Shape Index bit classifier, 2-stage dynamic-programming column decoder, and grid mesh triangulator.
- `seal_scan/hardware.py`: sysfs V4L2 lookup, read-only Sonix XU Unit 3 SPI flash serial reader, and `VIDIOC_S_CTRL` exposure control.
- `seal_scan/calibration.py`: `calib_<SN>.txt` parser, `sw.3dyunzhan.com` calibration download handshake, and OpenCV-2.4-style `fc = min(f1, f2)` stereo rectification.
- `seal_scan/decoder.py`: `ctypes` wrapper around `libseal_oneshot.so` (`1280×720` 10 Hz and `1024×576` 30.25 Hz single-step remap), `3×3` Camera A peak saturation filtering, per-vertex M-array bit-match / ridge prominence extraction, and Camera B vertex color projection.
- `seal_scan/filtering.py`: structured-light `(row, col)` radiometric, 2nd-difference spike, 4-column codeword/triplet component support, Camera B FOV overlap veto, 0-face silhouette veil pruning, 3D `cKDTree` Statistical Outlier Removal, and multi-view free-space ray carving.
- `seal_scan/hdr.py`: single-stream pipelined V4L2 multi-exposure HDR sweep, Camera B exposure fusion, cross-stop depth consensus, and unsaturated highest-SNR `(row, col)` grid fusion.
- `seal_scan/splat.py`: analytic triangle-subdivision and PCA surface 3D Gaussian Splatting (`.ply` and 32-byte WebGL `.splat`), multiview ZNCC heightfield splat export, software EWA pinhole verifier, and `gsplat` / Nerfstudio / COLMAP multi-view dataset export.
- `seal_scan/metrology.py`: 3D RANSAC plane fitting, Camera A/B transforms, Camera B ray-plane intersection, subpixel circle/annulus/rectangle measurement on tilted planes, and 3+-hole CNC `G54` fixture pose registration.
- `seal_scan/multiview.py`: pure-bed tilted gantry mount calibration, spindle lever-arm calibration, and multi-view Camera B ZNCC heightfield + glint-free orthophoto reconstruction.
- `seal_scan/tracker.py`: `30.25 Hz` `1024×576` fast-mode streaming and matched-`(row, col)` micron displacement/drift tracker.
- `seal_scan/ply.py`: binary and ASCII `.ply` reader and writer.
- `PROTOCOL.md`: USB descriptors, Sonix XU selectors, SPI flash layout, exposure presets, calibration format, and single-shot reconstruction reference with `[verified]` and `[unverified]` markers.
- `udev/99-3dmakerpro-seal.rules`: optional `uaccess` rule for unprivileged V4L2 access.

## Provenance

Independent interoperability tooling developed by probing physical hardware (`JMS1001508`) over Linux V4L2/UVC and inspecting the vendor software for calibration handshake and stereo rectification compatibility. This is not a clean-room implementation and is not affiliated with or endorsed by 3DMakerpro or JimuMeta.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
