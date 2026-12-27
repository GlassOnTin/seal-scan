# 3DMakerpro Seal and Seal Lite: USB Protocol and 3D Reconstruction Reference

Documented by probing physical hardware (`JMS1001508`, Seal Lite) over Linux V4L2/UVC and inspecting the vendor desktop and mobile software for calibration handshake and stereo rectification compatibility. This is an independent interoperability specification, not a clean-room derivation. Each item is marked `[verified]` where tested on hardware or against reference outputs, and `[unverified]` otherwise.

## 1. Hardware Architecture and Y-Cable Power `[verified]`

The scanner's single USB-C port connects through a split Y-cable:

1. USB-C power tail: power-only, negotiates 20 V USB-PD (rated `20 V 2 A` on the housing). Without 20 V PD power, the internal USB hub and cameras do not power up or enumerate.
2. USB-A data tail: USB 2.0 High-Speed (480 Mbit/s). There are no SuperSpeed pairs, HID interfaces, CDC-ACM serial ports, or custom vendor bulk endpoints.

Internal USB topology (`lsusb -t`):

- `1a40:0101`: Terminus Technology 4-Port USB 2.0 High-Speed Hub
  - Port 1, `0c45:636a` (`KYT Camera A`, `bcdDevice = 90.31`): structured-light depth camera, Sonix `SN9C2855` USB 2.0 UVC 1.00 ISP. Streams `1280×720` MJPG (10/30/60 fps), `1024×576` MJPG (30.25 fps), or `640×480` YUYV.
  - Port 2, `0c45:636b` (`KYT Camera B`, `bcdDevice = 90.32`): auxiliary texture and metrology camera, Sonix `SN9C2855` USB 2.0 UVC 1.00 ISP. Streams the same formats as Camera A.

Projector gating `[verified]`:

- Starting the V4L2 video stream (`VIDIOC_STREAMON`) on Camera A (`0c45:636a`) enables the blue structured-light projector in hardware.
- Stopping or closing Camera A (`VIDIOC_STREAMOFF` / `close`) turns the blue projector off immediately.
- No UVC Extension Unit (XU) command or register write is required to toggle the projector. Sweeping Camera B after closing Camera A captures projector-off ambient imagery.

Camera B sensor type:

- `[verified]` On `JMS1001508` (Seal Lite, serial prefix `JMS1`), Camera B (`0c45:636b`) produces monochrome frames across Brightness levels 1..9 (mean R/B difference `< 0.5` DN; max JPEG block difference `<= 20` DN).
- `[unverified]` Color Bayer output and white texture LED strobing on `JMS2xxxxxx` (Seal) hardware, which has not been tested on physical hardware here.

## 2. Sonix UVC Extension Unit 3 and SPI Flash Map `[verified]`

Both `0c45:636a` and `0c45:636b` expose a Sonix UVC Extension Unit:

- Unit ID: `3`
- GUID: `{28f03370-6311-4a2e-ba2c-6890eb334016}`
- Descriptor `bmControls`: `0x1f` (Selectors `1..5` enabled; Selector `6` disabled)
- Linux ioctl: `UVCIOC_CTRL_QUERY` (`0xC0107521`) with `struct uvc_xu_control_query { uint8_t unit; uint8_t selector; uint8_t query; uint16_t size; uint8_t *data; }` (`UVC_SET_CUR = 0x01`, `UVC_GET_CUR = 0x81`).

| Selector | Size | Function | Payload Format |
|---:|---:|---|---|
| `1` | 4 B | ASIC Register R/W | Read: `SET_CUR [addr_lo, addr_hi, 0x00, 0xFF]`, then `GET_CUR` -> value in `buf[2]`.<br>Write: `SET_CUR [addr_lo, addr_hi, val, 0x00]`. |
| `2` | 8 B | Sensor I2C R/W | Internal sensor register access via SN9C2855 I2C master. |
| `3` | 11 B | 18-bit SPI Flash R/W | Read (`1..8` B): `SET_CUR [addr & 0xFF, (addr >> 8) & 0xFF, 0x80 \| (((addr >> 16) & 3) << 4) \| len, 0..0]`, then `GET_CUR` -> `buf[3 .. 3+len-1]`.<br>Write: bit 7 of `buf[2]` cleared (`0x00`), `[unverified]` on hardware by design; keep bit 7 set (`0x80`). |
| `4` | 11 B | Extended I2C Burst | Multi-byte I2C transfer. |
| `5` | 11 B | XU Status / Flash Ready | Busy/status poll during flash operations. |

### 256 KB (`0x00000..0x3FFFF`) SPI Flash Layout `[verified]`

Read-only dump of the `0x40000`-byte address space on both cameras:

- `0x00000..0x1AFFF`: Sonix `SN9C2855` firmware and UVC descriptors (`"CXSX-000"` at `0x02000`; `"SN9C285\0"` and `"2855\0\0\x0c\x45"` at `0x17000`).
- `0x1B000..0x3FFFF`: erased (`0xFF`), except on Camera A (`0c45:636a`) at `0x1F100..0x1F109`, which stores the 10-byte ASCII factory serial number (e.g. `JMS1001508`). Camera B (`0c45:636b`) leaves `0x1F100..0x1F109` as `0xFF`.
- Optical calibration parameters are not stored on the device.

## 3. Model Dispatch, Image Orientation, and Exposure Table

### Serial Prefix Dispatch

| Serial Prefix | Device Type | Model | Camera A 180° Flip | Camera B 180° Flip | Status |
|---|---:|---|---|---|---|
| `JMS1` + 6 digits | `10` | Seal Lite | No | No | `[verified]` on `JMS1001508` |
| `JMS2` + 6 digits | `9` | Seal | Yes (`cv::flip(-1)`) | No | `[unverified]` on hardware |
| `JMM4` + 6 digits | `14` | Moose Lite | Yes (`cv::flip(-1)`) | Yes (`cv::flip(-1)`) | `[unverified]` on hardware |

### KYT (`0c45:636a / 0c45:636b`) V4L2 Exposure and Gain Table `[verified]`

Log2-second exposures (`-8`..`-5`) map to V4L2 `auto_exposure = 1` (Manual Mode) and `exposure_time_absolute` in `100 µs` units (`39` = 3.9 ms, `78` = 7.8 ms, `156` = 15.6 ms, `312` = 31.2 ms), with `gain` in `0..100`:

| Brightness Level | Camera A `exposure_time_absolute` | Camera A `gain` | Camera B `exposure_time_absolute` | Camera B `gain` |
|---:|---:|---:|---:|---:|
| `1` | `78` (7.8 ms) | `20` | `39` (3.9 ms) | `0` |
| `2` | `78` (7.8 ms) | `30` | `39` (3.9 ms) | `10` |
| `3` | `156` (15.6 ms) | `20` | `39` (3.9 ms) | `20` |
| `4` | `156` (15.6 ms) | `30` | `39` (3.9 ms) | `40` |
| `5` | `156` (15.6 ms) | `40` | `78` (7.8 ms) | `10` |
| `6` (default) | `156` (15.6 ms) | `60` | `156` (15.6 ms) | `0` |
| `7` | `156` (15.6 ms) | `80` | `156` (15.6 ms) | `10` |
| `8` | `312` (31.2 ms) | `80` | `156` (15.6 ms) | `30` |
| `9` | `312` (31.2 ms) | `90` | `312` (31.2 ms) | `40` |

Linux V4L2 power-on defaults (`exposure_time_absolute = 78, gain = 0`) underexpose the blue projector pattern; setting Brightness `6` (`156, 60`) is needed for normal matte targets at `180..280 mm`. Dual-camera frames are paired when `|t_B - t_A| < 61 ms`.

## 4. Cloud Calibration Handshake and `calib_<SN>.txt` Format `[verified]`

### HTTP Calibration Download

- Salt: `SALT = "kPpdCtfbdhVaoZpbAwNPQFapfprpUOZOia9eBlwo6Gk="`
- Signature: `sign(s) = md5_hex(md5_hex(s + SALT))` (lowercase 32-char ASCII hex at both stages).
- Step 1: `POST https://sw.3dyunzhan.com/v2/swift/calibration/find`
  - Headers: `Content-Type: application/json`, `sn: <SN>`, `sign: sign(<SN>)`
  - Body: `{"sn": "<SN>"}`
  - Response JSON: `data.uploadUrl` (`https://s3.jimumeta.com/swift/<uuid>.txt`).
- Step 2: `GET <uploadUrl>` with headers `sn: 1`, `sign: sign("1")` returns plaintext ASCII `calib_<SN>.txt` (~7.7 KB).

### `calib_<SN>.txt` Structure

1. Line 1: `width height` (`1280 720`)
2. Line 2: `pitch_x pitch_y` (`9.100000 4.400000` projector pattern grid pitch in projector pixels)
3. Line 3: `num_rows num_cols` (`162 140` active structured-light grid dimensions)
4. Line 4: `row_phase_offset col_code_offset` (`5 -53`)
5. Line 5 (Camera A / Depth reference, 15 floats): `fx fy cx cy k1 k2 p1 p2 k3 rx ry rz tx ty tz` (`R = I, t = (0, 0, 0)` mm)
6. Line 6 (Camera B / Aux Texture, 15 floats): `fx fy cx cy k1 k2 p1 p2 k3 rx ry rz tx ty tz` (`t = (-39.209, -0.136, 12.272)` mm, `ry = +0.183924` rad on `JMS1001508`; optical axes cross near `Z ≈ 211 mm`; transforms Camera A 3D points into Camera B via `P_B = R_b * P_A + t_b`)
7. Line 7 (Structured-Light Projector, 15 floats): `fx fy cx cy k1 k2 p1 p2 k3 rx ry rz tx ty tz` (`t = (+28.387, 0.071, 0.015)` mm, `ry = -0.142329` rad; transforms Camera A 3D points into Projector via `P_prj = R_prj * P_A + t_prj`)
8. Line 8: `N_lines` (`154`), followed by `154` lines of `line_id slope intercept` (`line_id = 2..155`), defining horizontal epipolar scanlines `y_rect = round(x_rect * slope + intercept)` in stereo-rectified Camera A space.
9. Line 163: `N_seq` (`246`), followed by `246` lines of 6 integers in `{1, 2, 3, 4}`. Each value converts to binary via `(val - 1) & 1`, forming a `6 × 246` matrix sliced horizontally at `[-col_code_offset : -col_code_offset + num_cols]` (`[53 : 193]`) to yield the `6 × 140` binary spatial code matrix `code_mat[phase, col]`.

## 5. Single-Shot 3D Reconstruction `[verified]`

The scanner projects a static 2D spatial M-array pattern of 140 vertical stripes modulated across 162 rows with a period-6 binary code of continuous ridge segments (`bit = 1`) and isolated bright dots (`bit = 0`).

1. Stereo rectification:
   Uses OpenCV-2.4-style Bouguet stereo rectification between Camera A and Projector with two differences from OpenCV 4 `cv::stereoRectify`:
   - Rectified focal length uses `fc = min(f1, f2)` (with radial `k1 < 0` adjustment `f_k *= 1 + k1 * (w^2 + h^2) / (4 * f_k^2)`), giving `fc = 2398.1718 px` on `JMS1001508` instead of OpenCV 4's average `2525.2892 px`. Using OpenCV 4's `stereoRectify` shifts `y_rect` off the 154 calibrated scanlines and scales depth by 5.3%.
   - Principal points `(cx1, cx2, cy)` are centered using the mean projection of the 4 image corners `(0, 0), (w-1, 0), (0, h-1), (w-1, h-1)`.
2. Projector column polynomial LUT:
   For each column `c in 0..139` and `y in 0..719`, undistorts `(c * pitch_x, y)` through `(K_prj, D_prj, R2, P2)` and fits a 5th-degree polynomial `x_proj_rect = P_c(y_rect)`.
3. Steger Gaussian ridge detection and chaining:
   - Remaps Camera A grayscale frame into rectified space.
   - Separable Steger Gaussian filters (`sigma = 2.0`): `mask0` along Y, 1st derivative `mask1 -> I_x` and 2nd derivative `mask2 -> I_xx` along X. Marks ridge candidates where `I_xx <= -0.05` and subpixel offset `|dx| = |-I_x / I_xx| < 1.5` (border margin `20 px`).
   - Samples along each of the 154 calibrated scanlines and records one dot per contiguous ridge crossing at the pixel minimizing `|dx|`.
   - Flood-fills downward (`x-1, x+1, x-1+w, x+1+w, x+w`) through ridge pixels to link each dot on `line_id` to its vertical neighbor on `line_id + 1`.
4. Koenderink Hessian Shape Index bit classification:
   Evaluates the `2×2` Gaussian Hessian `[I_xx, I_xy; I_xy, I_yy]` at each dot, sorts eigenvalues by magnitude `|l_small| <= |l_large|`, and classifies `bit = (((atan2(l_small, l_large) + pi) * 255.0) / (2 * pi) >= 50.0) ? 1 : 0`.
5. 2-stage dynamic programming decoder:
   - 3-dot horizontal windows `(b0 + 2*b1 + 4*b2)` on `phase = ((line_id - row_phase_offset) % 6 + 6) % 6` vote `+1` into `score[i][c]`, `score[i+1][c+1]`, `score[i+2][c+2]` for matching columns `c`.
   - Stage 1 (vertical DP): along each vertical chain, transitions `c -> c` earn `+smooth_bonus` (`5`), adding `+smooth_bonus` back along the winning column path.
   - Stage 2 (horizontal DP): along each horizontal scanline run (`dx < 20 px`), transitions `c - 1 -> c` earn `+1` and assign `decoded_col`.
6. Connected component pruning, outlier filtering, and triangulation:
   - Prunes 4-connected `(line_id, decoded_col)` components with `<= min_comp_size` nodes, computes subpixel disparity `d = (x + dx) - proj_col_x_lut[col, y]`, filters `[z_min, z_max]`, reprojects through `Q` and `R1^-1` into Camera A 3D coordinates (mm), and triangulates adjacent grid quads satisfying `max_edge / min_z < 0.018` and `max_edge / min_edge < 10.0`.
   - Optional multi-stage filtering (`--clean`, enabled by default in `--hdr`) rejects `1..3` column un-coded filaments, low-agreement M-array components (`< 76%` bit match), 2nd-difference depth spikes, `0`-face silhouette veil vertices, and 3D Statistical Outlier Removal floaters.
7. Reference parity and hardware behavior `[verified]`:
   - Synthetic plane (`10,735` vertices): median 3D difference against reference decoder output = `0.811 µm`, mean = `1.320 µm`.
   - Bare `21700` Li-Ion cell at `Z ≈ 212 mm` (Brightness 6): reconstructs `2,204` raw vertices (`6.64 µm` median 3D difference against reference output); unconstrained 5-DOF cylinder fit measures `Ø 21.22 mm` (`0.157 mm` inlier radial RMS).
   - Hardware or PD supply disconnects from USB after `3,000.5 s` (`50.0 min`) of idle power-on time; unplugging and reconnecting the USB-C power tail wakes it up.
   - Handheld multi-frame SLAM / TSDF fusion is `[unverified]` and not implemented here.
