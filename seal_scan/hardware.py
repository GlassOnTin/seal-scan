"""Linux V4L2 device discovery, Sonix SN9C2855 XU SPI flash readback, and exposure control."""

from __future__ import annotations

import ctypes
import fcntl
import os
from pathlib import Path
import shutil
import subprocess


UVCIOC_CTRL_QUERY = 0xC0107521
UVC_SET_CUR = 0x01
UVC_GET_CUR = 0x81
SONIX_XU_UNIT = 3
SONIX_SEL_FLASH = 3
SERIAL_FLASH_ADDR = 0x1F100
SERIAL_LEN = 10

VIDIOC_S_CTRL = 0xC008561C
V4L2_CID_GAIN = 0x00980913
V4L2_CID_EXPOSURE_AUTO = 0x009A0901
V4L2_CID_EXPOSURE_ABSOLUTE = 0x009A0902
V4L2_EXPOSURE_MANUAL = 1

# KYT (0c45:636a / 0c45:636b) V4L2 exposure_time_absolute (100 us units) and gain (0..100),
# mapped from brightness presets 1..9.
KYT_EXPOSURE_TABLE: dict[int, tuple[int, int, int, int]] = {
    # level: (camA_exp, camA_gain, camB_exp, camB_gain)
    1: (78, 20, 39, 0),
    2: (78, 30, 39, 10),
    3: (156, 20, 39, 20),
    4: (156, 30, 39, 40),
    5: (156, 40, 78, 10),
    6: (156, 60, 156, 0),
    7: (156, 80, 156, 10),
    8: (312, 80, 156, 30),
    9: (312, 90, 312, 40),
}


class UvcXuControlQuery(ctypes.Structure):
    _fields_ = [
        ("unit", ctypes.c_uint8),
        ("selector", ctypes.c_uint8),
        ("query", ctypes.c_uint8),
        ("size", ctypes.c_uint16),
        ("data", ctypes.c_void_p),
    ]


class V4l2Control(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("value", ctypes.c_int32),
    ]


def find_scanner_v4l2_devices(
    v4l_root: Path = Path("/sys/class/video4linux"),
) -> tuple[str, str | None]:
    """Locate 0c45:636a (Camera A) and 0c45:636b (Camera B) primary capture nodes via sysfs."""
    cam_a: str | None = None
    cam_b: str | None = None
    if not v4l_root.exists():
        raise RuntimeError(f"V4L2 sysfs directory {v4l_root} does not exist")

    entries = sorted(
        (p for p in v4l_root.glob("video*") if p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    for entry in entries:
        idx_file = entry / "index"
        if idx_file.exists() and idx_file.read_text().strip() != "0":
            continue
        usb_dir = (entry / "device").resolve().parent
        vid_file = usb_dir / "idVendor"
        pid_file = usb_dir / "idProduct"
        if not (vid_file.exists() and pid_file.exists()):
            continue
        vid = vid_file.read_text().strip().lower()
        pid = pid_file.read_text().strip().lower()
        dev_node = f"/dev/{entry.name}"
        if vid == "0c45" and pid == "636a" and cam_a is None:
            cam_a = dev_node
        elif vid == "0c45" and pid == "636b" and cam_b is None:
            cam_b = dev_node

    if cam_a is None:
        raise RuntimeError(
            "Could not find 3DMakerpro Seal Camera A (0c45:636a) under /sys/class/video4linux. "
            "Check that both the 20 V USB-PD power tail and USB-A data tail are connected."
        )
    return cam_a, cam_b


def sonix_flash_read(fd: int, addr: int, count: int) -> bytes:
    """Read 1..8 bytes from Sonix SN9C2855 18-bit SPI flash (read-only: bit 7 = 1)."""
    if not (1 <= count <= 8):
        raise ValueError("Sonix XU Selector 3 supports 1..8 bytes per transfer")
    if not (0 <= addr <= 0x3FFFF):
        raise ValueError("18-bit SPI flash address out of range (0..0x3FFFF)")

    buf = (ctypes.c_uint8 * 11)()
    buf[0] = addr & 0xFF
    buf[1] = (addr >> 8) & 0xFF
    # Bit 7 = 0x80 MUST remain set for read; clearing bit 7 triggers flash write.
    buf[2] = 0x80 | (((addr >> 16) & 0x03) << 4) | (count & 0x0F)

    q_set = UvcXuControlQuery(
        SONIX_XU_UNIT, SONIX_SEL_FLASH, UVC_SET_CUR, 11, ctypes.addressof(buf)
    )
    fcntl.ioctl(fd, UVCIOC_CTRL_QUERY, q_set)

    out = (ctypes.c_uint8 * 11)()
    q_get = UvcXuControlQuery(
        SONIX_XU_UNIT, SONIX_SEL_FLASH, UVC_GET_CUR, 11, ctypes.addressof(out)
    )
    fcntl.ioctl(fd, UVCIOC_CTRL_QUERY, q_get)
    return bytes(out[3 : 3 + count])


def read_factory_serial(cam_a_dev: str) -> str:
    """Read 10-byte ASCII factory serial number from Camera A SPI flash at 0x1F100."""
    fd = os.open(cam_a_dev, os.O_RDWR)
    try:
        raw = sonix_flash_read(fd, SERIAL_FLASH_ADDR, 8) + sonix_flash_read(
            fd, SERIAL_FLASH_ADDR + 8, SERIAL_LEN - 8
        )
    finally:
        os.close(fd)
    sn = raw.split(b"\x00", 1)[0].split(b"\xff", 1)[0].decode("ascii", errors="replace").strip()
    if not sn:
        raise RuntimeError(f"No valid factory serial found at SPI flash 0x{SERIAL_FLASH_ADDR:05X}")
    return sn


def classify_device_from_serial(sn: str) -> tuple[str, bool, bool]:
    """
    Map factory serial prefix to (model_name, flip_cam_a_180, flip_cam_b_180):
      - JMS1xxxxxx -> Seal Lite: no flip on Camera A or B
      - JMS2xxxxxx -> Seal: 180-deg flip on Camera A only
      - JMM4xxxxxx -> Moose Lite: 180-deg flip on Camera A and B
    """
    if sn.startswith("JMS1"):
        return ("3DMakerpro Seal Lite", False, False)
    if sn.startswith("JMS2"):
        return ("3DMakerpro Seal", True, False)
    if sn.startswith("JMM4"):
        return ("3DMakerpro Moose Lite", True, True)
    return (f"Unknown JM Scanner ({sn[:4]})", False, False)


def configure_v4l2_exposure(dev: str, exp: int, gain: int) -> None:
    """Set manual V4L2 exposure_time_absolute (100 us units) and gain via VIDIOC_S_CTRL."""
    try:
        fd = os.open(dev, os.O_RDWR)
        try:
            for cid, val in (
                (V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_MANUAL),
                (V4L2_CID_EXPOSURE_ABSOLUTE, int(exp)),
                (V4L2_CID_GAIN, int(gain)),
            ):
                ctrl = V4l2Control(cid, val)
                fcntl.ioctl(fd, VIDIOC_S_CTRL, ctrl)
            return
        finally:
            os.close(fd)
    except OSError:
        if shutil.which("v4l2-ctl") is None:
            raise
        subprocess.run(
            [
                "v4l2-ctl",
                "-d",
                dev,
                "-c",
                f"auto_exposure=1,exposure_time_absolute={int(exp)},gain={int(gain)}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
