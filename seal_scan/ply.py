"""Binary and ASCII PLY point-cloud / triangle-mesh export and import."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def write_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    *,
    ascii_fmt: bool = False,
) -> None:
    """Write 3D vertices (mm), RGB colors, and optional triangle faces to a .ply file."""
    n_verts = len(xyz)
    if rgb is None:
        rgb = np.full((n_verts, 3), 200, dtype=np.uint8)
    n_faces = len(faces) if (faces is not None) else 0
    fmt = "ascii 1.0" if ascii_fmt else "binary_little_endian 1.0"
    header = [
        "ply",
        f"format {fmt}",
        "comment Captured via seal-scan (units: mm)",
        f"element vertex {n_verts}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if n_faces > 0:
        header += [
            f"element face {n_faces}",
            "property list uchar int vertex_indices",
        ]
    header.append("end_header\n")
    hdr_bytes = "\n".join(header).encode("ascii")

    with path.open("wb") as fp:
        fp.write(hdr_bytes)
        if ascii_fmt:
            for (x, y, z), (r, g, b) in zip(xyz, rgb):
                fp.write(f"{x:.4f} {y:.4f} {z:.4f} {int(r)} {int(g)} {int(b)}\n".encode("ascii"))
            if n_faces > 0 and faces is not None:
                for f0, f1, f2 in faces:
                    fp.write(f"3 {int(f0)} {int(f1)} {int(f2)}\n".encode("ascii"))
        else:
            v_dtype = np.dtype(
                [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
            )
            v_arr = np.empty(n_verts, dtype=v_dtype)
            v_arr["x"] = xyz[:, 0]
            v_arr["y"] = xyz[:, 1]
            v_arr["z"] = xyz[:, 2]
            v_arr["r"] = rgb[:, 0]
            v_arr["g"] = rgb[:, 1]
            v_arr["b"] = rgb[:, 2]
            fp.write(v_arr.tobytes())
            if n_faces > 0 and faces is not None:
                f_dtype = np.dtype([("n", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
                f_arr = np.empty(n_faces, dtype=f_dtype)
                f_arr["n"] = 3
                f_arr["v0"] = faces[:, 0]
                f_arr["v1"] = faces[:, 1]
                f_arr["v2"] = faces[:, 2]
                fp.write(f_arr.tobytes())


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read (xyz, rgb, faces) written by write_ply (binary_little_endian or ascii)."""
    data = path.read_bytes()
    marker = b"end_header\n"
    end_hdr = data.index(marker) + len(marker)
    hdr_lines = data[:end_hdr].decode("ascii").splitlines()

    fmt = ""
    n_verts = 0
    n_faces = 0
    for ln in hdr_lines:
        if ln.startswith("format "):
            fmt = ln.split()[1]
        elif ln.startswith("element vertex "):
            n_verts = int(ln.split()[2])
        elif ln.startswith("element face "):
            n_faces = int(ln.split()[2])

    if fmt == "binary_little_endian":
        v_dtype = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
        )
        v_arr = np.frombuffer(data, dtype=v_dtype, count=n_verts, offset=end_hdr)
        xyz = np.column_stack([v_arr["x"], v_arr["y"], v_arr["z"]]).astype(np.float32)
        rgb = np.column_stack([v_arr["r"], v_arr["g"], v_arr["b"]]).astype(np.uint8)
        off = end_hdr + n_verts * v_dtype.itemsize
        if n_faces > 0:
            f_dtype = np.dtype([("n", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
            f_arr = np.frombuffer(data, dtype=f_dtype, count=n_faces, offset=off)
            faces = np.column_stack([f_arr["v0"], f_arr["v1"], f_arr["v2"]]).astype(np.int32)
        else:
            faces = np.zeros((0, 3), dtype=np.int32)
        return xyz, rgb, faces

    if fmt == "ascii":
        body_lines = data[end_hdr:].decode("ascii").splitlines()
        xyz = np.zeros((n_verts, 3), dtype=np.float32)
        rgb = np.zeros((n_verts, 3), dtype=np.uint8)
        for i in range(n_verts):
            parts = body_lines[i].split()
            xyz[i] = [float(parts[0]), float(parts[1]), float(parts[2])]
            rgb[i] = [int(parts[3]), int(parts[4]), int(parts[5])]
        faces = np.zeros((n_faces, 3), dtype=np.int32)
        for j in range(n_faces):
            parts = body_lines[n_verts + j].split()
            faces[j] = [int(parts[1]), int(parts[2]), int(parts[3])]
        return xyz, rgb, faces

    raise ValueError(f"Unsupported PLY format: {fmt}")
