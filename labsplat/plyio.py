"""Minimal binary PLY I/O (vertex element only) for seed clouds and nerfstudio splat exports.

Works without plyfile/open3d. Reads any binary_little_endian / ascii vertex-only PLY with
scalar properties (what COLMAP, nerfstudio and our writers produce).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
_NP_TO_PLY = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int", "u4": "uint",
              "f4": "float", "f8": "double"}


def write_ply(path: Path, props: Dict[str, np.ndarray]) -> None:
    """Write a vertex-only binary PLY. ``props`` maps property name -> 1-D array (same length)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(props)
    n = len(props[names[0]]) if names else 0
    dtype = []
    for k in names:
        a = np.asarray(props[k])
        if a.ndim != 1 or len(a) != n:
            raise ValueError(f"property {k} must be 1-D of length {n}")
        code = a.dtype.str.lstrip("<>|=")
        if code == "f8":
            code = "f8"
        if code not in _NP_TO_PLY:
            raise ValueError(f"unsupported dtype {a.dtype} for {k}")
        dtype.append((k, "<" + code))
    rec = np.empty(n, dtype=dtype)
    for k in names:
        rec[k] = props[k]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property {_NP_TO_PLY[t[1][1:]]} {t[0]}" for t in dtype]
    header.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(rec.tobytes())


def read_ply(path: Path) -> Dict[str, np.ndarray]:
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY")
        fmt = None
        props = []
        n = None
        in_vertex = False
        while True:
            line = fh.readline().decode("ascii").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n = int(parts[2])
                elif n is not None and int(parts[2]) > 0:
                    pass  # trailing elements after vertex are ignored
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError("list properties in vertex element not supported")
                props.append((parts[2], _PLY_TYPES[parts[1]]))
        if n is None:
            raise ValueError("no vertex element")
        if fmt == "binary_little_endian":
            dt = np.dtype([(k, "<" + t) for k, t in props])
            rec = np.frombuffer(fh.read(dt.itemsize * n), dtype=dt)
        elif fmt == "ascii":
            rows = [fh.readline().split() for _ in range(n)]
            arr = np.array(rows, dtype=np.float64).reshape(n, len(props))
            return {k: arr[:, i].astype(t) for i, (k, t) in enumerate(props)}
        else:
            raise ValueError(f"unsupported PLY format {fmt}")
    return {k: rec[k].copy() for k, _ in props}


def write_points_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Seed cloud in the format nerfstudio's ply_file_path loader expects (x,y,z,red,green,blue)."""
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, np.uint8).reshape(-1, 3)
    write_ply(path, {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
                     "red": rgb[:, 0], "green": rgb[:, 1], "blue": rgb[:, 2]})


def read_points_ply(path: Path):
    d = read_ply(path)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    if "red" in d:
        rgb = np.stack([d["red"], d["green"], d["blue"]], 1).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, np.uint8)
    return xyz, rgb


# ---------------------------------------------------------------------------
# nerfstudio 1.1.5 `ns-export gaussian-splat` layout
# ---------------------------------------------------------------------------

def write_splat_ply(path: Path, means, quats_wxyz, log_scales, opacity_logits, sh_dc, sh_rest) -> None:
    """Write in the exact field order nerfstudio 1.1.5 exports (x,y,z,nx,ny,nz,f_dc_*,f_rest_*,opacity,scale_*,rot_*).

    sh_dc: (N,3); sh_rest: (N,K,3) with K = (deg+1)^2 - 1. f_rest is stored channel-major
    (N,3,K) flattened, as nerfstudio does with ``shs_rest.transpose(1, 2)``.
    """
    means = np.asarray(means, np.float32)
    n = len(means)
    props = {"x": means[:, 0], "y": means[:, 1], "z": means[:, 2],
             "nx": np.zeros(n, np.float32), "ny": np.zeros(n, np.float32), "nz": np.zeros(n, np.float32)}
    sh_dc = np.asarray(sh_dc, np.float32)
    for i in range(3):
        props[f"f_dc_{i}"] = sh_dc[:, i]
    sh_rest = np.asarray(sh_rest, np.float32)
    rest = sh_rest.transpose(0, 2, 1).reshape(n, -1)
    for i in range(rest.shape[1]):
        props[f"f_rest_{i}"] = rest[:, i]
    props["opacity"] = np.asarray(opacity_logits, np.float32).reshape(n)
    ls = np.asarray(log_scales, np.float32)
    for i in range(3):
        props[f"scale_{i}"] = ls[:, i]
    q = np.asarray(quats_wxyz, np.float32)
    for i in range(4):
        props[f"rot_{i}"] = q[:, i]
    write_ply(path, props)


def read_splat_ply(path: Path) -> dict:
    """Return dict: means (N,3), quats (N,4 wxyz, normalised), scales (N,3, linear), opacities (N, 0..1),
    sh (N,K+1,3) and sh_degree."""
    d = read_ply(path)
    n = len(d["x"])
    means = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float32)
    dc = np.stack([d[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)
    rest_keys = sorted([k for k in d if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
    K = len(rest_keys) // 3
    if rest_keys:
        rest = np.stack([d[k] for k in rest_keys], 1).reshape(n, 3, K).transpose(0, 2, 1)
    else:
        rest = np.zeros((n, 0, 3), np.float32)
    sh = np.concatenate([dc[:, None, :], rest], 1).astype(np.float32)
    deg = int(round(np.sqrt(K + 1))) - 1
    quats = np.stack([d[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    scales = np.exp(np.stack([d[f"scale_{i}"] for i in range(3)], 1)).astype(np.float32)
    opac = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))
    return {"means": means, "quats": quats, "scales": scales, "opacities": opac.astype(np.float32),
            "sh": sh, "sh_degree": deg, "opacity_logits": d["opacity"].astype(np.float32),
            "log_scales": np.log(scales)}
