#!/usr/bin/env python3
"""Cut a GARField split PLY (split_<scale>_v4.ply) into one file per group (one per segmented object).

    python extract_groups.py split_medium_v4.ply out_medium
    python extract_groups.py split_medium_v4.ply out_medium --groups 12,40 --format points --dense 8 --merge
    python extract_groups.py split_medium_v4.ply out_m --frame metric --transforms v4_dataparser_transforms.json

Writes splat/group_NNNN.ply (rows unchanged), points/group_NNNN.ply (x y z + red green blue), index.csv.
group_id -1 (unassigned) goes to group_unassigned.ply. Only numpy and plyfile are needed.
Metric frame: x_m = R^T (x_s / s - t); Gaussians are rotated by R^T and sizes divided by s. The
view-dependent colour (f_rest_*) is not rotated, so metric splats keep only their base colour exactly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH0 = 0.28209479177387814


def read_split(path) -> np.ndarray:
    v = PlyData.read(str(path))["vertex"].data
    if "group_id" not in v.dtype.names:
        sys.exit(f"{path} has no 'group_id' property, so it isn't a GARField split PLY (split_<scale>_v4.ply).")
    return v


def write_ply(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def colours(v) -> np.ndarray:
    rgb = np.stack([v[f"f_dc_{k}"] for k in range(3)], 1).astype(np.float64) * SH0 + 0.5
    return np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def quat_to_mat(q) -> np.ndarray:
    """(n,4) quaternions (w, x, y, z), any length -> (n,3,3) rotation matrices (written out, no matmul)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def mat_to_quat(m) -> np.ndarray:
    """3x3 rotation -> (w, x, y, z)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_mul(a, b) -> np.ndarray:
    """a (4,) times b (n,4), both (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b.T
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1)


class Frame:
    """splat frame (identity) or metric frame from dataparser_transforms.json."""

    def __init__(self, transforms: dict | None):
        self.metric = transforms is not None
        if self.metric:
            T = np.asarray(transforms["transform"], dtype=np.float64)
            self.R, self.t, self.s = T[:, :3], T[:, 3], float(transforms["scale"])
            self.q = mat_to_quat(self.R.T)

    def points(self, p: np.ndarray) -> np.ndarray:
        if not self.metric:
            return p
        y = p / self.s - self.t
        R = self.R                                         # x_m[j] = sum_i R[i, j] * y[i]   (= R^T y)
        return np.stack([R[0, j] * y[:, 0] + R[1, j] * y[:, 1] + R[2, j] * y[:, 2] for j in range(3)], 1)

    def splat_rows(self, v: np.ndarray) -> np.ndarray:
        if not self.metric:
            return v
        out = v.copy()
        p = self.points(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64))
        for k, n in enumerate("xyz"):
            out[n] = p[:, k]
        q = quat_mul(self.q, np.stack([v[f"rot_{k}"] for k in range(4)], 1).astype(np.float64))
        for k in range(4):
            out[f"rot_{k}"] = q[:, k]
        for k in range(3):
            out[f"scale_{k}"] = v[f"scale_{k}"] - math.log(self.s)
        if "nx" in v.dtype.names:                          # normals: rotate only
            n = np.stack([v["nx"], v["ny"], v["nz"]], 1).astype(np.float64)
            R = self.R
            for j, nm in enumerate(("nx", "ny", "nz")):
                out[nm] = R[0, j] * n[:, 0] + R[1, j] * n[:, 1] + R[2, j] * n[:, 2]
        return out


def sample_points(v, n: int, rng, clip: bool = True):
    """n points per Gaussian from N(mean, R diag(exp(scale)^2) R^T), clipped at 2 sigma; plus their colours."""
    mean = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    if n <= 0:
        return mean, colours(v)
    R = quat_to_mat(np.stack([v[f"rot_{k}"] for k in range(4)], 1).astype(np.float64))
    sc = np.exp(np.stack([v[f"scale_{k}"] for k in range(3)], 1).astype(np.float64))
    z = rng.standard_normal((len(v), n, 3))
    if clip:
        z = np.clip(z, -2.0, 2.0)
    local = z * sc[:, None, :]                             # (g, n, 3)
    p = mean[:, None, :] + np.einsum("gij,gnj->gni", R, local)
    return p.reshape(-1, 3), np.repeat(colours(v), n, axis=0)


def points_array(p: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    a = np.empty(len(p), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a["x"], a["y"], a["z"] = p[:, 0], p[:, 1], p[:, 2]
    a["red"], a["green"], a["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    return a


def group_colours(ids, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    return {g: (np.array([128, 128, 128], np.uint8) if g < 0 else rng.integers(40, 256, 3).astype(np.uint8))
            for g in sorted(ids)}


def name(g: int) -> str:
    return "group_unassigned" if g < 0 else f"group_{g:04d}"


def run(args) -> dict:
    v = read_split(args.split)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()) and not args.force:
        sys.exit(f"{out} already exists and isn't empty; pass --force to write into it.")
    out.mkdir(parents=True, exist_ok=True)
    if args.frame == "metric" and not args.transforms:
        sys.exit("--frame metric needs --transforms v4_dataparser_transforms.json")
    tf = json.loads(Path(args.transforms).read_text()) if args.frame == "metric" else None
    frame = Frame(tf)
    gid = v["group_id"].astype(np.int64)
    keep = np.ones(len(v), bool)
    if args.min_opacity > 0:
        keep &= sigmoid(v["opacity"].astype(np.float64)) >= args.min_opacity
    groups = sorted(set(gid.tolist()))
    if args.groups:
        wanted = {int(g) for g in args.groups.split(",")}
        groups = [g for g in groups if g in wanted]
    rng = np.random.default_rng(args.seed)
    gcol = group_colours(set(gid.tolist()))
    rows_written, total_pts, merged, index = 0, 0, [], []
    for g in groups:
        sel = v[(gid == g) & keep]
        if len(sel) == 0:
            continue
        if args.format in ("splat", "both"):
            write_ply(out / "splat" / f"{name(g)}.ply", frame.splat_rows(sel))
            rows_written += len(sel)
        p, rgb = sample_points(sel, args.dense, rng)
        p = frame.points(p)
        if args.format in ("points", "both"):
            write_ply(out / "points" / f"{name(g)}.ply", points_array(p, rgb))
        total_pts += len(p)
        if args.merge:
            merged.append(points_array(p, np.repeat(gcol[g][None], len(p), 0)))
        c = frame.points(np.stack([sel["x"], sel["y"], sel["z"]], 1).astype(np.float64))
        lo, hi, mc = c.min(0), c.max(0), colours(sel).mean(0).round().astype(int)
        index.append([g, len(sel), *c.mean(0).round(5), *lo.round(5), *hi.round(5), *(hi - lo).round(5),
                      "#%02x%02x%02x" % tuple(mc)])
    if args.merge and merged:
        write_ply(out / "merged_by_group.ply", np.concatenate(merged))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "n_gaussians", "cx", "cy", "cz", "min_x", "min_y", "min_z", "max_x", "max_y", "max_z",
                    "extent_x", "extent_y", "extent_z", "mean_colour"])
        w.writerows(index)
    if not args.groups and args.min_opacity <= 0 and args.format in ("splat", "both"):
        assert rows_written == len(v), f"wrote {rows_written} rows but the input has {len(v)}"
    big = sorted(index, key=lambda r: -r[1])[:10]
    print(f"{len(index)} groups written ({args.frame} frame), {total_pts} points, from {len(v)} input rows")
    for r in big:
        print(f"  {name(r[0]):18s} {r[1]:8d} Gaussians   centre ({r[2]:.3f}, {r[3]:.3f}, {r[4]:.3f})")
    return {"groups": len(index), "points": total_pts, "rows": rows_written}


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Cut a GARField split PLY into one file per group.")
    ap.add_argument("split", help="split_<scale>_v4.ply")
    ap.add_argument("out_dir")
    ap.add_argument("--groups", help="comma-separated group ids (default: all, plus unassigned -1)")
    ap.add_argument("--format", choices=["splat", "points", "both"], default="both")
    ap.add_argument("--frame", choices=["splat", "metric"], default="splat")
    ap.add_argument("--transforms", help="v4_dataparser_transforms.json (needed for --frame metric)")
    ap.add_argument("--min-opacity", type=float, default=0.0)
    ap.add_argument("--dense", type=int, default=0, help="points sampled per Gaussian (0 = centres only)")
    ap.add_argument("--merge", action="store_true", help="also write merged_by_group.ply coloured by group")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
