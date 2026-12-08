"""Synthetic RGB-D 'lab' for tests: random points on the walls of a box room, a pinhole camera,
sparse depth PNGs at keypoint pixels, and the matching COLMAP model / database pieces."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from labsplat.colmap_io import Camera, Image, Model, Point3D
from labsplat.geometry import qvec_to_rotmat, rotmat_to_qvec

W, H = 320, 240
FX = FY = 260.0
CX, CY = 160.0, 120.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])


def room_points(rng, n=6000, size=(8.0, 3.0, 6.0)):
    sx, sy, sz = size
    pts = []
    for _ in range(n):
        face = rng.integers(0, 6)
        p = rng.uniform([-sx / 2, -sy / 2, -sz / 2], [sx / 2, sy / 2, sz / 2])
        axis, sign = face // 2, (face % 2) * 2 - 1
        p[axis] = sign * size[axis] / 2
        pts.append(p)
    return np.array(pts)


def look_rotation(yaw, pitch=0.0):
    """World->camera rotation for a camera looking along +z rotated by yaw about world y."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    R_wc = Ry @ Rx          # camera->world
    return R_wc.T           # world->camera


def pose_from_center(R_cam, C):
    return R_cam, -R_cam @ C


def project(points, R, t, min_z=0.15, max_z=12.0):
    Xc = points @ R.T + t
    z = Xc[:, 2]
    ok = (z > min_z) & (z < max_z)
    uv = np.full((len(points), 2), -1.0)
    uv[ok] = (Xc[ok, :2] / z[ok, None]) * [FX, FY] + [CX, CY]
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, z, ok


def visible(points, R, t, rng, max_kp=400, noise_px=0.0):
    """Indices + pixel coords of visible points; one point per pixel (nearest wins)."""
    uv, z, ok = project(points, R, t)
    idx = np.nonzero(ok)[0]
    idx = idx[np.argsort(z[idx])]
    seen = set()
    keep = []
    for i in idx:
        key = (int(uv[i, 0]), int(uv[i, 1]))
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    keep = np.array(keep, dtype=np.int64)
    if len(keep) > max_kp:
        keep = rng.choice(keep, max_kp, replace=False)
    xy = uv[keep] + rng.normal(size=(len(keep), 2)) * noise_px
    xy = np.clip(xy, 0, [W - 1e-3, H - 1e-3])
    return keep, xy, z[keep]


def depth_image(xy, z, dilate=0):
    d = np.zeros((H, W), np.uint16)
    u = np.floor(xy[:, 0]).astype(int)
    v = np.floor(xy[:, 1]).astype(int)
    d[v, u] = np.clip(np.round(z * 1000), 0, 65535).astype(np.uint16)
    return d


def write_recording(root: Path, frames_depth: list[np.ndarray], depth_offset: int = 0, colors=None):
    """Write walkthrough folder. Depth for colour frame i is stored as depth/(i+offset).png."""
    (root / "color").mkdir(parents=True, exist_ok=True)
    (root / "depth").mkdir(parents=True, exist_ok=True)
    n = len(frames_depth)
    for i in range(n):
        col = colors[i] if colors is not None else np.full((H, W, 3), 100 + (i % 50), np.uint8)
        cv2.imwrite(str(root / "color" / f"{i:06d}.jpg"), col)
        cv2.imwrite(str(root / "depth" / f"{i + depth_offset:06d}.png"), frames_depth[i])
    # pad depth frames at the start so every index exists
    for j in range(depth_offset):
        cv2.imwrite(str(root / "depth" / f"{j:06d}.png"), np.zeros((H, W), np.uint16))
    meta = {"intrinsics_color": {"fx": FX, "fy": FY, "cx": CX, "cy": CY}, "frames": n, "seconds": n / 30,
            "timestamps": [i / 30 for i in range(n)], "sharpness": [1.0] * n, "depth_units": 0.001,
            "width": W, "height": H}
    (root / "intrinsics.json").write_text(json.dumps(meta))


def build_model(points, poses, obs, names=None) -> Model:
    """COLMAP model from metric poses (R,t) and per-image observations [(point_idx, xy)]."""
    m = Model()
    m.cameras[1] = Camera(1, "PINHOLE", W, H, np.array([FX, FY, CX, CY]))
    tracks: dict[int, list] = {}
    for i, ((R, t), (pidx, xy)) in enumerate(zip(poses, obs)):
        iid = i + 1
        name = names[i] if names else f"{i:06d}.jpg"
        m.images[iid] = Image(iid, rotmat_to_qvec(R), np.asarray(t, float), 1, name, xy.copy(),
                              (pidx + 1).astype(np.int64))
        for k, p in enumerate(pidx):
            tracks.setdefault(int(p) + 1, []).append((iid, k))
    for pid, tr in tracks.items():
        tr = np.array(tr)
        m.points3D[pid] = Point3D(pid, points[pid - 1].copy(), np.array([128, 128, 128], np.uint8), 0.5,
                                  tr[:, 0].astype(np.int64), tr[:, 1].astype(np.int64))
    m.relink()
    return m


def walk_poses(n, radius=1.5, yaw_span=2 * np.pi, height=0.0):
    poses = []
    for i in range(n):
        a = yaw_span * i / max(n, 1)
        C = np.array([radius * np.sin(a) * 0.5, height, radius * np.cos(a) * 0.3])
        R = look_rotation(a)
        poses.append(pose_from_center(R, C))
    return poses
