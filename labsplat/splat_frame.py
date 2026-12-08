"""The SPLAT FRAME and nerfstudio dataset writers.

Base dataset (stage 2) is written like nerfstudio's own ``colmap_to_json``: poses are
rotated by ``applied_transform`` (A) and that A is stored in transforms.json. After
training, ``dataparser_transforms.json`` holds ``transform`` (3x4, = T_orient @ A) and
``scale`` s. nerfstudio's convention gives, for a metric COLMAP-world point,

    x_splat = s * (R @ x_metric + t),       R, t = transform[:, :3], transform[:, 3]

and the base renderer maps a transforms.json camera M (OpenGL c2w in A-rotated world) as

    c2w_splat = T @ inv(A) @ M,  then translation *= s.

Clip datasets are written directly in the splat frame and trained with orientation/centering
"none" and auto-scale off, so the dataparser is the identity and the exported splat already
lines up with the base splat.ply.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .geometry import camera_center
from .recording import Intrinsics

# nerfstudio colmap_utils.colmap_to_json: rows [0,2,1], then row 2 negated.
APPLIED_TRANSFORM = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0]])
FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])  # right-multiply: OpenCV <-> OpenGL camera axes


def h4(M34) -> np.ndarray:
    M = np.eye(4)
    M[:3, :] = np.asarray(M34)[:3, :4]
    return M


@dataclass
class DataparserTransform:
    transform: np.ndarray   # 3x4
    scale: float

    @property
    def R(self) -> np.ndarray:
        return self.transform[:, :3]

    @property
    def t(self) -> np.ndarray:
        return self.transform[:, 3]

    @staticmethod
    def load(path: Path) -> "DataparserTransform":
        d = json.loads(Path(path).read_text())
        return DataparserTransform(np.asarray(d["transform"], float)[:3, :4], float(d["scale"]))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"transform": self.transform.tolist(), "scale": self.scale}, indent=2))

    @staticmethod
    def identity() -> "DataparserTransform":
        return DataparserTransform(np.eye(4)[:3], 1.0)

    def points(self, X) -> np.ndarray:
        """Metric COLMAP-world points -> splat frame."""
        X = np.asarray(X, float).reshape(-1, 3)
        return self.scale * (X @ self.R.T + self.t)

    def points_to_metric(self, Y) -> np.ndarray:
        Y = np.asarray(Y, float).reshape(-1, 3)
        return (Y / self.scale - self.t) @ self.R


# ---------------------------------------------------------------------------
# pose conversions
# ---------------------------------------------------------------------------

def colmap_to_ns_c2w(R_cam, t_cam, apply_A: bool = True) -> np.ndarray:
    """COLMAP w2c -> transforms.json OpenGL c2w (as nerfstudio's colmap_to_json does)."""
    w2c = np.eye(4)
    w2c[:3, :3] = R_cam
    w2c[:3, 3] = t_cam
    c2w = np.linalg.inv(w2c)
    c2w[0:3, 1:3] *= -1
    if apply_A:
        c2w = c2w[np.array([0, 2, 1, 3]), :]
        c2w[2, :] *= -1
    return c2w


def splat_c2w(R_cam, t_cam, dp: DataparserTransform) -> np.ndarray:
    """Metric COLMAP w2c -> OpenGL c2w in the splat frame (direct formula used for clips).

    c2w[:3,:3] = R @ R_cam^T ; c2w[:3,3] = s * (R @ C + t) ; flip columns 1 and 2.
    """
    R_cam = np.asarray(R_cam, float)
    C = camera_center(R_cam, t_cam)
    c2w = np.eye(4)
    c2w[:3, :3] = dp.R @ R_cam.T
    c2w[:3, 3] = dp.scale * (dp.R @ C + dp.t)
    c2w[:3, 1:3] *= -1
    return c2w


def base_renderer_c2w(M, dp: DataparserTransform, applied=APPLIED_TRANSFORM) -> np.ndarray:
    """nerfstudio's mapping of a transforms.json pose M into the splat frame: T @ inv(A) @ M, t *= s."""
    out = h4(dp.transform) @ np.linalg.inv(h4(applied)) @ np.asarray(M, float)
    out[:3, 3] *= dp.scale
    return out


def splat_viewmat(R_cam, t_cam, dp: DataparserTransform) -> np.ndarray:
    """OpenCV world-to-camera (4x4) in the splat frame, for gsplat rasterization."""
    c2w = splat_c2w(R_cam, t_cam, dp) @ FLIP_YZ  # back to OpenCV axes
    return np.linalg.inv(c2w)


# ---------------------------------------------------------------------------
# transforms.json
# ---------------------------------------------------------------------------

def camera_block(intr: Intrinsics) -> dict:
    return {"camera_model": "OPENCV", "fl_x": intr.fx, "fl_y": intr.fy, "cx": intr.cx, "cy": intr.cy,
            "w": intr.width, "h": intr.height, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}


def write_transforms(path: Path, intr: Intrinsics, frames: Iterable[tuple[str, np.ndarray]],
                     ply_file_path: Optional[str] = None, applied_transform: Optional[np.ndarray] = None,
                     extra: Optional[dict] = None) -> dict:
    out = camera_block(intr)
    out["frames"] = [{"file_path": fp, "transform_matrix": np.asarray(M, float).tolist()} for fp, M in frames]
    if applied_transform is not None:
        out["applied_transform"] = np.asarray(applied_transform, float)[:3].tolist()
    if ply_file_path:
        out["ply_file_path"] = ply_file_path
    if extra:
        out.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=2))
    return out


def nerfstudio_train_eval_split(n: int, fraction: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """nerfstudio get_train_eval_split_fraction (frames already sorted by file name)."""
    import math
    n_train = math.ceil(n * fraction)
    i_all = np.arange(n)
    i_train = np.linspace(0, n - 1, n_train, dtype=int)
    i_eval = np.setdiff1d(i_all, i_train)
    return i_train, i_eval


def load_ns_poses(transforms_path: Path, dp: Optional[DataparserTransform] = None) -> list[tuple[str, np.ndarray]]:
    """Mimic nerfstudio-data: frames sorted by name, A folded into the transform, poses -> splat frame.

    With ``dp=None`` the dataparser is the identity (clip datasets trained with orientation none).
    Returns (file_path, OpenGL c2w in splat frame).
    """
    meta = json.loads(Path(transforms_path).read_text())
    frames = sorted(meta["frames"], key=lambda f: f["file_path"])
    out = []
    for f in frames:
        M = np.asarray(f["transform_matrix"], float)
        if dp is None:
            out.append((f["file_path"], M))
        else:
            A = np.asarray(meta.get("applied_transform", np.eye(4)[:3]), float)
            out.append((f["file_path"], base_renderer_c2w(M, dp, A)))
    return out
