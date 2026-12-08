"""Rotations, Sim3 (Umeyama) fitting and rigid helpers.

Conventions: COLMAP stores world-to-camera ``x_cam = R_cam @ x_world + t_cam`` with
quaternion ``qvec = (w, x, y, z)``. Camera centre ``C = -R_cam^T t_cam``.
A Sim3 maps ``x' = s * R @ x + t``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def qvec_to_rotmat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def rotmat_to_qvec(R) -> np.ndarray:
    """Robust matrix->quaternion (w,x,y,z), w >= 0 (same algorithm as COLMAP's read_write_model)."""
    R = np.asarray(R, dtype=np.float64)
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
    ]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    q = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if q[0] < 0:
        q *= -1
    return q


def rotation_angle_deg(R) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rot_angle_between_deg(Ra, Rb) -> float:
    return rotation_angle_deg(np.asarray(Ra).T @ np.asarray(Rb))


def camera_center(R_cam, t_cam) -> np.ndarray:
    return -np.asarray(R_cam).T @ np.asarray(t_cam)


def to_h(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


@dataclass
class Sim3:
    s: float
    R: np.ndarray
    t: np.ndarray

    @staticmethod
    def identity() -> "Sim3":
        return Sim3(1.0, np.eye(3), np.zeros(3))

    def apply(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return self.s * (X @ self.R.T) + self.t

    def matrix(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = self.s * self.R
        M[:3, 3] = self.t
        return M

    def inverse(self) -> "Sim3":
        Ri = self.R.T
        return Sim3(1.0 / self.s, Ri, -(Ri @ self.t) / self.s)

    def compose(self, other: "Sim3") -> "Sim3":
        """self ∘ other."""
        return Sim3(self.s * other.s, self.R @ other.R, self.s * self.R @ other.t + self.t)

    def transform_pose(self, R_cam, t_cam):
        """New world-to-camera pose after the world is mapped by this Sim3 (camera keeps metric-free intrinsics)."""
        R_new = np.asarray(R_cam) @ self.R.T
        t_new = self.s * np.asarray(t_cam) - R_new @ self.t
        return R_new, t_new

    def to_dict(self) -> dict:
        return {"s": float(self.s), "R": self.R.tolist(), "t": self.t.tolist()}

    @staticmethod
    def from_dict(d) -> "Sim3":
        return Sim3(float(d["s"]), np.asarray(d["R"], float), np.asarray(d["t"], float))


def umeyama(src, dst, with_scale: bool = True) -> Sim3:
    """Least-squares Sim3 with ``dst ≈ s R src + t`` (Umeyama 1991)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError(f"umeyama needs >=3 matched points, got {src.shape} vs {dst.shape}")
    n = src.shape[0]
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = (xs ** 2).sum() / n
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return Sim3(s, R, t)


@dataclass
class RobustSim3Result:
    sim3: Sim3
    inliers: np.ndarray          # bool mask over the input points
    residuals: np.ndarray        # per point, after final fit (all points)
    rounds: list                 # [(n_used, median_resid)]


def robust_umeyama(src, dst, rounds: int = 5, k: float = 3.0, floor: float = 0.05) -> RobustSim3Result:
    """Fit, then refit ``rounds`` times dropping points with residual > max(k*median, floor)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mask = np.ones(len(src), dtype=bool)
    sim = umeyama(src, dst)
    hist = []
    for _ in range(rounds):
        res = np.linalg.norm(sim.apply(src) - dst, axis=1)
        med = float(np.median(res[mask]))
        thr = max(k * med, floor)
        new_mask = res <= thr
        hist.append((int(mask.sum()), med))
        if new_mask.sum() < 3:
            break
        mask = new_mask
        sim = umeyama(src[mask], dst[mask])
    res = np.linalg.norm(sim.apply(src) - dst, axis=1)
    return RobustSim3Result(sim, mask, res, hist)


def rotvec_to_rotmat(v) -> np.ndarray:
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(v, dtype=np.float64).reshape(3, 1))
    return R


def rotmat_to_rotvec(R) -> np.ndarray:
    import cv2
    v, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return v.ravel()
