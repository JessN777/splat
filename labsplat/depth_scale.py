"""Metric scale from sensor depth, and colour/depth frame-offset detection.

For every registered keypoint with a 3D point: ratio = sensor_depth / colmap_depth.
Scale = median(ratio); spread = relative MAD = median(|r - med|) / med.
A model already in metres (e.g. a placed clip) must read 1.00 +- tol.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .colmap_io import Model
from .recording import Recording, frame_index, sample_depth


@dataclass
class ScaleResult:
    scale: float
    rel_mad: float
    n_obs: int
    n_images: int
    offset: int = 0
    per_offset: dict = field(default_factory=dict)   # offset -> (scale, rel_mad, n)

    def to_dict(self) -> dict:
        return {"scale": self.scale, "rel_mad": self.rel_mad, "n_obs": self.n_obs, "n_images": self.n_images,
                "offset": self.offset, "per_offset": {str(k): list(v) for k, v in self.per_offset.items()}}


def depth_ratios(model: Model, rec: Recording, offset: int = 0, min_m: float = 0.15, max_m: float = 10.0,
                 every: int = 1, max_obs_per_image: int = 0, name_to_index: Optional[Callable[[str], int]] = None,
                 rng_seed: int = 0) -> tuple[np.ndarray, int]:
    """All sensor/COLMAP depth ratios. Returns (ratios, n_images_used)."""
    name_to_index = name_to_index or frame_index
    if not model.points3D:
        return np.zeros(0), 0
    pid_list = np.fromiter(model.points3D.keys(), dtype=np.int64)
    xyz = np.stack([model.points3D[int(p)].xyz for p in pid_list])
    order = np.argsort(pid_list)
    pid_sorted = pid_list[order]
    rng = np.random.default_rng(rng_seed)
    out = []
    used = 0
    for k, im in enumerate(model.sorted_images()):
        if every > 1 and k % every:
            continue
        sel = im.point3D_ids >= 0
        if not sel.any():
            continue
        ids = im.point3D_ids[sel]
        pos = np.searchsorted(pid_sorted, ids)
        pos = np.clip(pos, 0, len(pid_sorted) - 1)
        ok = pid_sorted[pos] == ids
        if not ok.any():
            continue
        X = xyz[order[pos[ok]]]
        xy = im.xys[sel][ok]
        if max_obs_per_image and len(xy) > max_obs_per_image:
            pick = rng.choice(len(xy), max_obs_per_image, replace=False)
            X, xy = X[pick], xy[pick]
        try:
            idx = name_to_index(im.name)
        except ValueError:
            continue
        depth = rec.load_depth_m(idx, offset)
        if depth is None:
            continue
        z_model = (X @ im.R.T + im.tvec)[:, 2]
        z_sensor = sample_depth(depth, xy)
        good = (z_sensor >= min_m) & (z_sensor <= max_m) & (z_model > 1e-9)
        if good.any():
            out.append(z_sensor[good] / z_model[good])
            used += 1
    return (np.concatenate(out) if out else np.zeros(0)), used


def robust_stats(r: np.ndarray) -> tuple[float, float]:
    if len(r) == 0:
        return float("nan"), float("nan")
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    return med, mad / med if med else float("nan")


def metric_scale(model: Model, rec: Recording, offset: int = 0, min_m: float = 0.15, max_m: float = 10.0,
                 every: int = 1, max_obs_per_image: int = 0, name_to_index=None) -> ScaleResult:
    r, n_im = depth_ratios(model, rec, offset, min_m, max_m, every, max_obs_per_image, name_to_index)
    s, rm = robust_stats(r)
    return ScaleResult(s, rm, int(len(r)), n_im, offset)


def pick_offset(per: dict, margin: float = 0.10, min_obs: int = 100) -> int:
    """Offset with the lowest relative MAD, but keep 0 unless the winner is clearly better.

    ``per``: offset -> (scale, rel_mad, n_obs). On real clips all offsets can score within 1-2 %
    of each other (e.g. 0.0068-0.0069); without a margin the noise picks a wrong offset.
    """
    valid = {k: v for k, v in per.items() if v[2] >= min_obs and np.isfinite(v[1])}
    if not valid:
        valid = {k: v for k, v in per.items() if np.isfinite(v[1])}
    if not valid:
        raise RuntimeError("no usable depth observations for the scale check")
    best = min(valid, key=lambda k: (valid[k][1], k))
    if 0 in valid and best != 0 and not valid[best][1] < (1.0 - margin) * valid[0][1]:
        return 0
    return best


def find_offset(model: Model, rec: Recording, max_offset: int = 6, min_m: float = 0.15, max_m: float = 10.0,
                every: int = 1, max_obs_per_image: int = 0, name_to_index=None, min_obs: int = 100,
                margin: float = 0.10) -> ScaleResult:
    """Try depth frame i+k for k = 0..max_offset; pick the lowest relative MAD, preferring 0
    unless another offset is more than ``margin`` (fraction) lower."""
    per = {}
    for k in range(0, max_offset + 1):
        res = metric_scale(model, rec, k, min_m, max_m, every, max_obs_per_image, name_to_index)
        per[k] = (res.scale, res.rel_mad, res.n_obs)
    best = pick_offset(per, margin, min_obs)
    s, rm, n = per[best]
    return ScaleResult(s, rm, n, 0, best, per)
