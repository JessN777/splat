"""Trajectory outlier cleaning: drop images that jump away from their temporal neighbours."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .colmap_io import Model


@dataclass
class CleanResult:
    dropped_images: list[str]
    dropped_points: int
    max_dev: float          # largest deviation seen (model units)
    threshold: float        # threshold used (model units)


def neighbour_deviation(centers: np.ndarray, window: int) -> np.ndarray:
    """Distance of each centre from the component-wise median of its +-window neighbours (self excluded)."""
    n = len(centers)
    dev = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        idx = [j for j in range(lo, hi) if j != i]
        if not idx:
            continue
        med = np.median(centers[idx], axis=0)
        dev[i] = np.linalg.norm(centers[i] - med)
    return dev


def clean_model(model: Model, window: int = 15, max_dev_m: float = 0.5, metres_per_unit: float = 1.0,
                min_track: int = 2) -> CleanResult:
    """In-place clean. ``max_dev_m`` is metric; ``metres_per_unit`` converts the model's units."""
    ims = model.sorted_images()
    thr = max_dev_m / metres_per_unit
    if len(ims) < 2:
        dropped_pts = model.filter_points(min_track)
        return CleanResult([], dropped_pts, 0.0, thr)
    centers = np.stack([im.center for im in ims])
    dev = neighbour_deviation(centers, window)
    bad = [im for im, d in zip(ims, dev) if d > thr]
    model.remove_images([im.id for im in bad])
    dropped_pts = model.filter_points(min_track)
    return CleanResult([im.name for im in bad], dropped_pts, float(dev.max()), thr)
