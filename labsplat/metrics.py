"""Image and depth metrics (numpy only; matches nerfstudio/torchmetrics conventions)."""
from __future__ import annotations

import numpy as np


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """Images in [0,1], float."""
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else -10.0 * np.log10(mse)


def ssim(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    """Gaussian-window SSIM (11x11, sigma 1.5), mean over channels -- same as torchmetrics defaults."""
    import cv2
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    if pred.ndim == 2:
        pred, gt = pred[..., None], gt[..., None]
    vals = []
    for c in range(pred.shape[2]):
        x, y = pred[..., c], gt[..., c]
        blur = lambda a: cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)  # noqa: E731
        mx, my = blur(x), blur(y)
        sxx = blur(x * x) - mx * mx
        syy = blur(y * y) - my * my
        sxy = blur(x * y) - mx * my
        m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
        vals.append(m[5:-5, 5:-5].mean())
    return float(np.mean(vals))


def depth_errors(pred_m: np.ndarray, sensor_m: np.ndarray, alpha: np.ndarray, alpha_min: float = 0.5,
                 min_m: float = 0.15, max_m: float = 10.0, tol_m: float = 0.05) -> dict:
    """Rendered vs sensor depth on pixels with alpha > alpha_min and a valid sensor reading."""
    ok = (alpha > alpha_min) & (sensor_m >= min_m) & (sensor_m <= max_m) & np.isfinite(pred_m)
    if not ok.any():
        return {"n": 0, "median_abs_m": float("nan"), "frac_within": float("nan")}
    err = np.abs(pred_m[ok] - sensor_m[ok])
    return {"n": int(ok.sum()), "median_abs_m": float(np.median(err)), "frac_within": float(np.mean(err <= tol_m)),
            "abs_err": err}


def aggregate_depth(per_frame: list[dict], tol_m: float = 0.05) -> dict:
    errs = [d["abs_err"] for d in per_frame if d.get("n", 0)]
    if not errs:
        return {"n": 0, "median_abs_m": float("nan"), "frac_within": float("nan")}
    e = np.concatenate(errs)
    return {"n": int(len(e)), "median_abs_m": float(np.median(e)), "frac_within": float(np.mean(e <= tol_m))}
