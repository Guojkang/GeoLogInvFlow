"""TOC regression metrics: R2, RMSE, MAE."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    yt, yp = _to_numpy(y_true), _to_numpy(y_pred)
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    yt, yp = _to_numpy(y_true), _to_numpy(y_pred)
    return float(np.mean(np.abs(yp - yt)))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination."""
    yt, yp = _to_numpy(y_true), _to_numpy(y_pred)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def mre(y_true, y_pred, eps: float = 1e-8) -> float:
    """Mean relative error (%) for SWBM response-fitting monitor."""
    yt, yp = _to_numpy(y_true), _to_numpy(y_pred)
    return float(np.mean(np.abs((yp - yt) / (np.abs(yt) + eps))) * 100.0)


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """Return the three TOC evaluation metrics."""
    return {
        "R2": r2(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
    }
