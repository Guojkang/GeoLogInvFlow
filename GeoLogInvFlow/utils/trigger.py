"""
Organic-rich interval residual trigger.

Compute well-log response residuals over depth blocks. When residuals
deviate from a local linear trend beyond a threshold for consecutive
blocks on at least one curve, mark an organic-rich interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class TriggerConfig:
    window: int = 5
    residual_threshold: float = 0.03
    consecutive_blocks: int = 3


class OrganicRichTrigger:
    """Detect organic-rich trigger blocks from residual sequences."""

    def __init__(self, config: Optional[TriggerConfig] = None):
        self.cfg = config or TriggerConfig()

    def compute_block_residual(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
    ) -> np.ndarray:
        """
        Mean absolute residual inside a depth block.

        actual, predicted: [T, N_curves]
        returns: [N_curves]
        """
        return np.mean(np.abs(actual - predicted), axis=0)

    def fit_slope_residual(self, history: np.ndarray) -> float:
        """Mean absolute residual of a linear fit over the window (Delta R)."""
        w = len(history)
        if w < 2:
            return 0.0
        x = np.arange(w, dtype=np.float64)
        a = np.vstack([np.ones(w), x]).T
        theta, _, _, _ = np.linalg.lstsq(a, history.astype(np.float64), rcond=None)
        fitted = a @ theta
        return float(np.mean(np.abs(history - fitted)))

    def find_trigger_block(
        self,
        residual_series: np.ndarray,
    ) -> Optional[int]:
        """
        residual_series: [B, N_curves], ordered by depth block
        Returns trigger block index (0-based), or None if not triggered.
        """
        n_blocks, n_curves = residual_series.shape
        w = self.cfg.window
        need = self.cfg.consecutive_blocks
        thr = self.cfg.residual_threshold

        flags = np.zeros((n_blocks, n_curves), dtype=bool)
        for b in range(w, n_blocks):
            hist = residual_series[b - w : b]
            for s in range(n_curves):
                delta = self.fit_slope_residual(hist[:, s])
                flags[b, s] = delta >= thr

        for b in range(w + need - 1, n_blocks):
            window_flags = flags[b - need + 1 : b + 1]
            if np.any(np.all(window_flags, axis=0)):
                return int(b - need + 1)
        return None

    def build_residual_series_from_blocks(
        self,
        residuals_per_block: List[np.ndarray],
    ) -> np.ndarray:
        """Stack per-block residual vectors to [B, N]."""
        return np.stack(residuals_per_block, axis=0)
