"""
Lightweight Residual Calibration Branch (LRCB).

Single-hidden-layer MLP (default 32 units), applied pointwise along depth.
Outputs a compensation term Delta Y with the same shape as the SWBM output:

    Y_TWCM = Y_SWBM + DeltaY_LRCB
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LightweightResidualCalibrationBranch(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C_in, L]
        Returns:
            delta: [B, C_out, L]
        """
        xt = x.transpose(1, 2)
        out = self.net(xt)
        return out.transpose(1, 2)
