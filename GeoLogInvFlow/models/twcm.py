"""
Target-Well Calibrated Model (TWCM).

Freeze SWBM and train only LRCB:

    Y_TWCM = Y_SWBM + DeltaY_LRCB
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .lrcb import LightweightResidualCalibrationBranch
from .swbm import SourceWellBaselineModel


class TargetWellCalibratedModel(nn.Module):
    def __init__(
        self,
        swbm: SourceWellBaselineModel,
        in_features: int,
        out_features: int,
        lrcb_hidden: int = 32,
        lrcb_dropout: float = 0.1,
    ):
        super().__init__()
        self.swbm = swbm
        for p in self.swbm.parameters():
            p.requires_grad = False
        self.swbm.eval()

        self.lrcb = LightweightResidualCalibrationBranch(
            in_features=in_features,
            out_features=out_features,
            hidden_dim=lrcb_hidden,
            dropout=lrcb_dropout,
        )

    def train(self, mode: bool = True):
        """Keep SWBM in eval; only LRCB follows train/eval."""
        super().train(mode)
        self.swbm.eval()
        self.lrcb.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            y_swbm = self.swbm(x)
        delta = self.lrcb(x)
        return y_swbm + delta

    def lrcb_parameters(self):
        return self.lrcb.parameters()
