"""
Source-Well Baseline Model (SWBM).

Input: lithology / background well logs
Output: organic-sensitive response logs along depth
Backbone: PDCN
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .pdcn import PDCN


class SourceWellBaselineModel(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_branches: int = 2,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = PDCN(
            in_channels=in_channels,
            num_branches=num_branches,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Conv1d(self.backbone.out_channels, self.backbone.out_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(self.backbone.out_channels, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C_in, L]
        Returns:
            y: [B, C_out, L]
        """
        feat = self.backbone(x)
        return self.head(feat)
