"""
PDCN-DRCA: pyramidal depth convolution + complementary attention for TOC regression.

Pipeline:
  1) PDCN extracts multi-scale depth features from logs or residuals
  2) DCA || LRA in parallel
  3) Concatenate DRCA features -> fully connected layers -> TOC
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import DepthResponseComplementaryAttention
from .pdcn import PDCN


class PDCN_DRCA(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_branches: int = 3,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.2,
        attn_reduction: int = 4,
        fc_hidden: int = 64,
    ):
        super().__init__()
        self.backbone = PDCN(
            in_channels=in_channels,
            num_branches=num_branches,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.attention = DepthResponseComplementaryAttention(
            channels=self.backbone.out_channels,
            reduction=attn_reduction,
        )
        fused_ch = self.attention.out_channels
        self.regressor = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(fused_ch, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, L] residual or well-log depth window
        Returns:
            y: [B] TOC prediction
        """
        feat = self.backbone(x)
        fused = self.attention(feat)
        return self.regressor(fused).squeeze(-1)

    def extract_attention_maps(self, x: torch.Tensor):
        """Export DCA/LRA intermediates for curve-sensitivity analysis."""
        feat = self.backbone(x)
        d_out = self.attention.dca(feat)
        r_out = self.attention.lra(feat)
        s = feat.mean(dim=-1)
        ch_w = self.attention.lra.fc(s)
        return {
            "backbone_feat": feat,
            "dca_out": d_out,
            "lra_out": r_out,
            "lra_weights": ch_w,
        }
