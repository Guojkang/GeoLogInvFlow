"""
Pyramidal Depth Convolutional Network (PDCN).

Bottom-up: M pyramid branches with depth-sequence downsampling,
increasing channels, and dilation 2^{m}.
Top-down fusion:
  1) Linear interpolation to branch-1 length
  2) 1x1 conv to unify channels
  3) Top-down residual add + conv denoising
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .residual_block import ResidualBlock


class PyramidBranch(nn.Module):
    """One pyramid branch: residual-block feature extraction."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        self.block = ResidualBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PDCN(nn.Module):
    """Pyramidal Depth Convolutional Network."""

    def __init__(
        self,
        in_channels: int,
        num_branches: int = 2,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.2,
        channel_multiplier: int = 2,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.hidden_channels = hidden_channels

        self.input_proj = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)

        self.branch_channels: List[int] = [
            hidden_channels * (channel_multiplier ** m) for m in range(num_branches)
        ]

        self.downsamples = nn.ModuleList(
            [nn.AvgPool1d(kernel_size=2, stride=2) for _ in range(num_branches - 1)]
        )

        branches = []
        for m in range(num_branches):
            in_ch = self.branch_channels[0] if m == 0 else self.branch_channels[m - 1]
            out_ch = self.branch_channels[m]
            branches.append(
                PyramidBranch(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=2 ** m,
                    dropout=dropout,
                )
            )
        self.branches = nn.ModuleList(branches)

        unified = self.branch_channels[0]
        self.lateral_convs = nn.ModuleList(
            [nn.Conv1d(ch, unified, kernel_size=1) for ch in self.branch_channels]
        )

        self.fuse_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(unified, unified, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_branches - 1)
            ]
        )

        self.out_channels = unified

    def _upsample_to(self, x: torch.Tensor, length: int) -> torch.Tensor:
        """Linear interpolation to a target depth-sequence length."""
        if x.size(-1) == length:
            return x
        return F.interpolate(x, size=length, mode="linear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C_in, L]
        Returns:
            fused: [B, C_unified, L]
        """
        x = self.input_proj(x)

        feats: List[torch.Tensor] = []
        current = x
        for m in range(self.num_branches):
            if m > 0:
                if current.size(-1) >= 2:
                    current = self.downsamples[m - 1](current)
                else:
                    current = F.adaptive_avg_pool1d(current, 1)
            feat = self.branches[m](current)
            feats.append(feat)
            current = feat

        base_len = feats[0].size(-1)
        norms = []
        for m, feat in enumerate(feats):
            aligned = self._upsample_to(feat, base_len)
            norms.append(self.lateral_convs[m](aligned))

        fused = norms[-1]
        for m in range(self.num_branches - 2, -1, -1):
            fused = norms[m] + fused
            fused = self.fuse_convs[m](fused)

        return fused
