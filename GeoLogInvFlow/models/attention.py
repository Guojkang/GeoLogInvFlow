"""
Depth-Response Complementary Attention (DRCA).

- DCA (Depth-Context Attention): QKV self-attention along depth
- LRA (Log-Response Attention): GAP + two-layer FC channel reweighting
- Parallel fusion by concatenating along the channel dimension
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthContextAttention(nn.Module):
    """DCA: global depth-context modeling."""

    def __init__(self, channels: int):
        super().__init__()
        self.wq = nn.Linear(channels, channels)
        self.wk = nn.Linear(channels, channels)
        self.wv = nn.Linear(channels, channels)
        self.scale = math.sqrt(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, L]
        Returns:
            out: [B, C, L]
        """
        xt = x.transpose(1, 2)
        q = self.wq(xt)
        k = self.wk(xt)
        v = self.wv(xt)
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        return out.transpose(1, 2)


class LogResponseAttention(nn.Module):
    """LRA: log-response channel attention (GAP + two-layer FC)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, L]
        Returns:
            out: [B, C, L]
        """
        s = x.mean(dim=-1)  # [B, C]
        mc = self.fc(s).unsqueeze(-1)  # [B, C, 1]
        return x * mc


class DepthResponseComplementaryAttention(nn.Module):
    """DRCA: parallel complementary fusion of DCA and LRA."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.dca = DepthContextAttention(channels)
        self.lra = LogResponseAttention(channels, reduction=reduction)
        self.out_channels = channels * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            fused: [B, 2C, L]
        """
        d_out = self.dca(x)
        r_out = self.lra(x)
        return torch.cat([d_out, r_out], dim=1)
