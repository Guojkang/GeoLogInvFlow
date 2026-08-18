"""
Build well-log response residuals.

At each depth:
  R_n(d) = |S_n(d) - S_hat_n(d)|
where S_hat comes from the well-specific TWCM.

Block-averaged residuals are used for organic-rich triggering;
point-wise / window residuals are TOC-regression inputs.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import config
from models.twcm import TargetWellCalibratedModel
from utils.trigger import OrganicRichTrigger, TriggerConfig


@torch.no_grad()
def predict_response_series(
    twcm: TargetWellCalibratedModel,
    x_series: np.ndarray,
    device: str,
    seq_len: int = None,
) -> np.ndarray:
    """
    Overlapping-window prediction with averaging to obtain pointwise responses.

    x_series: [T, C_in] (standardized)
    returns: [T, C_out]
    """
    seq_len = seq_len or config.SWBM_SEQ_LEN
    t, _ = x_series.shape
    c_out = len(config.SWBM_OUTPUT_FEATURES)
    if t < seq_len:
        pad = np.repeat(x_series[:1], seq_len - t, axis=0)
        x_pad = np.concatenate([pad, x_series], axis=0)
        xt = torch.from_numpy(x_pad.T[None].astype(np.float32)).to(device)
        yp = twcm(xt).cpu().numpy()[0].T
        return yp[-t:]

    acc = np.zeros((t, c_out), dtype=np.float64)
    cnt = np.zeros((t, 1), dtype=np.float64)
    twcm.eval()
    for i in range(0, t - seq_len + 1):
        win = x_series[i : i + seq_len]
        xt = torch.from_numpy(win.T[None].astype(np.float32)).to(device)
        yp = twcm(xt).cpu().numpy()[0].T
        acc[i : i + seq_len] += yp
        cnt[i : i + seq_len] += 1.0
    return acc / np.maximum(cnt, 1.0)


def build_residual_features_for_well(
    df_well,
    twcm: TargetWellCalibratedModel,
    x_scaler,
    y_scaler,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        residual: [T, C_out]
        toc:      [T]
        depths:   [T]
    """
    x = x_scaler.transform(df_well[config.SWBM_INPUT_FEATURES].to_numpy(np.float64))
    y_true = df_well[config.SWBM_OUTPUT_FEATURES].to_numpy(np.float64)
    y_hat_std = predict_response_series(twcm, x, device)
    y_hat = y_scaler.inverse_transform(y_hat_std)
    residual = np.abs(y_true - y_hat)
    toc = df_well[config.TARGET].to_numpy(np.float64)
    depths = (
        df_well[config.DEPTH_COL].to_numpy(np.float64)
        if config.DEPTH_COL in df_well.columns
        else np.arange(len(df_well), dtype=np.float64)
    )
    return residual, toc, depths


def block_aggregate_residuals(
    residual: np.ndarray,
    block_len: int,
) -> np.ndarray:
    """Aggregate point residuals into depth-block residuals [B, N_curves]."""
    t, n = residual.shape
    n_blocks = t // block_len
    if n_blocks == 0:
        return residual.mean(axis=0, keepdims=True)
    trimmed = residual[: n_blocks * block_len].reshape(n_blocks, block_len, n)
    return trimmed.mean(axis=1)


def detect_trigger_index(
    residual: np.ndarray,
    block_len: int = 16,
) -> Optional[int]:
    """Return the depth index of an organic-rich trigger (block start), or None."""
    series = block_aggregate_residuals(residual, block_len)
    trigger = OrganicRichTrigger(
        TriggerConfig(
            window=config.TRIGGER["window"],
            residual_threshold=config.TRIGGER["residual_threshold"],
            consecutive_blocks=config.TRIGGER["consecutive_blocks"],
        )
    )
    blk = trigger.find_trigger_block(series)
    if blk is None:
        return None
    return int(blk * block_len)


def assemble_toc_training_residuals(
    df,
    twcms: Dict[int, TargetWellCalibratedModel],
    x_scaler,
    y_scaler,
    well_ids: List[int],
    device: str,
    apply_trigger: bool = True,
):
    """Collect multi-well residuals for TOC sliding-window datasets."""
    rows = []
    for wid in well_ids:
        g = df[df["well_id"] == wid].copy().reset_index(drop=True)
        if wid not in twcms:
            continue
        residual, toc, depths = build_residual_features_for_well(
            g, twcms[wid], x_scaler, y_scaler, device
        )
        start = 0
        if apply_trigger:
            trig = detect_trigger_index(residual, block_len=config.SWBM_SEQ_LEN)
            _ = trig
        for i in range(start, len(g)):
            rows.append(
                {
                    "well_id": wid,
                    "depth": depths[i],
                    "toc": toc[i],
                    **{
                        f"res_{name}": residual[i, j]
                        for j, name in enumerate(config.SWBM_OUTPUT_FEATURES)
                    },
                }
            )

    out = pd.DataFrame(rows)
    res_cols = [f"res_{n}" for n in config.SWBM_OUTPUT_FEATURES]
    return out, res_cols
