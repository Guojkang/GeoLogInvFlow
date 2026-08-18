"""Stage 1: train SWBM on low-TOC (inorganic-leaning) samples."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

import config
from data.dataset import SlidingWindowDataset, build_dataloaders, build_window_arrays_from_df
from data.preprocess import StandardScaler1D, select_low_toc_mask
from models.swbm import SourceWellBaselineModel
from train.trainer_utils import eval_regression, save_checkpoint, train_one_epoch
from utils.metrics import mre
from utils.seed import set_seed


def prepare_swbm_data(df, train_wells):
    """Build standardized SWBM windows from low-TOC intervals of training wells."""
    well_col = "well_id"
    mask = select_low_toc_mask(
        df[config.TARGET].to_numpy(), config.LOW_TOC_QUANTILE
    )
    baseline_df = df[mask & df[well_col].isin(train_wells)].copy()

    x_raw = baseline_df[config.SWBM_INPUT_FEATURES].to_numpy(np.float64)
    y_raw = baseline_df[config.SWBM_OUTPUT_FEATURES].to_numpy(np.float64)
    x_scaler = StandardScaler1D().fit(x_raw)
    y_scaler = StandardScaler1D().fit(y_raw)

    baseline_std = baseline_df.copy()
    baseline_std[config.SWBM_INPUT_FEATURES] = x_scaler.transform(x_raw)
    baseline_std[config.SWBM_OUTPUT_FEATURES] = y_scaler.transform(y_raw)

    xw, yw, wids, _ = build_window_arrays_from_df(
        baseline_std,
        input_cols=config.SWBM_INPUT_FEATURES,
        output_cols=config.SWBM_OUTPUT_FEATURES,
        target_col=None,
        seq_len=config.SWBM_SEQ_LEN,
        stride=config.SWBM_STRIDE,
        mode="seq2seq",
        well_col=well_col,
        well_filter=train_wells,
    )
    return xw, yw, wids, x_scaler, y_scaler


def train_swbm(df, train_wells, device: str) -> Tuple[SourceWellBaselineModel, Dict]:
    set_seed(config.SEED)
    xw, yw, wids, x_scaler, y_scaler = prepare_swbm_data(df, train_wells)
    if len(xw) == 0:
        raise RuntimeError("SWBM training set is empty; check LOW_TOC_QUANTILE or window length.")

    idx = np.arange(len(xw))
    tr_idx, va_idx = train_test_split(
        idx, test_size=config.SWBM_TRAIN["val_ratio"], random_state=config.SEED
    )
    train_ds = SlidingWindowDataset(xw[tr_idx], yw[tr_idx], wids[tr_idx])
    val_ds = SlidingWindowDataset(xw[va_idx], yw[va_idx], wids[va_idx])
    train_loader, val_loader = build_dataloaders(
        train_ds, val_ds, config.SWBM_TRAIN["batch_size"], config.NUM_WORKERS
    )

    model = SourceWellBaselineModel(
        in_channels=len(config.SWBM_INPUT_FEATURES),
        out_channels=len(config.SWBM_OUTPUT_FEATURES),
        **config.SWBM_PDCN,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.SWBM_TRAIN["lr"],
        weight_decay=config.SWBM_TRAIN["weight_decay"],
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    history = []

    for epoch in range(1, config.SWBM_TRAIN["epochs"] + 1):
        tr_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, desc=f"SWBM {epoch}"
        )
        val_out = eval_regression(model, val_loader, device, criterion)
        pred = val_out["pred"].numpy().transpose(0, 2, 1).reshape(
            -1, len(config.SWBM_OUTPUT_FEATURES)
        )
        true = val_out["true"].numpy().transpose(0, 2, 1).reshape(
            -1, len(config.SWBM_OUTPUT_FEATURES)
        )
        pred_inv = y_scaler.inverse_transform(pred)
        true_inv = y_scaler.inverse_transform(true)
        val_mre = mre(true_inv, pred_inv)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": val_out["loss"],
                "val_mre": val_mre,
            }
        )
        print(
            f"[SWBM] epoch {epoch:03d}  train_loss={tr_loss:.6f}  "
            f"val_loss={val_out['loss']:.6f}  val_MRE={val_mre:.4f}%"
        )
        if val_out["loss"] < best_val:
            best_val = val_out["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt = config.CHECKPOINT_DIR / "swbm_best.pt"
    save_checkpoint(
        ckpt,
        model,
        meta={
            "x_scaler": x_scaler.state_dict(),
            "y_scaler": y_scaler.state_dict(),
            "history": history,
            "best_val_loss": best_val,
        },
    )
    print(f"[SWBM] saved: {ckpt}")
    return model, {
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "history": history,
        "checkpoint": ckpt,
    }
