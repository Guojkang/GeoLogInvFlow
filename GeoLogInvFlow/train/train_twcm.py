"""Stage 2: freeze SWBM and train LRCB per target well to obtain TWCM."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

import config
from data.dataset import SlidingWindowDataset, build_dataloaders, build_window_arrays_from_df
from data.preprocess import select_low_toc_mask
from models.swbm import SourceWellBaselineModel
from models.twcm import TargetWellCalibratedModel
from train.trainer_utils import eval_regression, save_checkpoint, train_one_epoch
from utils.seed import set_seed


def _well_low_toc_windows(df, well_id, x_scaler, y_scaler):
    well_col = "well_id"
    g = df[df[well_col] == well_id].copy()
    mask = select_low_toc_mask(g[config.TARGET].to_numpy(), config.LOW_TOC_QUANTILE)
    g = g[mask]
    if len(g) < config.SWBM_SEQ_LEN:
        return None, None

    g = g.copy()
    g[config.SWBM_INPUT_FEATURES] = x_scaler.transform(
        g[config.SWBM_INPUT_FEATURES].to_numpy(np.float64)
    )
    g[config.SWBM_OUTPUT_FEATURES] = y_scaler.transform(
        g[config.SWBM_OUTPUT_FEATURES].to_numpy(np.float64)
    )
    xw, yw, _, _ = build_window_arrays_from_df(
        g.assign(well_id=well_id),
        input_cols=config.SWBM_INPUT_FEATURES,
        output_cols=config.SWBM_OUTPUT_FEATURES,
        target_col=None,
        seq_len=config.SWBM_SEQ_LEN,
        stride=config.SWBM_STRIDE,
        mode="seq2seq",
        well_filter=[well_id],
    )
    if len(xw) == 0:
        return None, None
    return xw, yw


def fine_tune_twcm_for_well(
    swbm: SourceWellBaselineModel,
    df,
    well_id: int,
    x_scaler,
    y_scaler,
    device: str,
) -> TargetWellCalibratedModel:
    set_seed(config.SEED + int(well_id))
    xw, yw = _well_low_toc_windows(df, well_id, x_scaler, y_scaler)
    if xw is None:
        raise RuntimeError(f"Well {well_id} has too few low-TOC windows to fine-tune TWCM.")

    n = len(xw)
    n_ft = max(1, n // 2)
    train_ds = SlidingWindowDataset(xw[:n_ft], yw[:n_ft])
    val_ds = SlidingWindowDataset(xw[n_ft:], yw[n_ft:]) if n_ft < n else None
    train_loader, val_loader = build_dataloaders(
        train_ds, val_ds, config.TWCM_TRAIN["batch_size"], config.NUM_WORKERS
    )

    twcm = TargetWellCalibratedModel(
        swbm=swbm,
        in_features=len(config.SWBM_INPUT_FEATURES),
        out_features=len(config.SWBM_OUTPUT_FEATURES),
        lrcb_hidden=config.LRCB["hidden_dim"],
        lrcb_dropout=config.LRCB["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(
        twcm.lrcb_parameters(),
        lr=config.TWCM_TRAIN["lr"],
        weight_decay=config.TWCM_TRAIN["weight_decay"],
    )
    criterion = nn.MSELoss()

    best_state = None
    best_val = float("inf")
    for epoch in range(1, config.TWCM_TRAIN["epochs"] + 1):
        tr_loss = train_one_epoch(
            twcm, train_loader, optimizer, criterion, device, desc=f"TWCM-W{well_id} {epoch}"
        )
        if val_loader is not None:
            val_out = eval_regression(twcm, val_loader, device, criterion)
            val_loss = val_out["loss"]
        else:
            val_loss = tr_loss
        print(
            f"[TWCM][well={well_id}] epoch {epoch:03d}  "
            f"train_loss={tr_loss:.6f}  val_loss={val_loss:.6f}"
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in twcm.lrcb.state_dict().items()
            }

    if best_state is not None:
        twcm.lrcb.load_state_dict(best_state)

    ckpt = config.CHECKPOINT_DIR / f"twcm_well_{well_id}.pt"
    save_checkpoint(ckpt, twcm.lrcb, meta={"well_id": well_id, "best_val": best_val})
    return twcm


def train_all_twcms(
    swbm: SourceWellBaselineModel,
    df,
    well_ids: List[int],
    x_scaler,
    y_scaler,
    device: str,
) -> Dict[int, TargetWellCalibratedModel]:
    """Build a TWCM for each well."""
    twcms = {}
    for wid in well_ids:
        print(f"==== Fine-tune TWCM / LRCB: well_id={wid} ====")
        twcms[wid] = fine_tune_twcm_for_well(swbm, df, wid, x_scaler, y_scaler, device)
    return twcms
