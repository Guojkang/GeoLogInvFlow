"""Stage 3: predict TOC from residual depth windows with PDCN-DRCA."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

import config
from data.dataset import SlidingWindowDataset, build_dataloaders, build_window_arrays_from_df
from data.preprocess import StandardScaler1D
from models.pdcn_drca import PDCN_DRCA
from train.build_residuals import assemble_toc_training_residuals
from train.trainer_utils import eval_regression, save_checkpoint, train_one_epoch
from utils.metrics import regression_metrics
from utils.seed import set_seed
from visualize.plots import generate_all_figures


def _prepare_toc_frames(df, twcms, x_scaler, y_scaler, train_wells, test_wells, device):
    train_df, res_cols = assemble_toc_training_residuals(
        df, twcms, x_scaler, y_scaler, train_wells, device, apply_trigger=True
    )
    test_df, _ = assemble_toc_training_residuals(
        df, twcms, x_scaler, y_scaler, test_wells, device, apply_trigger=True
    )
    res_scaler = StandardScaler1D().fit(train_df[res_cols].to_numpy(np.float64))
    toc_scaler = StandardScaler1D().fit(train_df[["toc"]].to_numpy(np.float64))

    def _apply(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[res_cols] = res_scaler.transform(out[res_cols].to_numpy(np.float64))
        out["toc_std"] = toc_scaler.transform(out[["toc"]].to_numpy(np.float64)).ravel()
        return out

    return _apply(train_df), _apply(test_df), res_cols, res_scaler, toc_scaler


@torch.no_grad()
def _predict_table(model, xw, yw, wids, depths, toc_scaler, device, split_name: str) -> pd.DataFrame:
    model.eval()
    preds = []
    loader = torch.utils.data.DataLoader(
        SlidingWindowDataset(xw, yw, wids),
        batch_size=config.TOC_TRAIN["batch_size"],
        shuffle=False,
    )
    for batch in loader:
        x = batch[0].to(device)
        preds.append(model(x).detach().cpu().numpy())
    pred_std = np.concatenate(preds, axis=0).reshape(-1, 1)
    true_std = yw.reshape(-1, 1)
    pred = toc_scaler.inverse_transform(pred_std).ravel()
    true = toc_scaler.inverse_transform(true_std).ravel()
    return pd.DataFrame(
        {
            "Dataset": split_name,
            "well_id": wids,
            "Pseudo_Depth": depths,
            "TOC_Actual": true,
            "TOC_Predicted": pred,
            "Residual": true - pred,
            "Absolute_Error": np.abs(true - pred),
        }
    )


def train_toc_model(
    df,
    twcms,
    x_scaler,
    y_scaler,
    train_wells: List[int],
    test_wells: List[int],
    device: str,
) -> Tuple[PDCN_DRCA, Dict]:
    set_seed(config.SEED)
    train_df, test_df, res_cols, res_scaler, toc_scaler = _prepare_toc_frames(
        df, twcms, x_scaler, y_scaler, train_wells, test_wells, device
    )

    train_df = train_df.rename(columns={"toc_std": config.TARGET})
    test_df = test_df.rename(columns={"toc_std": config.TARGET})

    depth_col = "depth" if "depth" in train_df.columns else None
    xw_tr, yw_tr, wid_tr, dep_tr = build_window_arrays_from_df(
        train_df,
        input_cols=res_cols,
        output_cols=None,
        target_col=config.TARGET,
        seq_len=config.TOC_SEQ_LEN,
        stride=config.TOC_STRIDE,
        mode="end",
        depth_col=depth_col,
    )
    xw_te, yw_te, wid_te, dep_te = build_window_arrays_from_df(
        test_df,
        input_cols=res_cols,
        output_cols=None,
        target_col=config.TARGET,
        seq_len=config.TOC_SEQ_LEN,
        stride=config.TOC_STRIDE,
        mode="end",
        depth_col=depth_col,
    )
    if len(xw_tr) == 0:
        raise RuntimeError("TOC training windows are empty; reduce TOC_SEQ_LEN or check residual construction.")

    idx = np.arange(len(xw_tr))
    tr_idx, va_idx = train_test_split(
        idx, test_size=config.TOC_TRAIN["val_ratio"], random_state=config.SEED
    )
    train_loader, val_loader = build_dataloaders(
        SlidingWindowDataset(xw_tr[tr_idx], yw_tr[tr_idx], wid_tr[tr_idx]),
        SlidingWindowDataset(xw_tr[va_idx], yw_tr[va_idx], wid_tr[va_idx]),
        config.TOC_TRAIN["batch_size"],
        config.NUM_WORKERS,
    )
    test_loader, _ = build_dataloaders(
        SlidingWindowDataset(xw_te, yw_te, wid_te),
        None,
        config.TOC_TRAIN["batch_size"],
        config.NUM_WORKERS,
    )

    model = PDCN_DRCA(
        in_channels=len(res_cols),
        attn_reduction=config.ATTENTION["reduction"],
        **config.TOC_PDCN,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.TOC_TRAIN["lr"],
        weight_decay=config.TOC_TRAIN["weight_decay"],
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    history = []

    for epoch in range(1, config.TOC_TRAIN["epochs"] + 1):
        tr_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, desc=f"TOC {epoch}"
        )
        val_out = eval_regression(model, val_loader, device, criterion)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_out["loss"]})
        print(
            f"[TOC] epoch {epoch:03d}  train_loss={tr_loss:.6f}  val_loss={val_out['loss']:.6f}"
        )
        if val_out["loss"] < best_val:
            best_val = val_out["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    te = eval_regression(model, test_loader, device, criterion)
    pred_std = te["pred"].numpy().reshape(-1, 1)
    true_std = te["true"].numpy().reshape(-1, 1)
    pred = toc_scaler.inverse_transform(pred_std).ravel()
    true = toc_scaler.inverse_transform(true_std).ravel()
    metrics = regression_metrics(true, pred)
    print("[TOC] Test metrics:", metrics)

    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    train_pred = _predict_table(model, xw_tr, yw_tr, wid_tr, dep_tr, toc_scaler, device, "Train")
    test_pred = _predict_table(model, xw_te, yw_te, wid_te, dep_te, toc_scaler, device, "Test")
    all_pred = pd.concat([train_pred, test_pred], ignore_index=True)
    all_pred.to_csv(config.RESULT_DIR / "toc_predictions.csv", index=False)
    test_pred.to_csv(config.RESULT_DIR / "toc_test_predictions.csv", index=False)
    pd.DataFrame([{"Dataset": "Test", **metrics}]).to_csv(
        config.RESULT_DIR / "toc_metrics.csv", index=False
    )

    feature_df = df.copy()
    if config.DEPTH_COL in feature_df.columns:
        feature_df = feature_df.rename(columns={config.DEPTH_COL: "Pseudo_Depth"})
    generate_all_figures(
        pred_df=test_pred,
        out_dir=config.RESULT_DIR,
        metrics=metrics,
        feature_df=feature_df,
        feature_cols=config.ALL_LOG_FEATURES,
        prefix="toc",
    )

    ckpt = config.CHECKPOINT_DIR / "pdcn_drca_toc_best.pt"
    save_checkpoint(
        ckpt,
        model,
        meta={
            "res_scaler": res_scaler.state_dict(),
            "toc_scaler": toc_scaler.state_dict(),
            "res_cols": res_cols,
            "metrics": metrics,
            "history": history,
        },
    )
    print(f"[TOC] saved: {ckpt}")
    return model, {"metrics": metrics, "history": history, "checkpoint": ckpt}
