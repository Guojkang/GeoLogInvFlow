"""
GeoLogInvFlow entry: well-log TOC prediction with PDCN-DRCA.

Pipeline:
  1) Train SWBM on low-TOC intervals (PDCN backbone)
  2) Freeze SWBM and train LRCB per well to obtain TWCM
  3) Build organic-rich residual features from TWCM
  4) Map residual depth windows to TOC with PDCN-DRCA (DCA + LRA)

Usage:
  python main.py --stage all
  python main.py --stage swbm
  python main.py --stage twcm
  python main.py --stage toc
  python main.py --stage direct   # baseline: log windows -> TOC, no SWBM/TWCM
"""

from __future__ import annotations

import argparse
import json

import torch

import config
from data.preprocess import (
    assign_pseudo_wells,
    load_well_dataframe,
    split_wells,
    validate_required_columns,
)
from train.train_swbm import train_swbm
from train.train_twcm import train_all_twcms
from train.train_toc import train_toc_model
from utils.seed import set_seed


def resolve_device(prefer: str) -> str:
    if prefer.startswith("cuda") and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[Device] CUDA available: {name}")
        return "cuda"
    print("[Device] CUDA unavailable, falling back to CPU.")
    return "cpu"


def prepare_dataframe():
    df = load_well_dataframe(
        config.DATA_PATH,
        aliases=config.CURVE_ALIASES,
        depth_col=config.DEPTH_COL,
    )
    validate_required_columns(
        df,
        depth_col=config.DEPTH_COL,
        feature_cols=config.ALL_LOG_FEATURES,
        target_col=config.TARGET,
    )
    if config.WELL_ID_COL and config.WELL_ID_COL in df.columns:
        df = df.rename(columns={config.WELL_ID_COL: "well_id"})
    else:
        df = assign_pseudo_wells(
            df,
            n_wells=config.N_PSEUDO_WELLS,
            depth_col=config.DEPTH_COL,
            well_name=getattr(config, "WELL_NAME", None),
        )
    train_wells, test_wells = split_wells(df["well_id"].tolist(), config.TRAIN_WELL_RATIO)
    depth_min = float(df[config.DEPTH_COL].min())
    depth_max = float(df[config.DEPTH_COL].max())

    is_sample = getattr(config, "IS_SAMPLE_DATA", False) or (
        config.DATA_PATH.name.lower() == "sample_well.csv"
    )
    if is_sample:
        print("[Data] Using synthetic sample_well.csv (demo only).")
    else:
        print("[Data] Using local well-log data.")

    print(
        f"[Data] well={getattr(config, 'WELL_NAME', 'N/A')}  "
        f"file={config.DATA_PATH.name}  samples={len(df)}  "
        f"depth=[{depth_min:.3f}, {depth_max:.3f}]  "
        f"curves={config.ALL_LOG_FEATURES}  target={config.TARGET}"
    )
    print(f"[Data] train_wells={train_wells}, test_wells={test_wells}")
    return df, train_wells, test_wells


def run_direct_toc(df, train_wells, test_wells, device: str):
    """Baseline: predict TOC from log windows with PDCN-DRCA (no SWBM/TWCM)."""
    import numpy as np
    import pandas as pd
    import torch.nn as nn
    from sklearn.model_selection import train_test_split

    from data.dataset import SlidingWindowDataset, build_dataloaders, build_window_arrays_from_df
    from data.preprocess import StandardScaler1D
    from models.pdcn_drca import PDCN_DRCA
    from train.trainer_utils import eval_regression, save_checkpoint, train_one_epoch
    from utils.metrics import regression_metrics
    from visualize.plots import generate_all_figures

    set_seed(config.SEED)
    feats = config.ALL_LOG_FEATURES
    train_df = df[df["well_id"].isin(train_wells)].copy()
    test_df = df[df["well_id"].isin(test_wells)].copy()
    depth_col = config.DEPTH_COL if config.DEPTH_COL in train_df.columns else None

    x_scaler = StandardScaler1D().fit(train_df[feats].to_numpy(np.float64))
    y_scaler = StandardScaler1D().fit(train_df[[config.TARGET]].to_numpy(np.float64))
    for frame in (train_df, test_df):
        frame[feats] = x_scaler.transform(frame[feats].to_numpy(np.float64))
        frame[config.TARGET] = y_scaler.transform(
            frame[[config.TARGET]].to_numpy(np.float64)
        ).ravel()

    xw_tr, yw_tr, wid_tr, dep_tr = build_window_arrays_from_df(
        train_df, feats, None, config.TARGET, config.TOC_SEQ_LEN, config.TOC_STRIDE, "end",
        depth_col=depth_col,
    )
    xw_te, yw_te, wid_te, dep_te = build_window_arrays_from_df(
        test_df, feats, None, config.TARGET, config.TOC_SEQ_LEN, config.TOC_STRIDE, "end",
        depth_col=depth_col,
    )
    idx = np.arange(len(xw_tr))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=config.SEED)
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

    model = PDCN_DRCA(in_channels=len(feats), **config.TOC_PDCN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.TOC_TRAIN["lr"])
    crit = nn.MSELoss()
    best, state = float("inf"), None
    for ep in range(1, config.TOC_TRAIN["epochs"] + 1):
        tr = train_one_epoch(model, train_loader, opt, crit, device, desc=f"Direct {ep}")
        va = eval_regression(model, val_loader, device, crit)
        print(f"[Direct] epoch {ep:03d} train={tr:.6f} val={va['loss']:.6f}")
        if va["loss"] < best:
            best = va["loss"]
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if state:
        model.load_state_dict(state)

    te = eval_regression(model, test_loader, device, crit)
    pred = y_scaler.inverse_transform(te["pred"].numpy().reshape(-1, 1)).ravel()
    true = y_scaler.inverse_transform(te["true"].numpy().reshape(-1, 1)).ravel()
    metrics = regression_metrics(true, pred)
    print("[Direct] Test metrics:", metrics)
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    test_pred = pd.DataFrame(
        {
            "Dataset": "Test",
            "well_id": wid_te,
            "Pseudo_Depth": dep_te,
            "TOC_Actual": true,
            "TOC_Predicted": pred,
            "Residual": true - pred,
            "Absolute_Error": np.abs(true - pred),
        }
    )
    test_pred.to_csv(config.RESULT_DIR / "toc_direct_predictions.csv", index=False)
    feature_df = df.copy()
    if config.DEPTH_COL in feature_df.columns:
        feature_df = feature_df.rename(columns={config.DEPTH_COL: "Pseudo_Depth"})
    generate_all_figures(
        pred_df=test_pred,
        out_dir=config.RESULT_DIR,
        metrics=metrics,
        feature_df=feature_df,
        feature_cols=feats,
        prefix="toc_direct",
    )
    save_checkpoint(
        config.CHECKPOINT_DIR / "pdcn_drca_direct.pt", model, meta={"metrics": metrics}
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Well-log TOC prediction with PDCN-DRCA")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "swbm", "twcm", "toc", "direct"],
        help="Pipeline stage to run",
    )
    parser.add_argument("--device", type=str, default=config.DEVICE)
    args = parser.parse_args()

    set_seed(config.SEED)
    device = resolve_device(args.device)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)

    df, train_wells, test_wells = prepare_dataframe()
    all_wells = train_wells + test_wells

    if args.stage == "direct":
        metrics = run_direct_toc(df, train_wells, test_wells, device)
        (config.RESULT_DIR / "metrics_direct.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        return

    swbm_pack = None
    twcms = None

    if args.stage in ("all", "swbm", "twcm", "toc"):
        if args.stage in ("all", "swbm"):
            swbm, swbm_pack = train_swbm(df, train_wells, device)
        else:
            from models.swbm import SourceWellBaselineModel
            from data.preprocess import StandardScaler1D

            ckpt_path = config.CHECKPOINT_DIR / "swbm_best.pt"
            payload = torch.load(ckpt_path, map_location=device)
            swbm = SourceWellBaselineModel(
                in_channels=len(config.SWBM_INPUT_FEATURES),
                out_channels=len(config.SWBM_OUTPUT_FEATURES),
                **config.SWBM_PDCN,
            ).to(device)
            swbm.load_state_dict(payload["model"])
            x_scaler = StandardScaler1D()
            y_scaler = StandardScaler1D()
            x_scaler.load_state_dict(payload["meta"]["x_scaler"])
            y_scaler.load_state_dict(payload["meta"]["y_scaler"])
            swbm_pack = {"x_scaler": x_scaler, "y_scaler": y_scaler}

        if args.stage == "swbm":
            return

        if args.stage in ("all", "twcm", "toc"):
            if args.stage == "all" or args.stage == "twcm" or (
                args.stage == "toc" and not list(config.CHECKPOINT_DIR.glob("twcm_well_*.pt"))
            ):
                twcms = train_all_twcms(
                    swbm,
                    df,
                    all_wells,
                    swbm_pack["x_scaler"],
                    swbm_pack["y_scaler"],
                    device,
                )
            else:
                from models.twcm import TargetWellCalibratedModel

                twcms = {}
                for wid in all_wells:
                    path = config.CHECKPOINT_DIR / f"twcm_well_{wid}.pt"
                    twcm = TargetWellCalibratedModel(
                        swbm=swbm,
                        in_features=len(config.SWBM_INPUT_FEATURES),
                        out_features=len(config.SWBM_OUTPUT_FEATURES),
                        lrcb_hidden=config.LRCB["hidden_dim"],
                        lrcb_dropout=config.LRCB["dropout"],
                    ).to(device)
                    payload = torch.load(path, map_location=device)
                    twcm.lrcb.load_state_dict(payload["model"])
                    twcms[wid] = twcm

        if args.stage == "twcm":
            return

        if args.stage in ("all", "toc"):
            _, toc_pack = train_toc_model(
                df,
                twcms,
                swbm_pack["x_scaler"],
                swbm_pack["y_scaler"],
                train_wells,
                test_wells,
                device,
            )
            (config.RESULT_DIR / "metrics_toc.json").write_text(
                json.dumps(toc_pack["metrics"], indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
