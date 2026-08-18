"""
TOC prediction visualization.

Outputs:
  1) Depth profile
  2) Crossplot + residual plot
  3) Predicted-vs-actual fit scatter
  4) Heatmaps (2D density / depth-residual / correlation)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec

STYLE = {
    "figure.facecolor": "#F7F8FA",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#C8CDD5",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
}

COLORS = {
    "actual": "#2F3542",
    "pred": "#2E86AB",
    "residual": "#C0392B",
    "scatter": "#4C72B0",
    "fit": "#E67E22",
}


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)


def _ensure_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Residual" not in out.columns:
        out["Residual"] = out["TOC_Actual"] - out["TOC_Predicted"]
    if "Absolute_Error" not in out.columns:
        out["Absolute_Error"] = np.abs(out["Residual"])
    depth_col = None
    for c in ("Pseudo_Depth", "depth", "Depth"):
        if c in out.columns:
            depth_col = c
            break
    if depth_col is None:
        out["Pseudo_Depth"] = np.arange(len(out), dtype=float)
        depth_col = "Pseudo_Depth"
    elif depth_col != "Pseudo_Depth":
        out["Pseudo_Depth"] = out[depth_col]
    return out


def _metrics_text(metrics: Optional[Dict[str, float]]) -> str:
    if not metrics:
        return ""
    parts = []
    for k in ("R2", "RMSE", "MAE"):
        if k in metrics:
            if k == "R2":
                parts.append(f"R²={metrics[k]:.4f}")
            else:
                parts.append(f"{k}={metrics[k]:.4f}")
    return "  |  ".join(parts)


def plot_depth_profile(
    df: pd.DataFrame,
    out_path: Path,
    metrics: Optional[Dict[str, float]] = None,
):
    """Depth profile: actual/predicted TOC and absolute error."""
    data = _ensure_cols(df).sort_values("Pseudo_Depth")
    depth = data["Pseudo_Depth"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 12), sharey=True, facecolor=STYLE["figure.facecolor"])
    axes[0].plot(data["TOC_Actual"], depth, color=COLORS["actual"], lw=1.0, label="Actual")
    axes[0].plot(data["TOC_Predicted"], depth, color=COLORS["pred"], lw=1.0, alpha=0.9, label="Predicted")
    axes[0].set_xlabel("TOC (wt%)")
    axes[0].set_title("TOC Profile", fontweight="bold")
    axes[0].legend(loc="best", fontsize=10)
    _style_ax(axes[0])

    axes[1].plot(data["Residual"], depth, color=COLORS["residual"], lw=0.9)
    axes[1].axvline(0, color="k", ls="--", lw=1.0)
    axes[1].set_xlabel("Residual (wt%)")
    axes[1].set_title("Residual vs Depth", fontweight="bold")
    _style_ax(axes[1])

    axes[2].fill_betweenx(depth, 0, data["Absolute_Error"], color=COLORS["residual"], alpha=0.35)
    axes[2].plot(data["Absolute_Error"], depth, color=COLORS["residual"], lw=0.8)
    axes[2].set_xlabel("Absolute Error (wt%)")
    axes[2].set_title("Abs Error vs Depth", fontweight="bold")
    _style_ax(axes[2])

    axes[0].set_ylim(depth.max(), depth.min())
    axes[0].set_ylabel("Depth (m)", fontweight="bold")
    fig.suptitle(f"Depth Profile  {_metrics_text(metrics)}", fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_crossplot_and_residual(
    df: pd.DataFrame,
    out_path: Path,
    metrics: Optional[Dict[str, float]] = None,
):
    """Crossplot (predicted vs actual) and residual plot."""
    data = _ensure_cols(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=STYLE["figure.facecolor"])

    ax = axes[0]
    ax.scatter(
        data["TOC_Actual"],
        data["TOC_Predicted"],
        s=16,
        alpha=0.45,
        c=COLORS["scatter"],
        edgecolors="none",
    )
    lo = float(min(data["TOC_Actual"].min(), data["TOC_Predicted"].min())) - 0.2
    hi = float(max(data["TOC_Actual"].max(), data["TOC_Predicted"].max())) + 0.2
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, label="1:1")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual TOC (wt%)")
    ax.set_ylabel("Predicted TOC (wt%)")
    ax.set_title("Crossplot: Actual vs Predicted", fontweight="bold")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    _style_ax(ax)

    ax = axes[1]
    ax.scatter(
        data["TOC_Predicted"],
        data["Residual"],
        s=16,
        alpha=0.45,
        c=COLORS["residual"],
        edgecolors="none",
    )
    ax.axhline(0, color="k", ls="--", lw=1.2)
    ax.set_xlabel("Predicted TOC (wt%)")
    ax.set_ylabel("Residual (Actual - Predicted) (wt%)")
    ax.set_title("Residual Plot", fontweight="bold")
    _style_ax(ax)

    fig.suptitle(f"Crossplot & Residual  {_metrics_text(metrics)}", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fit_scatter(
    df: pd.DataFrame,
    out_path: Path,
    metrics: Optional[Dict[str, float]] = None,
):
    """Predicted-vs-actual scatter with a least-squares fit line."""
    data = _ensure_cols(df)
    x = data["TOC_Actual"].to_numpy(dtype=float)
    y = data["TOC_Predicted"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor=STYLE["figure.facecolor"])
    ax.scatter(x, y, s=18, alpha=0.4, c=COLORS["scatter"], edgecolors="none", label="Samples")

    lo = float(min(x.min(), y.min())) - 0.2
    hi = float(max(x.max(), y.max())) + 0.2
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, label="1:1 Line")

    # Linear fit: Predicted = a * Actual + b
    coef = np.polyfit(x, y, 1)
    xx = np.linspace(lo, hi, 100)
    ax.plot(xx, coef[0] * xx + coef[1], color=COLORS["fit"], lw=2.0,
            label=f"Fit: y={coef[0]:.3f}x+{coef[1]:.3f}")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual TOC (wt%)")
    ax.set_ylabel("Predicted TOC (wt%)")
    ax.set_title(f"Fit Scatter  {_metrics_text(metrics)}", fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_aspect("equal")
    _style_ax(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(
    df: pd.DataFrame,
    out_path: Path,
    feature_df: Optional[pd.DataFrame] = None,
    feature_cols: Optional[Sequence[str]] = None,
    metrics: Optional[Dict[str, float]] = None,
):
    """
    Three heatmaps:
      (a) Actual-Predicted 2D density
      (b) Depth-residual color strip
      (c) Correlation heatmap (if log features are provided)
    """
    data = _ensure_cols(df).sort_values("Pseudo_Depth")
    fig = plt.figure(figsize=(16, 5.2), facecolor=STYLE["figure.facecolor"])
    gs = GridSpec(1, 3, figure=fig, wspace=0.28)

    # (a) 2D density
    ax0 = fig.add_subplot(gs[0, 0])
    hb = ax0.hexbin(
        data["TOC_Actual"],
        data["TOC_Predicted"],
        gridsize=35,
        cmap="YlOrRd",
        mincnt=1,
    )
    lo = float(min(data["TOC_Actual"].min(), data["TOC_Predicted"].min())) - 0.2
    hi = float(max(data["TOC_Actual"].max(), data["TOC_Predicted"].max())) + 0.2
    ax0.plot([lo, hi], [lo, hi], "k--", lw=1.2)
    ax0.set_xlim(lo, hi)
    ax0.set_ylim(lo, hi)
    ax0.set_xlabel("Actual TOC (wt%)")
    ax0.set_ylabel("Predicted TOC (wt%)")
    ax0.set_title("(a) Density Heatmap", fontweight="bold")
    fig.colorbar(hb, ax=ax0, fraction=0.046, pad=0.04, label="Count")
    _style_ax(ax0)

    # (b) Depth-residual strip
    ax1 = fig.add_subplot(gs[0, 1])
    depth = data["Pseudo_Depth"].to_numpy()
    residual = data["Residual"].to_numpy()
    # Thin-strip image: [1, N]
    img = residual[None, :]
    extent = [depth.min(), depth.max(), 0, 1]
    im = ax1.imshow(
        img,
        aspect="auto",
        cmap="RdBu_r",
        norm=Normalize(vmin=-np.percentile(np.abs(residual), 95), vmax=np.percentile(np.abs(residual), 95)),
        extent=extent,
        origin="lower",
    )
    ax1.set_yticks([])
    ax1.set_xlabel("Depth (m)")
    ax1.set_title("(b) Residual along Depth", fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Residual (wt%)")

    # (c) Correlation heatmap
    ax2 = fig.add_subplot(gs[0, 2])
    corr_df = pd.DataFrame(
        {
            "TOC_Actual": data["TOC_Actual"],
            "TOC_Predicted": data["TOC_Predicted"],
            "Residual": data["Residual"],
        }
    )
    if feature_df is not None and feature_cols:
        # Align by depth when possible
        feat = feature_df.copy()
        merge_on = None
        for c in ("Pseudo_Depth", "depth", "Depth"):
            if c in feat.columns and c in data.columns:
                merge_on = c
                break
        if merge_on is not None:
            merged = pd.merge(
                data[[merge_on, "TOC_Actual", "TOC_Predicted", "Residual"]],
                feat[[merge_on] + [c for c in feature_cols if c in feat.columns]],
                on=merge_on,
                how="inner",
            )
            use_cols = [c for c in feature_cols if c in merged.columns] + [
                "TOC_Actual",
                "TOC_Predicted",
                "Residual",
            ]
            corr_df = merged[use_cols]
        else:
            use_cols = [c for c in feature_cols if c in feat.columns]
            if use_cols and len(feat) == len(data):
                corr_df = pd.concat(
                    [feat[use_cols].reset_index(drop=True), corr_df.reset_index(drop=True)],
                    axis=1,
                )

    cmat = corr_df.corr()
    im2 = ax2.imshow(cmat.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(cmat.columns)))
    ax2.set_yticks(range(len(cmat.columns)))
    ax2.set_xticklabels(cmat.columns, rotation=45, ha="right", fontsize=9)
    ax2.set_yticklabels(cmat.columns, fontsize=9)
    ax2.set_title("(c) Correlation Heatmap", fontweight="bold")
    for i in range(cmat.shape[0]):
        for j in range(cmat.shape[1]):
            ax2.text(j, i, f"{cmat.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle(f"Heatmaps  {_metrics_text(metrics)}", fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    pred_df: pd.DataFrame,
    out_dir: Path,
    metrics: Optional[Dict[str, float]] = None,
    feature_df: Optional[pd.DataFrame] = None,
    feature_cols: Optional[Sequence[str]] = None,
    prefix: str = "toc",
) -> Dict[str, Path]:
    """Generate all result figures and return a path dict."""
    plt.rcParams.update(STYLE)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "depth_profile": out_dir / f"{prefix}_depth_profile.png",
        "crossplot_residual": out_dir / f"{prefix}_crossplot_residual.png",
        "fit_scatter": out_dir / f"{prefix}_fit_scatter.png",
        "heatmap": out_dir / f"{prefix}_heatmap.png",
    }
    plot_depth_profile(pred_df, paths["depth_profile"], metrics)
    plot_crossplot_and_residual(pred_df, paths["crossplot_residual"], metrics)
    plot_fit_scatter(pred_df, paths["fit_scatter"], metrics)
    plot_heatmaps(pred_df, paths["heatmap"], feature_df, feature_cols, metrics)

    print("[Viz] saved:")
    for k, p in paths.items():
        print(f"  - {k}: {p}")
    return paths
