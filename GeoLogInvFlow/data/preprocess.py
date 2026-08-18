"""
Well-log loading and standardization.

- Curve-name alias mapping (e.g. RS -> R25)
- Missing / infinite value handling and depth sorting
- Z-score standardization
- Split a single well into pseudo-wells for SWBM + LRCB calibration
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _normalize_columns(df: pd.DataFrame, aliases: Optional[Dict[str, Sequence[str]]] = None) -> pd.DataFrame:
    """Strip column names and map aliases to canonical curve names."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if not aliases:
        return out

    rename_map = {}
    cols = set(out.columns)
    for canonical, alts in aliases.items():
        if canonical in cols:
            continue
        for alt in alts:
            if alt in cols:
                rename_map[alt] = canonical
                break
    if rename_map:
        out = out.rename(columns=rename_map)
        print(f"[Data] Curve alias mapping: {rename_map}")
    return out


def validate_required_columns(
    df: pd.DataFrame,
    depth_col: str,
    feature_cols: Sequence[str],
    target_col: str,
) -> None:
    required = [depth_col, *feature_cols, target_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def load_well_dataframe(
    path: Path,
    aliases: Optional[Dict[str, Sequence[str]]] = None,
    depth_col: str = "Pseudo_Depth",
    sort_by_depth: bool = True,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    df = _normalize_columns(df, aliases=aliases)
    df = df.replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        print(f"[Data] Dropped rows with missing/infinite values: {dropped}")

    if sort_by_depth and depth_col in df.columns:
        df = df.sort_values(depth_col).reset_index(drop=True)

    return df


def assign_pseudo_wells(
    df: pd.DataFrame,
    n_wells: int,
    depth_col: str = "Pseudo_Depth",
    well_col: str = "well_id",
    well_name: Optional[str] = None,
) -> pd.DataFrame:
    """Split one continuous depth profile into n_wells equal segments."""
    out = df.copy()
    if well_col in out.columns and out[well_col].nunique() > 1:
        return out

    n = len(out)
    if n == 0:
        raise ValueError("Empty dataframe; cannot assign pseudo-wells.")
    n_wells = max(1, min(int(n_wells), n))
    edges = np.linspace(0, n, n_wells + 1, dtype=int)
    well_ids = np.empty(n, dtype=int)
    for i in range(n_wells):
        well_ids[edges[i] : edges[i + 1]] = i + 1
    out[well_col] = well_ids
    if well_name is not None:
        out["well_name"] = well_name
    if depth_col in out.columns:
        out = out.sort_values([well_col, depth_col]).reset_index(drop=True)
    return out


class StandardScaler1D:
    """Per-feature Z-score; fit on training data only."""

    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "StandardScaler1D":
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None
        return (x - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None
        return x * self.std_ + self.mean_

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {"mean": self.mean_, "std": self.std_}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        self.mean_ = np.asarray(state["mean"])
        self.std_ = np.asarray(state["std"])


def select_low_toc_mask(
    toc: np.ndarray,
    quantile: float = 0.20,
) -> np.ndarray:
    """Select low-TOC samples used as inorganic / baseline intervals."""
    thr = np.quantile(toc, quantile)
    return toc <= thr


def split_wells(
    well_ids: Sequence[int],
    train_ratio: float = 0.7,
) -> Tuple[List[int], List[int]]:
    """Split unique well IDs into train and test sets."""
    unique = sorted(set(int(w) for w in well_ids))
    n_train = max(1, int(round(len(unique) * train_ratio)))
    n_train = min(n_train, len(unique) - 1) if len(unique) > 1 else 1
    return unique[:n_train], unique[n_train:]
