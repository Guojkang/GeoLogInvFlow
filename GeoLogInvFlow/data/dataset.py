"""
Build well-log samples with sliding windows along depth.

SWBM: window length L, stride S=L/2, equal-length input/output mapping.
TOC regression (PDCN-DRCA): shorter windows, stride 1, label = TOC at window end.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def make_windows(
    x: np.ndarray,
    y: Optional[np.ndarray],
    seq_len: int,
    stride: int,
    mode: str = "seq2seq",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Args:
        x: [T, C]
        y: [T, C_out] or [T]
        mode:
          - seq2seq: y windows [N, L, C_out]
          - end:     label at window end [N] or [N, ...]
    """
    t = len(x)
    if t < seq_len:
        return np.empty((0, seq_len, x.shape[1])), None

    xs, ys = [], []
    for i in range(0, t - seq_len + 1, stride):
        xs.append(x[i : i + seq_len])
        if y is not None:
            if mode == "seq2seq":
                ys.append(y[i : i + seq_len])
            elif mode == "end":
                ys.append(y[i + seq_len - 1])
            else:
                raise ValueError(f"Unknown mode: {mode}")
    x_arr = np.stack(xs, axis=0)
    y_arr = np.stack(ys, axis=0) if y is not None else None
    return x_arr, y_arr


class SlidingWindowDataset(Dataset):
    """Convert windows to Conv1d layout [C, L].

    x_windows: [N, L, C]
    y_windows: [N, L, C_out] or [N]
    """

    def __init__(
        self,
        x_windows: np.ndarray,
        y_windows: np.ndarray,
        well_ids: Optional[np.ndarray] = None,
    ):
        assert len(x_windows) == len(y_windows)
        self.x = torch.from_numpy(x_windows.astype(np.float32))
        self.y = torch.from_numpy(y_windows.astype(np.float32))
        self.well_ids = (
            None if well_ids is None else torch.from_numpy(well_ids.astype(np.int64))
        )

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = self.x[idx].transpose(0, 1)  # [C, L]
        y = self.y[idx]
        if y.ndim == 2:
            y = y.transpose(0, 1)  # [C_out, L]
        if self.well_ids is None:
            return x, y
        return x, y, self.well_ids[idx]


def build_window_arrays_from_df(
    df,
    input_cols: Sequence[str],
    output_cols: Optional[Sequence[str]],
    target_col: Optional[str],
    seq_len: int,
    stride: int,
    mode: str,
    well_col: str = "well_id",
    well_filter: Optional[Sequence[int]] = None,
    depth_col: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build windows per well to avoid cross-well sequence mixing.

    Returns:
        x_windows, y_windows, well_ids, end_depths
        end_depths is the depth at each window end (NaN if no depth column).
    """
    sub = df if well_filter is None else df[df[well_col].isin(well_filter)]
    xs, ys, wids, depths = [], [], [], []
    for wid, g in sub.groupby(well_col, sort=True):
        x = g[list(input_cols)].to_numpy(dtype=np.float64)
        if mode == "seq2seq":
            assert output_cols is not None
            y = g[list(output_cols)].to_numpy(dtype=np.float64)
        else:
            assert target_col is not None
            y = g[target_col].to_numpy(dtype=np.float64)
        xw, yw = make_windows(x, y, seq_len=seq_len, stride=stride, mode=mode)
        if len(xw) == 0:
            continue
        xs.append(xw)
        ys.append(yw)
        wids.append(np.full(len(xw), int(wid), dtype=np.int64))
        if depth_col is not None and depth_col in g.columns:
            d = g[depth_col].to_numpy(dtype=np.float64)
            end_d = np.array(
                [d[i + seq_len - 1] for i in range(0, len(d) - seq_len + 1, stride)],
                dtype=np.float64,
            )
        else:
            end_d = np.full(len(xw), np.nan, dtype=np.float64)
        depths.append(end_d)
    if not xs:
        return (
            np.empty((0, seq_len, len(input_cols))),
            np.empty((0,)),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    return (
        np.concatenate(xs, 0),
        np.concatenate(ys, 0),
        np.concatenate(wids, 0),
        np.concatenate(depths, 0),
    )


def build_dataloaders(
    train_ds: Dataset,
    val_ds: Optional[Dataset],
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = None
    if val_ds is not None and len(val_ds) > 0:
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    return train_loader, val_loader
