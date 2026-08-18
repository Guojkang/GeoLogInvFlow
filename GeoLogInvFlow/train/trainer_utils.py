from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from tqdm import tqdm


def move_batch(batch, device):
    if len(batch) == 2:
        x, y = batch
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True), None
    x, y, wid = batch
    return (
        x.to(device, non_blocking=True),
        y.to(device, non_blocking=True),
        wid.to(device, non_blocking=True),
    )


@torch.no_grad()
def eval_regression(model, loader, device, criterion) -> Dict[str, float]:
    model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    for batch in loader:
        x, y, _ = move_batch(batch, device)
        out = model(x)
        loss = criterion(out, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs
        preds.append(out.detach().cpu())
        trues.append(y.detach().cpu())
    return {
        "loss": total_loss / max(n, 1),
        "pred": torch.cat(preds, 0) if preds else torch.empty(0),
        "true": torch.cat(trues, 0) if trues else torch.empty(0),
    }


def train_one_epoch(model, loader, optimizer, criterion, device, desc: str = "train"):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        x, y, _ = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs
        pbar.set_postfix(loss=f"{loss.item():.5f}")
    return total_loss / max(n, 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    meta: Optional[dict] = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)
