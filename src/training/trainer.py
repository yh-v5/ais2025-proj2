from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.common import ensure_dir


@dataclass
class TrainState:
    epoch: int
    best_val_loss: float
    epochs_no_improve: int


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return float(correct) / float(targets.numel())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn: nn.Module,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0
    for inputs, targets in tqdm(loader, desc="train", leave=False, disable=True):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()

        bs = inputs.size(0)
        total_loss += float(loss.item()) * bs
        total_acc += _accuracy(logits.detach(), targets) * bs
        total_samples += bs

    return total_loss / max(1, total_samples), total_acc / max(1, total_samples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0
    for inputs, targets in tqdm(loader, desc="val", leave=False, disable=True):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss = loss_fn(logits, targets)

        bs = inputs.size(0)
        total_loss += float(loss.item()) * bs
        total_acc += _accuracy(logits, targets) * bs
        total_samples += bs

    return total_loss / max(1, total_samples), total_acc / max(1, total_samples)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    patience: int,
    min_delta: float,
    checkpoints_dir: str | Path,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_desc: Optional[str] = None,
) -> Dict[str, float]:
    ensure_dir(checkpoints_dir)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    state = TrainState(epoch=0, best_val_loss=float("inf"), epochs_no_improve=0)
    best_path = Path(checkpoints_dir) / "best.pt"
    last_path = Path(checkpoints_dir) / "last.pt"
    history: list[Dict[str, float]] = []

    epoch_iter = range(1, epochs + 1)
    pbar = None
    if progress_desc is not None:
        pbar = tqdm(epoch_iter, desc=progress_desc, dynamic_ncols=True)
        epoch_iter = pbar

    for epoch in epoch_iter:
        state.epoch = epoch
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, loss_fn)
        val_loss, val_acc = evaluate(model, val_loader, device, loss_fn)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
            }
        )

        # Handle NaN/Inf losses: stop training and fall back to last valid state
        if not torch.isfinite(torch.as_tensor(val_loss)):
            if log_fn is not None:
                log_fn("Non-finite validation loss encountered. Stopping training and using last checkpoint.")
            else:
                print("Non-finite validation loss encountered. Stopping training and using last checkpoint.")
            break

        improved = (state.best_val_loss - val_loss) > min_delta
        if improved:
            state.best_val_loss = val_loss
            state.epochs_no_improve = 0
            torch.save({"epoch": epoch, "model": model.state_dict()}, best_path)
        else:
            state.epochs_no_improve += 1

        torch.save({"epoch": epoch, "model": model.state_dict()}, last_path)

        msg = (
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc*100:.2f}% | "
            f"no_improve={state.epochs_no_improve}"
        )
        if pbar is not None:
            pbar.set_postfix(
                tr_loss=f"{train_loss:.3f}",
                va_loss=f"{val_loss:.3f}",
                tr_acc=f"{train_acc*100:.1f}",
                va_acc=f"{val_acc*100:.1f}",
            )
        if log_fn is not None:
            log_fn(msg)
        else:
            print(msg)

        if state.epochs_no_improve >= patience:
            if log_fn is not None:
                log_fn("Early stopping triggered.")
            else:
                print("Early stopping triggered.")
            break

    if pbar is not None:
        pbar.close()

    # Prefer best checkpoint if it exists, otherwise fall back to last
    ckpt_path = None
    if best_path.exists():
        ckpt_path = best_path
    elif last_path.exists():
        ckpt_path = last_path

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        best_val_loss, best_val_acc = evaluate(model, val_loader, device, loss_fn)
        best_val_loss_f = float(best_val_loss)
        best_val_acc_f = float(best_val_acc)
    else:
        if history:
            best_val_loss_f = float(history[-1]["val_loss"])
            best_val_acc_f = float(history[-1]["val_acc"])
        else:
            best_val_loss_f = float("nan")
            best_val_acc_f = 0.0

    return {
        "best_val_loss": best_val_loss_f,
        "best_val_acc": best_val_acc_f,
        "epochs_trained": float(state.epoch),
        "history": history,
    }


