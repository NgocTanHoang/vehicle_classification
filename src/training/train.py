"""Shared PyTorch training, AMP, and evaluation loop."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.config import CLASS_NAMES, IMG_SIZE, OUTPUT_DIR, PROCESSED_DATA_DIR, SEED
from src.data.augmentation import get_eval_transforms, get_train_transforms
from src.training.callbacks import EarlyStopping, ModelCheckpoint
from src.training.metrics import compute_classification_metrics


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(
    processed_dir: Path = PROCESSED_DATA_DIR,
    img_size: int = IMG_SIZE,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, ImageFolder]:
    """Build train, val, and test DataLoaders from ImageFolder directories."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_ds = ImageFolder(
        processed_dir / "train",
        transform=get_train_transforms(img_size),
    )
    val_ds = ImageFolder(
        processed_dir / "val",
        transform=get_eval_transforms(img_size),
    )
    test_ds = ImageFolder(
        processed_dir / "test",
        transform=get_eval_transforms(img_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, train_ds


def _amp_autocast(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast(device_type="cuda", enabled=True)
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def _create_grad_scaler(device: torch.device, use_amp: bool):
    enabled = bool(use_amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _amp_autocast(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        running_loss += float(loss.item()) * bs
        total_samples += bs

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str] = CLASS_NAMES,
    use_amp: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Evaluate model on a DataLoader and return (avg_loss, metrics_dict)."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with _amp_autocast(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        bs = targets.size(0)
        running_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    avg_loss = running_loss / max(total_samples, 1)
    metrics = compute_classification_metrics(all_targets, all_preds, class_names)
    return avg_loss, metrics


def train_and_evaluate(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor | None = None,
    epochs: int = 20,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    output_root: Path = OUTPUT_DIR,
    device: torch.device | None = None,
    use_amp: bool = True,
    class_names: list[str] = CLASS_NAMES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Full training + validation + test evaluation loop saving best artifacts."""
    set_seed(seed)
    resolved_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = model.to(resolved_device)

    save_dir = Path(output_root) / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = save_dir / "best_model.pth"

    weight_tensor = class_weights.to(resolved_device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = _create_grad_scaler(resolved_device, use_amp)

    checkpoint = ModelCheckpoint(best_model_path, monitor="val_macro_f1", mode="max")
    early_stopping = EarlyStopping(patience=patience, mode="max")

    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, resolved_device, use_amp
        )
        val_loss, val_metrics = evaluate_model(
            model, val_loader, criterion, resolved_device, class_names, use_amp
        )
        scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        val_macro_f1 = float(val_metrics["macro_f1"])
        val_acc = float(val_metrics["accuracy"])

        saved = checkpoint.step(
            val_macro_f1,
            model,
            epoch,
            extra={"model_name": model_name, "class_names": list(class_names)},
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "lr": current_lr,
            }
        )
        mark = "*" if saved else ""
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f} {mark}"
        )

        if early_stopping.step(val_macro_f1):
            print(f"[{model_name}] Early stopping triggered at epoch {epoch}.")
            break

    if best_model_path.exists():
        ckpt = torch.load(best_model_path, map_location=resolved_device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_metrics = evaluate_model(
        model, test_loader, criterion, resolved_device, class_names, use_amp
    )

    summary = {
        "model_name": model_name,
        "best_epoch": checkpoint.best_epoch,
        "best_val_macro_f1": checkpoint.best_score,
        "test_loss": round(float(test_loss), 4),
        "test_metrics": test_metrics,
        "artifacts": {
            "best_model": str(best_model_path),
            "history": str(save_dir / "history.json"),
            "metrics": str(save_dir / "metrics.json"),
        },
    }

    (save_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (save_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
