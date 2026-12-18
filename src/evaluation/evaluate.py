"""Model comparison summary and training curve visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.config import FIGURES_DIR, MODELS_DIR

DEFAULT_MODEL_ORDER: list[str] = [
    "hog_svm",
    "custom_cnn",
    "mobilenetv2",
    "efficientnet_b0",
    "vit",
]

DISPLAY_NAMES: dict[str, str] = {
    "hog_svm": "HOG + LinearSVC",
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
    "vit": "ViT-B/16",
}


def count_checkpoint_params(model_dir: Path) -> int | None:
    """Count learnable parameters from best_model.pth without requiring timm."""
    pth = model_dir / "best_model.pth"
    if not pth.exists():
        return None
    ckpt = torch.load(pth, map_location="cpu", weights_only=True)
    sd = ckpt.get("model_state_dict", ckpt)
    if not isinstance(sd, dict):
        return None
    return int(
        sum(
            v.numel()
            for k, v in sd.items()
            if isinstance(v, torch.Tensor)
            and "running_" not in k
            and "num_batches_tracked" not in k
        )
    )


def _artifact_size_mb(model_dir: Path) -> float | None:
    for fname in ("best_model.pth", "hog_svm_pipeline.joblib"):
        fp = model_dir / fname
        if fp.exists():
            return round(fp.stat().st_size / (1024**2), 2)
    return None


def load_all_model_summaries(
    models_dir: Path = MODELS_DIR,
    model_names: list[str] = DEFAULT_MODEL_ORDER,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load metrics.json and history.json for all trained models."""
    rows: list[dict[str, Any]] = []
    metrics_by_model: dict[str, dict[str, Any]] = {}
    histories_by_model: dict[str, list[dict[str, Any]]] = {}

    for name in model_names:
        m_dir = models_dir / name
        metrics_path = m_dir / "metrics.json"
        if not metrics_path.exists():
            continue

        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics_by_model[name] = data

        hist_path = m_dir / "history.json"
        if hist_path.exists():
            histories_by_model[name] = json.loads(
                hist_path.read_text(encoding="utf-8")
            )

        tm = data["test_metrics"]
        ft = tm["per_class"]["fire_truck"]
        tr = tm["per_class"]["truck"]

        rows.append(
            {
                "model_key": name,
                "model": DISPLAY_NAMES.get(name, name),
                "params": count_checkpoint_params(m_dir),
                "size_mb": _artifact_size_mb(m_dir),
                "best_epoch": data.get("best_epoch"),
                "val_macro_f1": data.get("best_val_macro_f1"),
                "test_accuracy": tm["accuracy"],
                "test_macro_f1": tm["macro_f1"],
                "fire_truck_f1": ft["f1"],
                "fire_truck_recall": ft["recall"],
                "truck_f1": tr["f1"],
                "truck_recall": tr["recall"],
            }
        )

    df = pd.DataFrame(rows)
    return df, metrics_by_model, histories_by_model


def plot_training_curves(
    histories: dict[str, list[dict[str, Any]]],
    save_path: Path = FIGURES_DIR / "training_curves.png",
) -> Path:
    """Plot training/validation loss and validation Macro F1 curves for DL models."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {
        "custom_cnn": "#1f77b4",
        "mobilenetv2": "#ff7f0e",
        "efficientnet_b0": "#2ca02c",
        "vit": "#d62728",
    }

    for name, hist in histories.items():
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        va_loss = [h["val_loss"] for h in hist]
        va_f1 = [h["val_macro_f1"] for h in hist]
        label = DISPLAY_NAMES.get(name, name)
        c = colors.get(name)

        axes[0].plot(epochs, tr_loss, linestyle="--", alpha=0.55, color=c, label=f"{label} (train)")
        axes[0].plot(epochs, va_loss, linestyle="-", linewidth=2, color=c, label=f"{label} (val)")
        axes[1].plot(epochs, va_f1, marker="o", markersize=3, linewidth=2, color=c, label=label)

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_title("Validation Macro F1-Score")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
