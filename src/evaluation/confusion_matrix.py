"""Confusion matrix visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import FIGURES_DIR


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    title: str = "Normalized Confusion Matrix — EfficientNet-B0 (Test Set)",
    save_path: Path = FIGURES_DIR / "confusion_matrix.png",
) -> Path:
    """Plot row-normalized confusion matrix annotated with percentages and counts."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    cm_norm = cm_arr / row_sums

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_norm[i, j] * 100:.1f}%\n({cm_arr[i, j]})"

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Recall (Row-normalized)"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
