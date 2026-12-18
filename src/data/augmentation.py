"""On-the-fly torchvision transforms and class-imbalance helpers."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import torch
from torch.utils.data import WeightedRandomSampler
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def get_train_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Return on-the-fly data augmentation pipeline for training split."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Return deterministic evaluation pipeline for validation/test splits."""
    resize_size = int(round(img_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def compute_class_weights(
    targets: Sequence[int],
    num_classes: int | None = None,
) -> torch.Tensor:
    """Compute inverse-frequency class weights: N / (K * count_k)."""
    if len(targets) == 0:
        raise ValueError("targets must not be empty")

    counts = Counter(int(t) for t in targets)
    k = num_classes if num_classes is not None else (max(counts.keys()) + 1)
    total = float(len(targets))

    weights = []
    for cls_idx in range(k):
        cnt = counts.get(cls_idx, 0)
        weights.append(total / (k * cnt) if cnt > 0 else 0.0)

    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(targets: Sequence[int]) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler to balance class sampling during training."""
    class_weights = compute_class_weights(targets)
    sample_weights = torch.tensor(
        [float(class_weights[int(t)]) for t in targets],
        dtype=torch.double,
    )
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
