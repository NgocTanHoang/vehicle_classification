"""On-the-fly torchvision transforms (letterbox + quality robustness) and imbalance helpers."""

from __future__ import annotations

import io
import random
from collections import Counter
from typing import Sequence

import torch
from PIL import Image, ImageFilter
from torch.utils.data import WeightedRandomSampler
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

LETTERBOX_FILL: tuple[int, int, int] = (114, 114, 114)


def letterbox_image(
    img: Image.Image,
    size: int = IMG_SIZE,
    fill: tuple[int, int, int] = LETTERBOX_FILL,
) -> Image.Image:
    """Resize preserving aspect ratio so max(w, h) == size, then pad symmetrically."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w == size and h == size:
        return rgb
    scale = size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size), fill)
    paste_x = (size - new_w) // 2
    paste_y = (size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


class LetterboxPad:
    """PIL transform: aspect-preserving resize + symmetric pad to (size, size)."""

    def __init__(
        self,
        size: int = IMG_SIZE,
        fill: tuple[int, int, int] = LETTERBOX_FILL,
    ) -> None:
        self.size = int(size)
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox_image(img, size=self.size, fill=self.fill)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size}, fill={self.fill})"


class RandomJPEGCompression:
    """Randomly re-encode PIL image as JPEG to reduce compression-artifact shortcuts."""

    def __init__(
        self,
        quality_range: tuple[int, int] = (40, 95),
        p: float = 0.5,
    ) -> None:
        self.quality_range = quality_range
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(quality_range={self.quality_range}, p={self.p})"
        )


class RandomBlurOrDownscale:
    """Randomly apply mild Gaussian blur or downscale-upscale for resolution robustness."""

    def __init__(
        self,
        p: float = 0.25,
        blur_radius_range: tuple[float, float] = (0.3, 1.2),
        downscale_range: tuple[float, float] = (0.5, 0.85),
    ) -> None:
        self.p = float(p)
        self.blur_radius_range = blur_radius_range
        self.downscale_range = downscale_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        rgb = img.convert("RGB")
        if random.random() < 0.5:
            radius = random.uniform(*self.blur_radius_range)
            return rgb.filter(ImageFilter.GaussianBlur(radius=radius))
        w, h = rgb.size
        scale = random.uniform(*self.downscale_range)
        small_w = max(16, int(round(w * scale)))
        small_h = max(16, int(round(h * scale)))
        down = rgb.resize((small_w, small_h), Image.Resampling.BILINEAR)
        return down.resize((w, h), Image.Resampling.BILINEAR)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p})"


def get_train_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Return letterbox + quality-robustness augmentation pipeline for training."""
    return transforms.Compose(
        [
            LetterboxPad(size=img_size, fill=LETTERBOX_FILL),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                scale=(0.85, 1.0),
                fill=LETTERBOX_FILL,
            ),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            RandomJPEGCompression(quality_range=(40, 95), p=0.5),
            RandomBlurOrDownscale(p=0.25),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Return deterministic letterbox evaluation pipeline for val/test/inference."""
    return transforms.Compose(
        [
            LetterboxPad(size=img_size, fill=LETTERBOX_FILL),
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
