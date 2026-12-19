"""Inference and Grad-CAM helpers for trained vehicle classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.config import IMG_SIZE, MODELS_DIR
from src.data.augmentation import get_eval_transforms
from src.evaluation.gradcam import GradCAM, overlay_cam_on_image
from src.inference.class_names import format_label, load_class_names
from src.models.efficientnet import build_efficientnet_b0
from src.models.mobilenet import build_mobilenet_v2
from src.models.vit import build_vit

SUPPORTED_MODELS: tuple[str, ...] = ("efficientnet_b0", "mobilenetv2", "vit")


def load_model(
    model_name: str,
    models_dir: Path = MODELS_DIR,
    device: torch.device | None = None,
) -> tuple[nn.Module, list[str]]:
    """Load trained model weights and canonical class names for inference."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name={model_name!r}. Choose from {SUPPORTED_MODELS}."
        )

    class_names = load_class_names()
    num_classes = len(class_names)
    resolved_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt_path = Path(models_dir) / model_name / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if model_name == "vit":
        try:
            import timm  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "ViT-B/16 checkpoint was trained with timm. "
                "Install timm to run ViT inference: pip install timm"
            ) from exc
        model = build_vit(num_classes=num_classes, pretrained=False)
    elif model_name == "efficientnet_b0":
        model = build_efficientnet_b0(num_classes=num_classes, pretrained=False)
    else:
        model = build_mobilenet_v2(num_classes=num_classes, pretrained=False)

    ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=True)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model = model.to(resolved_device)
    model.eval()
    return model, class_names


def _to_rgb_image(img_or_path: Image.Image | str | Path) -> Image.Image:
    if isinstance(img_or_path, Image.Image):
        return img_or_path.convert("RGB")
    with Image.open(img_or_path) as img:
        return img.convert("RGB")


@torch.no_grad()
def predict_image(
    model: nn.Module,
    img_or_path: Image.Image | str | Path,
    class_names: list[str],
    top_k: int = 3,
    device: torch.device | None = None,
    img_size: int = IMG_SIZE,
) -> list[dict[str, Any]]:
    """Predict top-k classes with probabilities for a single image."""
    resolved_device = device or next(model.parameters()).device
    rgb_img = _to_rgb_image(img_or_path)
    eval_tf = get_eval_transforms(img_size)
    inp = eval_tf(rgb_img).unsqueeze(0).to(resolved_device)

    logits = model(inp)
    probs = torch.softmax(logits, dim=1)[0].cpu()
    k = min(top_k, len(class_names))
    top_probs, top_idxs = torch.topk(probs, k=k)

    results: list[dict[str, Any]] = []
    for prob, idx in zip(top_probs.tolist(), top_idxs.tolist()):
        cls = class_names[idx]
        results.append(
            {
                "label": cls,
                "display_label": format_label(cls),
                "probability": float(prob),
            }
        )
    return results


def predict_with_gradcam(
    model: nn.Module,
    model_name: str,
    img_or_path: Image.Image | str | Path,
    class_names: list[str],
    top_k: int = 3,
    device: torch.device | None = None,
    img_size: int = IMG_SIZE,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    """Predict top-k classes and optionally compute a Grad-CAM RGB overlay."""
    resolved_device = device or next(model.parameters()).device
    rgb_img = _to_rgb_image(img_or_path)
    preds = predict_image(
        model=model,
        img_or_path=rgb_img,
        class_names=class_names,
        top_k=top_k,
        device=resolved_device,
        img_size=img_size,
    )

    if model_name not in {"efficientnet_b0", "mobilenetv2"} or not preds:
        return preds, None

    top_idx = class_names.index(preds[0]["label"])
    eval_tf = get_eval_transforms(img_size)
    inp = eval_tf(rgb_img).unsqueeze(0).to(resolved_device)
    rgb_resized = np.asarray(
        rgb_img.resize((img_size, img_size), Image.Resampling.BILINEAR)
    )

    gradcam = GradCAM(model, target_layer=model.features[-1])
    try:
        cam = gradcam.generate(inp, class_idx=top_idx)
        overlay = overlay_cam_on_image(rgb_resized, cam, alpha=0.45)
    finally:
        gradcam.remove_hooks()

    return preds, overlay
