"""Grad-CAM visualization for EfficientNet-B0 on representative test examples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.config import CLASS_NAMES, FIGURES_DIR, IMG_SIZE, MODELS_DIR, PROCESSED_DATA_DIR
from src.data.augmentation import get_eval_transforms
from src.models.efficientnet import build_efficientnet_b0


class GradCAM:
    """Compute Grad-CAM saliency maps for a CNN target layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Generate a [0, 1] Grad-CAM heatmap matching input_tensor spatial size."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[0, class_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=False)[0]
        cam = torch.relu(cam).cpu().numpy()

        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam


def overlay_cam_on_image(
    rgb_np: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend JET heatmap onto an RGB uint8 image."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_np.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _select_examples(
    records: list[dict[str, Any]],
    max_correct: int = 4,
    max_errors: int = 4,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    # Prioritize key confusion pairs for error examples
    priority_pairs = [
        ("truck", "fire_truck"),
        ("fire_truck", "truck"),
        ("car", "bus"),
        ("car", "ambulance"),
        ("bus", "truck"),
        ("ambulance", "car"),
    ]
    errors = [r for r in records if r["true_label"] != r["pred_label"]]
    for t_cls, p_cls in priority_pairs:
        for r in errors:
            if len(selected) >= max_errors:
                break
            if r["idx"] not in used_indices and r["true_label"] == t_cls and r["pred_label"] == p_cls:
                selected.append(r)
                used_indices.add(r["idx"])
    for r in errors:
        if len(selected) >= max_errors:
            break
        if r["idx"] not in used_indices:
            selected.append(r)
            used_indices.add(r["idx"])

    # Prioritize high-confidence correct predictions across distinct key classes
    correct = sorted(
        [r for r in records if r["true_label"] == r["pred_label"]],
        key=lambda x: -x["conf"],
    )
    for target_cls in ["fire_truck", "truck", "ambulance", "car"]:
        for r in correct:
            if len(selected) >= max_errors + max_correct:
                break
            if r["idx"] not in used_indices and r["true_label"] == target_cls:
                selected.append(r)
                used_indices.add(r["idx"])
                break

    for r in correct:
        if len(selected) >= max_errors + max_correct:
            break
        if r["idx"] not in used_indices:
            selected.append(r)
            used_indices.add(r["idx"])

    return selected


def run_efficientnet_test_inference_and_gradcam(
    model_path: Path = MODELS_DIR / "efficientnet_b0" / "best_model.pth",
    test_dir: Path = PROCESSED_DATA_DIR / "test",
    save_path: Path = FIGURES_DIR / "gradcam_examples.png",
    img_size: int = IMG_SIZE,
    device: torch.device | None = None,
) -> Path:
    """Run EfficientNet-B0 on test set and plot Grad-CAM for correct & misclassified images."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_efficientnet_b0(num_classes=len(CLASS_NAMES), pretrained=False)
    ckpt = torch.load(model_path, map_location=resolved_device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(resolved_device)
    model.eval()

    eval_tf = get_eval_transforms(img_size)
    test_ds = ImageFolder(test_dir, transform=eval_tf)
    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    records: list[dict[str, Any]] = []
    offset = 0
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(resolved_device))
            probs = torch.softmax(logits, dim=1).cpu()
            confs, preds = probs.max(dim=1)
            for i in range(len(targets)):
                ds_idx = offset + i
                t_idx = int(targets[i].item())
                p_idx = int(preds[i].item())
                records.append(
                    {
                        "idx": ds_idx,
                        "path": test_ds.samples[ds_idx][0],
                        "true_idx": t_idx,
                        "pred_idx": p_idx,
                        "true_label": CLASS_NAMES[t_idx],
                        "pred_label": CLASS_NAMES[p_idx],
                        "conf": float(confs[i].item()),
                    }
                )
            offset += len(targets)

    chosen = _select_examples(records, max_correct=4, max_errors=4)
    gradcam = GradCAM(model, target_layer=model.features[-1])

    n_items = len(chosen)
    cols = 4
    rows = int(np.ceil(n_items / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    try:
        for ax_idx, rec in enumerate(chosen):
            with Image.open(rec["path"]) as img:
                rgb_img = img.convert("RGB")
                rgb_resized = np.asarray(
                    rgb_img.resize((img_size, img_size), Image.Resampling.BILINEAR)
                )
                inp = eval_tf(rgb_img).unsqueeze(0).to(resolved_device)

            cam = gradcam.generate(inp, class_idx=rec["pred_idx"])
            overlay = overlay_cam_on_image(rgb_resized, cam, alpha=0.45)

            is_ok = rec["true_label"] == rec["pred_label"]
            status_tag = "OK" if is_ok else "ERR"
            color = "green" if is_ok else "crimson"

            ax = axes_flat[ax_idx]
            ax.imshow(overlay)
            ax.set_title(
                f"[{status_tag}] True: {rec['true_label']}\nPred: {rec['pred_label']} ({rec['conf']*100:.1f}%)",
                fontsize=10,
                color=color,
            )
            ax.axis("off")

        for j in range(n_items, len(axes_flat)):
            axes_flat[j].axis("off")
    finally:
        gradcam.remove_hooks()

    fig.suptitle(
        "EfficientNet-B0 Grad-CAM: Misclassified Priority Pairs & High-Confidence Correct Samples",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout(h_pad=3.5)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
