"""Vision Transformer (ViT) model builder using timm with torchvision fallback."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models import ViT_B_16_Weights


def build_vit(
    num_classes: int = 7,
    model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build ViT classifier via timm, falling back to torchvision vit_b_16."""
    try:
        import timm

        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
        )
        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("head"):
                    param.requires_grad = False
        return model
    except ImportError:
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=weights)
        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("heads"):
                    param.requires_grad = False
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        return model
