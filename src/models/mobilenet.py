"""MobileNetV2 transfer learning model builder."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


def build_mobilenet_v2(
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Build MobileNetV2 with a custom classification head."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model
