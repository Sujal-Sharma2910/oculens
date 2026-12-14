"""
OcuLens AI v3.1 — Dedicated Retinal Image Quality Models (Correction 6).

Preserves native dataset quality taxonomies without unsupported auto-conversions:
  1. `BRSETMultiAxisIQANet`: 4-output multi-label sigmoid model predicting BRSET's
     original four quality dimensions (`focus`, `illumination`, `image_field`, `artifacts`).
  2. `EyeQThreeClassIQANet`: 3-class softmax model preserving EyeQ's original
     quality categories (`Good`, `Usable`, `Reject`).

Strictly isolated from diagnostic glaucoma labels.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None


BRSET_IQA_AXES = ("focus", "illumination", "image_field", "artifacts")
EYEQ_IQA_CLASSES = ("Good", "Usable", "Reject")
IQA_CLASSES = EYEQ_IQA_CLASSES  # Backward-compatible alias


class BRSETMultiAxisIQANet(nn.Module):
    """4-output multi-label sigmoid classifier for BRSET's native 4 quality dimensions."""

    def __init__(self, architecture: str = "resnet34", pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is required for BRSETMultiAxisIQANet.")
        self.architecture = architecture
        self.axes = BRSET_IQA_AXES
        self.backbone = timm.create_model(architecture, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features, len(BRSET_IQA_AXES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class EyeQThreeClassIQANet(nn.Module):
    """3-class softmax classifier for EyeQ's native Good / Usable / Reject taxonomy."""

    def __init__(self, architecture: str = "resnet34", pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is required for EyeQThreeClassIQANet.")
        self.architecture = architecture
        self.classes = EYEQ_IQA_CLASSES
        self.backbone = timm.create_model(architecture, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features, len(EYEQ_IQA_CLASSES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


OcuLensIQANet = EyeQThreeClassIQANet  # Backward-compatible alias
