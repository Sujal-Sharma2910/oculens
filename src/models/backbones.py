"""
OcuLens AI — Phases 3 & 4: Fair Multi-Backbone Binary Glaucoma Screening Models.

Supported architectures:
  - resnet50              (Phase 3 baseline)
  - efficientnet_b3       (Phase 4)
  - tf_efficientnetv2_s   (Phase 4)
  - convnext_tiny         (Phase 4)
  - convnext_small        (Phase 4, L4/A100 recommended)

All models:
  - Output a single raw logit for sigmoid binary classification (RG vs NRG).
  - Include an explicit Dropout head so Monte Carlo Dropout (T stochastic passes)
    can be enabled cleanly at inference time without affecting BatchNorm/LayerNorm.
  - Expose `get_gradcam_target_layer()` for architecture-agnostic Grad-CAM.
  - Explicitly disclose pretrained ImageNet weight provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None


SUPPORTED_ARCHITECTURES: Dict[str, Dict[str, str]] = {
    "resnet50": {
        "timm_name": "resnet50",
        "weight_source": "ImageNet-1K (timm/torchvision standard pretrained weights)",
        "family": "ResNet",
    },
    "efficientnet_b3": {
        "timm_name": "efficientnet_b3",
        "weight_source": "ImageNet-1K (timm standard pretrained weights)",
        "family": "EfficientNet",
    },
    "tf_efficientnetv2_s": {
        "timm_name": "tf_efficientnetv2_s.in21k_ft_in1k",
        "weight_source": "ImageNet-21K pretrain + ImageNet-1K fine-tune (timm)",
        "family": "EfficientNetV2",
    },
    "convnext_tiny": {
        "timm_name": "convnext_tiny.fb_in22k_ft_in1k_384",
        "weight_source": "ImageNet-22K pretrain + ImageNet-1K 384px fine-tune (timm)",
        "family": "ConvNeXt",
    },
    "convnext_small": {
        "timm_name": "convnext_small.fb_in22k_ft_in1k_384",
        "weight_source": "ImageNet-22K pretrain + ImageNet-1K 384px fine-tune (timm)",
        "family": "ConvNeXt",
    },
}


@dataclass(frozen=True)
class ModelSpec:
    architecture: str = "resnet50"
    pretrained: bool = True
    dropout: float = 0.3


class OcuLensScreeningNet(nn.Module):
    """Unified binary screening model with explicit MC-Dropout head & Grad-CAM hook."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is required to instantiate OcuLensScreeningNet. Run: pip install timm")
        if spec.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{spec.architecture}'. "
                f"Choose from: {sorted(SUPPORTED_ARCHITECTURES.keys())}"
            )
        self.spec = spec
        meta = SUPPORTED_ARCHITECTURES[spec.architecture]
        self.weight_source = meta["weight_source"] if spec.pretrained else "Random initialization (no pretrained weights)"
        self.backbone = timm.create_model(
            meta["timm_name"],
            pretrained=spec.pretrained,
            num_classes=0,
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features
        self.mc_dropout = nn.Dropout(p=spec.dropout)
        self.classifier = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        feats = self.mc_dropout(feats)
        return self.classifier(feats).squeeze(-1)

    def enable_mc_dropout(self) -> None:
        """Keep backbone in eval() (frozen BN/LN stats) while activating mc_dropout."""
        self.eval()
        self.mc_dropout.train()

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final spatial feature block for Grad-CAM across supported backbones."""
        arch = self.spec.architecture
        if arch == "resnet50":
            return self.backbone.layer4[-1]
        if arch in {"efficientnet_b3", "tf_efficientnetv2_s"}:
            return self.backbone.conv_head
        if arch in {"convnext_tiny", "convnext_small"}:
            return self.backbone.stages[-1].blocks[-1]
        raise ValueError(f"No Grad-CAM target layer registered for {arch}")

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.1) -> list:
        """Differential learning rates: lower LR on pretrained backbone, full LR on head."""
        return [
            {"params": list(self.backbone.parameters()), "lr": lr * backbone_lr_mult},
            {"params": list(self.classifier.parameters()), "lr": lr},
        ]


def build_model(architecture: str = "resnet50", pretrained: bool = True, dropout: float = 0.3) -> OcuLensScreeningNet:
    return OcuLensScreeningNet(ModelSpec(architecture=architecture, pretrained=pretrained, dropout=dropout))
