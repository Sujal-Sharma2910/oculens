"""
OcuLens AI — Phases 3-5: Binary Classification Loss Functions.

Supports controlled comparisons across:
  - Standard Binary Cross-Entropy (bce)
  - Positive-Weighted BCE (weighted_bce)
  - Binary Focal Loss (focal)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLossWithLogits(nn.Module):
    """Numerically stable binary focal loss operating on raw logits."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    loss_name: str = "weighted_bce",
    pos_weight: float = 8.0,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    device: str = "cpu",
) -> nn.Module:
    name = loss_name.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if name == "focal":
        return BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss '{loss_name}'. Choose from: bce, weighted_bce, focal.")
