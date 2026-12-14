"""
OcuLens AI — Phase 7: Native PyTorch Grad-CAM & Border-Attention Sanity Auditor.

Note: Grad-CAM highlights image regions that influenced the model's logit score.
It does NOT prove biological causality or identify a confirmed clinical lesion.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """Architecture-agnostic Grad-CAM supporting ResNet, EfficientNet, and ConvNeXt."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _inp, out) -> None:
        self._activations = out.detach()

    def _save_gradients(self, _module, _grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor) -> np.ndarray:
        """Return a normalized 2D Grad-CAM map in [0, 1] matching input spatial size."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = input_tensor.requires_grad_(True)
        logit = self.model(x)
        logit.sum().backward()

        acts = self._activations
        grads = self._gradients
        if acts is None or grads is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        h, w = input_tensor.shape[-2], input_tensor.shape[-1]
        return cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def overlay_gradcam_on_rgb(rgb_uint8: np.ndarray, cam_01: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over a preprocessed uint8 RGB fundus image."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * np.clip(cam_01, 0.0, 1.0)), cv2.COLORMAP_TURBO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def audit_border_attention_fraction(cam_01: np.ndarray, border_width_frac: float = 0.08) -> Dict[str, float]:
    """
    Sanity check whether Grad-CAM energy leaks into the black camera border
    instead of focusing on interior retinal structures.
    """
    h, w = cam_01.shape
    bh = max(1, int(round(h * border_width_frac)))
    bw = max(1, int(round(w * border_width_frac)))
    border_mask = np.ones((h, w), dtype=bool)
    border_mask[bh : h - bh, bw : w - bw] = False
    total = float(cam_01.sum()) + 1e-8
    border_share = float(cam_01[border_mask].sum() / total)
    return {
        "border_attention_fraction": round(border_share, 4),
        "border_shortcut_warning": border_share > 0.25,
    }
