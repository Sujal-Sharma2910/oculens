"""
OcuLens AI — Phase 2/5: Realistic Ophthalmic Fundus Augmentations.

Simulates real-world acquisition variation (illumination, contrast, gamma, mild
color shifts, small camera rotation/translation/scale, optical defocus blur, and
JPEG compression) while avoiding destructive warps that distort optic-disc anatomy.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class AugmentationPolicy:
    name: str = "realistic_fundus_v1"
    hflip_prob: float = 0.5          # Horizontal flip mirrors OD/OS anatomy plausibly
    max_rotation_deg: float = 12.0
    max_translate_frac: float = 0.04
    scale_range: tuple = (0.94, 1.06)
    brightness_range: tuple = (0.85, 1.15)
    contrast_range: tuple = (0.85, 1.15)
    gamma_range: tuple = (0.88, 1.12)
    color_shift_std: float = 0.03
    blur_prob: float = 0.2
    jpeg_prob: float = 0.25
    jpeg_quality_range: tuple = (55, 95)


def apply_fundus_augmentation(
    rgb_uint8: np.ndarray,
    policy: AugmentationPolicy,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply anatomically safe stochastic augmentations to a preprocessed uint8 RGB image."""
    img = rgb_uint8.copy()
    h, w = img.shape[:2]

    if rng.random() < policy.hflip_prob:
        img = np.ascontiguousarray(img[:, ::-1, :])

    angle = float(rng.uniform(-policy.max_rotation_deg, policy.max_rotation_deg))
    scale = float(rng.uniform(*policy.scale_range))
    tx = float(rng.uniform(-policy.max_translate_frac, policy.max_translate_frac) * w)
    ty = float(rng.uniform(-policy.max_translate_frac, policy.max_translate_frac) * h)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    # Photometric shifts (brightness, contrast, gamma, mild channel gain)
    f = img.astype(np.float32) / 255.0
    brightness = float(rng.uniform(*policy.brightness_range))
    contrast = float(rng.uniform(*policy.contrast_range))
    gamma = float(rng.uniform(*policy.gamma_range))

    f = np.clip((f - 0.5) * contrast + 0.5, 0.0, 1.0)
    f = np.clip(f * brightness, 0.0, 1.0)
    f = np.power(np.clip(f, 1e-6, 1.0), gamma)

    if policy.color_shift_std > 0:
        gains = rng.normal(1.0, policy.color_shift_std, size=(1, 1, 3)).astype(np.float32)
        f = np.clip(f * gains, 0.0, 1.0)

    img = (f * 255.0).round().astype(np.uint8)

    if rng.random() < policy.blur_prob:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), sigmaX=float(rng.uniform(0.4, 1.2)))

    if rng.random() < policy.jpeg_prob:
        q = int(rng.integers(policy.jpeg_quality_range[0], policy.jpeg_quality_range[1] + 1))
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = np.array(Image.open(buf).convert("RGB"))

    return img
