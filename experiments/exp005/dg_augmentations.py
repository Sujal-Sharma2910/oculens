"""
OcuLens AI — EXP005 Experiment B: Anatomically Safe Photometric Domain-Generalization Augmentations.

Design rules grounded in prior OcuLens ablations:
  - Strictly NO vertical flips (vertical flips degraded PAPILA AUROC on exp003).
  - Preserves dead black FOV borders so illumination/color shifts never light up background pixels.
  - Simulates cross-camera acquisition variation: color temperature (warm/cool), HSV saturation,
    uneven retinal illumination gradient, gamma/contrast/brightness, mild sensor noise, blur, JPEG.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PhotometricDGPolicy:
    name: str = "exp005_photometric_dg_v1"
    hflip_prob: float = 0.5
    vflip_prob: float = 0.0  # Explicitly locked at 0.0 (prior ablation proved vflip hurts OOD)
    max_rotation_deg: float = 15.0
    max_translate_frac: float = 0.05
    scale_range: Tuple[float, float] = (0.90, 1.10)
    brightness_range: Tuple[float, float] = (0.78, 1.22)
    contrast_range: Tuple[float, float] = (0.78, 1.22)
    gamma_range: Tuple[float, float] = (0.78, 1.25)
    color_temp_strength: float = 0.12     # Warm/cool R-vs-B shift
    saturation_range: Tuple[float, float] = (0.80, 1.22)
    illumination_grad_prob: float = 0.40
    illumination_grad_strength: float = 0.18
    sensor_noise_prob: float = 0.30
    sensor_noise_std: float = 0.015
    blur_prob: float = 0.25
    jpeg_prob: float = 0.30
    jpeg_quality_range: Tuple[int, int] = (50, 95)


def apply_photometric_dg_augmentation(
    rgb_uint8: np.ndarray,
    policy: PhotometricDGPolicy,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply anatomically safe geometric + cross-camera photometric augmentations."""
    if policy.vflip_prob > 0.0:
        raise ValueError("Vertical flips are disabled in EXP005 due to verified OOD degradation.")

    img = rgb_uint8.copy()
    h, w = img.shape[:2]

    # 1. Geometric (horizontal flip mirrors OD/OS plausibly; small affine jitter)
    if rng.random() < policy.hflip_prob:
        img = np.ascontiguousarray(img[:, ::-1, :])

    angle = float(rng.uniform(-policy.max_rotation_deg, policy.max_rotation_deg))
    scale = float(rng.uniform(*policy.scale_range))
    tx = float(rng.uniform(-policy.max_translate_frac, policy.max_translate_frac) * w)
    ty = float(rng.uniform(-policy.max_translate_frac, policy.max_translate_frac) * h)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    img = cv2.warpAffine(
        img, mat, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    # Preserve black FOV mask so background never gets tinted
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    fg_mask = (gray > 5).astype(np.float32)[:, :, None]

    # 2. Brightness, contrast, gamma
    f = img.astype(np.float32) / 255.0
    brightness = float(rng.uniform(*policy.brightness_range))
    contrast = float(rng.uniform(*policy.contrast_range))
    gamma = float(rng.uniform(*policy.gamma_range))

    f = np.clip((f - 0.5) * contrast + 0.5, 0.0, 1.0)
    f = np.clip(f * brightness, 0.0, 1.0)
    f = np.power(np.clip(f, 1e-6, 1.0), gamma)

    # 3. Camera color temperature shift (warm <-> cool)
    if policy.color_temp_strength > 0:
        dt = float(rng.uniform(-policy.color_temp_strength, policy.color_temp_strength))
        gains = np.array([1.0 + dt, 1.0 + 0.15 * dt, 1.0 - dt], dtype=np.float32).reshape(1, 1, 3)
        f = np.clip(f * gains, 0.0, 1.0)

    # 4. Saturation shift in HSV
    sat_scale = float(rng.uniform(*policy.saturation_range))
    if abs(sat_scale - 1.0) > 1e-3:
        hsv = cv2.cvtColor((f * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0.0, 255.0)
        f = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    # 5. Uneven retinal illumination gradient (simulates off-axis flash / camera optics)
    if rng.random() < policy.illumination_grad_prob:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(w - 1, 1)) * 2.0 - 1.0
        yy = (yy / max(h - 1, 1)) * 2.0 - 1.0
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        grad = np.cos(theta) * xx + np.sin(theta) * yy
        strength = float(rng.uniform(0.05, policy.illumination_grad_strength))
        illum = (1.0 + strength * grad)[:, :, None]
        f = np.clip(f * illum, 0.0, 1.0)

    # 6. Mild camera sensor noise
    if rng.random() < policy.sensor_noise_prob:
        noise = rng.normal(0.0, policy.sensor_noise_std, size=f.shape).astype(np.float32)
        f = np.clip(f + noise, 0.0, 1.0)

    # Re-zero dead FOV border
    f = f * fg_mask
    img = (f * 255.0).round().astype(np.uint8)

    # 7. Mild optical defocus blur
    if rng.random() < policy.blur_prob:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), sigmaX=float(rng.uniform(0.4, 1.3)))

    # 8. JPEG compression artifacts
    if rng.random() < policy.jpeg_prob:
        q = int(rng.integers(policy.jpeg_quality_range[0], policy.jpeg_quality_range[1] + 1))
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = np.array(Image.open(buf).convert("RGB"))

    return img
