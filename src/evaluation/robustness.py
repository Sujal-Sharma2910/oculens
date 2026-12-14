"""
OcuLens AI — Phase 6: Dedicated Corruption & Domain-Shift Robustness Suite.

Applies 8 controlled, non-destructive acquisition corruptions exclusively to
held-out test images at evaluation time (NEVER added to training data).
"""

from __future__ import annotations

import io
from typing import Callable, Dict

import cv2
import numpy as np
from PIL import Image


def corrupt_brightness(rgb: np.ndarray, factor: float = 0.7) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def corrupt_contrast(rgb: np.ndarray, factor: float = 0.65) -> np.ndarray:
    f = rgb.astype(np.float32) / 255.0
    return (np.clip((f - 0.5) * factor + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)


def corrupt_gaussian_blur(rgb: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (7, 7), sigmaX=sigma)


def corrupt_jpeg(rgb: np.ndarray, quality: int = 25) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def corrupt_color_shift(rgb: np.ndarray, gains=(1.15, 0.92, 0.85)) -> np.ndarray:
    g = np.array(gains, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(rgb.astype(np.float32) * g, 0, 255).astype(np.uint8)


def corrupt_resolution_drop(rgb: np.ndarray, downscale: float = 0.4) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(16, int(w * downscale)), max(16, int(h * downscale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def corrupt_sensor_noise(rgb: np.ndarray, std: float = 14.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, std, size=rgb.shape).astype(np.float32)
    return np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def get_robustness_suite() -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Return the 8-condition robustness evaluation suite."""
    return {
        "clean": lambda x: x,
        "brightness_low": lambda x: corrupt_brightness(x, factor=0.70),
        "brightness_high": lambda x: corrupt_brightness(x, factor=1.30),
        "contrast_low": lambda x: corrupt_contrast(x, factor=0.60),
        "gaussian_blur": lambda x: corrupt_gaussian_blur(x, sigma=2.0),
        "jpeg_q25": lambda x: corrupt_jpeg(x, quality=25),
        "color_shift": lambda x: corrupt_color_shift(x, gains=(1.15, 0.92, 0.85)),
        "resolution_drop_40pct": lambda x: corrupt_resolution_drop(x, downscale=0.40),
        "sensor_noise": lambda x: corrupt_sensor_noise(x, std=14.0),
    }
