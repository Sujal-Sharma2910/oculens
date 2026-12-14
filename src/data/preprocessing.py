"""
OcuLens AI — Phase 2: Reproducible Retinal Fundus Preprocessing Pipeline.

Guarantees identical preprocessing during training, validation, external testing,
and FastAPI/Streamlit inference. Supports controlled ablations on FOV border
cropping, CLAHE contrast normalization, and input resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class PreprocessConfig:
    image_size: int = 384
    crop_fov: bool = True
    fov_threshold: int = 10
    apply_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    normalize_imagenet: bool = True


def crop_retinal_fov(rgb: np.ndarray, threshold: int = 10, min_area_ratio: float = 0.05) -> np.ndarray:
    """
    Detect the retinal field-of-view foreground and tightly remove dead black borders
    without clipping optic nerve head or peripheral retinal pixels.
    Falls back to the original image if no valid foreground mask is found.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {rgb.shape}")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    if mask.mean() < min_area_ratio:
        return rgb

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Guard against degenerate crops
    if (rmax - rmin) < 16 or (cmax - cmin) < 16:
        return rgb
    return rgb[rmin : rmax + 1, cmin : cmax + 1]


def resize_with_aspect_pad(rgb: np.ndarray, target_size: int = 384) -> np.ndarray:
    """Resize preserving aspect ratio and pad symmetrically with black border."""
    h, w = rgb.shape[:2]
    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def apply_lab_clahe(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE strictly on the luminance (L) channel in CIE LAB space to avoid color artifacts."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_fundus_rgb(rgb: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Return processed uint8 RGB image (H, W, 3) suitable for visualization or tensor conversion."""
    img = rgb.copy()
    if cfg.crop_fov:
        img = crop_retinal_fov(img, threshold=cfg.fov_threshold)
    img = resize_with_aspect_pad(img, target_size=cfg.image_size)
    if cfg.apply_clahe:
        img = apply_lab_clahe(img, clip_limit=cfg.clahe_clip_limit, tile_grid=cfg.clahe_tile_grid)
    return img


def to_model_tensor_np(rgb_uint8: np.ndarray, normalize_imagenet: bool = True) -> np.ndarray:
    """Convert processed uint8 HWC RGB image to float32 CHW array."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    if normalize_imagenet:
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))
