#!/usr/bin/env python3
"""
OcuLens AI — Stage-2 OD/OC U-Net Anatomical Post-Processing Utility (v4.0.1).

Fixes two failure modes on wide-field / OOD fundus scans:
  1. Stray peripheral mask islands (keeps single anatomical Optic Disc + hole fill).
  2. Bright top/bottom FOV rim lens reflections (e.g. wide-field 4288x2848 IDRiD scans)
     by scoring connected components on circularity, aspect ratio, and border proximity
     so elongated rim crescents are rejected in favor of the circular Optic Disc.
  3. Constrains Optic Cup (OC) strictly inside the cleaned Optic Disc.

Usage:
  python experiments/exp006/od_oc_postprocess.py --apply-to-backend
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def _largest_component(mask_u8: np.ndarray, min_area: int = 16) -> np.ndarray:
    binary = (mask_u8 > 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    if int(stats[best_idx, cv2.CC_STAT_AREA]) < min_area:
        return np.zeros_like(binary)
    return (labels == best_idx).astype(np.uint8)


def _best_optic_disc_component(mask_u8: np.ndarray, min_area: int = 32) -> np.ndarray:
    """Select the most anatomically plausible Optic Disc component.

    Penalizes elongated crescent artifacts touching the image/FOV rim (aspect ratio > 2.2
    or low circularity) when a compact circular interior candidate exists.
    """
    binary = (mask_u8 > 0).astype(np.uint8)
    h, w = binary.shape[:2]
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        return binary

    margin_y = max(4, int(round(0.06 * h)))
    margin_x = max(4, int(round(0.06 * w)))

    best_idx = -1
    best_score = -1.0

    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = max(1, int(stats[idx, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(stats[idx, cv2.CC_STAT_HEIGHT]))
        aspect = max(bw / bh, bh / bw)

        comp = (labels == idx).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = float(sum(cv2.arcLength(c, True) for c in contours))
        circularity = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-6 else 0.0
        circularity = max(0.05, min(1.0, circularity))

        touches_border = (
            y <= margin_y
            or (y + bh) >= (h - margin_y)
            or x <= margin_x
            or (x + bw) >= (w - margin_x)
        )

        # Strong penalty for elongated rim-glare crescents hugging the top/bottom/side edge
        elongation_penalty = 0.15 if aspect > 2.2 else (0.55 if aspect > 1.7 else 1.0)
        border_penalty = 0.20 if (touches_border and (aspect > 1.6 or circularity < 0.55)) else (
            0.70 if touches_border else 1.0
        )

        score = float(area) * (circularity ** 1.5) * elongation_penalty * border_penalty
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return np.zeros_like(binary)
    return (labels == best_idx).astype(np.uint8)


def _fill_holes(mask_u8: np.ndarray) -> np.ndarray:
    binary = (mask_u8 > 0).astype(np.uint8)
    if not binary.any():
        return binary
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled


def clean_od_oc_masks(od_mask: np.ndarray, oc_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce single circular interior Optic Disc + disc-constrained single Optic Cup."""
    od_clean = _fill_holes(_best_optic_disc_component(od_mask, min_area=32))
    oc_inside = ((oc_mask > 0) & (od_clean > 0)).astype(np.uint8)
    oc_clean = _fill_holes(_largest_component(oc_inside, min_area=8))
    return od_clean, oc_clean


def patch_backend_model_manager(model_manager_path: Path) -> bool:
    if not model_manager_path.exists():
        raise FileNotFoundError(f"Not found: {model_manager_path}")

    src = model_manager_path.read_text(encoding="utf-8")
    if "clean_od_oc_masks" in src:
        print(f"[SKIP] {model_manager_path} already uses clean_od_oc_masks.")
        return False

    target = (
        "        od_mask = (probs[0] >= 0.5).astype(np.uint8)\n"
        "        oc_mask = (probs[1] >= 0.5).astype(np.uint8)\n"
        "        morphology = compute_optic_disc_morphology(od_mask, oc_mask)"
    )
    replacement = (
        "        from experiments.exp006.od_oc_postprocess import clean_od_oc_masks\n\n"
        "        od_mask = (probs[0] >= 0.5).astype(np.uint8)\n"
        "        oc_mask = (probs[1] >= 0.5).astype(np.uint8)\n"
        "        od_mask, oc_mask = clean_od_oc_masks(od_mask, oc_mask)\n"
        "        morphology = compute_optic_disc_morphology(od_mask, oc_mask)"
    )
    if target not in src:
        raise RuntimeError("Could not locate expected OD/OC threshold lines in model_manager.py.")

    backup = model_manager_path.with_suffix(".py.bak")
    shutil.copy2(model_manager_path, backup)
    model_manager_path.write_text(src.replace(target, replacement, 1), encoding="utf-8")
    print(f"[PATCHED] {model_manager_path} (backup saved to {backup.name})")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply Stage-2 OD/OC U-Net cleanup patch.")
    parser.add_argument("--apply-to-backend", action="store_true")
    parser.add_argument("--model-manager", type=Path, default=Path("backend/app/ml/model_manager.py"))
    args = parser.parse_args()

    if args.apply_to_backend:
        patch_backend_model_manager(args.model_manager)
    else:
        # Test 1: stray peripheral islands
        od = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(od, (185, 115), 21, 1, -1)  # true optic disc (~1385 px)
        cv2.circle(od, (25, 25), 5, 1, -1)     # stray island
        # Test 2: elongated bright top-rim lens reflection (~2400 px > disc area!)
        cv2.ellipse(od, (128, 12), (76, 10), 0, 0, 360, 1, -1)

        oc = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(oc, (185, 115), 9, 1, -1)
        cv2.ellipse(oc, (128, 12), (40, 5), 0, 0, 360, 1, -1)  # false cup in top glare

        od_c, oc_c = clean_od_oc_masks(od, oc)
        assert od_c[12, 128] == 0, "Failed to reject top-rim glare crescent!"
        assert od_c[25, 25] == 0, "Failed to reject stray island!"
        assert od_c[115, 185] == 1, "Failed to retain circular optic disc!"
        assert oc_c[12, 128] == 0 and oc_c[115, 185] == 1, "Failed to constrain cup inside true disc!"
        print("Self-test PASSED: stray islands AND top-rim glare crescent rejected; circular OD/OC retained.")
