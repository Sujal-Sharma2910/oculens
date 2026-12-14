"""
OcuLens AI — Retinal Anatomical Intelligence: Optic Disc, Optic Cup, vCDR & ISNT Geometry.

Medical Terminology Guide (for ML Engineers):
  - Optic Disc (OD): Circular/oval region where the optic nerve exits the retina.
  - Optic Cup (OC): Brighter central depression inside the optic disc.
  - Vertical Cup-to-Disc Ratio (vCDR): Vertical height of the optic cup divided by
    the vertical height of the optic disc. Progressive glaucomatous optic neuropathy
    typically thins the neuroretinal rim, enlarging the cup and increasing vCDR.
  - Neuroretinal Rim & ISNT Rule: The tissue between the cup boundary and disc
    boundary. In healthy eyes, rim thickness commonly follows Inferior >= Superior
    >= Nasal >= Temporal (ISNT), though normal anatomical variation exists.

Safety Rule:
  Anatomical measurements MUST only be reported when produced by a segmentation
  model trained and validated on genuine OD/OC masks (e.g., REFUGE, Chákṣu,
  PAPILA, G1020, RIM-ONE DL). Never fabricate measurements.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _vertical_span(mask: np.ndarray) -> int:
    rows = np.where(mask > 0)[0]
    if rows.size == 0:
        return 0
    return int(rows.max() - rows.min() + 1)


def _horizontal_span(mask: np.ndarray) -> int:
    cols = np.where(mask > 0)[1]
    if cols.size == 0:
        return 0
    return int(cols.max() - cols.min() + 1)


def compute_optic_disc_morphology(
    od_mask: np.ndarray,
    oc_mask: np.ndarray,
    eye_laterality: str = "unknown",
) -> Dict[str, object]:
    """
    Compute validated morphological measurements from binary OD and OC masks.
    Note: OC pixels are intersected with OD pixels to guarantee anatomical consistency.
    """
    od = (np.asarray(od_mask) > 0).astype(np.uint8)
    oc = ((np.asarray(oc_mask) > 0) & (od > 0)).astype(np.uint8)

    od_area = int(od.sum())
    oc_area = int(oc.sum())
    if od_area == 0:
        return {"valid": False, "reason": "Empty optic disc mask."}

    od_v = _vertical_span(od)
    oc_v = _vertical_span(oc)
    od_h = _horizontal_span(od)
    oc_h = _horizontal_span(oc)

    vcdr = oc_v / float(max(od_v, 1))
    hcdr = oc_h / float(max(od_h, 1))
    acdr = oc_area / float(max(od_area, 1))

    # Superior & Inferior rim thickness estimates along vertical bounding span
    od_rows = np.where(od > 0)[0]
    oc_rows = np.where(oc > 0)[0]
    if oc_rows.size > 0:
        superior_rim_px = int(max(0, oc_rows[0] - od_rows[0]))
        inferior_rim_px = int(max(0, od_rows[-1] - oc_rows[-1]))
    else:
        superior_rim_px = od_v // 2
        inferior_rim_px = od_v - superior_rim_px

    return {
        "valid": True,
        "eye_laterality": eye_laterality,
        "od_area_px": od_area,
        "oc_area_px": oc_area,
        "neuroretinal_rim_area_px": od_area - oc_area,
        "od_vertical_px": od_v,
        "oc_vertical_px": oc_v,
        "vcdr": round(float(vcdr), 4),
        "hcdr": round(float(hcdr), 4),
        "acdr": round(float(acdr), 4),
        "superior_rim_px": superior_rim_px,
        "inferior_rim_px": inferior_rim_px,
        "note": "Research anatomical measurement derived from segmentation masks; not a clinical diagnosis.",
    }
