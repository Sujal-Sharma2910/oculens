"""
OcuLens AI — Structured Ophthalmic Research Report Builder (Part 1.7).

Combines image-quality intelligence, calibrated glaucoma screening, optional
validated anatomical OD/OC & vCDR measurements, Grad-CAM explainability, and
uncertainty/abstention into a standardized research report dictionary.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.inference.predictor import RESEARCH_DISCLAIMER


def build_research_report(
    image_id: str,
    screening_result: Dict[str, Any],
    anatomical_result: Optional[Dict[str, Any]] = None,
    segmentation_validated: bool = False,
) -> Dict[str, Any]:
    """
    Generate a structured research report.
    Strictly omits anatomical/vCDR claims unless `segmentation_validated=True`.
    """
    anat_section: Dict[str, Any]
    if segmentation_validated and anatomical_result and anatomical_result.get("valid"):
        anat_section = {
            "status": "validated_segmentation_available",
            "vcdr": anatomical_result.get("vcdr"),
            "hcdr": anatomical_result.get("hcdr"),
            "acdr": anatomical_result.get("acdr"),
            "od_area_px": anatomical_result.get("od_area_px"),
            "oc_area_px": anatomical_result.get("oc_area_px"),
            "neuroretinal_rim_area_px": anatomical_result.get("neuroretinal_rim_area_px"),
        }
    else:
        anat_section = {
            "status": "not_available_unvalidated",
            "message": "Anatomical OD/OC and vCDR measurements are withheld until a validated segmentation checkpoint is loaded.",
        }

    return {
        "report_schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "image_identifier": image_id,
        "image_quality_assessment": screening_result.get("quality_diagnostics", {}),
        "screening_prediction": {
            "category": screening_result.get("category"),
            "calibrated_probability_rg": screening_result.get("calibrated_probability"),
            "abstain": screening_result.get("abstain"),
            "abstention_reasons": screening_result.get("abstention_reasons", []),
        },
        "anatomical_analysis": anat_section,
        "uncertainty": screening_result.get("uncertainty", {}),
        "explainability": {
            "method": "Grad-CAM",
            "overlay_available": screening_result.get("gradcam_overlay_png_base64") is not None,
            "border_audit": screening_result.get("gradcam_border_audit"),
            "limitation": "Saliency heatmaps highlight regions affecting the model logit and do NOT prove a biological lesion.",
        },
        "model_version": screening_result.get("model_metadata", {}),
        "limitations": [
            "Experimental research screening prototype; NOT a clinical diagnostic system.",
            "Screening labels (referable vs non-referable glaucoma) are not equivalent to clinical OCT/visual-field diagnoses.",
            "Performance may degrade under unseen camera hardware, severe media opacity, or ungradable acquisitions.",
        ],
        "disclaimer": RESEARCH_DISCLAIMER,
    }
