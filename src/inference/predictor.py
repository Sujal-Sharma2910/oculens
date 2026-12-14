"""
OcuLens AI v3 — Unified Integrated Inference Engine (Issue I).

Integrates independently validated modules without faking unvalidated capabilities:
  - Glaucoma screening (calibrated temperature scaling + MC-Dropout uncertainty + abstention)
  - Optional trained RIQA model (distinct from heuristic optical diagnostics)
  - Optional validated OD/OC U-Net segmentation -> vCDR & neuroretinal rim measurements
  - Grad-CAM saliency overlay + border-attention shortcut audit
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from src.training.recovery import safe_torch_load
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from src.data.validation import compute_basic_image_quality
from src.evaluation.calibration import binary_predictive_entropy, sigmoid_np
from src.segmentation.morphology import compute_optic_disc_morphology


RESEARCH_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH OUTPUT ONLY: OcuLens AI is an educational and research "
    "screening prototype. It is NOT a clinical diagnostic device and cannot replace "
    "comprehensive ophthalmic examination."
)


@dataclass
class AbstentionConfig:
    entropy_threshold: float = 0.45
    mc_std_threshold: float = 0.12
    min_laplacian_var: float = 12.0
    min_fg_fraction: float = 0.25


def encode_rgb_png_base64(rgb_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OcuLensPredictor:
    """Unified predictor loading screening checkpoint plus optional validated RIQA & OD/OC checkpoints."""

    def __init__(
        self,
        checkpoint_path: Path,
        iqa_checkpoint_path: Optional[Path] = None,
        seg_checkpoint_path: Optional[Path] = None,
        device: Optional[str] = None,
        mc_passes: int = 20,
        abstention_cfg: Optional[AbstentionConfig] = None,
    ) -> None:
        import torch
        from src.explainability.gradcam import GradCAM
        from src.models.backbones import build_model
        from src.models.iqa_model import IQA_CLASSES, OcuLensIQANet
        from src.segmentation.od_oc_unet import ODOCSegmentationUNet

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mc_passes = max(1, int(mc_passes))
        self.abstention_cfg = abstention_cfg or AbstentionConfig()

        ckpt = safe_torch_load(checkpoint_path, map_location=self.device)
        self.metadata: Dict[str, Any] = {
            "experiment_id": ckpt.get("experiment_id", "unknown"),
            "architecture": ckpt["architecture"],
            "weight_source": ckpt.get("weight_source", "disclosed_in_checkpoint"),
            "temperature": float(ckpt.get("temperature", 1.0)),
            "iqa_model_loaded": False,
            "segmentation_model_loaded": False,
        }
        self.preprocess_cfg = PreprocessConfig(**ckpt.get("preprocess_cfg", {}))
        self.model = build_model(
            architecture=ckpt["architecture"],
            pretrained=False,
            dropout=float(ckpt.get("dropout", 0.3)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.gradcam = GradCAM(self.model, self.model.get_gradcam_target_layer())

        # Optional validated RIQA model
        self.iqa_model = None
        self.iqa_classes = IQA_CLASSES
        self.iqa_size = 256
        if iqa_checkpoint_path and Path(iqa_checkpoint_path).exists():
            ickpt = safe_torch_load(iqa_checkpoint_path, map_location=self.device)
            if ickpt.get("validated_iqa", False):
                self.iqa_size = int(ickpt.get("image_size", 256))
                self.iqa_model = OcuLensIQANet(architecture=ickpt["architecture"], pretrained=False).to(self.device)
                self.iqa_model.load_state_dict(ickpt["state_dict"])
                self.iqa_model.eval()
                self.metadata["iqa_model_loaded"] = True

        # Optional validated OD/OC segmentation model
        self.seg_model = None
        self.seg_size = 256
        if seg_checkpoint_path and Path(seg_checkpoint_path).exists():
            sckpt = safe_torch_load(seg_checkpoint_path, map_location=self.device)
            if sckpt.get("validated_segmentation", False):
                self.seg_size = int(sckpt.get("image_size", 256))
                self.seg_model = ODOCSegmentationUNet().to(self.device)
                self.seg_model.load_state_dict(sckpt["state_dict"])
                self.seg_model.eval()
                self.metadata["segmentation_model_loaded"] = True

    def _run_iqa(self, rgb_uint8: np.ndarray) -> Dict[str, Any]:
        heuristics = compute_basic_image_quality(rgb_uint8)
        if self.iqa_model is None:
            return {
                **heuristics,
                "riqa_source": "heuristic_diagnostics_only",
                "riqa_class": None,
                "riqa_probabilities": None,
            }
        pp = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=self.iqa_size, crop_fov=True))
        t = self.torch.from_numpy(to_model_tensor_np(pp)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.iqa_model(t), dim=1).cpu().numpy()[0]
        pred_cls = self.iqa_classes[int(np.argmax(probs))]
        return {
            **heuristics,
            "riqa_source": "trained_riqa_model",
            "riqa_class": pred_cls,
            "riqa_probabilities": {c: round(float(p), 5) for c, p in zip(self.iqa_classes, probs)},
        }

    def _run_segmentation(self, rgb_uint8: np.ndarray) -> Optional[Dict[str, Any]]:
        if self.seg_model is None:
            return None
        pp = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=self.seg_size, crop_fov=False))
        t = self.torch.from_numpy(to_model_tensor_np(pp)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            probs = self.torch.sigmoid(self.seg_model(t)).cpu().numpy()[0]
        od_mask = (probs[0] >= 0.5).astype(np.uint8)
        oc_mask = (probs[1] >= 0.5).astype(np.uint8)
        return compute_optic_disc_morphology(od_mask, oc_mask)

    def predict_rgb(self, rgb_uint8: np.ndarray, threshold: float = 0.5, include_gradcam: bool = True) -> Dict[str, Any]:
        from src.explainability.gradcam import audit_border_attention_fraction, overlay_gradcam_on_rgb

        quality = self._run_iqa(rgb_uint8)
        proc_rgb = preprocess_fundus_rgb(rgb_uint8, self.preprocess_cfg)
        chw = to_model_tensor_np(proc_rgb, normalize_imagenet=self.preprocess_cfg.normalize_imagenet)
        tensor = self.torch.from_numpy(chw).unsqueeze(0).to(self.device)

        self.model.enable_mc_dropout()
        temp = self.metadata["temperature"]
        probs = []
        with self.torch.no_grad():
            for _ in range(self.mc_passes):
                logit = self.model(tensor).float().cpu().numpy()[0]
                probs.append(float(sigmoid_np(logit / temp)))

        mean_prob = float(np.mean(probs))
        mc_std = float(np.std(probs))
        entropy = float(binary_predictive_entropy([mean_prob])[0])

        abstain_reasons = []
        if quality.get("riqa_class") == "Reject":
            abstain_reasons.append("trained_riqa_reject")
        if quality["fg_fraction"] < self.abstention_cfg.min_fg_fraction:
            abstain_reasons.append("insufficient_retinal_foreground")
        if quality["laplacian_var"] < self.abstention_cfg.min_laplacian_var:
            abstain_reasons.append("low_image_sharpness")
        if entropy >= self.abstention_cfg.entropy_threshold:
            abstain_reasons.append("high_predictive_entropy")
        if mc_std >= self.abstention_cfg.mc_std_threshold:
            abstain_reasons.append("high_mc_dropout_variance")

        should_abstain = len(abstain_reasons) > 0
        category = (
            "abstain_uncertain_or_unsuitable"
            if should_abstain
            else ("referable_glaucoma_screening_flag" if mean_prob >= threshold else "non_referable_glaucoma")
        )

        gradcam_b64 = None
        border_audit = None
        if include_gradcam:
            cam_map = self.gradcam.generate(tensor)
            overlay = overlay_gradcam_on_rgb(proc_rgb, cam_map)
            gradcam_b64 = encode_rgb_png_base64(overlay)
            border_audit = audit_border_attention_fraction(cam_map)

        anatomy = self._run_segmentation(rgb_uint8)

        return {
            "category": category,
            "calibrated_probability": round(mean_prob, 5),
            "uncertainty": {
                "predictive_entropy": round(entropy, 5),
                "mc_dropout_std": round(mc_std, 5),
                "mc_passes": self.mc_passes,
            },
            "abstain": should_abstain,
            "abstention_reasons": abstain_reasons,
            "quality_diagnostics": quality,
            "anatomical_analysis": anatomy,
            "gradcam_overlay_png_base64": gradcam_b64,
            "gradcam_border_audit": border_audit,
            "model_metadata": self.metadata,
            "disclaimer": RESEARCH_DISCLAIMER,
        }
