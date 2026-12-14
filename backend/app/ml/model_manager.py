"""
OcuLens AI Backend — Lifespan-Managed Model Loader & Inference Engine (v2.0).

Upgrades in v2.0:
  1. Loads the calibrated multi-center CNN + DINOv2 ViT ensemble (`ens_004_005d_005e`)
     at startup, gracefully falling back to whichever checkpoints exist on disk.
  2. Loads the Stage-0 Fundus & Gradability Gatekeeper (`mobilenetv3_large_100`) to
     reject non-fundus or severely ungradable uploads before screening.
  3. Averages calibrated logits (`logit / temperature`) across all ensemble members
     at their native input resolutions (384px ConvNeXt + 392px DINOv2 ViT).
  4. Preserves Grad-CAM on the primary ConvNeXt backbone (`exp004`) and strictly bans
     vertical flips in TTA (horizontal flip only when `use_tta=True`).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.core.config import GRADCAM_DISCLAIMER, RESEARCH_DISCLAIMER, Settings
from backend.app.core.logging_config import get_logger
from backend.app.utils.image_validation import encode_rgb_png_base64
from src.data.preprocessing import PreprocessConfig, preprocess_fundus_rgb, to_model_tensor_np
from backend.app.ml.checkpoint_audit import audit_checkpoint_state_dict
from backend.app.ml.image_quality import assess_retinal_image_quality
from backend.app.ml.uncertainty import evaluate_screening_uncertainty
from src.data.validation import compute_basic_image_quality
from src.evaluation.calibration import binary_predictive_entropy, sigmoid_np
from src.segmentation.morphology import compute_optic_disc_morphology

logger = get_logger("oculens.ml")


@dataclass(frozen=True)
class AbstentionThresholds:
    entropy_threshold: float = 0.55
    mc_std_threshold: float = 0.14
    min_laplacian_var: float = 12.0
    min_fg_fraction: float = 0.25


def render_segmentation_visuals(
    base_rgb: np.ndarray,
    od_mask: np.ndarray,
    oc_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render (1) color-coded OD/OC mask RGB and (2) translucent contour/fill overlay on fundus RGB."""
    h, w = od_mask.shape
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask_rgb[od_mask > 0] = (20, 184, 166)
    mask_rgb[oc_mask > 0] = (245, 158, 11)

    overlay = base_rgb.astype(np.float32).copy()
    od_bool = od_mask > 0
    oc_bool = oc_mask > 0
    overlay[od_bool] = 0.62 * overlay[od_bool] + 0.38 * np.array([20.0, 184.0, 166.0], dtype=np.float32)
    overlay[oc_bool] = 0.52 * overlay[oc_bool] + 0.48 * np.array([245.0, 158.0, 11.0], dtype=np.float32)
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    for m, color in ((od_mask, (20, 220, 195)), (oc_mask, (255, 190, 20))):
        contours, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_u8, contours, -1, color, 2)
    return mask_rgb, overlay_u8


class ModelManager:
    """Thread-safe singleton holding loaded PyTorch models, telemetry counters, and inference methods."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.abstention = AbstentionThresholds()
        self._infer_lock = threading.Lock()
        self._start_time = time.time()

        self.torch: Any = None
        self.device: str = "cpu"
        self.classifier_model: Any = None
        self.ensemble_members: List[Dict[str, Any]] = []
        self.gradcam: Any = None
        self.gradcam_target_layer_name: str = 'convnext_last_stage'
        self.checkpoint_audits: List[Dict[str, Any]] = []
        self.classifier_meta: Optional[Dict[str, Any]] = None
        self.classifier_preprocess: PreprocessConfig = PreprocessConfig(image_size=384, crop_fov=True)

        self.gatekeeper_model: Any = None
        self.gatekeeper_size: int = 224
        self.gatekeeper_threshold: float = float(settings.gatekeeper_threshold)

        self.seg_model: Any = None
        self.seg_meta: Optional[Dict[str, Any]] = None
        self.seg_size: int = 256

        self.dr_model: Any = None
        self.dr_meta: Optional[Dict[str, Any]] = None
        self.dr_size: int = 512
        self.dr_temp_icdr: float = 1.0
        self.dr_temp_ref: float = 1.0
        self.dr_ordinal_thresholds: List[float] = [0.5, 1.5, 2.5, 3.5]

        self.total_inferences: int = 0
        self.total_errors: int = 0
        self._latency_sum_ms: float = 0.0

    @property
    def classifier_loaded(self) -> bool:
        return len(self.ensemble_members) > 0 or self.classifier_model is not None

    @property
    def gatekeeper_loaded(self) -> bool:
        return self.gatekeeper_model is not None

    @property
    def segmentation_loaded(self) -> bool:
        return self.seg_model is not None

    @property
    def dr_loaded(self) -> bool:
        return self.dr_model is not None

    @property
    def uptime_seconds(self) -> float:
        return round(time.time() - self._start_time, 2)

    @property
    def avg_latency_ms(self) -> float:
        if self.total_inferences == 0:
            return 0.0
        return round(self._latency_sum_ms / self.total_inferences, 2)

    def _resolve_device(self, torch_mod: Any) -> str:
        req = (self.settings.device or "auto").strip().lower()
        if req == "cpu":
            return "cpu"
        if req == "cuda":
            return "cuda" if torch_mod.cuda.is_available() else "cpu"
        return "cuda" if torch_mod.cuda.is_available() else "cpu"

    def _load_single_classifier(self, ckpt_path: Path) -> Dict[str, Any]:
        """Load either a legacy OcuLens ConvNeXt checkpoint or an EXP005 ConvNeXt/ViT checkpoint."""
        from src.models.backbones import SUPPORTED_ARCHITECTURES, build_model
        from src.training.recovery import safe_torch_load

        ckpt = safe_torch_load(ckpt_path, map_location="cpu")
        cfg = ckpt.get("config", {})
        if cfg and "model" in cfg:
            model_cfg = dict(cfg["model"])
            arch = str(model_cfg["architecture"])
            img_size = int(ckpt.get("image_size", model_cfg.get("image_size", 384)))
            dropout = float(model_cfg.get("dropout", 0.3))
            if arch in SUPPORTED_ARCHITECTURES and not model_cfg.get("retfound_weights_path"):
                model = build_model(architecture=arch, pretrained=False, dropout=dropout)
            else:
                from experiments.exp005.train_exp005 import FoundationGlaucomaNet
                model = FoundationGlaucomaNet(
                    architecture=arch,
                    image_size=img_size,
                    dropout=dropout,
                    retfound_weights_path=str(model_cfg.get("retfound_weights_path", "") or ""),
                    grad_checkpointing=False,
                )
        else:
            arch = str(ckpt.get("architecture", "convnext_tiny"))
            dropout = float(ckpt.get("dropout", 0.35))
            img_size = int(ckpt.get("image_size", ckpt.get("preprocess_cfg", {}).get("image_size", 384)))
            model = build_model(architecture=arch, pretrained=False, dropout=dropout)

        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        audit_rec = audit_checkpoint_state_dict(
            ckpt_path=ckpt_path,
            declared_architecture=arch,
            state_dict=state,
            experiment_id=str(ckpt.get("experiment_id", ckpt_path.stem)),
            input_resolution=img_size,
            strict=True,
        )
        self.checkpoint_audits.append(audit_rec.to_dict())
        model.load_state_dict(state, strict=True)
        model = model.to(self.device).eval()

        pp_kwargs = dict(ckpt.get("preprocess_cfg", {}))
        pp_kwargs.setdefault("image_size", img_size)
        pp_kwargs.setdefault("crop_fov", True)
        pp_kwargs["apply_clahe"] = False
        pp_cfg = PreprocessConfig(**pp_kwargs)

        temp = float(ckpt.get("calibration_temperature", ckpt.get("cal_temperature", ckpt.get("temperature", 1.0))))
        thr = float(ckpt.get("calibration_threshold_youden", ckpt.get("cal_thr_youden", 0.50)))
        return {
            "name": str(ckpt.get("experiment_id", ckpt_path.stem)),
            "architecture": arch,
            "checkpoint_name": ckpt_path.name,
            "image_size": img_size,
            "temperature": max(temp, 1e-6),
            "threshold": thr,
            "preprocess_cfg": pp_cfg,
            "model": model,
            "supports_gradcam": hasattr(model, "get_gradcam_target_layer"),
        }

    def load_models(self) -> Dict[str, Any]:
        """Load configured ensemble, Stage-0 gatekeeper, and OD/OC U-Net once at startup."""
        status: Dict[str, Any] = {
            "classifier_loaded": False,
            "gatekeeper_loaded": False,
            "segmentation_loaded": False,
            "dr_loaded": False,
            "warnings": [],
        }
        try:
            import torch
        except ImportError:
            msg = "PyTorch is not installed in this environment; inference endpoints will return 503 until installed."
            status["warnings"].append(msg)
            logger.warning(msg)
            return status

        self.torch = torch
        self.device = self._resolve_device(torch)
        status["device"] = self.device

        # 1. Load Stage-0 Fundus & Gradability Gatekeeper (optional)
        gk_path = self.settings.gatekeeper_checkpoint
        if gk_path and gk_path.exists():
            try:
                import timm
                from src.training.recovery import safe_torch_load

                gk_ckpt = safe_torch_load(gk_path, map_location=self.device)
                gk_arch = str(gk_ckpt.get("architecture", "mobilenetv3_large_100"))
                gk_model = timm.create_model(gk_arch, pretrained=False, num_classes=1).to(self.device)
                self.checkpoint_audits.append(
                    audit_checkpoint_state_dict(
                        ckpt_path=gk_path,
                        declared_architecture=gk_arch,
                        state_dict=gk_ckpt["state_dict"],
                        experiment_id="stage0_fundus_gatekeeper",
                        input_resolution=int(gk_ckpt.get("image_size", 224)),
                        strict=True,
                    ).to_dict()
                )
                gk_model.load_state_dict(gk_ckpt["state_dict"], strict=True)
                gk_model.eval()
                self.gatekeeper_model = gk_model
                self.gatekeeper_size = int(gk_ckpt.get("image_size", 224))
                self.gatekeeper_threshold = float(gk_ckpt.get("threshold", self.settings.gatekeeper_threshold))
                status["gatekeeper_loaded"] = True
                logger.info("Loaded Stage-0 Fundus Gatekeeper", extra={"extra_data": {"checkpoint": gk_path.name}})
            except Exception as exc:
                msg = f"Failed to load Stage-0 gatekeeper '{gk_path}': {exc}"
                status["warnings"].append(msg)
                logger.error(msg)

        # 2. Load Multi-Center CNN + ViT Ensemble (or fall back to single classifier checkpoint)
        candidate_paths: List[Path] = [p for p in self.settings.ensemble_checkpoints if p.exists()]
        if not candidate_paths and self.settings.classifier_checkpoint and self.settings.classifier_checkpoint.exists():
            candidate_paths = [self.settings.classifier_checkpoint]
        if not candidate_paths:
            fallback = Path("artifacts/checkpoints/exp003_justraigs_to_chaksu_convnext_tiny_384_best.pt")
            if fallback.exists():
                candidate_paths = [fallback]

        self.ensemble_members = []
        for p in candidate_paths:
            try:
                member = self._load_single_classifier(p)
                self.ensemble_members.append(member)
            except Exception as exc:
                msg = f"Failed to load classifier member '{p}': {exc}"
                status["warnings"].append(msg)
                logger.error(msg)

        if self.ensemble_members:
            from src.explainability.gradcam import GradCAM

            primary = next((m for m in self.ensemble_members if m["supports_gradcam"]), self.ensemble_members[0])
            self.classifier_model = primary["model"]
            self.classifier_preprocess = primary["preprocess_cfg"]
            if primary["supports_gradcam"]:
                target_layer = primary["model"].get_gradcam_target_layer()
                self.gradcam = GradCAM(primary["model"], target_layer)
                self.gradcam_target_layer_name = next(
                    (n for n, m in primary["model"].named_modules() if m is target_layer),
                    target_layer.__class__.__name__,
                )

            if len(self.ensemble_members) > 1:
                ver_tag = "ensemble(" + "+".join(m["name"][:14] for m in self.ensemble_members) + ")"
                arch_tag = "ensemble(" + "+".join(m["architecture"] for m in self.ensemble_members) + ")"
                ckpt_tag = " + ".join(m["checkpoint_name"] for m in self.ensemble_members)
                rec_thr = 0.50
            else:
                ver_tag = primary["name"]
                arch_tag = primary["architecture"]
                ckpt_tag = primary["checkpoint_name"]
                rec_thr = primary["threshold"]

            self.classifier_meta = {
                "version_tag": ver_tag,
                "architecture": arch_tag,
                "checkpoint_name": ckpt_tag,
                "input_resolution": primary["image_size"],
                "temperature": primary["temperature"],
                "recommended_threshold": rec_thr,
                "ensemble_size": len(self.ensemble_members),
                "gatekeeper_active": self.gatekeeper_loaded,
                "device": self.device,
            }
            status["classifier_loaded"] = True
            logger.info("Loaded glaucoma screening model(s)", extra={"extra_data": self.classifier_meta})
        else:
            msg = "No classifier checkpoints found; running without active classifier."
            status["warnings"].append(msg)
            logger.warning(msg)

        # 3. Load OD/OC segmentation checkpoint
        seg_path = self.settings.segmentation_checkpoint
        if seg_path and seg_path.exists():
            try:
                from src.segmentation.od_oc_unet import ODOCSegmentationUNet
                from src.training.recovery import safe_torch_load

                sckpt = safe_torch_load(seg_path, map_location=self.device)
                self.seg_size = int(sckpt.get("image_size", 256))
                seg_model = ODOCSegmentationUNet().to(self.device)
                self.checkpoint_audits.append(
                    audit_checkpoint_state_dict(
                        ckpt_path=seg_path,
                        declared_architecture="od_oc_unet",
                        state_dict=sckpt["state_dict"],
                        experiment_id="od-oc-unet-256-chaksu-v1",
                        input_resolution=self.seg_size,
                        strict=False,
                    ).to_dict()
                )
                seg_model.load_state_dict(sckpt["state_dict"])
                seg_model.eval()
                self.seg_model = seg_model
                self.seg_meta = {
                    "version_tag": "od-oc-unet-256-chaksu-v1",
                    "architecture": "od_oc_unet",
                    "checkpoint_name": seg_path.name,
                    "input_resolution": self.seg_size,
                    "best_epoch": sckpt.get("best_epoch"),
                    "device": self.device,
                }
                status["segmentation_loaded"] = True
                logger.info("Loaded OD/OC segmentation checkpoint", extra={"extra_data": self.seg_meta})
            except Exception as exc:
                msg = f"Failed to load segmentation checkpoint '{seg_path}': {exc}"
                status["warnings"].append(msg)
                logger.error(msg)
        else:
            msg = f"Segmentation checkpoint not found at '{seg_path}'; running without active segmentation model."
            status["warnings"].append(msg)
            logger.warning(msg)


        # 4. Load Diabetic Retinopathy (EXP006b / EXP006) checkpoint
        dr_path = self.settings.dr_checkpoint
        if dr_path and dr_path.exists():
            try:
                from experiments.exp006.train_exp006_dr_convnext import DualHeadDRModel
                from src.training.recovery import safe_torch_load

                dckpt = safe_torch_load(dr_path, map_location=self.device)
                dr_backbone = str(dckpt.get("backbone", "convnext_tiny.fb_in22k_ft_in1k_384"))
                self.dr_size = int(dckpt.get("image_size", 512))
                dr_model = DualHeadDRModel(backbone_name=dr_backbone, pretrained=False).to(self.device)
                self.checkpoint_audits.append(
                    audit_checkpoint_state_dict(
                        ckpt_path=dr_path,
                        declared_architecture=dr_backbone,
                        state_dict=dckpt["state_dict"],
                        experiment_id=str(dckpt.get("model_version", "exp006b_dr_multicenter_convnext_tiny_512_v1")),
                        input_resolution=self.dr_size,
                        strict=True,
                    ).to_dict()
                )
                dr_model.load_state_dict(dckpt["state_dict"])
                dr_model.eval()
                self.dr_model = dr_model
                self.dr_temp_icdr = float(dckpt.get("temperature_icdr", 1.0))
                self.dr_temp_ref = float(dckpt.get("temperature_referable", 1.0))
                self.dr_ordinal_thresholds = list(dckpt.get("ordinal_thresholds", [0.5, 1.5, 2.5, 3.5]))
                self.dr_meta = {
                    "version_tag": str(dckpt.get("model_version", "exp006b_dr_multicenter_convnext_tiny_512_v1")),
                    "backbone": dr_backbone,
                    "checkpoint_name": dr_path.name,
                    "input_resolution": self.dr_size,
                    "temperature_icdr": self.dr_temp_icdr,
                    "temperature_referable": self.dr_temp_ref,
                    "device": self.device,
                }
                status["dr_loaded"] = True
                logger.info("Loaded Diabetic Retinopathy checkpoint", extra={"extra_data": self.dr_meta})
            except Exception as exc:
                msg = f"Failed to load DR checkpoint '{dr_path}': {exc}"
                status["warnings"].append(msg)
                logger.error(msg)

        return status

    def record_telemetry(self, latency_ms: float, is_error: bool = False) -> None:
        if is_error:
            self.total_errors += 1
        else:
            self.total_inferences += 1
            self._latency_sum_ms += float(latency_ms)

    def _run_gatekeeper(self, rgb_uint8: np.ndarray) -> Optional[Dict[str, Any]]:
        if not self.gatekeeper_loaded:
            return None
        resized = cv2.resize(rgb_uint8, (self.gatekeeper_size, self.gatekeeper_size), interpolation=cv2.INTER_AREA)
        tensor = self.torch.from_numpy(to_model_tensor_np(resized, True)).unsqueeze(0).float().to(self.device)
        with self.torch.no_grad():
            logit = float(self.gatekeeper_model(tensor).reshape(-1)[0].item())
        valid_prob = float(sigmoid_np(np.array([logit]))[0])
        return {
            "valid_fundus_probability": round(valid_prob, 5),
            "threshold": self.gatekeeper_threshold,
            "passed": valid_prob >= self.gatekeeper_threshold,
        }

    def predict_glaucoma(
        self,
        rgb_uint8: np.ndarray,
        threshold: Optional[float] = None,
        use_tta: bool = False,
        include_gradcam: bool = True,
    ) -> Dict[str, Any]:
        if not self.classifier_loaded or self.classifier_meta is None:
            raise RuntimeError("Glaucoma classification model is not loaded.")

        t0 = time.perf_counter()
        from src.explainability.gradcam import audit_border_attention_fraction, overlay_gradcam_on_rgb

        thr = float(threshold if threshold is not None else self.classifier_meta["recommended_threshold"])
        mc_passes = max(1, int(self.settings.mc_dropout_passes))

        with self._infer_lock:
            gk_result = self._run_gatekeeper(rgb_uint8)

        qa = assess_retinal_image_quality(rgb_uint8, gatekeeper_result=gk_result)
        quality = qa.to_dict()

        # Do NOT force predictions on blocking unusable/non-fundus images
        if not qa.suitable:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "model_version": self.classifier_meta["version_tag"],
                "architecture": self.classifier_meta["architecture"],
                "checkpoint_name": self.classifier_meta["checkpoint_name"],
                "input_resolution": self.classifier_meta["input_resolution"],
                "calibrated_probability": 0.5,
                "temperature": round(float(self.classifier_meta["temperature"]), 5),
                "threshold_used": round(thr, 4),
                "screening_category": "abstain_uncertain_or_low_quality",
                "used_tta": bool(use_tta),
                "tta_views": 2 if use_tta else 1,
                "uncertainty": {
                    "predictive_entropy": 0.69315,
                    "mc_dropout_std": 0.0,
                    "mc_passes": 1,
                    "member_disagreement_std": 0.0,
                    "margin_from_threshold": round(abs(0.5 - thr), 5),
                    "confidence_tier": "low",
                    "requires_human_review": True,
                    "review_reasons": [i.message for i in qa.issues if i.severity == "blocking"],
                },
                "abstained": True,
                "abstention_reasons": qa.blocking_codes,
                "quality_diagnostics": quality,
                "gradcam": None,
                "latency_ms": latency_ms,
            }

        # Preprocess once per distinct member resolution (e.g. 384px ConvNeXt + 392px DINOv2)
        prep_cache: Dict[int, np.ndarray] = {}
        tensor_cache: Dict[int, List[Any]] = {}
        for m in self.ensemble_members:
            sz = int(m["image_size"])
            if sz not in prep_cache:
                proc = preprocess_fundus_rgb(rgb_uint8, m["preprocess_cfg"])
                prep_cache[sz] = proc
                # Strictly NO vertical flips (verified EXP005 ablation: vflip hurts OOD generalization)
                views = [proc, np.ascontiguousarray(proc[:, ::-1, :])] if use_tta else [proc]
                tensor_cache[sz] = [
                    self.torch.from_numpy(
                        to_model_tensor_np(v, normalize_imagenet=m["preprocess_cfg"].normalize_imagenet)
                    )
                    .unsqueeze(0)
                    .float()
                    .to(self.device)
                    for v in views
                ]

        with self._infer_lock:
            # Enable MC-Dropout on all members (backbone stays eval, only mc_dropout active)
            for m in self.ensemble_members:
                mdl = m["model"]
                mdl.eval()
                if hasattr(mdl, "mc_dropout"):
                    mdl.mc_dropout.train()

            probs: List[float] = []
            member_prob_accum: List[List[float]] = [[] for _ in self.ensemble_members]
            try:
                with self.torch.no_grad():
                    for _ in range(mc_passes):
                        cal_logits: List[float] = []
                        for idx, m in enumerate(self.ensemble_members):
                            vts = tensor_cache[int(m["image_size"])]
                            with self.torch.amp.autocast(device_type="cuda", enabled=(self.device == "cuda")):
                                member_logits = [
                                    float(m["model"](vt).reshape(-1)[0].item()) for vt in vts
                                ]
                            cal_l = float(np.mean(member_logits)) / float(m["temperature"])
                            cal_logits.append(cal_l)
                            member_prob_accum[idx].append(float(sigmoid_np(np.array([cal_l]))[0]))
                        ens_logit = float(np.mean(cal_logits))
                        probs.append(float(sigmoid_np(np.array([ens_logit]))[0]))
            finally:
                for m in self.ensemble_members:
                    m["model"].eval()

            gradcam_payload = None
            if include_gradcam and self.gradcam is not None:
                primary_sz = int(self.classifier_meta["input_resolution"])
                cam_map = self.gradcam.generate(tensor_cache[primary_sz][0])
                overlay = overlay_gradcam_on_rgb(prep_cache[primary_sz], cam_map)
                cam_resized = cv2.resize(
                    np.clip(cam_map, 0.0, 1.0).astype(np.float32),
                    (prep_cache[primary_sz].shape[1], prep_cache[primary_sz].shape[0]),
                    interpolation=cv2.INTER_CUBIC,
                )
                heat_bgr = cv2.applyColorMap(np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
                border_audit = audit_border_attention_fraction(cam_map)
                gradcam_payload = {
                    "overlay_png_base64": encode_rgb_png_base64(overlay),
                    "heatmap_png_base64": encode_rgb_png_base64(heat_rgb),
                    "target_layer": self.gradcam_target_layer_name,
                    "method": "Grad-CAM",
                    "border_attention_fraction": float(border_audit["border_attention_fraction"]),
                    "border_shortcut_warning": bool(border_audit["border_shortcut_warning"]),
                    "limitations": [
                        "Grad-CAM visualizes coarse final-stage spatial gradients and does not prove causal pathology.",
                        "Highlighted regions reflect primary ConvNeXt-Tiny feature activations, not DINOv2 ViT attention.",
                        "Always verify optic nerve head rim thinning and RNFL defects directly on the unedited fundus image.",
                    ],
                    "disclaimer": GRADCAM_DISCLAIMER,
                }

        mean_prob = float(np.mean(probs))
        member_means = [float(np.mean(mp)) for mp in member_prob_accum if mp]
        entropy = float(binary_predictive_entropy([mean_prob])[0])
        unc = evaluate_screening_uncertainty(
            mean_prob=mean_prob,
            mc_probs=probs,
            member_probs=member_means,
            threshold=thr,
            predictive_entropy=entropy,
        )

        abstain_reasons: List[str] = list(dict.fromkeys(qa.blocking_codes + unc.abstain_reasons))
        abstained = len(abstain_reasons) > 0
        category = (
            "abstain_uncertain_or_low_quality"
            if abstained
            else ("elevated_screening_score" if mean_prob >= thr else "below_threshold_screening_score")
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "model_version": self.classifier_meta["version_tag"],
            "architecture": self.classifier_meta["architecture"],
            "checkpoint_name": self.classifier_meta["checkpoint_name"],
            "input_resolution": self.classifier_meta["input_resolution"],
            "calibrated_probability": round(mean_prob, 5),
            "temperature": round(float(self.classifier_meta["temperature"]), 5),
            "threshold_used": round(thr, 4),
            "screening_category": category,
            "used_tta": bool(use_tta),
            "tta_views": 2 if use_tta else 1,
            "uncertainty": {
                "predictive_entropy": unc.predictive_entropy,
                "mc_dropout_std": unc.mc_dropout_std,
                "mc_passes": unc.mc_passes,
                "member_disagreement_std": unc.member_disagreement_std,
                "margin_from_threshold": unc.margin_from_threshold,
                "confidence_tier": unc.confidence_tier,
                "requires_human_review": unc.requires_human_review,
                "review_reasons": unc.review_reasons,
            },
            "abstained": abstained,
            "abstention_reasons": abstain_reasons,
            "quality_diagnostics": quality,
            "gradcam": gradcam_payload,
            "latency_ms": latency_ms,
        }

    def segment_od_oc(self, rgb_uint8: np.ndarray) -> Dict[str, Any]:
        if not self.segmentation_loaded or self.seg_meta is None:
            raise RuntimeError("OD/OC segmentation model is not loaded.")

        t0 = time.perf_counter()
        proc_rgb = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=self.seg_size, crop_fov=False))
        tensor = self.torch.from_numpy(to_model_tensor_np(proc_rgb)).unsqueeze(0).to(self.device)

        with self._infer_lock:
            self.seg_model.eval()
            with self.torch.no_grad():
                probs = self.torch.sigmoid(self.seg_model(tensor)).cpu().numpy()[0]

        from experiments.exp006.od_oc_postprocess import clean_od_oc_masks

        od_mask = (probs[0] >= 0.5).astype(np.uint8)
        oc_mask = (probs[1] >= 0.5).astype(np.uint8)
        od_mask, oc_mask = clean_od_oc_masks(od_mask, oc_mask)
        morphology = compute_optic_disc_morphology(od_mask, oc_mask)
        mask_rgb, overlay_rgb = render_segmentation_visuals(proc_rgb, od_mask, oc_mask)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "model_version": self.seg_meta["version_tag"],
            "input_resolution": self.seg_size,
            "mask_png_base64": encode_rgb_png_base64(mask_rgb),
            "overlay_png_base64": encode_rgb_png_base64(overlay_rgb),
            "original_resized_png_base64": encode_rgb_png_base64(proc_rgb),
            "morphology": morphology,
            "latency_ms": latency_ms,
            "disclaimer": RESEARCH_DISCLAIMER,
        }

    def _compute_dr_gradcam_b64(self, tensor: Any, proc_rgb: np.ndarray) -> Optional[str]:
        try:
            import base64
            import cv2

            backbone = getattr(self.dr_model, "backbone", self.dr_model)
            target_layer = None
            for m in backbone.modules():
                if isinstance(m, self.torch.nn.Conv2d):
                    target_layer = m
            if target_layer is None:
                return None

            acts: list = []
            grads: list = []

            def fwd_hook(_m, _inp, out):
                acts.append(out.detach())

            def bwd_hook(_m, _gin, gout):
                grads.append(gout[0].detach())

            h1 = target_layer.register_forward_hook(fwd_hook)
            h2 = target_layer.register_full_backward_hook(bwd_hook)
            try:
                self.dr_model.zero_grad(set_to_none=True)
                with self.torch.enable_grad():
                    x = tensor.detach().clone().requires_grad_(True)
                    _icdr_l, ref_l = self.dr_model(x)
                    ref_l.sum().backward()
            finally:
                h1.remove()
                h2.remove()

            if not acts or not grads:
                return None
            a = acts[0][0]
            g = grads[0][0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = self.torch.relu((weights * a).sum(dim=0)).float().cpu().numpy()
            cam_max = float(cam.max())
            if cam_max <= 1e-8:
                return None
            cam = cam / cam_max
            h, w = proc_rgb.shape[:2]
            cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
            cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
            heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            fov = (proc_rgb.mean(axis=2) > 8).astype(np.float32)[:, :, None]
            blended = (proc_rgb.astype(np.float32) * (1.0 - 0.42 * fov) + heat_rgb.astype(np.float32) * (0.42 * fov))
            blended_u8 = np.clip(blended, 0, 255).astype(np.uint8)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(blended_u8, cv2.COLOR_RGB2BGR))
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            return None

    def _compute_dr_gradcam_bundle(self, tensor: Any, proc_rgb: np.ndarray) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        try:
            backbone = getattr(self.dr_model, "backbone", self.dr_model)
            target_layer = None
            target_name = None
            for name, m in backbone.named_modules():
                if isinstance(m, self.torch.nn.Conv2d):
                    target_layer = m
                    target_name = f"backbone.{name}"
            if target_layer is None:
                return None, None, None

            acts: list = []
            grads: list = []

            def fwd_hook(_m, _inp, out):
                acts.append(out.detach())

            def bwd_hook(_m, _gin, gout):
                grads.append(gout[0].detach())

            h1 = target_layer.register_forward_hook(fwd_hook)
            h2 = target_layer.register_full_backward_hook(bwd_hook)
            try:
                self.dr_model.zero_grad(set_to_none=True)
                with self.torch.enable_grad():
                    x = tensor.detach().clone().requires_grad_(True)
                    _icdr_l, ref_l = self.dr_model(x)
                    ref_l.sum().backward()
            finally:
                h1.remove()
                h2.remove()

            if not acts or not grads:
                return None, None, target_name
            a = acts[0][0]
            g = grads[0][0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = self.torch.relu((weights * a).sum(dim=0)).float().cpu().numpy()
            cam_max = float(cam.max())
            if cam_max <= 1e-8:
                return None, None, target_name
            cam = cam / cam_max
            h, w = proc_rgb.shape[:2]
            cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
            cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
            heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            fov = (proc_rgb.mean(axis=2) > 8).astype(np.float32)[:, :, None]
            blended = proc_rgb.astype(np.float32) * (1.0 - 0.42 * fov) + heat_rgb.astype(np.float32) * (0.42 * fov)
            blended_u8 = np.clip(blended, 0, 255).astype(np.uint8)
            return encode_rgb_png_base64(blended_u8), encode_rgb_png_base64(heat_rgb), target_name
        except Exception:
            return None, None, None

    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False, include_gradcam: bool = False) -> Dict[str, Any]:
        if not self.dr_loaded or self.dr_meta is None:
            raise RuntimeError("Diabetic Retinopathy model is not loaded.")

        t0 = time.perf_counter()
        proc_rgb = preprocess_fundus_rgb(rgb_uint8, PreprocessConfig(image_size=self.dr_size, crop_fov=True))
        tensor = self.torch.from_numpy(to_model_tensor_np(proc_rgb)).unsqueeze(0).to(self.device)

        with self._infer_lock:
            self.dr_model.eval()
            with self.torch.no_grad():
                icdr_1, ref_1 = self.dr_model(tensor)
                if use_tta:
                    icdr_2, ref_2 = self.dr_model(self.torch.flip(tensor, dims=[3]))
                    icdr_logits = 0.5 * (icdr_1 + icdr_2)
                    ref_logit = 0.5 * (ref_1 + ref_2)
                else:
                    icdr_logits, ref_logit = icdr_1, ref_1

        icdr_np = icdr_logits.float().cpu().numpy()[0]
        ref_val = float(ref_logit.float().cpu().numpy()[0])

        probs_5 = self.torch.softmax(self.torch.from_numpy(icdr_np / self.dr_temp_icdr), dim=-1).numpy()
        ref_head = float(sigmoid_np(np.array([ref_val / self.dr_temp_ref]))[0])
        ref_icdr = float(probs_5[2:].sum())
        ref_prob = float(np.clip(0.5 * ref_head + 0.5 * ref_icdr, 0.0, 1.0))
        vt_prob = float(np.clip(probs_5[3:].sum(), 0.0, 1.0))
        exp_grade = float((probs_5 * np.arange(5, dtype=np.float32)).sum())

        t0_c, t1_c, t2_c, t3_c = sorted(self.dr_ordinal_thresholds)
        grade = 0
        if exp_grade >= t0_c:
            grade = 1
        if exp_grade >= t1_c:
            grade = 2
        if exp_grade >= t2_c:
            grade = 3
        if exp_grade >= t3_c:
            grade = 4

        labels = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
        dr_gradcam_b64, dr_cam_heat, dr_cam_layer = (None, None, None)
        if include_gradcam:
            with self._infer_lock:
                dr_gradcam_b64, dr_cam_heat, dr_cam_layer = self._compute_dr_gradcam_bundle(tensor, proc_rgb)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model_version": self.dr_meta["version_tag"],
            "gradcam_overlay_png_base64": dr_gradcam_b64,
            "gradcam_heatmap_png_base64": dr_cam_heat,
            "gradcam_target_layer": dr_cam_layer,
            "input_resolution": self.dr_size,
            "icdr_grade": grade,
            "icdr_grade_label": labels[grade],
            "expected_grade": round(exp_grade, 4),
            "referable_dr_probability": round(ref_prob, 5),
            "vt_dr_probability": round(vt_prob, 5),
            "icdr_probabilities": [round(float(p), 5) for p in probs_5.tolist()],
            "temperature_icdr": round(self.dr_temp_icdr, 4),
            "temperature_referable": round(self.dr_temp_ref, 4),
            "used_tta": bool(use_tta),
            "latency_ms": latency_ms,
        }



