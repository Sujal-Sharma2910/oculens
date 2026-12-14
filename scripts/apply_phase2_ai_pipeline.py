#!/usr/bin/env python3
"""
OcuLens AI — Phase 2 AI Pipeline Hardening Patcher (Idempotent).

Upgrades an existing OcuLens AI repository (v4.0+ / v5.x) in-place with backups:
  1. Pre-inference Image Quality Assessment (`backend/app/ml/image_quality.py`):
     sharpness, illumination/clipping, RMS contrast, dynamic range, FOV, aspect ratio,
     resolution, and Stage-0 gatekeeper with actionable blocking/warning issues.
  2. Startup Checkpoint Integrity & Architecture Audit (`backend/app/ml/checkpoint_audit.py`):
     verifies state_dict tensor keys against declared backbone architecture and naming,
     exposing results via `GET /api/v1/models`.
  3. Calibrated Uncertainty & Human-Review Referral (`backend/app/ml/uncertainty.py`):
     adds ensemble member disagreement, threshold margin, confidence tier, and referral flags.
  4. Explainable AI Upgrade:
     adds raw Grad-CAM heatmap (`heatmap_png_base64`), verified `target_layer`, `method`,
     and explicit `limitations` for both Glaucoma and DR (folding in DR Lesion Grad-CAM).
  5. Safe Unusable-Image Handling:
     skips forcing OD/OC segmentation and DR grading on blocking unusable/non-fundus images.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(".").resolve()


def backup_once(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".phase2.bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def patch_api_schemas() -> None:
    p = ROOT / "backend/app/schemas/api_schemas.py"
    src = p.read_text(encoding="utf-8")
    if "class QualityIssueSchema" in src:
        print("[SKIP] backend/app/schemas/api_schemas.py already has Phase 2 schemas.")
        return
    backup_once(p)

    # 1. Expand UncertaintySchema
    old_unc = """class UncertaintySchema(BaseModel):
    predictive_entropy: float = Field(..., ge=0.0)
    mc_dropout_std: float = Field(..., ge=0.0)
    mc_passes: int = Field(..., ge=1)"""
    new_unc = """class UncertaintySchema(BaseModel):
    predictive_entropy: float = Field(..., ge=0.0)
    mc_dropout_std: float = Field(..., ge=0.0)
    mc_passes: int = Field(..., ge=1)
    member_disagreement_std: Optional[float] = Field(None, ge=0.0)
    margin_from_threshold: Optional[float] = Field(None, ge=0.0)
    confidence_tier: Optional[str] = None
    requires_human_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)"""
    assert old_unc in src, "UncertaintySchema anchor not found in api_schemas.py"
    src = src.replace(old_unc, new_unc, 1)

    # 2. Expand QualitySchema + add QualityIssueSchema
    old_qual = """class QualitySchema(BaseModel):
    laplacian_var: float
    fg_mean_luma: float
    fg_fraction: float"""
    new_qual = """class QualityIssueSchema(BaseModel):
    code: str
    severity: str
    metric: str
    value: float
    threshold: float
    message: str


class QualitySchema(BaseModel):
    laplacian_var: float
    fg_mean_luma: float
    fg_fraction: float
    suitable: bool = True
    grade: str = "good"
    rms_contrast: Optional[float] = None
    dynamic_range: Optional[float] = None
    dark_pixel_fraction: Optional[float] = None
    overexposed_fraction: Optional[float] = None
    aspect_ratio: Optional[float] = None
    min_dimension: Optional[int] = None
    stage0_gatekeeper: Optional[Dict[str, Any]] = None
    issues: List[QualityIssueSchema] = Field(default_factory=list)"""
    assert old_qual in src, "QualitySchema anchor not found in api_schemas.py"
    src = src.replace(old_qual, new_qual, 1)

    # 3. Expand GradCAMSchema
    old_cam = """class GradCAMSchema(BaseModel):
    overlay_png_base64: str
    border_attention_fraction: float
    border_shortcut_warning: bool
    disclaimer: str"""
    new_cam = """class GradCAMSchema(BaseModel):
    overlay_png_base64: str
    heatmap_png_base64: Optional[str] = None
    target_layer: Optional[str] = None
    method: str = "Grad-CAM"
    border_attention_fraction: float
    border_shortcut_warning: bool
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str"""
    assert old_cam in src, "GradCAMSchema anchor not found in api_schemas.py"
    src = src.replace(old_cam, new_cam, 1)

    # 4. Expand DiabeticRetinopathySchema (handle with or without v5.2 field)
    if "class DiabeticRetinopathySchema" in src:
        if "gradcam_heatmap_png_base64" not in src:
            if "gradcam_overlay_png_base64: Optional[str] = None" in src:
                src = src.replace(
                    "    gradcam_overlay_png_base64: Optional[str] = None",
                    "    gradcam_overlay_png_base64: Optional[str] = None\n"
                    "    gradcam_heatmap_png_base64: Optional[str] = None\n"
                    "    gradcam_target_layer: Optional[str] = None",
                    1,
                )
            else:
                src = src.replace(
                    "    used_tta: bool\n    latency_ms: float",
                    "    used_tta: bool\n"
                    "    latency_ms: float\n"
                    "    gradcam_overlay_png_base64: Optional[str] = None\n"
                    "    gradcam_heatmap_png_base64: Optional[str] = None\n"
                    "    gradcam_target_layer: Optional[str] = None",
                    1,
                )

    # 5. Expand ModelsInfoResponse with dr_loaded, active_dr, checkpoint_audit
    old_models_resp = """class ModelsInfoResponse(BaseModel):
    device: str
    classifier_loaded: bool
    segmentation_loaded: bool
    active_classifier: Optional[Dict[str, Any]] = None
    active_segmentation: Optional[Dict[str, Any]] = None
    registered_models: List[ModelVersionSchema]
    disclaimer: str"""
    new_models_resp = """class CheckpointAuditSchema(BaseModel):
    checkpoint_name: str
    checkpoint_path: str
    file_sha256_prefix: str
    file_size_mb: float
    declared_architecture: str
    inferred_family: str
    experiment_id: str
    input_resolution: int
    parameter_tensors: int
    status: str
    warnings: List[str] = Field(default_factory=list)


class ModelsInfoResponse(BaseModel):
    device: str
    classifier_loaded: bool
    segmentation_loaded: bool
    dr_loaded: bool = False
    active_classifier: Optional[Dict[str, Any]] = None
    active_segmentation: Optional[Dict[str, Any]] = None
    active_dr: Optional[Dict[str, Any]] = None
    checkpoint_audit: List[CheckpointAuditSchema] = Field(default_factory=list)
    registered_models: List[ModelVersionSchema]
    disclaimer: str"""
    assert old_models_resp in src, "ModelsInfoResponse anchor not found in api_schemas.py"
    src = src.replace(old_models_resp, new_models_resp, 1)

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/schemas/api_schemas.py")


def patch_model_manager() -> None:
    p = ROOT / "backend/app/ml/model_manager.py"
    src = p.read_text(encoding="utf-8")
    if "assess_retinal_image_quality" in src:
        print("[SKIP] backend/app/ml/model_manager.py already has Phase 2 hardening.")
        return
    backup_once(p)

    # 1. Add Phase 2 imports
    imp_anchor = "from src.data.validation import compute_basic_image_quality"
    imp_repl = (
        "from backend.app.ml.checkpoint_audit import audit_checkpoint_state_dict\n"
        "from backend.app.ml.image_quality import assess_retinal_image_quality\n"
        "from backend.app.ml.uncertainty import evaluate_screening_uncertainty\n"
        "from src.data.validation import compute_basic_image_quality"
    )
    assert imp_anchor in src, "Import anchor not found in model_manager.py"
    src = src.replace(imp_anchor, imp_repl, 1)

    # 2. Initialize self.checkpoint_audits and self.gradcam_target_layer_name
    init_anchor = "        self.gradcam: Any = None"
    init_repl = (
        "        self.gradcam: Any = None\n"
        "        self.gradcam_target_layer_name: str = 'convnext_last_stage'\n"
        "        self.checkpoint_audits: List[Dict[str, Any]] = []"
    )
    assert init_anchor in src, "Init anchor not found in model_manager.py"
    src = src.replace(init_anchor, init_repl, 1)

    # 3. Audit classifier checkpoint state_dict inside _load_single_classifier
    cls_load_anchor = '        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))\n        model.load_state_dict(state, strict=True)'
    cls_load_repl = (
        '        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))\n'
        '        audit_rec = audit_checkpoint_state_dict(\n'
        '            ckpt_path=ckpt_path,\n'
        '            declared_architecture=arch,\n'
        '            state_dict=state,\n'
        '            experiment_id=str(ckpt.get("experiment_id", ckpt_path.stem)),\n'
        '            input_resolution=img_size,\n'
        '            strict=True,\n'
        '        )\n'
        '        self.checkpoint_audits.append(audit_rec.to_dict())\n'
        '        model.load_state_dict(state, strict=True)'
    )
    assert cls_load_anchor in src, "Classifier load anchor not found in model_manager.py"
    src = src.replace(cls_load_anchor, cls_load_repl, 1)

    # 4. Audit Stage-0 gatekeeper checkpoint
    gk_anchor = '                gk_model.load_state_dict(gk_ckpt["state_dict"], strict=True)'
    gk_repl = (
        '                self.checkpoint_audits.append(\n'
        '                    audit_checkpoint_state_dict(\n'
        '                        ckpt_path=gk_path,\n'
        '                        declared_architecture=gk_arch,\n'
        '                        state_dict=gk_ckpt["state_dict"],\n'
        '                        experiment_id="stage0_fundus_gatekeeper",\n'
        '                        input_resolution=int(gk_ckpt.get("image_size", 224)),\n'
        '                        strict=True,\n'
        '                    ).to_dict()\n'
        '                )\n'
        '                gk_model.load_state_dict(gk_ckpt["state_dict"], strict=True)'
    )
    if gk_anchor in src:
        src = src.replace(gk_anchor, gk_repl, 1)

    # 5. Record Grad-CAM target layer name when attaching GradCAM
    gcam_init_anchor = '            if primary["supports_gradcam"]:\n                self.gradcam = GradCAM(primary["model"], primary["model"].get_gradcam_target_layer())'
    gcam_init_repl = (
        '            if primary["supports_gradcam"]:\n'
        '                target_layer = primary["model"].get_gradcam_target_layer()\n'
        '                self.gradcam = GradCAM(primary["model"], target_layer)\n'
        '                self.gradcam_target_layer_name = next(\n'
        '                    (n for n, m in primary["model"].named_modules() if m is target_layer),\n'
        '                    target_layer.__class__.__name__,\n'
        '                )'
    )
    if gcam_init_anchor in src:
        src = src.replace(gcam_init_anchor, gcam_init_repl, 1)

    # 6. Audit OD/OC segmentation checkpoint
    seg_anchor = '                seg_model.load_state_dict(sckpt["state_dict"])'
    seg_repl = (
        '                self.checkpoint_audits.append(\n'
        '                    audit_checkpoint_state_dict(\n'
        '                        ckpt_path=seg_path,\n'
        '                        declared_architecture="od_oc_unet",\n'
        '                        state_dict=sckpt["state_dict"],\n'
        '                        experiment_id="od-oc-unet-256-chaksu-v1",\n'
        '                        input_resolution=self.seg_size,\n'
        '                        strict=False,\n'
        '                    ).to_dict()\n'
        '                )\n'
        '                seg_model.load_state_dict(sckpt["state_dict"])'
    )
    if seg_anchor in src:
        src = src.replace(seg_anchor, seg_repl, 1)

    # 7. Audit DR checkpoint if DR loader exists
    dr_anchor = '                dr_model.load_state_dict(dckpt["state_dict"])'
    dr_repl = (
        '                self.checkpoint_audits.append(\n'
        '                    audit_checkpoint_state_dict(\n'
        '                        ckpt_path=dr_path,\n'
        '                        declared_architecture=dr_backbone,\n'
        '                        state_dict=dckpt["state_dict"],\n'
        '                        experiment_id=str(dckpt.get("model_version", "exp006b_dr_multicenter_convnext_tiny_512_v1")),\n'
        '                        input_resolution=self.dr_size,\n'
        '                        strict=True,\n'
        '                    ).to_dict()\n'
        '                )\n'
        '                dr_model.load_state_dict(dckpt["state_dict"])'
    )
    if dr_anchor in src:
        src = src.replace(dr_anchor, dr_repl, 1)

    # 8. Upgrade predict_glaucoma: full IQA + ensemble member disagreement + raw heatmap + limitations
    old_predict_body = """        quality = compute_basic_image_quality(rgb_uint8)
        thr = float(threshold if threshold is not None else self.classifier_meta["recommended_threshold"])
        mc_passes = max(1, int(self.settings.mc_dropout_passes))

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
            gk_result = self._run_gatekeeper(rgb_uint8)
            if gk_result is not None:
                quality["stage0_gatekeeper"] = gk_result

            # Enable MC-Dropout on all members (backbone stays eval, only mc_dropout active)
            for m in self.ensemble_members:
                mdl = m["model"]
                mdl.eval()
                if hasattr(mdl, "mc_dropout"):
                    mdl.mc_dropout.train()

            probs: List[float] = []
            try:
                with self.torch.no_grad():
                    for _ in range(mc_passes):
                        cal_logits: List[float] = []
                        for m in self.ensemble_members:
                            vts = tensor_cache[int(m["image_size"])]
                            with self.torch.amp.autocast(device_type="cuda", enabled=(self.device == "cuda")):
                                member_logits = [
                                    float(m["model"](vt).reshape(-1)[0].item()) for vt in vts
                                ]
                            cal_logits.append(float(np.mean(member_logits)) / float(m["temperature"]))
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
                border_audit = audit_border_attention_fraction(cam_map)
                gradcam_payload = {
                    "overlay_png_base64": encode_rgb_png_base64(overlay),
                    "border_attention_fraction": float(border_audit["border_attention_fraction"]),
                    "border_shortcut_warning": bool(border_audit["border_shortcut_warning"]),
                    "disclaimer": GRADCAM_DISCLAIMER,
                }

        mean_prob = float(np.mean(probs))
        mc_std = float(np.std(probs))
        entropy = float(binary_predictive_entropy([mean_prob])[0])

        abstain_reasons: List[str] = []
        if gk_result is not None and not gk_result["passed"]:
            abstain_reasons.append("stage0_non_fundus_or_ungradable")
        if quality["fg_fraction"] < self.abstention.min_fg_fraction:
            abstain_reasons.append("insufficient_retinal_foreground")
        if quality["laplacian_var"] < self.abstention.min_laplacian_var:
            abstain_reasons.append("low_image_sharpness")
        if entropy >= self.abstention.entropy_threshold:
            abstain_reasons.append("high_predictive_entropy")
        if mc_std >= self.abstention.mc_std_threshold:
            abstain_reasons.append("high_mc_dropout_variance")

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
                "predictive_entropy": round(entropy, 5),
                "mc_dropout_std": round(mc_std, 5),
                "mc_passes": mc_passes,
            },
            "abstained": abstained,
            "abstention_reasons": abstain_reasons,
            "quality_diagnostics": quality,
            "gradcam": gradcam_payload,
            "latency_ms": latency_ms,
        }"""

    new_predict_body = """        thr = float(threshold if threshold is not None else self.classifier_meta["recommended_threshold"])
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
        }"""

    assert old_predict_body in src, "predict_glaucoma body anchor not found in model_manager.py"
    src = src.replace(old_predict_body, new_predict_body, 1)

    # 9. Ensure DR Lesion Grad-CAM returns both overlay & raw heatmap + target layer
    if "def predict_dr(" in src and "_compute_dr_gradcam_bundle" not in src:
        dr_helper = """    def _compute_dr_gradcam_bundle(self, tensor: Any, proc_rgb: np.ndarray) -> Tuple[Optional[str], Optional[str], Optional[str]]:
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

"""
        if "def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False) -> Dict[str, Any]:" in src:
            src = src.replace(
                "    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False) -> Dict[str, Any]:",
                dr_helper + "    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False, include_gradcam: bool = False) -> Dict[str, Any]:",
                1,
            )
            src = src.replace(
                '        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)\n'
                '        return {\n'
                '            "model_version": self.dr_meta["version_tag"],',
                '        dr_cam_overlay, dr_cam_heat, dr_cam_layer = (None, None, None)\n'
                '        if include_gradcam:\n'
                '            with self._infer_lock:\n'
                '                dr_cam_overlay, dr_cam_heat, dr_cam_layer = self._compute_dr_gradcam_bundle(tensor, proc_rgb)\n\n'
                '        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)\n'
                '        return {\n'
                '            "model_version": self.dr_meta["version_tag"],\n'
                '            "gradcam_overlay_png_base64": dr_cam_overlay,\n'
                '            "gradcam_heatmap_png_base64": dr_cam_heat,\n'
                '            "gradcam_target_layer": dr_cam_layer,',
                1,
            )
        elif "def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False, include_gradcam: bool = False) -> Dict[str, Any]:" in src:
            src = src.replace(
                "    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False, include_gradcam: bool = False) -> Dict[str, Any]:",
                dr_helper + "    def predict_dr(self, rgb_uint8: np.ndarray, use_tta: bool = False, include_gradcam: bool = False) -> Dict[str, Any]:",
                1,
            )
            if "dr_gradcam_b64 = self._compute_dr_gradcam_b64(tensor, proc_rgb)" in src:
                src = src.replace(
                    "        dr_gradcam_b64 = None\n"
                    "        if include_gradcam:\n"
                    "            with self._infer_lock:\n"
                    "                dr_gradcam_b64 = self._compute_dr_gradcam_b64(tensor, proc_rgb)",
                    "        dr_gradcam_b64, dr_cam_heat, dr_cam_layer = (None, None, None)\n"
                    "        if include_gradcam:\n"
                    "            with self._infer_lock:\n"
                    "                dr_gradcam_b64, dr_cam_heat, dr_cam_layer = self._compute_dr_gradcam_bundle(tensor, proc_rgb)",
                    1,
                )
                src = src.replace(
                    '            "gradcam_overlay_png_base64": dr_gradcam_b64,',
                    '            "gradcam_overlay_png_base64": dr_gradcam_b64,\n'
                    '            "gradcam_heatmap_png_base64": dr_cam_heat,\n'
                    '            "gradcam_target_layer": dr_cam_layer,',
                    1,
                )

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/ml/model_manager.py")


def patch_inference_service() -> None:
    p = ROOT / "backend/app/services/inference_service.py"
    src = p.read_text(encoding="utf-8")
    if "quality_suitable" in src:
        print("[SKIP] backend/app/services/inference_service.py already has Phase 2 unusable-image gating.")
        return
    backup_once(p)

    # Ensure unusable images skip forcing OD/OC segmentation and DR prediction
    old_seg = "            if run_segmentation and self.models.segmentation_loaded:\n                seg_out = self.models.segment_od_oc(validated.rgb)"
    new_seg = (
        '            quality_suitable = True\n'
        '            if screening_out and isinstance(screening_out.get("quality_diagnostics"), dict):\n'
        '                quality_suitable = bool(screening_out["quality_diagnostics"].get("suitable", True))\n'
        '            if quality_suitable and run_segmentation and self.models.segmentation_loaded:\n'
        '                seg_out = self.models.segment_od_oc(validated.rgb)'
    )
    assert old_seg in src, "Segmentation call anchor not found in inference_service.py"
    src = src.replace(old_seg, new_seg, 1)

    # Gate DR prediction on quality_suitable and pass include_gradcam
    if "self.models.predict_dr(validated.rgb, use_tta=use_tta, include_gradcam=include_gradcam)" in src:
        src = src.replace(
            "            if self.models.dr_loaded:\n                dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta, include_gradcam=include_gradcam)",
            "            if quality_suitable and self.models.dr_loaded:\n                dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta, include_gradcam=include_gradcam)",
            1,
        )
    elif "self.models.predict_dr(validated.rgb, use_tta=use_tta)" in src:
        src = src.replace(
            "            if self.models.dr_loaded:\n                dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta)",
            "            if quality_suitable and self.models.dr_loaded:\n                dr_out = self.models.predict_dr(validated.rgb, use_tta=use_tta, include_gradcam=include_gradcam)",
            1,
        )

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/services/inference_service.py")


def patch_routes() -> None:
    p = ROOT / "backend/app/api/routes.py"
    src = p.read_text(encoding="utf-8")
    if "checkpoint_audit=" in src:
        print("[SKIP] backend/app/api/routes.py already exposes checkpoint_audit.")
        return
    backup_once(p)

    old_models = """    active_cls_name = (state.models.classifier_meta or {}).get("checkpoint_name")
    active_seg_name = (state.models.seg_meta or {}).get("checkpoint_name")
    for m in registered:
        m["active_in_memory"] = m["checkpoint_name"] in {active_cls_name, active_seg_name}
    return ModelsInfoResponse(
        device=state.models.device,
        classifier_loaded=state.models.classifier_loaded,
        segmentation_loaded=state.models.segmentation_loaded,
        active_classifier=state.models.classifier_meta,
        active_segmentation=state.models.seg_meta,
        registered_models=registered,
        disclaimer=RESEARCH_DISCLAIMER,
    )"""
    new_models = """    active_cls_name = (state.models.classifier_meta or {}).get("checkpoint_name") or ""
    active_seg_name = (state.models.seg_meta or {}).get("checkpoint_name") or ""
    active_dr_name = (getattr(state.models, "dr_meta", None) or {}).get("checkpoint_name") or ""
    active_names = {active_seg_name, active_dr_name} | {s.strip() for s in active_cls_name.split("+") if s.strip()}
    for m in registered:
        m["active_in_memory"] = m["checkpoint_name"] in active_names
    return ModelsInfoResponse(
        device=state.models.device,
        classifier_loaded=state.models.classifier_loaded,
        segmentation_loaded=state.models.segmentation_loaded,
        dr_loaded=bool(getattr(state.models, "dr_loaded", False)),
        active_classifier=state.models.classifier_meta,
        active_segmentation=state.models.seg_meta,
        active_dr=getattr(state.models, "dr_meta", None),
        checkpoint_audit=getattr(state.models, "checkpoint_audits", []),
        registered_models=registered,
        disclaimer=RESEARCH_DISCLAIMER,
    )"""
    assert old_models in src, "get_models_info anchor not found in routes.py"
    src = src.replace(old_models, new_models, 1)
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] backend/app/api/routes.py")


def main() -> None:
    patch_api_schemas()
    patch_model_manager()
    patch_inference_service()
    patch_routes()
    print("\nPhase 2 AI Pipeline hardening applied successfully.")


if __name__ == "__main__":
    main()
