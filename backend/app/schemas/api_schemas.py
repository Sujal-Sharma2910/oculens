"""Pydantic v2 request and response schemas for OcuLens AI API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_version: str
    environment: str
    database_connected: bool
    database_backend: str
    device: str
    classifier_loaded: bool
    segmentation_loaded: bool
    dr_loaded: bool = False
    uptime_seconds: float
    total_inferences: int
    total_errors: int
    avg_latency_ms: float
    store_uploaded_images: bool
    retention_days: int
    disclaimer: str


class UncertaintySchema(BaseModel):
    predictive_entropy: float = Field(..., ge=0.0)
    mc_dropout_std: float = Field(..., ge=0.0)
    mc_passes: int = Field(..., ge=1)
    member_disagreement_std: Optional[float] = Field(None, ge=0.0)
    margin_from_threshold: Optional[float] = Field(None, ge=0.0)
    confidence_tier: Optional[str] = None
    requires_human_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)


class QualityIssueSchema(BaseModel):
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
    issues: List[QualityIssueSchema] = Field(default_factory=list)


class GradCAMSchema(BaseModel):
    overlay_png_base64: str
    heatmap_png_base64: Optional[str] = None
    target_layer: Optional[str] = None
    method: str = "Grad-CAM"
    border_attention_fraction: float
    border_shortcut_warning: bool
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str


class SegmentationSchema(BaseModel):
    model_version: str
    input_resolution: int
    mask_png_base64: str
    overlay_png_base64: str
    original_resized_png_base64: str
    morphology: Dict[str, Any]
    latency_ms: float
    disclaimer: str


class ScreeningSchema(BaseModel):
    model_version: str
    architecture: str
    checkpoint_name: str
    input_resolution: int
    calibrated_probability: float = Field(..., ge=0.0, le=1.0)
    temperature: float
    threshold_used: float = Field(..., ge=0.01, le=0.99)
    screening_category: str
    used_tta: bool
    tta_views: int
    uncertainty: UncertaintySchema
    abstained: bool
    abstention_reasons: List[str]
    quality_diagnostics: QualitySchema
    gradcam: Optional[GradCAMSchema] = None
    latency_ms: float


class DiabeticRetinopathySchema(BaseModel):
    model_version: str
    input_resolution: int
    icdr_grade: int = Field(..., ge=0, le=4)
    icdr_grade_label: str
    expected_grade: float
    referable_dr_probability: float = Field(..., ge=0.0, le=1.0)
    vt_dr_probability: float = Field(..., ge=0.0, le=1.0)
    icdr_probabilities: List[float]
    temperature_icdr: float
    temperature_referable: float
    used_tta: bool
    latency_ms: float
    gradcam_overlay_png_base64: Optional[str] = None
    gradcam_heatmap_png_base64: Optional[str] = None
    gradcam_target_layer: Optional[str] = None


class AnalyzeResponse(BaseModel):
    request_id: str
    case_id: Optional[str] = None
    image_sha256: str
    image_width: int
    image_height: int
    image_format: str
    device: str
    total_latency_ms: float
    original_preview_png_base64: str
    screening: Optional[ScreeningSchema] = None
    segmentation: Optional[SegmentationSchema] = None
    diabetic_retinopathy: Optional[DiabeticRetinopathySchema] = None
    privacy_notice: str
    disclaimer: str


class ModelVersionSchema(BaseModel):
    version_tag: str
    task: str
    architecture: str
    checkpoint_name: str
    input_resolution: int
    dataset_version: str
    split_version: str
    temperature: float
    recommended_threshold: float
    status: str
    limitations: List[str]
    metrics: Dict[str, Any]
    active_in_memory: bool = False


class CheckpointAuditSchema(BaseModel):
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
    disclaimer: str


class EvaluationRunSchema(BaseModel):
    run_name: str
    model_version: str
    dataset_name: str
    split_type: str
    n_samples: int
    n_positives: Optional[int] = None
    auroc: Optional[float] = None
    auprc: Optional[float] = None
    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    f1: Optional[float] = None
    ece: Optional[float] = None
    brier: Optional[float] = None
    mean_dice: Optional[float] = None
    od_dice: Optional[float] = None
    oc_dice: Optional[float] = None
    operating_point_note: str
    leakage_audit_note: str


class EvaluationsResponse(BaseModel):
    total: int
    runs: List[EvaluationRunSchema]
    disclaimer: str


class InferenceHistoryItem(BaseModel):
    request_id: str
    image_sha256: str
    image_width: int
    image_height: int
    task: str
    model_version: str
    device: str
    used_tta: bool
    include_gradcam: bool
    include_segmentation: bool
    calibrated_probability: Optional[float] = None
    threshold_used: Optional[float] = None
    screening_category: Optional[str] = None
    abstained: bool
    abstention_reasons: List[str]
    od_cup_to_disc_ratio: Optional[float] = None
    latency_ms: float
    created_at: str
    expires_at: str


class HistoryListResponse(BaseModel):
    total: int
    retention_days: int
    store_uploaded_images: bool
    items: List[InferenceHistoryItem]


class DeleteResponse(BaseModel):
    deleted: bool
    deleted_count: int
    message: str


class SystemEventSchema(BaseModel):
    id: int
    level: str
    event_type: str
    message: str
    metadata: Dict[str, Any]
    created_at: str


class SystemEventsResponse(BaseModel):
    events: List[SystemEventSchema]

class CaseCreateRequest(BaseModel):
    case_id: Optional[str] = Field(None, description="Optional pseudonymous ID (3-40 chars, alphanumeric/_/-); auto-generated if omitted.")
    eye_laterality: str = Field("Unspecified", pattern="^(OD|OS|OU|Unspecified)$")
    clinical_notes: str = Field("", max_length=500)


class CaseSummarySchema(BaseModel):
    case_id: str
    eye_laterality: str
    status: str
    clinical_notes: str
    latest_request_id: Optional[str] = None
    quality_grade: Optional[str] = None
    glaucoma_probability: Optional[float] = None
    dr_grade_label: Optional[str] = None
    requires_human_review: bool
    report_snapshot: Optional[Dict[str, Any]] = None
    created_at: str
    updated_at: str
    expires_at: str


class CaseListResponse(BaseModel):
    total: int
    items: List[CaseSummarySchema]


class OverviewStatsResponse(BaseModel):
    total_screenings: int
    abstained_count: int
    avg_db_latency_ms: float
    total_cases: int
    review_required_cases: int
    registered_models_count: int
    evaluation_runs_count: int
    auth_enabled: bool
    rate_limit_per_min: int
    disclaimer: str
