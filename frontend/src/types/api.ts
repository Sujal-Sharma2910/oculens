export interface HealthResponse {
  status: string;
  app_version: string;
  environment: string;
  database_connected: boolean;
  database_backend: string;
  device: string;
  classifier_loaded: boolean;
  segmentation_loaded: boolean;
  dr_loaded?: boolean;
  uptime_seconds: number;
  total_inferences: number;
  total_errors: number;
  avg_latency_ms: number;
  store_uploaded_images: boolean;
  retention_days: number;
  disclaimer: string;
}

export interface GradCAMData {
  overlay_png_base64: string;
  heatmap_png_base64?: string | null;
  target_layer?: string | null;
  method?: string;
  limitations?: string[];
  border_attention_fraction: number;
  border_shortcut_warning: boolean;
  disclaimer: string;
}

export interface SegmentationData {
  model_version: string;
  input_resolution: number;
  mask_png_base64: string;
  overlay_png_base64: string;
  original_resized_png_base64: string;
  morphology: {
    vertical_cdr?: number;
    horizontal_cdr?: number;
    area_cdr?: number;
    od_area_px?: number;
    oc_area_px?: number;
    [key: string]: unknown;
  };
  latency_ms: number;
  disclaimer: string;
}

export interface ScreeningData {
  model_version: string;
  architecture: string;
  checkpoint_name: string;
  input_resolution: number;
  calibrated_probability: number;
  temperature: number;
  threshold_used: number;
  screening_category: string;
  used_tta: boolean;
  tta_views: number;
  uncertainty: {
    predictive_entropy: number;
    mc_dropout_std: number;
    mc_passes: number;
    member_disagreement_std?: number;
    margin_from_threshold?: number;
    confidence_tier?: string;
    requires_human_review?: boolean;
    review_reasons?: string[];
  };
  abstained: boolean;
  abstention_reasons: string[];
  quality_diagnostics: {
    laplacian_var: number;
    fg_mean_luma: number;
    fg_fraction: number;
    suitable?: boolean;
    grade?: string;
    rms_contrast?: number;
    dynamic_range?: number;
    issues?: Array<{ code: string; severity: string; metric: string; value: number; threshold: number; message: string }>;
  };
  gradcam: GradCAMData | null;
  latency_ms: number;
}

export interface DiabeticRetinopathyData {
  model_version: string;
  input_resolution: number;
  icdr_grade: number;
  icdr_grade_label: string;
  expected_grade: number;
  referable_dr_probability: number;
  vt_dr_probability: number;
  icdr_probabilities: number[];
  temperature_icdr: number;
  temperature_referable: number;
  used_tta: boolean;
  latency_ms: number;
  gradcam_overlay_png_base64?: string | null;
}

export interface AnalyzeResponse {
  request_id: string;
  image_sha256: string;
  image_width: number;
  image_height: number;
  image_format: string;
  device: string;
  total_latency_ms: number;
  original_preview_png_base64: string;
  screening: ScreeningData | null;
  segmentation: SegmentationData | null;
  diabetic_retinopathy?: DiabeticRetinopathyData | null;
  privacy_notice: string;
  disclaimer: string;
}

export interface ModelVersion {
  version_tag: string;
  task: string;
  architecture: string;
  checkpoint_name: string;
  input_resolution: number;
  dataset_version: string;
  split_version: string;
  temperature: number;
  recommended_threshold: number;
  status: string;
  limitations: string[];
  metrics: Record<string, number | string>;
  active_in_memory: boolean;
}

export interface ModelsInfoResponse {
  device: string;
  classifier_loaded: boolean;
  segmentation_loaded: boolean;
  dr_loaded?: boolean;
  active_dr?: Record<string, unknown> | null;
  active_classifier: Record<string, unknown> | null;
  active_segmentation: Record<string, unknown> | null;
  registered_models: ModelVersion[];
  disclaimer: string;
}

export interface EvaluationRun {
  run_name: string;
  model_version: string;
  dataset_name: string;
  split_type: "validation" | "calibration" | "official_test";
  n_samples: number;
  n_positives: number | null;
  auroc: number | null;
  auprc: number | null;
  sensitivity: number | null;
  specificity: number | null;
  f1: number | null;
  ece: number | null;
  brier: number | null;
  mean_dice: number | null;
  od_dice: number | null;
  oc_dice: number | null;
  operating_point_note: string;
  leakage_audit_note: string;
}

export interface EvaluationsResponse {
  total: number;
  runs: EvaluationRun[];
  disclaimer: string;
}

export interface InferenceHistoryItem {
  request_id: string;
  image_sha256: string;
  image_width: number;
  image_height: number;
  task: string;
  model_version: string;
  device: string;
  used_tta: boolean;
  include_gradcam: boolean;
  include_segmentation: boolean;
  calibrated_probability: number | null;
  threshold_used: number | null;
  screening_category: string | null;
  abstained: boolean;
  abstention_reasons: string[];
  od_cup_to_disc_ratio: number | null;
  latency_ms: number;
  created_at: string;
  expires_at: string;
}

export interface HistoryListResponse {
  total: number;
  retention_days: number;
  store_uploaded_images: boolean;
  items: InferenceHistoryItem[];
}

export interface CheckpointAuditItem {
  checkpoint_name: string;
  checkpoint_path: string;
  file_sha256_prefix: string;
  file_size_mb: number;
  declared_architecture: string;
  inferred_family: string;
  experiment_id: string;
  input_resolution: number;
  parameter_tensors: number;
  status: string;
  warnings: string[];
}

export interface ModelAuditResponse {
  live_checkpoint_audits: CheckpointAuditItem[];
  all_live_verified: boolean;
  offline_repository_audit: Record<string, unknown> | null;
  lockbox_summary: {
    glaucoma_lockbox_sha256_hashes: number;
    dr_lockbox_sha256_hashes: number;
    cross_split_exact_overlaps: number;
  };
  disclaimer: string;
}

export interface EvaluationCurvesCohort {
  cohort_name: string;
  model_version: string;
  split_type: string;
  n_samples: number;
  n_positives: number;
  metrics: {
    auroc: number | null;
    auprc: number | null;
    sensitivity: number;
    specificity: number;
    f1: number;
    balanced_accuracy: number;
    ece: number;
    brier: number;
  };
  confusion_matrix: { tp: number; fp: number; tn: number; fn: number };
  curves: {
    roc: Array<{ fpr: number; tpr: number; threshold: number }>;
    pr: Array<{ recall: number; precision: number }>;
    calibration: Array<{ bin_lower: number; bin_upper: number; count: number; mean_predicted: number; empirical_positive_rate: number }>;
  };
}

export interface EvaluationCurvesResponse {
  total_reports: number;
  reports: Array<{ generated_at: string; model_version: string; cohorts: EvaluationCurvesCohort[] }>;
  note: string;
  disclaimer: string;
}

export interface CaseSummary {
  case_id: string;
  eye_laterality: "OD" | "OS" | "OU" | "Unspecified";
  status: string;
  clinical_notes: string;
  latest_request_id: string | null;
  quality_grade: string | null;
  glaucoma_probability: number | null;
  dr_grade_label: string | null;
  requires_human_review: boolean;
  report_snapshot: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
  expires_at: string;
}

export interface CaseListResponse {
  total: number;
  items: CaseSummary[];
}

export interface OverviewStatsResponse {
  total_screenings: number;
  abstained_count: number;
  avg_db_latency_ms: number;
  total_cases: number;
  review_required_cases: number;
  registered_models_count: number;
  evaluation_runs_count: number;
  auth_enabled: boolean;
  rate_limit_per_min: number;
  disclaimer: string;
}
