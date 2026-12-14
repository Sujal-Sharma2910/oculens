#!/usr/bin/env python3
"""
OcuLens AI — Phase 5 Frontend Platform Redesign & Workflows Patcher.

Safely upgrades an existing OcuLens AI frontend (v4.x / v5.x) in-place with `.phase5.bak` backups:
  1. `frontend/src/types/api.ts`: adds Phase 2/3/4 TypeScript contracts (`QualityIssue`,
     `CheckpointAudit`, `CaseSummary`, `OverviewStatsResponse`, `EvaluationCurvesResponse`,
     plus raw Grad-CAM `heatmap_png_base64`, `target_layer`, `limitations`, and uncertainty referral fields).
  2. `frontend/src/api/client.ts`: adds sessionStorage-only `X-API-Key` support, `getOverview()`,
     `getAudit()`, `getEvaluationCurves()`, `listCases()`, `createCase()`, `deleteCase()`,
     and optional `caseId` attachment on `analyzeFundus()`.
  3. `frontend/src/App.tsx`: wires `OverviewDashboard`, `ScreeningHistoryPanel`,
     `GradCAMOverlayControls`, `ModelAuditAndCurvesPanel`, and `SystemSettingsPanel` into
     navigation (`Overview`, `New Screening`, `Screening History`, `Model Intelligence`,
     `Research & Validation`, `System Settings`) while preserving all existing features.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(".").resolve()


def backup_once(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".phase5.bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def patch_types_api_ts() -> None:
    p = ROOT / "frontend/src/types/api.ts"
    src = p.read_text(encoding="utf-8")
    if "OverviewStatsResponse" in src:
        print("[SKIP] frontend/src/types/api.ts already has Phase 5 types.")
        return
    backup_once(p)

    # Expand GradCAMData
    src = src.replace(
        "export interface GradCAMData {\n  overlay_png_base64: string;",
        "export interface GradCAMData {\n"
        "  overlay_png_base64: string;\n"
        "  heatmap_png_base64?: string | null;\n"
        "  target_layer?: string | null;\n"
        "  method?: string;\n"
        "  limitations?: string[];",
        1,
    )

    # Expand ScreeningData uncertainty & quality_diagnostics
    src = src.replace(
        "  uncertainty: {\n    predictive_entropy: number;\n    mc_dropout_std: number;\n    mc_passes: number;\n  };",
        "  uncertainty: {\n"
        "    predictive_entropy: number;\n"
        "    mc_dropout_std: number;\n"
        "    mc_passes: number;\n"
        "    member_disagreement_std?: number;\n"
        "    margin_from_threshold?: number;\n"
        "    confidence_tier?: string;\n"
        "    requires_human_review?: boolean;\n"
        "    review_reasons?: string[];\n"
        "  };",
        1,
    )
    src = src.replace(
        "  quality_diagnostics: {\n    laplacian_var: number;\n    fg_mean_luma: number;\n    fg_fraction: number;\n  };",
        "  quality_diagnostics: {\n"
        "    laplacian_var: number;\n"
        "    fg_mean_luma: number;\n"
        "    fg_fraction: number;\n"
        "    suitable?: boolean;\n"
        "    grade?: string;\n"
        "    rms_contrast?: number;\n"
        "    dynamic_range?: number;\n"
        "    issues?: Array<{ code: string; severity: string; metric: string; value: number; threshold: number; message: string }>;\n"
        "  };",
        1,
    )

    # Expand ModelsInfoResponse
    src = src.replace(
        "export interface ModelsInfoResponse {\n  device: string;\n  classifier_loaded: boolean;\n  segmentation_loaded: boolean;",
        "export interface ModelsInfoResponse {\n  device: string;\n  classifier_loaded: boolean;\n  segmentation_loaded: boolean;\n  dr_loaded?: boolean;\n  active_dr?: Record<string, unknown> | null;",
        1,
    )

    # Append Phase 3 & Phase 4 response interfaces
    extra = """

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
"""
    p.write_text(src.rstrip() + extra, encoding="utf-8")
    print("[PATCHED] frontend/src/types/api.ts")


def patch_client_ts() -> None:
    p = ROOT / "frontend/src/api/client.ts"
    src = p.read_text(encoding="utf-8")
    if "getSessionApiKey" in src:
        print("[SKIP] frontend/src/api/client.ts already has Phase 5 client methods.")
        return
    backup_once(p)

    src = src.replace(
        "  ModelsInfoResponse,\n} from \"../types/api\";",
        "  CaseListResponse,\n"
        "  CaseSummary,\n"
        "  EvaluationCurvesResponse,\n"
        "  ModelAuditResponse,\n"
        "  ModelsInfoResponse,\n"
        "  OverviewStatsResponse,\n"
        '} from "../types/api";',
        1,
    )

    session_key_helpers = """const SESSION_KEY_STORAGE = "oculens_session_api_key";

export function getSessionApiKey(): string {
  if (typeof window === "undefined") return "";
  return window.sessionStorage.getItem(SESSION_KEY_STORAGE) || "";
}

export function setSessionApiKey(key: string): void {
  if (typeof window === "undefined") return;
  const clean = key.trim();
  if (clean) window.sessionStorage.setItem(SESSION_KEY_STORAGE, clean);
  else window.sessionStorage.removeItem(SESSION_KEY_STORAGE);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getApiBaseUrl();
  const headers = new Headers(init?.headers || {});
  const apiKey = getSessionApiKey();
  if (apiKey && !headers.has("X-API-Key")) {
    headers.set("X-API-Key", apiKey);
  }
  const res = await fetch(`${base}${path}`, { ...init, headers });"""

    old_req = "async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {\n  const base = getApiBaseUrl();\n  const res = await fetch(`${base}${path}`, init);"
    assert old_req in src, "requestJson anchor not found in client.ts"
    src = src.replace(old_req, session_key_helpers, 1)

    # Add Phase 3 & 4 endpoints + caseId option on analyzeFundus
    src = src.replace(
        "      includeSegmentation: boolean;\n    }",
        "      includeSegmentation: boolean;\n      caseId?: string;\n    }",
        1,
    )
    src = src.replace(
        "      include_segmentation: String(options.includeSegmentation),\n    });",
        "      include_segmentation: String(options.includeSegmentation),\n    });\n    if (options.caseId && options.caseId.trim()) params.set(\"case_id\", options.caseId.trim());",
        1,
    )

    new_methods = """  getOverview: () => requestJson<OverviewStatsResponse>("/api/v1/overview"),
  getAudit: () => requestJson<ModelAuditResponse>("/api/v1/audit"),
  getEvaluationCurves: () => requestJson<EvaluationCurvesResponse>("/api/v1/evaluations/curves"),
  listCases: (q?: string, status?: string) => {
    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (status) params.set("status", status);
    const qs = params.toString();
    return requestJson<CaseListResponse>(qs ? `/api/v1/cases?${qs}` : "/api/v1/cases");
  },
  createCase: (body: { case_id?: string; eye_laterality: "OD" | "OS" | "OU" | "Unspecified"; clinical_notes?: string }) =>
    requestJson<CaseSummary>("/api/v1/cases", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteCase: (caseId: string) =>
    requestJson<{ deleted: boolean }>(`/api/v1/cases/${encodeURIComponent(caseId)}`, { method: "DELETE" }),
  getHealth:"""
    src = src.replace("  getHealth:", new_methods, 1)
    p.write_text(src, encoding="utf-8")
    print("[PATCHED] frontend/src/api/client.ts")


def patch_app_tsx() -> None:
    p = ROOT / "frontend/src/App.tsx"
    src = p.read_text(encoding="utf-8")
    if "OverviewDashboard" in src:
        print("[SKIP] frontend/src/App.tsx already has Phase 5 screens.")
        return
    backup_once(p)

    # 1. Add component imports
    imp_anchor = 'import type {'
    new_imps = (
        'import { GradCAMOverlayControls } from "./components/GradCAMOverlayControls";\n'
        'import { ModelAuditAndCurvesPanel } from "./components/ModelAuditAndCurvesPanel";\n'
        'import { OverviewDashboard } from "./components/OverviewDashboard";\n'
        'import { ScreeningHistoryPanel } from "./components/ScreeningHistoryPanel";\n'
        'import { SystemSettingsPanel } from "./components/SystemSettingsPanel";\n'
        'import type {'
    )
    assert imp_anchor in src, "type import anchor not found in App.tsx"
    src = src.replace(imp_anchor, new_imps, 1)

    src = src.replace(
        "  ModelsInfoResponse,\n} from \"./types/api\";",
        "  EvaluationCurvesResponse,\n  ModelAuditResponse,\n  ModelsInfoResponse,\n  OverviewStatsResponse,\n} from \"./types/api\";",
        1,
    )

    # 2. Expand TabKey cleanly
    if 'type TabKey = "analyze" | "bilateral" | "overview" | "evaluations" | "models";' in src:
        src = src.replace(
            'type TabKey = "analyze" | "bilateral" | "overview" | "evaluations" | "models";',
            'type TabKey = "dashboard" | "analyze" | "bilateral" | "cases" | "overview" | "evaluations" | "models" | "settings";',
            1,
        )
    elif 'type TabKey = "analyze" | "overview" | "evaluations" | "models";' in src:
        src = src.replace(
            'type TabKey = "analyze" | "overview" | "evaluations" | "models";',
            'type TabKey = "dashboard" | "analyze" | "cases" | "overview" | "evaluations" | "models" | "settings";',
            1,
        )

    # 3. Add overview/audit/curves state + fetch inside refreshCore
    state_anchor = "  const [history, setHistory] = useState<HistoryListResponse | null>(null);"
    state_repl = (
        state_anchor
        + "\n  const [overviewStats, setOverviewStats] = useState<OverviewStatsResponse | null>(null);"
        + "\n  const [auditReport, setAuditReport] = useState<ModelAuditResponse | null>(null);"
        + "\n  const [evalCurves, setEvalCurves] = useState<EvaluationCurvesResponse | null>(null);"
    )
    assert state_anchor in src, "history state anchor not found in App.tsx"
    src = src.replace(state_anchor, state_repl, 1)

    core_anchor = "      const [h, m, hist] = await Promise.all([\n        apiClient.getHealth(),\n        apiClient.getModels(),\n        apiClient.getHistory(25),\n      ]);"
    core_repl = (
        "      const [h, m, hist, ov, aud, crv] = await Promise.all([\n"
        "        apiClient.getHealth(),\n"
        "        apiClient.getModels(),\n"
        "        apiClient.getHistory(25),\n"
        "        apiClient.getOverview().catch(() => null),\n"
        "        apiClient.getAudit().catch(() => null),\n"
        "        apiClient.getEvaluationCurves().catch(() => null),\n"
        "      ]);\n"
        "      setOverviewStats(ov);\n"
        "      setAuditReport(aud);\n"
        "      setEvalCurves(crv);"
    )
    assert core_anchor in src, "refreshCore Promise.all anchor not found in App.tsx"
    src = src.replace(core_anchor, core_repl, 1)

    # 4. Pass caseId to analyzeFundus if caseId state exists
    if "includeSegmentation,\n      });" in src:
        src = src.replace(
            "includeSegmentation,\n      });",
            "includeSegmentation,\n        caseId: caseId.trim() || undefined,\n      });",
            1,
        )

    # 5. Add Sidebar / Nav buttons for Overview, Screening History, System Settings
    if 'className="sidebar-nav"' in src:
        nav_anchor = '<div className="sidebar-section-label">Clinical</div>\n          <nav className="sidebar-nav">'
        nav_repl = (
            '<div className="sidebar-section-label">Clinical</div>\n          <nav className="sidebar-nav">\n'
            '            <button type="button" className={`sidebar-item ${tab === "dashboard" ? "active" : ""}`} onClick={() => setTab("dashboard")}>\n'
            '              Overview\n'
            '            </button>'
        )
        if nav_anchor in src:
            src = src.replace(nav_anchor, nav_repl, 1)

        hist_btn_anchor = "              Bilateral OD / OS\n            </button>"
        hist_btn_repl = (
            hist_btn_anchor
            + '\n            <button type="button" className={`sidebar-item ${tab === "cases" ? "active" : ""}`} onClick={() => setTab("cases")}>\n'
            + "              Screening History\n"
            + "            </button>"
        )
        if hist_btn_anchor in src:
            src = src.replace(hist_btn_anchor, hist_btn_repl, 1)

        settings_btn_anchor = "              Model Registry\n            </button>"
        settings_btn_repl = (
            settings_btn_anchor
            + '\n            <button type="button" className={`sidebar-item ${tab === "settings" ? "active" : ""}`} onClick={() => setTab("settings")}>\n'
            + "              System Settings\n"
            + "            </button>"
        )
        if settings_btn_anchor in src:
            src = src.replace(settings_btn_anchor, settings_btn_repl, 1)

    # 6. Inject GradCAMOverlayControls right below optical-meta when Grad-CAM is active
    meta_anchor = '''                        <span>
                          {analysis.total_latency_ms.toFixed(0)} ms · {analysis.device.toUpperCase()}
                        </span>
                      </div>
                    )}'''
    if meta_anchor in src and "<GradCAMOverlayControls" not in src:
        src = src.replace(
            meta_anchor,
            meta_anchor
            + '''
                    {analysis?.screening?.gradcam && activeLayer === "gradcam" && analysis.original_preview_png_base64 && (
                      <GradCAMOverlayControls
                        originalPreviewBase64={analysis.original_preview_png_base64}
                        gradcam={analysis.screening.gradcam}
                      />
                    )}''',
            1,
        )

    # 7. Render new Phase 5 tab panels right before {tab === "analyze" && (
    analyze_tab_anchor = '{tab === "analyze" && ('
    new_panels = """{tab === "dashboard" && (
          <OverviewDashboard
            health={health}
            models={models}
            overview={overviewStats}
            onNavigate={(next) => setTab(next)}
          />
        )}

        {tab === "cases" && (
          <ScreeningHistoryPanel
            history={history}
            onSelectCaseForScreening={(cid, lat) => {
              setCaseId(cid);
              setLaterality(lat === "OD" || lat === "OS" ? lat : "UNASSIGNED");
              setTab("analyze");
            }}
            onRefresh={() => void refreshCore()}
          />
        )}

        {tab === "settings" && (
          <SystemSettingsPanel
            health={health}
            overview={overviewStats}
            onApplied={() => void refreshCore()}
          />
        )}

        """
    assert analyze_tab_anchor in src, "analyze tab anchor not found in App.tsx"
    src = src.replace(analyze_tab_anchor, new_panels + analyze_tab_anchor, 1)

    # 8. Attach ModelAuditAndCurvesPanel at the bottom of evaluations tab
    eval_end_anchor = '        {tab === "models" && ('
    if eval_end_anchor in src:
        src = src.replace(
            eval_end_anchor,
            '        {tab === "evaluations" && <ModelAuditAndCurvesPanel audit={auditReport} curves={evalCurves} />}\n\n'
            + eval_end_anchor,
            1,
        )

    p.write_text(src, encoding="utf-8")
    print("[PATCHED] frontend/src/App.tsx")


def main() -> None:
    patch_types_api_ts()
    patch_client_ts()
    patch_app_tsx()
    print("\nPhase 5 Frontend Platform Redesign applied successfully.")


if __name__ == "__main__":
    main()
