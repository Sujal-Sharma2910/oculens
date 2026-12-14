import React, { useEffect, useRef, useState } from "react";
import { apiClient, getApiBaseUrl, setApiBaseUrl } from "./api/client";
import { BilateralWorkspace } from "./components/BilateralWorkspace";
import { DiabeticRetinopathyCard } from "./components/DiabeticRetinopathyCard";
import { RiskRing } from "./components/RiskRing";
import { buildClinicalImpression } from "./utils/clinicalImpression";
import { SampleCasesStrip, type SampleCase } from "./components/SampleCasesStrip";
import { TechnicalDiagnosticsPanel } from "./components/TechnicalDiagnosticsPanel";
import { openClinicalPdfReport } from "./utils/clinicalPdfReport";
import { GradCAMOverlayControls } from "./components/GradCAMOverlayControls";
import { ModelAuditAndCurvesPanel } from "./components/ModelAuditAndCurvesPanel";
import { OverviewDashboard } from "./components/OverviewDashboard";
import { ScreeningHistoryPanel } from "./components/ScreeningHistoryPanel";
import { SystemSettingsPanel } from "./components/SystemSettingsPanel";
import type {
  AnalyzeResponse,
  EvaluationsResponse,
  HealthResponse,
  HistoryListResponse,
  EvaluationCurvesResponse,
  ModelAuditResponse,
  ModelsInfoResponse,
  OverviewStatsResponse,
} from "./types/api";

type TabKey = "dashboard" | "analyze" | "bilateral" | "cases" | "overview" | "evaluations" | "models" | "settings";
type ViewLayer = "original" | "gradcam" | "dr_gradcam" | "od_oc_overlay" | "od_oc_mask";
type ThemeMode = "dark" | "light";
type Laterality = "UNASSIGNED" | "OD" | "OS";

const ABSTENTION_LABELS: Record<string, string> = {
  stage0_non_fundus_or_ungradable: "Stage-0 Gatekeeper: Non-fundus or ungradable image",
  low_image_sharpness: "Low optical sharpness (blurry fundus)",
  dark_or_overexposed_fundus: "Severe under- or over-exposure",
  insufficient_fundus_field: "Insufficient retinal field of view",
  high_predictive_uncertainty: "High ensemble predictive uncertainty",
};

function fmt(n: number | null | undefined, digits = 4): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

function fmtPct(n: number | null | undefined, digits = 1): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function humanizeReason(reason: string): string {
  return ABSTENTION_LABELS[reason] || reason.replace(/_/g, " ");
}

function categoryBadgeClass(category: string | null | undefined, abstained?: boolean): string {
  if (abstained) return "badge badge-warn";
  const lower = (category || "").toLowerCase();
  if (lower.includes("referable") || lower.includes("glaucoma") || lower.includes("high") || lower.includes("elevated")) {
    return "badge badge-high";
  }
  return "badge badge-low";
}

function splitBadgeClass(split: string): string {
  if (split === "official_test") return "badge badge-teal";
  if (split === "calibration") return "badge badge-info";
  return "badge badge-warn";
}

function sharpnessStatus(val: number): { label: string; cls: string } {
  if (val >= 45) return { label: "Adequate", cls: "badge badge-low" };
  if (val >= 20) return { label: "Marginal", cls: "badge badge-warn" };
  return { label: "Blurry", cls: "badge badge-high" };
}

function lumaStatus(val: number): { label: string; cls: string } {
  if (val >= 35 && val <= 215) return { label: "Balanced", cls: "badge badge-low" };
  return { label: "Check Exp.", cls: "badge badge-warn" };
}

function coverageStatus(val: number): { label: string; cls: string } {
  if (val >= 0.45) return { label: "Full FOV", cls: "badge badge-low" };
  return { label: "Partial FOV", cls: "badge badge-warn" };
}

function layerLabel(layer: ViewLayer): string {
  if (layer === "gradcam") return "Glaucoma AI Focus";
  if (layer === "dr_gradcam") return "DR Lesion Focus";
  if (layer === "od_oc_overlay") return "OD/OC U-Net Overlay";
  if (layer === "od_oc_mask") return "OD/OC Binary Mask";
  return "Original Fundus";
}

export default function App() {
  const [tab, setTab] = useState<TabKey>("analyze");
  const [theme, setTheme] = useState<ThemeMode>("light");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelsInfoResponse | null>(null);
  const [evaluations, setEvaluations] = useState<EvaluationsResponse | null>(null);
  const [history, setHistory] = useState<HistoryListResponse | null>(null);
  const [overviewStats, setOverviewStats] = useState<OverviewStatsResponse | null>(null);
  const [auditReport, setAuditReport] = useState<ModelAuditResponse | null>(null);
  const [evalCurves, setEvalCurves] = useState<EvaluationCurvesResponse | null>(null);
  const [splitFilter, setSplitFilter] = useState<string>("");
  const [historyFilter, setHistoryFilter] = useState<string>("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [backendUrlInput, setBackendUrlInput] = useState<string>(() => getApiBaseUrl());
  const [showBackendBar, setShowBackendBar] = useState<boolean>(false);

  // Session-only clinical case context (never persisted on server)
  const [caseId, setCaseId] = useState<string>("");
  const [laterality, setLaterality] = useState<Laterality>("UNASSIGNED");

  // Analysis & optical viewer state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [threshold, setThreshold] = useState<number>(0.5);
  const [useTta, setUseTta] = useState<boolean>(false);
  const [includeGradcam, setIncludeGradcam] = useState<boolean>(true);
  const [includeSegmentation, setIncludeSegmentation] = useState<boolean>(true);
  const [analyzing, setAnalyzing] = useState<boolean>(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [activeLayer, setActiveLayer] = useState<ViewLayer>("original");
  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [redFree, setRedFree] = useState<boolean>(false);
  const [zoom, setZoom] = useState<number>(1);
  const [copiedSummary, setCopiedSummary] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Keyboard shortcuts for clinical review speed (1-4 layers, C compare, G red-free)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      if (tab !== "analyze" || !analysis) return;

      if (e.key === "1") setActiveLayer("original");
      else if (e.key === "2" && analysis.screening?.gradcam?.overlay_png_base64) setActiveLayer("gradcam");
      else if (e.key === "3" && analysis.segmentation?.overlay_png_base64) setActiveLayer("od_oc_overlay");
      else if (e.key === "4" && analysis.segmentation?.mask_png_base64) setActiveLayer("od_oc_mask");
      else if (e.key.toLowerCase() === "c") setCompareMode((v) => !v);
      else if (e.key.toLowerCase() === "g") setRedFree((v) => !v);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [tab, analysis]);

  const refreshCore = async () => {
    try {
      const [h, m, hist, ov, aud, crv] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getModels(),
        apiClient.getHistory(25),
        apiClient.getOverview().catch(() => null),
        apiClient.getAudit().catch(() => null),
        apiClient.getEvaluationCurves().catch(() => null),
      ]);
      setOverviewStats(ov);
      setAuditReport(aud);
      setEvalCurves(crv);
      setHealth(h);
      setModels(m);
      setHistory(hist);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to connect to OcuLens AI backend.");
    }
  };

  const refreshEvaluations = async (split: string) => {
    try {
      const ev = await apiClient.getEvaluations(split || undefined);
      setEvaluations(ev);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to load evaluation benchmarks.");
    }
  };

  useEffect(() => {
    void refreshCore();
  }, []);

  useEffect(() => {
    void refreshEvaluations(splitFilter);
  }, [splitFilter]);

  useEffect(() => {
    return () => {
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    };
  }, [localPreviewUrl]);

  const handleSelectFile = (file: File | null) => {
    if (!file) return;
    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setSelectedFile(file);
    setLocalPreviewUrl(URL.createObjectURL(file));
    setAnalyzeError(null);
    setAnalysis(null);
    setActiveLayer("original");
    setZoom(1);
    setCompareMode(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) handleSelectFile(dropped);
  };

  const runAnalysis = async () => {
    if (!selectedFile) return;
    setAnalyzing(true);
    setAnalyzeError(null);
    try {
      const res = await apiClient.analyzeFundus(selectedFile, {
        threshold,
        useTta,
        includeGradcam,
        includeSegmentation,
        caseId: caseId.trim() || undefined,
      });
      setAnalysis(res);
      if (res.screening?.gradcam?.overlay_png_base64) {
        setActiveLayer("gradcam");
      } else if (res.segmentation?.overlay_png_base64) {
        setActiveLayer("od_oc_overlay");
      } else {
        setActiveLayer("original");
      }
      void refreshCore();
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : "Analysis request failed.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleLoadSample = async (sample: SampleCase) => {
    setAnalyzeError(null);
    setAnalyzing(true);
    setCaseId(sample.caseId);
    setLaterality(sample.eye);
    try {
      const resp = await fetch(sample.fileUrl);
      if (!resp.ok) throw new Error(`Sample scan unavailable (${resp.status}).`);
      const blob = await resp.blob();
      const file = new File([blob], sample.fileName, { type: "image/jpeg" });
      setSelectedFile(file);
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
      setLocalPreviewUrl(URL.createObjectURL(file));

      const res = await apiClient.analyzeFundus(file, {
        threshold,
        useTta,
        includeGradcam,
        includeSegmentation,
      });
      setAnalysis(res);
      if (res.segmentation?.overlay_png_base64) {
        setActiveLayer("od_oc_overlay");
      } else if (res.screening?.gradcam?.overlay_png_base64) {
        setActiveLayer("gradcam");
      } else {
        setActiveLayer("original");
      }
      void refreshCore();
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : "Failed to load sample scan.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleCopyClinicalSummary = async () => {
    if (!analysis) return;
    const s = analysis.screening;
    const seg = analysis.segmentation;
    const lines = [
      "OcuLens AI — Ophthalmic Research Screening Summary",
      "--------------------------------------------------",
      `Case ID: ${caseId.trim() || "Unassigned"} | Eye: ${laterality} | Request: ${analysis.request_id}`,
      `Image: ${analysis.image_width}x${analysis.image_height} ${analysis.image_format} | SHA-256: ${analysis.image_sha256.slice(0, 16)}`,
      s
        ? `Calibrated Glaucoma Model Score: ${(s.calibrated_probability * 100).toFixed(1)}% (Configured threshold: ${s.threshold_used.toFixed(2)})`
        : "Screening: Not executed",
      s ? `Screening Status: ${s.abstained ? "ABSTAINED" : s.screening_category}` : "",
      s && s.abstained ? `Abstention Reasons: ${s.abstention_reasons.map(humanizeReason).join("; ")}` : "",
      seg
        ? `Optic Disc/Cup Morphology: vCDR=${fmt(seg.morphology.vertical_cdr, 3)}, hCDR=${fmt(seg.morphology.horizontal_cdr, 3)}, aCDR=${fmt(seg.morphology.area_cdr, 3)}`
        : "",
      s
        ? `Optical Quality: Sharpness=${fmt(s.quality_diagnostics.laplacian_var, 1)}, Luma=${fmt(s.quality_diagnostics.fg_mean_luma, 1)}, FOV=${fmtPct(s.quality_diagnostics.fg_fraction, 1)}`
        : "",
      `Model: ${s?.model_version || "—"} | Latency: ${analysis.total_latency_ms.toFixed(0)} ms (${analysis.device.toUpperCase()})`,
      `Notice: ${analysis.disclaimer}`,
    ].filter(Boolean);

    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      setCopiedSummary(true);
      setTimeout(() => setCopiedSummary(false), 2000);
    } catch {
      // Clipboard API may be unavailable on non-HTTPS origins
    }
  };

  const handleDownloadJson = () => {
    if (!analysis) return;
    const payload = {
      case_id: caseId.trim() || null,
      laterality,
      exported_at: new Date().toISOString(),
      request_id: analysis.request_id,
      image_sha256: analysis.image_sha256,
      dimensions: `${analysis.image_width}x${analysis.image_height}`,
      device: analysis.device,
      total_latency_ms: analysis.total_latency_ms,
      screening: analysis.screening
        ? {
            model_version: analysis.screening.model_version,
            calibrated_probability: analysis.screening.calibrated_probability,
            threshold_used: analysis.screening.threshold_used,
            screening_category: analysis.screening.screening_category,
            abstained: analysis.screening.abstained,
            abstention_reasons: analysis.screening.abstention_reasons,
            temperature: analysis.screening.temperature,
            uncertainty: analysis.screening.uncertainty,
            quality_diagnostics: analysis.screening.quality_diagnostics,
          }
        : null,
      morphology: analysis.segmentation?.morphology ?? null,
      disclaimer: analysis.disclaimer,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `oculens_${caseId.trim() || analysis.request_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDeleteHistoryItem = async (requestId: string) => {
    try {
      await apiClient.deleteHistoryItem(requestId);
      void refreshCore();
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to delete history entry.");
    }
  };

  const handleClearHistory = async () => {
    try {
      await apiClient.clearHistory();
      void refreshCore();
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to clear history.");
    }
  };

  const originalSrc = analysis
    ? `data:image/png;base64,${analysis.original_preview_png_base64}`
    : localPreviewUrl;

  const activeImageSrc = (() => {
    if (!analysis) return localPreviewUrl;
    if (activeLayer === "gradcam" && analysis.screening?.gradcam?.overlay_png_base64) {
      return `data:image/png;base64,${analysis.screening.gradcam.overlay_png_base64}`;
    }
    if (activeLayer === "dr_gradcam" && analysis.diabetic_retinopathy?.gradcam_overlay_png_base64) {
      return `data:image/png;base64,${analysis.diabetic_retinopathy.gradcam_overlay_png_base64}`;
    }
    if (activeLayer === "od_oc_overlay" && analysis.segmentation?.overlay_png_base64) {
      return `data:image/png;base64,${analysis.segmentation.overlay_png_base64}`;
    }
    if (activeLayer === "od_oc_mask" && analysis.segmentation?.mask_png_base64) {
      return `data:image/png;base64,${analysis.segmentation.mask_png_base64}`;
    }
    return originalSrc;
  })();

  const screening = analysis?.screening ?? null;
  const segmentation = analysis?.segmentation ?? null;
  const probPct = screening ? Math.max(0, Math.min(100, screening.calibrated_probability * 100)) : 0;
  const thrPct = screening ? Math.max(2, Math.min(98, screening.threshold_used * 100)) : threshold * 100;
  const isHighRisk = Boolean(
    screening && !screening.abstained && screening.calibrated_probability >= screening.threshold_used
  );
  const riskTone = screening?.abstained ? "abstain" : isHighRisk ? "high" : "low";

  const vcdr = typeof segmentation?.morphology.vertical_cdr === "number" ? segmentation.morphology.vertical_cdr : null;
  const vcdrMarkerPct = vcdr !== null ? Math.max(2, Math.min(98, vcdr * 100)) : 0;

  const activeClassifierMeta = models?.active_classifier as Record<string, unknown> | null | undefined;
  const gatekeeperActive = Boolean(activeClassifierMeta?.gatekeeper_active);
  const ensembleSize = typeof activeClassifierMeta?.ensemble_size === "number" ? activeClassifierMeta.ensemble_size : 3;

  const filteredHistory = (history?.items ?? []).filter((item) => {
    const q = historyFilter.trim().toLowerCase();
    if (!q) return true;
    return (
      item.request_id.toLowerCase().includes(q) ||
      item.model_version.toLowerCase().includes(q) ||
      (item.screening_category || "").toLowerCase().includes(q) ||
      (item.abstained && "abstained".includes(q))
    );
  });

  return (
    <div className="app-shell">
      <aside className="clinical-sidebar no-print" aria-label="Primary navigation">
        <div>
          <div className="sidebar-brand">
            <div className="sidebar-logo" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                <path
                  d="M2.2 12C4.6 7.5 8 5.2 12 5.2C16 5.2 19.4 7.5 21.8 12C19.4 16.5 16 18.8 12 18.8C8 18.8 4.6 16.5 2.2 12Z"
                  stroke="#ffffff"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <circle cx="12" cy="12" r="3.4" stroke="#ffffff" strokeWidth="1.9" />
                <circle cx="12" cy="12" r="1.2" fill="#ffffff" />
              </svg>
            </div>
            <div>
              <div className="brand-title">
                OcuLens AI
                <span className="brand-version">{health?.app_version || "4.0"}</span>
              </div>
              <div className="brand-sub">Retinal AI Studio</div>
            </div>
          </div>

          <div className="sidebar-section-label">Clinical</div>
          <nav className="sidebar-nav">
            <button type="button" className={`sidebar-item ${tab === "dashboard" ? "active" : ""}`} onClick={() => setTab("dashboard")}>
              Overview
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "analyze" ? "active" : ""}`}
              onClick={() => setTab("analyze")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" />
                <circle cx="12" cy="12" r="3" />
              </svg>
              Screening Workstation
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "bilateral" ? "active" : ""}`}
              onClick={() => setTab("bilateral")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="4" width="7" height="16" rx="2" />
                <rect x="14" y="4" width="7" height="16" rx="2" />
              </svg>
              Bilateral OD / OS
            </button>
            <button type="button" className={`sidebar-item ${tab === "cases" ? "active" : ""}`} onClick={() => setTab("cases")}>
              Screening History
            </button>
          </nav>

          <div className="sidebar-section-label">Research &amp; Lab</div>
          <nav className="sidebar-nav">
            <button
              type="button"
              className={`sidebar-item ${tab === "overview" ? "active" : ""}`}
              onClick={() => setTab("overview")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
              </svg>
              Technical Lab
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "evaluations" ? "active" : ""}`}
              onClick={() => setTab("evaluations")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M3 3v18h18" />
                <path d="m19 9-5 5-4-4-3 3" />
              </svg>
              Benchmarks
            </button>
            <button
              type="button"
              className={`sidebar-item ${tab === "models" ? "active" : ""}`}
              onClick={() => setTab("models")}
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <polygon points="12 2 2 7 12 12 22 7 12 2" />
                <polyline points="2 17 12 22 22 17" />
                <polyline points="2 12 12 17 22 12" />
              </svg>
              Model Registry
            </button>
            <button type="button" className={`sidebar-item ${tab === "settings" ? "active" : ""}`} onClick={() => setTab("settings")}>
              System Settings
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          <button
            type="button"
            className="sidebar-status"
            onClick={() => setShowBackendBar((v) => !v)}
            title="Click to configure Backend API URL"
          >
            <span className="sidebar-status-left">
              <span className={`status-dot ${health ? "" : "offline"}`} />
              <span>{health ? "Screening Ready" : "Connect Backend"}</span>
            </span>
          </button>

          <button
            type="button"
            className="sidebar-theme-btn"
            onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          >
            <span>{theme === "light" ? "Dark Mode" : "Daylight Mode"}</span>
            <span>{theme === "light" ? "☾" : "☀"}</span>
          </button>
        </div>
      </aside>

      <div className="clinical-main">
        {showBackendBar && (
          <div style={{ padding: "12px 30px 0" }}>
            <div className="panel" style={{ padding: "12px 16px" }}>
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <span className="case-label">Backend API</span>
                <input
                  type="text"
                  className="case-input"
                  style={{ flex: 1, minWidth: 240 }}
                  value={backendUrlInput}
                  onChange={(e) => setBackendUrlInput(e.target.value)}
                  placeholder="https://your-backend-url"
                />
                <button type="button" className="btn-secondary" onClick={() => { setApiBaseUrl(backendUrlInput); setShowBackendBar(false); window.location.reload(); }}>
                  Connect
                </button>
              </div>
            </div>
          </div>
        )}
      <main className="container">
        {(showBackendBar || loadError) && (
          <div className="case-bar no-print" style={{ marginBottom: 14 }}>
            <div className="case-bar-group" style={{ flex: 1 }}>
              <span className="case-label">Backend API URL</span>
              <input
                type="url"
                className="case-input"
                style={{ width: "min(420px, 100%)", flex: 1 }}
                placeholder="https://your-tunnel.trycloudflare.com (or blank for same-origin)"
                value={backendUrlInput}
                onChange={(e) => setBackendUrlInput(e.target.value)}
              />
            </div>
            <div className="case-bar-group">
              <button
                type="button"
                className="btn-secondary active"
                onClick={() => {
                  setApiBaseUrl(backendUrlInput);
                  setShowBackendBar(false);
                  void refreshCore();
                  void refreshEvaluations(splitFilter);
                }}
              >
                Connect
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setBackendUrlInput("");
                  setApiBaseUrl("");
                  void refreshCore();
                  void refreshEvaluations(splitFilter);
                }}
              >
                Reset
              </button>
            </div>
          </div>
        )}

        {loadError && (
          <div className="alert-box alert-error">
            <div className="alert-title">Backend Connection Notice</div>
            <div>{loadError}</div>
          </div>
        )}

        {tab === "dashboard" && (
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

        {tab === "analyze" && (
          <>
            <div className="clinical-hero no-print">
              <div>
                <h1>Multi-Disease Retinal Screening</h1>
                <p>
                  Upload a color fundus photograph for glaucoma model scoring, model-estimated 5-stage ICDR diabetic retinopathy
                  categorization, and automated optic disc &amp; cup segmentation measurements.
                </p>
              </div>
              <div className="hero-pills">
                <span className="hero-pill">Glaucoma Model Score</span>
                <span className="hero-pill">Diabetic Retinopathy (ICDR 0–4)</span>
                <span className="hero-pill">Optic Disc &amp; Cup CDR</span>
              </div>
            </div>
            <div className="workbench-grid">
              {/* Left Panel: Case Context, Upload, Optical Viewer */}
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h2 className="panel-title">Fundus Acquisition &amp; Optical Viewer</h2>
                    <p className="panel-subtitle">
                      In-memory retinal image review with side-by-side comparison, zoom, and red-free vessel contrast.
                    </p>
                  </div>
                  <span className="badge badge-teal">Zero-Storage Privacy</span>
                </div>

                {/* Session-only clinical case context */}
                <div className="case-bar no-print">
                  <div className="case-bar-group">
                    <span className="case-label">Case ID</span>
                    <input
                      type="text"
                      className="case-input"
                      placeholder="e.g. STUDY-042"
                      value={caseId}
                      onChange={(e) => setCaseId(e.target.value)}
                      maxLength={32}
                    />
                  </div>
                  <div className="case-bar-group">
                    <span className="case-label">Eye</span>
                    <div className="seg-group" role="group" aria-label="Eye laterality">
                      {(["UNASSIGNED", "OD", "OS"] as Laterality[]).map((side) => (
                        <button
                          key={side}
                          type="button"
                          className={`seg-btn ${laterality === side ? "active" : ""}`}
                          onClick={() => setLaterality(side)}
                        >
                          {side === "UNASSIGNED" ? "N/A" : side === "OD" ? "OD (R)" : "OS (L)"}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/jpeg,image/png,image/tiff,image/bmp,image/webp"
                  style={{ display: "none" }}
                  onChange={(e) => handleSelectFile(e.target.files?.[0] || null)}
                />

                <div
                  className={`dropzone no-print ${selectedFile ? "compact" : ""} ${isDragging ? "dragging" : ""}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 12, justifyContent: selectedFile ? "flex-start" : "center", flexDirection: selectedFile ? "row" : "column" }}>
                    <div className="dropzone-icon" aria-hidden="true">
                      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" strokeLinecap="round" />
                        <polyline points="17 8 12 3 7 8" strokeLinecap="round" strokeLinejoin="round" />
                        <line x1="12" y1="3" x2="12" y2="15" strokeLinecap="round" />
                      </svg>
                    </div>
                    <div>
                      <div className="dropzone-title">
                        {selectedFile ? selectedFile.name : "Drop retinal fundus photograph here, or click to browse"}
                      </div>
                      <div className="dropzone-sub">
                        {selectedFile
                          ? `${formatBytes(selectedFile.size)} · Click or drop to load another scan`
                          : "JPEG, PNG, TIFF, BMP, WEBP (max 15 MB) · Auto-screened by Stage-0 Gatekeeper"}
                      </div>
                    </div>
                  </div>
                  {selectedFile && <span className="btn-secondary">Replace</span>}
                </div>

                <div className="controls-stack no-print">
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={!selectedFile || analyzing}
                    onClick={runAnalysis}
                  >
                    {analyzing ? (
                      <>
                        <span className="spinner" />
                        Analyzing Retinal Scan...
                      </>
                    ) : (
                      "Run Retinal Analysis"
                    )}
                  </button>

                  <details className="threshold-box" style={{ padding: "10px 12px" }}>
                    <summary
                      style={{
                        cursor: "pointer",
                        fontSize: "0.8rem",
                        fontWeight: 600,
                        color: "var(--text-secondary)",
                        userSelect: "none",
                      }}
                    >
                      Advanced Screening Controls (Threshold {threshold.toFixed(2)} ·{" "}
                      {useTta ? "2× TTA" : "Standard"} · {includeSegmentation ? "OD/OC On" : "OD/OC Off"})
                    </summary>

                    <div className="toggle-grid" style={{ marginTop: 12 }}>
                      <div
                        className={`toggle-card ${useTta ? "checked" : ""}`}
                        role="switch"
                        aria-checked={useTta}
                        tabIndex={0}
                        onClick={() => setUseTta((v) => !v)}
                        onKeyDown={(e) => e.key === "Enter" && setUseTta((v) => !v)}
                      >
                        <div>
                          <div className="toggle-label">2-View Horiz. TTA</div>
                          <div className="toggle-hint">Higher stability</div>
                        </div>
                        <span className="switch" />
                      </div>

                      <div
                        className={`toggle-card ${includeGradcam ? "checked" : ""}`}
                        role="switch"
                        aria-checked={includeGradcam}
                        tabIndex={0}
                        onClick={() => setIncludeGradcam((v) => !v)}
                        onKeyDown={(e) => e.key === "Enter" && setIncludeGradcam((v) => !v)}
                      >
                        <div>
                          <div className="toggle-label">AI Focus Map</div>
                          <div className="toggle-hint">Attention overlay</div>
                        </div>
                        <span className="switch" />
                      </div>

                      <div
                        className={`toggle-card ${includeSegmentation ? "checked" : ""}`}
                        role="switch"
                        aria-checked={includeSegmentation}
                        tabIndex={0}
                        onClick={() => setIncludeSegmentation((v) => !v)}
                        onKeyDown={(e) => e.key === "Enter" && setIncludeSegmentation((v) => !v)}
                      >
                        <div>
                          <div className="toggle-label">Optic Disc / Cup</div>
                          <div className="toggle-hint">vCDR &amp; contours</div>
                        </div>
                        <span className="switch" />
                      </div>
                    </div>

                    <div style={{ marginTop: 12 }}>
                      <div className="threshold-top">
                        <div>
                          <span style={{ fontSize: "0.78rem", fontWeight: 600 }}>Glaucoma Cutoff: </span>
                          <span className="threshold-val">{threshold.toFixed(2)}</span>
                        </div>
                        <div className="preset-row">
                          {[
                            { label: "0.25 High Sens", val: 0.25 },
                            { label: "0.50 Balanced", val: 0.5 },
                            { label: "0.65 High Spec", val: 0.65 },
                          ].map((preset) => (
                            <button
                              key={preset.val}
                              type="button"
                              className={`preset-btn ${Math.abs(threshold - preset.val) < 0.005 ? "active" : ""}`}
                              onClick={() => setThreshold(preset.val)}
                            >
                              {preset.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <input
                        type="range"
                        className="range-slider"
                        min={0.05}
                        max={0.95}
                        step={0.01}
                        value={threshold}
                        onChange={(e) => setThreshold(parseFloat(e.target.value))}
                      />
                    </div>
                  </details>
                </div>

                <SampleCasesStrip disabled={analyzing} onSelectSample={handleLoadSample} />

                {analyzeError && (
                  <div className="alert-box alert-error section-gap" style={{ marginBottom: 0 }}>
                    <div className="alert-title">Inference Error</div>
                    <div>{analyzeError}</div>
                  </div>
                )}

                {activeImageSrc && (
                  <div className="viewer-wrap">
                    <div className="viewer-toolbar no-print">
                      <div className="viewer-tabs">
                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "original" ? "active" : ""}`}
                          onClick={() => setActiveLayer("original")}
                        >
                          Original <kbd>1</kbd>
                        </button>
                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "gradcam" ? "active" : ""}`}
                          disabled={!analysis?.screening?.gradcam?.overlay_png_base64}
                          onClick={() => setActiveLayer("gradcam")}
                        >
                          Grad-CAM <kbd>2</kbd>
                        </button>
                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "od_oc_overlay" ? "active" : ""}`}
                          disabled={!analysis?.segmentation?.overlay_png_base64}
                          onClick={() => setActiveLayer("od_oc_overlay")}
                        >
                          OD/OC Overlay <kbd>3</kbd>
                        </button>
                        <button
                          type="button"
                          className={`viewer-tab ${activeLayer === "od_oc_mask" ? "active" : ""}`}
                          disabled={!analysis?.segmentation?.mask_png_base64}
                          onClick={() => setActiveLayer("od_oc_mask")}
                        >
                          Mask <kbd>4</kbd>
                        </button>
                      </div>

                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                        <button
                          type="button"
                          className={`btn-secondary ${compareMode ? "active" : ""}`}
                          disabled={!analysis || activeLayer === "original"}
                          onClick={() => setCompareMode((v) => !v)}
                          title="Compare Original side-by-side with active overlay (Shortcut: C)"
                        >
                          Compare <kbd>C</kbd>
                        </button>
                        <button
                          type="button"
                          className={`btn-secondary ${redFree ? "active" : ""}`}
                          onClick={() => setRedFree((v) => !v)}
                          title="Red-free green-channel vessel contrast filter (Shortcut: G)"
                        >
                          Red-Free <kbd>G</kbd>
                        </button>
                        <div className="seg-group" role="group" aria-label="Optical zoom">
                          {[1, 1.5, 2, 3].map((z) => (
                            <button
                              key={z}
                              type="button"
                              className={`seg-btn ${zoom === z ? "active" : ""}`}
                              onClick={() => setZoom(z)}
                            >
                              {z}×
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    <div className={`optical-stage ${compareMode && activeLayer !== "original" ? "compare" : ""}`}>
                      {compareMode && activeLayer !== "original" && originalSrc && (
                        <div className="optical-frame">
                          <span className="optical-pane-label">Original{laterality !== "UNASSIGNED" ? ` · ${laterality}` : ""}</span>
                          <img
                            src={originalSrc}
                            alt="Original retinal fundus"
                            className={`optical-img ${redFree ? "red-free" : ""}`}
                            style={{ transform: `scale(${zoom})` }}
                          />
                        </div>
                      )}
                      <div className="optical-frame">
                        <span className="optical-pane-label">
                          {layerLabel(activeLayer)}
                          {laterality !== "UNASSIGNED" ? ` · ${laterality}` : ""}
                        </span>
                        <img
                          src={activeImageSrc}
                          alt="Retinal fundus visualization"
                          className={`optical-img ${redFree && activeLayer === "original" ? "red-free" : ""}`}
                          style={{ transform: `scale(${zoom})` }}
                        />
                      </div>
                    </div>

                    {analysis && (
                      <div className="optical-meta">
                        <span>
                          {analysis.image_width}×{analysis.image_height} {analysis.image_format}
                          {caseId.trim() ? ` · ${caseId.trim()}` : ""}
                        </span>
                        <span>SHA-256: {analysis.image_sha256.slice(0, 12)}…</span>
                        <span>
                          {analysis.total_latency_ms.toFixed(0)} ms · {analysis.device.toUpperCase()}
                        </span>
                      </div>
                    )}
                    {analysis?.screening?.gradcam && activeLayer === "gradcam" && analysis.original_preview_png_base64 && (
                      <GradCAMOverlayControls
                        originalPreviewBase64={analysis.original_preview_png_base64}
                        gradcam={analysis.screening.gradcam}
                      />
                    )}
                  </div>
                )}
              </section>

              {/* Right Panel: Structured Clinical Readout, ONH Morphology & Quality Scorecard */}
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h2 className="panel-title">Clinical-Research Screening Readout</h2>
                    <p className="panel-subtitle">
                      Calibrated ensemble model score, optic nerve head segmentation measurements, and Stage-0 quality scorecard.
                    </p>
                  </div>
                  {screening && (
                    <span className={categoryBadgeClass(screening.screening_category, screening.abstained)}>
                      {screening.abstained ? "Quality Review Needed" : screening.screening_category === "elevated_screening_score" ? "Elevated AI Score" : "No Elevated AI Flag"}
                    </span>
                  )}
                </div>

                {!analysis ? (
                  <div className="empty-state">
                    <p className="panel-subtitle" style={{ marginTop: 0 }}>
                      Upload a color retinal fundus photograph on the left and click <strong>Run Retinal Analysis</strong>{" "}
                      for an automated multi-disease screening summary:
                    </p>
                    <div className="pipeline-steps">
                      <div className="pipeline-step">
                        <div className="step-num">01</div>
                        <div>
                          <div className="step-title">Image Quality &amp; Gradability Check</div>
                          <div className="step-desc">
                            Automatically verifies that the uploaded image is a gradable retinal fundus photograph before
                            generating screening scores.
                          </div>
                        </div>
                      </div>
                      <div className="pipeline-step">
                        <div className="step-num">02</div>
                        <div>
                          <div className="step-title">Glaucoma Model Screening &amp; Optic Nerve Head Measurements</div>
                          <div className="step-desc">
                            Produces a research model score alongside automated Optic Disc &amp; Cup contours and
                            segmentation-derived vertical, horizontal, and area Cup-to-Disc measurements. These outputs
                            are not a diagnosis.
                          </div>
                        </div>
                      </div>
                      <div className="pipeline-step">
                        <div className="step-num">03</div>
                        <div>
                          <div className="step-title">Diabetic Retinopathy — Model-Estimated ICDR Category</div>
                          <div className="step-desc">
                            Estimates an ICDR category from No DR to Proliferative DR and displays model scores for
                            referable and higher-grade categories. These are research outputs, not clinical findings.
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  <>
                    {analysis && (() => {
                      const imp = buildClinicalImpression(analysis);
                      const bgMap = {
                        routine: "rgba(16, 185, 129, 0.1)",
                        review: "rgba(245, 158, 11, 0.12)",
                        urgent: "rgba(244, 63, 94, 0.12)",
                        quality: "rgba(148, 163, 184, 0.14)",
                      };
                      const bdMap = {
                        routine: "#10b981",
                        review: "#f59e0b",
                        urgent: "#f43f5e",
                        quality: "#64748b",
                      };
                      return (
                        <div
                          className="clinical-impression-banner"
                          style={{
                            borderRadius: 14,
                            padding: "13px 16px",
                            marginBottom: 14,
                            background: bgMap[imp.level],
                            borderLeft: `4px solid ${bdMap[imp.level]}`,
                          }}
                        >
                          <div style={{ fontSize: "0.88rem", fontWeight: 800, color: "var(--text)" }}>
                            {imp.headline}
                          </div>
                          <div style={{ fontSize: "0.79rem", color: "var(--text-secondary)", marginTop: 3, lineHeight: 1.45 }}>
                            {imp.summary}
                          </div>
                        </div>
                      );
                    })()}

                    {screening?.abstained && (
                      <div className="alert-box alert-warn">
                        <div className="alert-title">Abstention Triggered — Manual Review Recommended</div>
                        <div>
                          The automated Stage-0 quality/gatekeeper layer abstained from issuing a routine screening call.
                        </div>
                        {screening.abstention_reasons.length > 0 && (
                          <div className="reason-chips">
                            {screening.abstention_reasons.map((r) => (
                              <span key={r} className="reason-chip">
                                {humanizeReason(r)}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    {screening && (
                      <div className="risk-hero">
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16 }}>
                          <div>
                            <div className="kpi-label">
                              Glaucoma Model Screening Output
                              {laterality !== "UNASSIGNED" ? ` · ${laterality}` : ""}
                            </div>
                            <div className={`risk-score ${riskTone}`} style={{ fontSize: "1.55rem", marginTop: 2 }}>
                              {screening.abstained
                                ? "Quality Review"
                                : screening.screening_category === "elevated_screening_score"
                                  ? "Elevated AI Score"
                                  : "No Elevated AI Flag"}
                            </div>
                            <div style={{ marginTop: 8 }}>
                              <span
                                className={`badge ${
                                  screening.abstained
                                    ? "badge-warn"
                                    : screening.screening_category === "elevated_screening_score"
                                      ? "badge-high"
                                      : "badge-low"
                                }`}
                              >
                                {screening.abstained
                                  ? "Retake / Manual Review"
                                  : screening.screening_category === "elevated_screening_score"
                                    ? "Professional Interpretation Recommended"
                                    : "No Elevated AI Flag"}
                              </span>
                            </div>
                          </div>
                          <RiskRing
                            valuePct={probPct}
                            tone={riskTone === "high" ? "high" : riskTone === "abstain" ? "warn" : "low"}
                            label="Model score"
                            size={86}
                          />
                        </div>

                        <div className="mini-stats" style={{ gridTemplateColumns: "1fr 1fr" }}>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Image Quality</div>
                            <div className="mini-stat-val">
                              {sharpnessStatus(screening.quality_diagnostics.laplacian_var).label}
                            </div>
                          </div>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Illumination</div>
                            <div className="mini-stat-val">
                              {lumaStatus(screening.quality_diagnostics.fg_mean_luma).label}
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    <DiabeticRetinopathyCard dr={analysis.diabetic_retinopathy} />

                    {segmentation && (
                      <>
                        <div className="divider-label">Optic Nerve Head Measurements</div>
                        <div className="grid-3">
                          <div className="mini-stat">
                            <div className="mini-stat-label">Vertical CDR</div>
                            <div
                              className="mini-stat-val"
                              style={{
                                color: "var(--accent-bright)",
                              }}
                            >
                              {fmt(vcdr, 3)}
                            </div>
                          </div>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Horizontal CDR</div>
                            <div className="mini-stat-val">{fmt((segmentation.morphology as Record<string, number | undefined>).hcdr ?? segmentation.morphology.horizontal_cdr, 3)}</div>
                          </div>
                          <div className="mini-stat">
                            <div className="mini-stat-label">Area CDR</div>
                            <div className="mini-stat-val">{fmt((segmentation.morphology as Record<string, number | undefined>).acdr ?? segmentation.morphology.area_cdr, 3)}</div>
                          </div>
                        </div>

                        {vcdr !== null && (
                          <div className="cdr-ref-box">
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem" }}>
                              <span style={{ fontWeight: 600 }}>Segmentation-Derived vCDR Estimate (Research)</span>
                              <span className="mono" style={{ color: "var(--text-secondary)" }}>
                                {fmt(vcdr, 3)} · not a clinical interpretation
                              </span>
                            </div>
                            <div className="cdr-ref-track">
                              <div className="cdr-marker" style={{ left: `${vcdrMarkerPct}%` }} />
                            </div>
                            <div className="gauge-labels">
                              <span>0.00</span>
                              <span>0.25</span>
                              <span>0.50</span>
                              <span>0.75</span>
                              <span>1.00</span>
                            </div>
                          </div>
                        )}
                      </>
                    )}

                    <div className="action-strip no-print">
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => openClinicalPdfReport({ caseId, laterality, single: analysis })}
                      >
                        Export AI Research Report
                      </button>
                      <button type="button" className="btn-secondary" onClick={() => setTab("overview")}>
                        Technical Diagnostics &rarr;
                      </button>
                      <button type="button" className="btn-secondary" onClick={handleCopyClinicalSummary}>
                        {copiedSummary ? "Copied Summary!" : "Copy Research Summary"}
                      </button>
                    </div>


                  </>
                )}
              </section>
            </div>

          </>
        )}

        {tab === "bilateral" && (
          <BilateralWorkspace
            caseId={caseId}
            threshold={threshold}
            useTta={useTta}
            includeGradcam={includeGradcam}
            includeSegmentation={includeSegmentation}
          />
        )}

        {tab === "overview" && (
          <>
            <TechnicalDiagnosticsPanel analysis={analysis} onDownloadJson={handleDownloadJson} />
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">PAPILA Zero-Shot (3-Model)</div>
                <div className="kpi-value">0.8783</div>
                <div className="kpi-sub">
                  AUROC (95% CI 0.819–0.928) · ECE <strong>0.0456</strong> (−52% vs single CNN) · Brier 0.0899
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Chákṣu Official Test</div>
                <div className="kpi-value">0.9401</div>
                <div className="kpi-sub">
                  2-Model CNN+ViT AUROC (3-Model: <strong>0.9246</strong>, Brier 0.0603, AUPRC 0.7870)
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">DR Zero-Shot (EXP006b 512px)</div>
                <div className="kpi-value">0.9454 / 0.9719</div>
                <div className="kpi-sub">
                  Ref-DR AUROC on Messidor-2 (ECE <strong>0.0476</strong>) &amp; IDRiD (ECE <strong>0.0418</strong>)
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">OD/OC U-Net Segmentation</div>
                <div className="kpi-value">0.8068</div>
                <div className="kpi-sub">Chákṣu Official Test Mean Dice (OD 0.8610 / OC 0.7527)</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Live Engine Telemetry</div>
                <div className="kpi-value">{health ? health.device.toUpperCase() : "—"}</div>
                <div className="kpi-sub">
                  {health
                    ? `${health.total_inferences} inferences · avg ${health.avg_latency_ms.toFixed(0)} ms · DB ${health.database_backend}`
                    : "Waiting for /health telemetry"}
                </div>
              </div>
            </div>

            <div className="grid-2">
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h2 className="panel-title">EXP005 Multi-Center Architecture</h2>
                    <p className="panel-subtitle">
                      Trained with SHA-256 zero-leakage lockbox scrubbing across JustRAIGS, Chákṣu, and SMDG-19 (8,575
                      clean multi-center images).
                    </p>
                  </div>
                  <span className="badge badge-teal">Zero-Leakage</span>
                </div>
                <div className="pipeline-steps" style={{ marginTop: 8 }}>
                  <div className="pipeline-step">
                    <div className="step-num">S0</div>
                    <div>
                      <div className="step-title">Stage-0 Fundus Gatekeeper (MobileNetV3-Large)</div>
                      <div className="step-desc">
                        Screens out non-fundus photographs and ungradable blurry uploads before ensemble scoring.
                      </div>
                    </div>
                  </div>
                  <div className="pipeline-step">
                    <div className="step-num">S1</div>
                    <div>
                      <div className="step-title">3-Model Calibrated Ensemble (CNN + DINOv2 ViT-B/14)</div>
                      <div className="step-desc">
                        Combines <code>exp004</code> ConvNeXt-Tiny, <code>exp005d</code> Multi-Center ConvNeXt-Tiny, and{" "}
                        <code>exp005e</code> Multi-Center DINOv2 ViT-B/14 with independent temperature scaling.
                      </div>
                    </div>
                  </div>
                  <div className="pipeline-step">
                    <div className="step-num">S2</div>
                    <div>
                      <div className="step-title">OD/OC U-Net &amp; Border-Audited Grad-CAM</div>
                      <div className="step-desc">
                        256px optic disc and cup segmentation delivering vCDR/hCDR/aCDR alongside Grad-CAM attribution.
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h2 className="panel-title">PAPILA External-Cohort Score Trend (Research)</h2>
                    <p className="panel-subtitle">
                      Spanish external cohort (420 definite-label cases; 68 suspects shown separately). This is an
                      exploratory cohort-level score trend, not a diagnostic or clinical severity assessment.
                    </p>
                  </div>
                  <span className="badge badge-info">External Cohort</span>
                </div>

                <div className="mono-bars">
                  <div className="mono-bar-row">
                    <span style={{ fontWeight: 600 }}>Healthy</span>
                    <div className="mono-track">
                      <div className="mono-fill" style={{ width: "8.82%", background: "var(--emerald)" }} />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>
                      0.0882
                    </span>
                  </div>
                  <div className="mono-bar-row">
                    <span style={{ fontWeight: 600 }}>Suspect (n=68)</span>
                    <div className="mono-track">
                      <div className="mono-fill" style={{ width: "22.15%", background: "var(--amber)" }} />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>
                      0.2215
                    </span>
                  </div>
                  <div className="mono-bar-row">
                    <span style={{ fontWeight: 600 }}>Glaucoma</span>
                    <div className="mono-track">
                      <div className="mono-fill" style={{ width: "55.48%", background: "var(--rose)" }} />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>
                      0.5548
                    </span>
                  </div>
                </div>

                <div className="divider-label" style={{ marginTop: 20 }}>
                  Runtime Verification
                </div>
                <div className="grid-3">
                  <div className="mini-stat">
                    <div className="mini-stat-label">Classifier</div>
                    <div className="mini-stat-val">{health?.classifier_loaded ? "Loaded" : "Missing"}</div>
                  </div>
                  <div className="mini-stat">
                    <div className="mini-stat-label">Gatekeeper</div>
                    <div className="mini-stat-val">{gatekeeperActive ? "Active" : "Standby"}</div>
                  </div>
                  <div className="mini-stat">
                    <div className="mini-stat-label">OD/OC U-Net</div>
                    <div className="mini-stat-val">{health?.segmentation_loaded ? "Loaded" : "Missing"}</div>
                  </div>
                  <div className="mini-stat">
                    <div className="mini-stat-label">DR 512px</div>
                    <div className="mini-stat-val">{health?.dr_loaded ? "Loaded" : "Missing"}</div>
                  </div>
                </div>
              </section>
            </div>

            {/* Session Audit Log */}
            <section className="panel section-gap no-print">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Session Audit Log</h2>
                  <p className="panel-subtitle">
                    Metadata-only inference history ({history?.total ?? 0} records · retention{" "}
                    {history?.retention_days ?? 30}d · uploaded images stored:{" "}
                    {history?.store_uploaded_images ? "yes" : "no"}).
                  </p>
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                  <input
                    type="text"
                    className="case-input"
                    placeholder="Filter by ID or status..."
                    value={historyFilter}
                    onChange={(e) => setHistoryFilter(e.target.value)}
                    style={{ width: 190 }}
                  />
                  {history && history.items.length > 0 && (
                    <button type="button" className="btn-danger-ghost" onClick={handleClearHistory}>
                      Clear All
                    </button>
                  )}
                </div>
              </div>

              {filteredHistory.length === 0 ? (
                <p className="panel-subtitle" style={{ margin: 0 }}>
                  {history && history.items.length > 0
                    ? "No session entries match your filter."
                    : "No inference records logged yet. Run your first retinal analysis above."}
                </p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Timestamp</th>
                        <th>Request ID</th>
                        <th>Model</th>
                        <th>Cal. Prob</th>
                        <th>vCDR</th>
                        <th>Status</th>
                        <th>Latency</th>
                        <th />
                      </tr>
                    </thead>
                    <tbody>
                      {filteredHistory.map((item) => (
                        <tr key={item.request_id}>
                          <td className="mono">{new Date(item.created_at).toLocaleString()}</td>
                          <td className="mono">{item.request_id.slice(0, 10)}</td>
                          <td className="mono" style={{ maxWidth: 220, overflow: "hidden", textOverflow: "ellipsis" }}>
                            {item.model_version}
                          </td>
                          <td className="mono">{fmtPct(item.calibrated_probability, 1)}</td>
                          <td className="mono">{fmt(item.od_cup_to_disc_ratio, 3)}</td>
                          <td>
                            <span className={categoryBadgeClass(item.screening_category, item.abstained)}>
                              {item.abstained ? "Abstained" : item.screening_category || "Completed"}
                            </span>
                          </td>
                          <td className="mono">{item.latency_ms.toFixed(0)} ms</td>
                          <td style={{ textAlign: "right" }}>
                            <button
                              type="button"
                              className="btn-danger-ghost"
                              onClick={() => handleDeleteHistoryItem(item.request_id)}
                            >
                              Delete
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}

        {tab === "evaluations" && (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Benchmark Evaluation Registry</h2>
                <p className="panel-subtitle">
                  Frozen operating points, calibration error (ECE / Brier), and leakage audit notes across splits.
                </p>
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <a
                  className="btn-secondary"
                  href={apiClient.exportEvaluationsUrl("csv", splitFilter || undefined)}
                  target="_blank"
                  rel="noreferrer"
                >
                  Export CSV
                </a>
                <a
                  className="btn-secondary"
                  href={apiClient.exportEvaluationsUrl("json", splitFilter || undefined)}
                  target="_blank"
                  rel="noreferrer"
                >
                  Export JSON
                </a>
              </div>
            </div>

            <div className="viewer-tabs" style={{ marginBottom: 14 }}>
              {[
                { key: "", label: "All Splits" },
                { key: "official_test", label: "Official Test" },
                { key: "validation", label: "Validation" },
                { key: "calibration", label: "Calibration" },
              ].map((item) => (
                <button
                  key={item.key}
                  type="button"
                  className={`viewer-tab ${splitFilter === item.key ? "active" : ""}`}
                  onClick={() => setSplitFilter(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Dataset</th>
                    <th>Split</th>
                    <th>N</th>
                    <th>AUROC</th>
                    <th>AUPRC</th>
                    <th>Sens</th>
                    <th>Spec</th>
                    <th>F1</th>
                    <th>ECE</th>
                    <th>Brier</th>
                    <th>Mean Dice (OD/OC)</th>
                    <th>Audit Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {evaluations?.runs.map((run) => (
                    <tr key={`${run.run_name}-${run.dataset_name}-${run.split_type}`}>
                      <td>
                        <strong>{run.run_name}</strong>
                        <div className="kpi-sub mono">{run.model_version}</div>
                      </td>
                      <td>{run.dataset_name}</td>
                      <td>
                        <span className={splitBadgeClass(run.split_type)}>{run.split_type}</span>
                      </td>
                      <td className="mono">{run.n_samples}</td>
                      <td className="mono">{fmt(run.auroc)}</td>
                      <td className="mono">{fmt(run.auprc)}</td>
                      <td className="mono">{fmtPct(run.sensitivity)}</td>
                      <td className="mono">{fmtPct(run.specificity)}</td>
                      <td className="mono">{fmt(run.f1)}</td>
                      <td className="mono">{fmt(run.ece)}</td>
                      <td className="mono">{fmt(run.brier)}</td>
                      <td className="mono">
                        {run.mean_dice !== null
                          ? `${run.mean_dice.toFixed(4)} (${run.od_dice?.toFixed(3)}/${run.oc_dice?.toFixed(3)})`
                          : "—"}
                      </td>
                      <td style={{ minWidth: 250 }}>
                        <div>{run.operating_point_note}</div>
                        <div className="kpi-sub">{run.leakage_audit_note}</div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {tab === "evaluations" && <ModelAuditAndCurvesPanel audit={auditReport} curves={evalCurves} />}

        {tab === "models" && (
          <div className="grid-2">
            {models?.registered_models.map((m) => (
              <section className="panel" key={m.version_tag}>
                <div className="panel-header" style={{ marginBottom: 12 }}>
                  <div>
                    <h2 className="panel-title mono">{m.version_tag}</h2>
                    <p className="panel-subtitle">
                      {m.architecture} · {m.input_resolution}px · {m.task}
                    </p>
                  </div>
                  <span className={m.active_in_memory ? "badge badge-teal" : "badge badge-info"}>
                    {m.active_in_memory ? "Loaded in Memory" : "Registered"}
                  </span>
                </div>

                <div className="kpi-sub" style={{ marginBottom: 12 }}>
                  <div>
                    Checkpoint: <code>{m.checkpoint_name}</code>
                  </div>
                  <div style={{ marginTop: 6 }}>
                    Dataset: <code>{m.dataset_version}</code> · Split: <code>{m.split_version}</code>
                  </div>
                  <div style={{ marginTop: 6 }}>
                    Temp: <code>{m.temperature}</code> · Recommended Thr: <code>{m.recommended_threshold}</code>
                  </div>
                </div>

                <div className="divider-label">Known Limitations</div>
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {m.limitations.map((lim, i) => (
                    <li key={i} className="kpi-sub" style={{ marginBottom: 4 }}>
                      {lim}
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        )}
      </main>
        <footer className="clinical-footer-notice no-print">
          <span className="clinical-footer-tag">Research Use Only</span>
          <span>
            {health?.disclaimer ||
              "Non-diagnostic ophthalmic AI research prototype. Outputs are not clinically cleared and must not replace examination by a qualified ophthalmologist."}
          </span>
        </footer>
      </div>
    </div>
  );
}
