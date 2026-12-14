import React, { useState } from "react";
import { apiClient } from "../api/client";
import type { AnalyzeResponse } from "../types/api";
import { DiabeticRetinopathyCard } from "./DiabeticRetinopathyCard";
import { openClinicalPdfReport } from "../utils/clinicalPdfReport";

interface Props {
  caseId: string;
  threshold: number;
  useTta: boolean;
  includeGradcam: boolean;
  includeSegmentation: boolean;
}

export const BilateralWorkspace: React.FC<Props> = ({
  caseId,
  threshold,
  useTta,
  includeGradcam,
  includeSegmentation,
}) => {
  const [odFile, setOdFile] = useState<File | null>(null);
  const [osFile, setOsFile] = useState<File | null>(null);
  const [odRes, setOdRes] = useState<AnalyzeResponse | null>(null);
  const [osRes, setOsRes] = useState<AnalyzeResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const handleAnalyzeBoth = async () => {
    if (!odFile || !osFile) return;
    setRunning(true);
    setErr(null);
    try {
      // Keep writes to the shared case ID sequential. The backend maintains one
      // case snapshot, so concurrent OD/OS updates could otherwise race and lose
      // one eye's report snapshot. Each request still has its own eye laterality.
      const rOd = await apiClient.analyzeFundus(odFile, {
        threshold, useTta, includeGradcam, includeSegmentation, caseId, eyeLaterality: "OD",
      });
      setOdRes(rOd);
      const rOs = await apiClient.analyzeFundus(osFile, {
        threshold, useTta, includeGradcam, includeSegmentation, caseId, eyeLaterality: "OS",
      });
      setOsRes(rOs);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Bilateral analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  const vOd = (odRes?.segmentation?.morphology?.vcdr ?? odRes?.segmentation?.morphology?.vertical_cdr) as number | undefined;
  const vOs = (osRes?.segmentation?.morphology?.vcdr ?? osRes?.segmentation?.morphology?.vertical_cdr) as number | undefined;
  const vDelta = vOd !== undefined && vOs !== undefined ? Math.abs(vOd - vOs) : null;

  const gOd = odRes?.screening?.calibrated_probability;
  const gOs = osRes?.screening?.calibrated_probability;
  const gDelta = gOd !== undefined && gOs !== undefined ? Math.abs(gOd - gOs) : null;

  const dOd = odRes?.diabetic_retinopathy?.icdr_grade;
  const dOs = osRes?.diabetic_retinopathy?.icdr_grade;
  const dDelta = dOd !== undefined && dOs !== undefined ? Math.abs(dOd - dOs) : null;

  const hasAsymmetryFlag =
    (vDelta !== null && vDelta >= 0.2) || (gDelta !== null && gDelta >= 0.25) || (dDelta !== null && dDelta >= 2);

  const renderEyeCard = (title: string, res: AnalyzeResponse) => {
    const s = res.screening;
    const seg = res.segmentation;
    const vcdr = (seg?.morphology?.vcdr ?? seg?.morphology?.vertical_cdr) as number | undefined;
    return (
      <div className="panel" style={{ padding: 16 }}>
        <div className="panel-header" style={{ marginBottom: 10 }}>
          <h3 className="panel-title">{title}</h3>
          <span className="mono" style={{ fontSize: "0.78rem", opacity: 0.75 }}>
            {res.total_latency_ms.toFixed(0)} ms
          </span>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 12 }}>
          <img
            src={`data:image/png;base64,${res.original_preview_png_base64}`}
            alt={`${title} Fundus`}
            style={{ width: "100%", borderRadius: 8, border: "1px solid rgba(148,163,184,0.2)" }}
          />
          {seg?.overlay_png_base64 ? (
            <img
              src={`data:image/png;base64,${seg.overlay_png_base64}`}
              alt={`${title} OD/OC`}
              style={{ width: "100%", borderRadius: 8, border: "1px solid rgba(148,163,184,0.2)" }}
            />
          ) : s?.gradcam?.overlay_png_base64 ? (
            <img
              src={`data:image/png;base64,${s.gradcam.overlay_png_base64}`}
              alt={`${title} Grad-CAM`}
              style={{ width: "100%", borderRadius: 8, border: "1px solid rgba(148,163,184,0.2)" }}
            />
          ) : null}
        </div>

        {s && (
          <div className="mini-stats">
            <div className="mini-stat">
              <div className="mini-stat-label">Glaucoma Model Score</div>
              <div className="mini-stat-val">
                {s.abstained ? "Abstained" : `${(s.calibrated_probability * 100).toFixed(1)}%`}
              </div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Vertical CDR</div>
              <div className="mini-stat-val">{vcdr !== undefined ? vcdr.toFixed(3) : "—"}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Sharpness</div>
              <div className="mini-stat-val">{s.quality_diagnostics.laplacian_var.toFixed(1)}</div>
            </div>
          </div>
        )}

        <DiabeticRetinopathyCard dr={res.diabetic_retinopathy} />
      </div>
    );
  };

  return (
    <section className="panel" style={{ padding: 20 }}>
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Bilateral Eye Comparison (OD + OS)</h2>
          <p className="panel-subtitle">
            Upload Right Eye (OD) and Left Eye (OS) fundus scans together for side-by-side AI research screening. The displayed asymmetry thresholds are exploratory indicators, not validated clinical cutoffs.
          </p>
        </div>
        {odRes && osRes && (
          <button
            type="button"
            className="btn-secondary"
            onClick={() => openClinicalPdfReport({ caseId, od: odRes, os: osRes })}
          >
            Export Bilateral PDF Report
          </button>
        )}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginTop: 14 }}>
        <label className="panel" style={{ padding: 14, cursor: "pointer", borderStyle: "dashed" }}>
          <div className="kpi-label">Right Eye (OD) Fundus Photo</div>
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp,image/tiff"
            onChange={(e) => setOdFile(e.target.files?.[0] ?? null)}
            style={{ marginTop: 8, width: "100%" }}
          />
          {odFile && <div className="mono" style={{ fontSize: "0.78rem", marginTop: 6 }}>{odFile.name}</div>}
        </label>

        <label className="panel" style={{ padding: 14, cursor: "pointer", borderStyle: "dashed" }}>
          <div className="kpi-label">Left Eye (OS) Fundus Photo</div>
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp,image/tiff"
            onChange={(e) => setOsFile(e.target.files?.[0] ?? null)}
            style={{ marginTop: 8, width: "100%" }}
          />
          {osFile && <div className="mono" style={{ fontSize: "0.78rem", marginTop: 6 }}>{osFile.name}</div>}
        </label>
      </div>

      <div style={{ marginTop: 14, display: "flex", gap: 10, alignItems: "center" }}>
        <button
          type="button"
          className="btn-primary"
          disabled={!odFile || !osFile || running}
          onClick={handleAnalyzeBoth}
        >
          {running ? "Analyzing Both Eyes..." : "Analyze OD + OS Pair"}
        </button>
        {err && <span style={{ color: "var(--rose, #f43f5e)", fontSize: "0.86rem" }}>{err}</span>}
      </div>

      {odRes && osRes && (
        <>
          <div
            className="panel"
            style={{
              marginTop: 16,
              padding: 14,
              borderColor: hasAsymmetryFlag ? "var(--amber, #f59e0b)" : "var(--accent, #14b8a6)",
              background: hasAsymmetryFlag ? "rgba(245,158,11,0.08)" : "rgba(20,184,166,0.06)",
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 6 }}>
              {hasAsymmetryFlag ? "Exploratory Inter-Eye Difference Flag" : "No Configured Research Threshold Exceeded"}
            </div>
            <div className="mini-stats">
              <div className="mini-stat">
                <div className="mini-stat-label">Research vCDR Difference |OD - OS|</div>
                <div className="mini-stat-val">
                  {vDelta !== null ? vDelta.toFixed(3) : "—"} {vDelta !== null && vDelta >= 0.2 ? "(!)" : ""}
                </div>
              </div>
              <div className="mini-stat">
                <div className="mini-stat-label">Glaucoma Prob &Delta;</div>
                <div className="mini-stat-val">{gDelta !== null ? `${(gDelta * 100).toFixed(1)}%` : "—"}</div>
              </div>
              <div className="mini-stat">
                <div className="mini-stat-label">DR ICDR Grade &Delta;</div>
                <div className="mini-stat-val">{dDelta !== null ? `${dDelta} stage(s)` : "—"}</div>
              </div>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginTop: 14 }}>
            {renderEyeCard("Right Eye (OD)", odRes)}
            {renderEyeCard("Left Eye (OS)", osRes)}
          </div>
        </>
      )}
    </section>
  );
};
