import React, { useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { CaseSummary, HistoryListResponse } from "../types/api";

function escapeHtml(value: unknown): string {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

interface ScreeningHistoryPanelProps {
  history: HistoryListResponse | null;
  onSelectCaseForScreening: (caseId: string, laterality: "OD" | "OS" | "OU" | "Unspecified") => void;
  onRefresh: () => void;
}

function exportCaseHtmlReport(c: CaseSummary): void {
  const snap = (c.report_snapshot || {}) as Record<string, unknown>;
  const qa = (snap.quality_assessment || {}) as Record<string, unknown>;
  const gl = (snap.glaucoma_screening || {}) as Record<string, unknown>;
  const dr = (snap.diabetic_retinopathy || {}) as Record<string, unknown>;
  const eyeReports = (snap.eye_reports || {}) as Record<string, Record<string, unknown>>;
  const eyeReportsHtml = Object.entries(eyeReports).map(([eye, report]) => {
    const glaucoma = (report.glaucoma_screening || {}) as Record<string, unknown>;
    const diabetic = (report.diabetic_retinopathy || {}) as Record<string, unknown>;
    const probability = glaucoma.calibrated_probability;
    const drLabel = diabetic.icdr_grade_label;
    return `<div class="card"><div class="lbl">${escapeHtml(eye === "OD" ? "Right eye (OD)" : eye === "OS" ? "Left eye (OS)" : eye)}</div>
      <div class="val">Glaucoma model score: ${probability !== undefined && probability !== null ? `${(Number(probability) * 100).toFixed(1)}%` : "—"}</div>
      <div>DR model output: ${escapeHtml(drLabel || "Not available")}</div>
      <div>Request: ${escapeHtml(report.request_id || "—")}</div></div>`;
  }).join("");

  const win = window.open("", "_blank", "width=860,height=920");
  if (!win) return;
  const html = `<!doctype html>
<html><head><meta charset="utf-8"><title>OcuLens AI Case Report - ${escapeHtml(c.case_id)}</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #0f172a; margin: 32px; line-height: 1.5; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: #475569; font-size: 13px; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  .card { border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 14px; }
  .lbl { font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; }
  .val { font-size: 15px; font-weight: 700; margin-top: 3px; }
  .warn { background: #fffbeb; border: 1px solid #f59e0b; border-radius: 8px; padding: 12px; margin-top: 16px; font-size: 12.5px; }
  @media print { .no-print { display: none; } }
</style></head><body>
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <div><h1>OcuLens AI — AI Research Screening Summary</h1>
    <div class="sub">Pseudonymous Case ID: <strong>${escapeHtml(c.case_id)}</strong> · Laterality: ${escapeHtml(c.eye_laterality)} · Updated: ${escapeHtml(new Date(c.updated_at).toLocaleString())}</div></div>
    <button class="no-print" onclick="window.print()" style="padding:8px 14px;cursor:pointer;">Print / Save PDF</button>
  </div>
  <div class="grid">
    <div class="card"><div class="lbl">Image Quality Assessment</div><div class="val">${escapeHtml(String(qa.grade || c.quality_grade || "Not assessed").toUpperCase())}</div><div>Sharpness (Laplacian): ${qa.laplacian_var ?? "—"} · Contrast: ${qa.rms_contrast ?? "—"}</div></div>
    <div class="card"><div class="lbl">AI Review Flag</div><div class="val">${c.requires_human_review ? "Professional Review Recommended" : "No Additional AI Review Flag"}</div><div>Case Status: ${escapeHtml(c.status)}</div></div>
    <div class="card"><div class="lbl">Glaucoma Screening — Model Output</div><div class="val">${gl.calibrated_probability !== undefined ? `${(Number(gl.calibrated_probability) * 100).toFixed(1)}%` : "—"}</div><div>Category: ${escapeHtml(gl.screening_category || "—")} · Model confidence tier: ${escapeHtml(gl.confidence_tier || "—")}</div></div>
    <div class="card"><div class="lbl">Diabetic Retinopathy — Model Estimate</div><div class="val">${escapeHtml(dr.icdr_grade_label || c.dr_grade_label || "—")}</div><div>Model score for referable DR: ${dr.referable_dr_probability !== undefined ? `${(Number(dr.referable_dr_probability) * 100).toFixed(1)}%` : "—"}</div></div>
  </div>
  ${eyeReportsHtml ? `<h2 style="font-size:16px;margin:20px 0 8px;">Bilateral eye-level results</h2><div class="grid">${eyeReportsHtml}</div>` : ""}
  <div class="card"><div class="lbl">AI Screening Summary &amp; Limitations</div>
    <p style="margin:6px 0;">${escapeHtml(snap.recommendation || "Interpretation by a qualified eye-care professional is required.")}</p>
    <p style="margin:6px 0;font-size:12px;color:#475569;">${escapeHtml(snap.disclaimer || "OcuLens AI is an AI-assisted screening and research prototype, not an autonomous diagnostic system.")} Model outputs are not diagnoses; a score below a configured threshold does not rule out disease. Interpretation by a qualified eye-care professional is required.</p>
  </div>
</body></html>`;
  win.document.write(html);
  win.document.close();
}

export const ScreeningHistoryPanel: React.FC<ScreeningHistoryPanelProps> = ({
  history,
  onSelectCaseForScreening,
  onRefresh,
}) => {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [search, setSearch] = useState<string>("");
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [newCaseId, setNewCaseId] = useState<string>("");
  const [newLaterality, setNewLaterality] = useState<"OD" | "OS" | "OU" | "Unspecified">("Unspecified");
  const [newNotes, setNewNotes] = useState<string>("");
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadCases = async () => {
    try {
      const res = await apiClient.listCases(search || undefined, statusFilter || undefined);
      setCases(res.items);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load pseudonymous cases.");
    }
  };

  useEffect(() => {
    void loadCases();
  }, [search, statusFilter]);

  const handleCreateCase = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const created = await apiClient.createCase({
        case_id: newCaseId.trim() || undefined,
        eye_laterality: newLaterality,
        clinical_notes: newNotes.trim(),
      });
      setNewCaseId("");
      setNewNotes("");
      await loadCases();
      onSelectCaseForScreening(created.case_id, created.eye_laterality);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create case.");
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteCase = async (caseId: string) => {
    try {
      await apiClient.deleteCase(caseId);
      await loadCases();
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete case.");
    }
  };

  return (
    <section className="stack-lg">
      <div className="panel" style={{ padding: 20 }}>
        <h2 style={{ margin: "0 0 6px", fontSize: "1.2rem" }}>Pseudonymous Case Management &amp; History</h2>
        <p className="muted" style={{ margin: "0 0 14px", fontSize: "0.85rem" }}>
          Create pseudonymous screening cases (no PII), attach retinal scans, track quality/review status, and re-export reports.
        </p>
        <form onSubmit={handleCreateCase} style={{ display: "grid", gridTemplateColumns: "1.2fr 0.8fr 1.6fr auto", gap: 10, alignItems: "end" }}>
          <div>
            <label className="muted" style={{ display: "block", fontSize: "0.74rem", marginBottom: 4 }}>Pseudonymous Case ID (optional)</label>
            <input
              type="text"
              placeholder="Auto (e.g. OCL-20261214-A1B2C3)"
              value={newCaseId}
              onChange={(e) => setNewCaseId(e.target.value)}
              style={{ width: "100%", padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            />
          </div>
          <div>
            <label className="muted" style={{ display: "block", fontSize: "0.74rem", marginBottom: 4 }}>Laterality</label>
            <select
              value={newLaterality}
              onChange={(e) => setNewLaterality(e.target.value as "OD" | "OS" | "OU" | "Unspecified")}
              style={{ width: "100%", padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            >
              <option value="Unspecified">Unspecified</option>
              <option value="OD">OD (Right Eye)</option>
              <option value="OS">OS (Left Eye)</option>
              <option value="OU">OU (Both Eyes)</option>
            </select>
          </div>
          <div>
            <label className="muted" style={{ display: "block", fontSize: "0.74rem", marginBottom: 4 }}>Non-PII Triage Note</label>
            <input
              type="text"
              placeholder="e.g. Elevated IOP screening referral"
              value={newNotes}
              onChange={(e) => setNewNotes(e.target.value)}
              style={{ width: "100%", padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={busy}>
            {busy ? "Creating..." : "Create & Screen"}
          </button>
        </form>
        {error && <div style={{ color: "#dc2626", fontSize: "0.82rem", marginTop: 10 }}>{error}</div>}
      </div>

      <div className="panel" style={{ padding: 20 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
          <h3 style={{ margin: 0, fontSize: "1.02rem" }}>Cases ({cases.length})</h3>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              type="search"
              placeholder="Search Case ID or notes..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ padding: "7px 10px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            />
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              style={{ padding: "7px 10px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            >
              <option value="">All Statuses</option>
              <option value="open">Open</option>
              <option value="screened">Screened</option>
              <option value="review_required">Review Required</option>
            </select>
          </div>
        </div>

        {cases.length === 0 ? (
          <div className="muted" style={{ fontSize: "0.85rem", padding: "12px 0" }}>
            No pseudonymous cases recorded yet. Create one above or pass a Case ID during screening.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.84rem" }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border, #e2e8f0)" }}>
                  <th style={{ padding: "8px 6px" }}>Case ID</th>
                  <th style={{ padding: "8px 6px" }}>Eye</th>
                  <th style={{ padding: "8px 6px" }}>Status</th>
                  <th style={{ padding: "8px 6px" }}>Quality</th>
                  <th style={{ padding: "8px 6px" }}>Glaucoma</th>
                  <th style={{ padding: "8px 6px" }}>DR Grade</th>
                  <th style={{ padding: "8px 6px" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((c) => (
                  <tr key={c.case_id} style={{ borderBottom: "1px solid var(--border, #f1f5f9)" }}>
                    <td style={{ padding: "9px 6px", fontWeight: 700 }}>{c.case_id}</td>
                    <td style={{ padding: "9px 6px" }}>{c.eye_laterality}</td>
                    <td style={{ padding: "9px 6px" }}>
                      <span className={`badge ${c.requires_human_review ? "badge-warn" : "badge-low"}`}>
                        {c.status.replace(/_/g, " ")}
                      </span>
                    </td>
                    <td style={{ padding: "9px 6px" }}>{c.quality_grade || "—"}</td>
                    <td style={{ padding: "9px 6px" }}>
                      {c.glaucoma_probability !== null && c.glaucoma_probability !== undefined
                        ? `${(c.glaucoma_probability * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td style={{ padding: "9px 6px" }}>{c.dr_grade_label || "—"}</td>
                    <td style={{ padding: "9px 6px", display: "flex", gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-ghost"
                        onClick={() => onSelectCaseForScreening(c.case_id, c.eye_laterality)}
                      >
                        Screen
                      </button>
                      {c.report_snapshot && (
                        <button type="button" className="btn btn-ghost" onClick={() => exportCaseHtmlReport(c)}>
                          PDF Report
                        </button>
                      )}
                      <button type="button" className="btn btn-ghost" onClick={() => void handleDeleteCase(c.case_id)}>
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {history && history.items.length > 0 && (
        <div className="panel" style={{ padding: 20 }}>
          <h3 style={{ margin: "0 0 10px", fontSize: "1.02rem" }}>Recent Inference Audit Log ({history.total})</h3>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.82rem" }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border, #e2e8f0)" }}>
                  <th style={{ padding: "6px" }}>Timestamp</th>
                  <th style={{ padding: "6px" }}>Task</th>
                  <th style={{ padding: "6px" }}>Prob</th>
                  <th style={{ padding: "6px" }}>Category</th>
                  <th style={{ padding: "6px" }}>Latency</th>
                </tr>
              </thead>
              <tbody>
                {history.items.slice(0, 12).map((item) => (
                  <tr key={item.request_id} style={{ borderBottom: "1px solid var(--border, #f1f5f9)" }}>
                    <td style={{ padding: "6px" }}>{new Date(item.created_at).toLocaleString()}</td>
                    <td style={{ padding: "6px" }}>{item.task}</td>
                    <td style={{ padding: "6px" }}>
                      {item.calibrated_probability !== null ? `${(item.calibrated_probability * 100).toFixed(1)}%` : "—"}
                    </td>
                    <td style={{ padding: "6px" }}>{item.abstained ? "Abstained" : item.screening_category || "—"}</td>
                    <td style={{ padding: "6px" }}>{item.latency_ms.toFixed(0)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
};
