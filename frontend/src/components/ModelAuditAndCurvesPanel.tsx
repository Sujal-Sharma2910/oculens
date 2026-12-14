import React from "react";
import type { EvaluationCurvesResponse, ModelAuditResponse } from "../types/api";

interface ModelAuditAndCurvesPanelProps {
  audit: ModelAuditResponse | null;
  curves: EvaluationCurvesResponse | null;
}

export const ModelAuditAndCurvesPanel: React.FC<ModelAuditAndCurvesPanelProps> = ({ audit, curves }) => {
  const firstReport = curves?.reports?.[0];
  const hasLiveAudits = (audit?.live_checkpoint_audits.length ?? 0) > 0;
  const liveVerified = Boolean(audit?.all_live_verified && hasLiveAudits);

  return (
    <section className="stack-lg" style={{ marginTop: 16 }}>
      {audit && (
        <div className="panel" style={{ padding: 20 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
            <div>
              <h3 style={{ margin: 0, fontSize: "1.04rem" }}>Checkpoint Integrity &amp; Architecture Audit</h3>
              <p className="muted" style={{ margin: "3px 0 0", fontSize: "0.8rem" }}>
                Verifies actual PyTorch tensor keys against declared backbone architecture &amp; experiment naming.
              </p>
            </div>
            <span className={`badge ${liveVerified ? "badge-low" : "badge-high"}`}>
              {!hasLiveAudits ? "No Live Audit" : liveVerified ? "All Live Checkpoints Verified" : "Review Required"}
            </span>
          </div>

          {audit.live_checkpoint_audits.length === 0 ? (
            <div className="muted" style={{ fontSize: "0.82rem" }}>No active checkpoints reported by backend yet.</div>
          ) : (
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
                <thead>
                  <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border, #e2e8f0)" }}>
                    <th style={{ padding: "6px" }}>Checkpoint</th>
                    <th style={{ padding: "6px" }}>Declared Arch</th>
                    <th style={{ padding: "6px" }}>Inferred Family</th>
                    <th style={{ padding: "6px" }}>Res</th>
                    <th style={{ padding: "6px" }}>SHA-256</th>
                    <th style={{ padding: "6px" }}>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {audit.live_checkpoint_audits.map((c) => (
                    <tr key={c.checkpoint_name} style={{ borderBottom: "1px solid var(--border, #f1f5f9)" }}>
                      <td style={{ padding: "6px", fontWeight: 600 }}>{c.checkpoint_name}</td>
                      <td style={{ padding: "6px" }}>{c.declared_architecture}</td>
                      <td style={{ padding: "6px" }}>{c.inferred_family}</td>
                      <td style={{ padding: "6px" }}>{c.input_resolution}px</td>
                      <td style={{ padding: "6px", fontFamily: "monospace" }}>{c.file_sha256_prefix}</td>
                      <td style={{ padding: "6px" }}>
                        <span className={`badge ${c.status === "verified" ? "badge-low" : "badge-warn"}`}>{c.status}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <div className="panel" style={{ padding: 20 }}>
        <h3 style={{ margin: "0 0 6px", fontSize: "1.04rem" }}>Real-Data ROC, Calibration &amp; Confusion Matrices</h3>
        {!firstReport ? (
          <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
            No prediction-level curve JSONs staged in <code>artifacts/evaluations/</code> yet. Run{" "}
            <code>python src/evaluation/multi_cohort_evaluator.py --predictions-csv ...</code> to populate verified ROC, PR, and calibration curves (synthetic curves are never generated).
          </p>
        ) : (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 14, marginTop: 10 }}>
            {firstReport.cohorts.map((cohort) => {
              const rocPts = cohort.curves.roc.map((p) => `${(p.fpr * 180 + 20).toFixed(1)},${(190 - p.tpr * 170).toFixed(1)}`).join(" ");
              const calPts = cohort.curves.calibration.map((p) => `${(p.mean_predicted * 180 + 20).toFixed(1)},${(190 - p.empirical_positive_rate * 170).toFixed(1)}`).join(" ");
              return (
                <div key={cohort.cohort_name} style={{ border: "1px solid var(--border, #e2e8f0)", borderRadius: 10, padding: 14 }}>
                  <div style={{ fontWeight: 700, fontSize: "0.9rem" }}>{cohort.cohort_name} (n={cohort.n_samples})</div>
                  <div className="muted" style={{ fontSize: "0.76rem", marginBottom: 8 }}>
                    AUROC {cohort.metrics.auroc?.toFixed(4)} · ECE {cohort.metrics.ece.toFixed(4)} · Brier {cohort.metrics.brier.toFixed(4)}
                  </div>
                  <div style={{ display: "flex", gap: 8 }}>
                    <svg viewBox="0 0 210 210" width="130" height="130" style={{ background: "#f8fafc", borderRadius: 6 }}>
                      <line x1="20" y1="190" x2="200" y2="20" stroke="#cbd5e1" strokeDasharray="3 3" />
                      <polyline fill="none" stroke="#0f766e" strokeWidth="2.2" points={rocPts} />
                      <text x="24" y="16" fontSize="10" fill="#475569">ROC Curve</text>
                    </svg>
                    <svg viewBox="0 0 210 210" width="130" height="130" style={{ background: "#f8fafc", borderRadius: 6 }}>
                      <line x1="20" y1="190" x2="200" y2="20" stroke="#cbd5e1" strokeDasharray="3 3" />
                      <polyline fill="none" stroke="#0284c7" strokeWidth="2.2" points={calPts} />
                      <text x="24" y="16" fontSize="10" fill="#475569">Calibration</text>
                    </svg>
                  </div>
                  <div className="muted" style={{ fontSize: "0.74rem", marginTop: 8 }}>
                    Confusion Matrix: TP={cohort.confusion_matrix.tp} · FP={cohort.confusion_matrix.fp} · TN={cohort.confusion_matrix.tn} · FN={cohort.confusion_matrix.fn}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
};
