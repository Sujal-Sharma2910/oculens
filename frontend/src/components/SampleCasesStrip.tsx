import React from "react";

export interface SampleCase {
  id: string;
  title: string;
  subtitle: string;
  tag: string;
  tone: "low" | "warn" | "high";
  fileUrl: string;
  fileName: string;
  caseId: string;
  eye: "OD" | "OS";
}

export const SAMPLE_CASES: SampleCase[] = [
  {
    id: "normal",
    title: "Healthy Control",
    subtitle: "Reference Fundus · Lower Model Score",
    tag: "Normal",
    tone: "low",
    fileUrl: "/samples/sample_normal.jpg",
    fileName: "sample_normal.jpg",
    caseId: "DEMO-NORMAL",
    eye: "OD",
  },
  {
    id: "suspect",
    title: "Optic Disc Suspect",
    subtitle: "Borderline Disc · Review",
    tag: "Suspect",
    tone: "warn",
    fileUrl: "/samples/sample_suspect.jpg",
    fileName: "sample_suspect.jpg",
    caseId: "DEMO-SUSPECT",
    eye: "OD",
  },
  {
    id: "glaucoma",
    title: "Higher-Score Example",
    subtitle: "Higher Model Score · Segmentation Output",
    tag: "Elevated",
    tone: "high",
    fileUrl: "/samples/sample_glaucoma.jpg",
    fileName: "sample_glaucoma.jpg",
    caseId: "DEMO-GLAUCOMA",
    eye: "OS",
  },
];

interface Props {
  disabled?: boolean;
  onSelectSample: (sample: SampleCase) => void;
}

export const SampleCasesStrip: React.FC<Props> = ({ disabled, onSelectSample }) => {
  return (
    <div style={{ marginTop: 16 }}>
      <div
        style={{
          fontSize: "0.72rem",
          fontWeight: 700,
          letterSpacing: "0.06em",
          textTransform: "uppercase",
          color: "var(--text-muted)",
          marginBottom: 8,
        }}
      >
        Try a 1-Click Sample Retinal Scan
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10 }}>
        {SAMPLE_CASES.map((s) => (
          <button
            key={s.id}
            type="button"
            disabled={disabled}
            onClick={() => onSelectSample(s)}
            style={{
              appearance: "none",
              textAlign: "left",
              padding: 8,
              borderRadius: 13,
              border: "1px solid var(--border)",
              background: "var(--bg-subtle)",
              cursor: disabled ? "wait" : "pointer",
              transition: "transform 0.16s ease, border-color 0.16s ease",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
            onMouseEnter={(e) => {
              if (!disabled) {
                e.currentTarget.style.borderColor = "var(--accent)";
                e.currentTarget.style.transform = "translateY(-2px)";
              }
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.borderColor = "var(--border)";
              e.currentTarget.style.transform = "translateY(0)";
            }}
          >
            <div style={{ position: "relative", borderRadius: 9, overflow: "hidden", aspectRatio: "4 / 3", background: "#020617" }}>
              <img
                src={s.fileUrl}
                alt={s.title}
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
              <span
                className={`badge ${s.tone === "high" ? "badge-high" : s.tone === "warn" ? "badge-warn" : "badge-low"}`}
                style={{ position: "absolute", top: 6, right: 6, fontSize: "0.62rem", padding: "2px 6px" }}
              >
                {s.tag}
              </span>
            </div>
            <div>
              <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text)" }}>{s.title}</div>
              <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: 1 }}>{s.subtitle}</div>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
};
