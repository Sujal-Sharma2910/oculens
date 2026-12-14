import React from "react";

interface Props {
  valuePct: number; // 0..100
  tone: "low" | "warn" | "high";
  label?: string;
  size?: number;
}

export const RiskRing: React.FC<Props> = ({ valuePct, tone, label, size = 84 }) => {
  const clamped = Math.max(0, Math.min(100, valuePct));
  const stroke = 8;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const offset = c * (1 - clamped / 100);

  const colorMap = {
    low: "#10b981",
    warn: "#f59e0b",
    high: "#f43f5e",
  };
  const strokeColor = colorMap[tone];

  return (
    <div
      style={{
        position: "relative",
        width: size,
        height: size,
        display: "grid",
        placeItems: "center",
        flexShrink: 0,
      }}
    >
      <svg width={size} height={size} style={{ transform: "rotate(-90deg)" }}>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="var(--ring-track, rgba(148, 163, 184, 0.22))"
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={strokeColor}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 0.7s cubic-bezier(0.22, 1, 0.36, 1)" }}
        />
      </svg>
      <div
        style={{
          position: "absolute",
          textAlign: "center",
          lineHeight: 1.1,
        }}
      >
        <div
          style={{
            fontFamily: "var(--font-display)",
            fontWeight: 800,
            fontSize: size >= 80 ? "1.08rem" : "0.92rem",
            color: strokeColor,
            fontVariantNumeric: "tabular-nums",
          }}
        >
          {clamped.toFixed(1)}%
        </div>
        {label && (
          <div style={{ fontSize: "0.62rem", color: "var(--text-muted)", marginTop: 2, fontWeight: 600 }}>
            {label}
          </div>
        )}
      </div>
    </div>
  );
};
