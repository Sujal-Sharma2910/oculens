import React, { useState } from "react";
import { getApiBaseUrl, getSessionApiKey, setApiBaseUrl, setSessionApiKey } from "../api/client";
import type { HealthResponse, OverviewStatsResponse } from "../types/api";

interface SystemSettingsPanelProps {
  health: HealthResponse | null;
  overview: OverviewStatsResponse | null;
  onApplied: () => void;
}

export const SystemSettingsPanel: React.FC<SystemSettingsPanelProps> = ({ health, overview, onApplied }) => {
  const [url, setUrl] = useState<string>(() => getApiBaseUrl());
  const [apiKey, setApiKey] = useState<string>(() => getSessionApiKey());
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    setApiBaseUrl(url);
    setSessionApiKey(apiKey);
    setSavedMsg("Settings saved for this browser session. Reconnecting...");
    onApplied();
  };

  return (
    <section className="stack-lg">
      <div className="panel" style={{ padding: 22 }}>
        <h2 style={{ margin: "0 0 6px", fontSize: "1.2rem" }}>System Settings &amp; Security Controls</h2>
        <p className="muted" style={{ margin: "0 0 16px", fontSize: "0.85rem" }}>
          Configure your FastAPI endpoint and optional session API key (stored only in browser sessionStorage; never embedded in source code).
        </p>

        <form onSubmit={handleSave} style={{ display: "grid", gap: 14, maxWidth: 600 }}>
          <div>
            <label className="muted" style={{ display: "block", fontSize: "0.78rem", marginBottom: 4 }}>Backend API Base URL</label>
            <input
              type="url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://your-modal-endpoint.modal.run"
              style={{ width: "100%", padding: "9px 12px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            />
          </div>
          <div>
            <label className="muted" style={{ display: "block", fontSize: "0.78rem", marginBottom: 4 }}>
              Session API Key / Bearer Token {overview?.auth_enabled ? "(Required by server)" : "(Optional — server auth open)"}
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Leave blank if server OCULENS_API_KEY is unset"
              style={{ width: "100%", padding: "9px 12px", borderRadius: 8, border: "1px solid var(--border, #cbd5e1)" }}
            />
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <button type="submit" className="btn btn-primary">Save &amp; Reconnect</button>
            {savedMsg && <span className="muted" style={{ fontSize: "0.82rem" }}>{savedMsg}</span>}
          </div>
        </form>
      </div>

      <div className="panel" style={{ padding: 20 }}>
        <h3 style={{ margin: "0 0 10px", fontSize: "1.02rem" }}>Runtime Configuration</h3>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 12, fontSize: "0.84rem" }}>
          <div><strong>Environment:</strong> {health?.environment || "—"}</div>
          <div><strong>Database Backend:</strong> {health?.database_backend || "—"}</div>
          <div><strong>Retention Window:</strong> {health?.retention_days ?? 30} days</div>
          <div><strong>Store Raw Images:</strong> {health?.store_uploaded_images ? "Yes" : "No (In-Memory Only)"}</div>
          <div><strong>Rate Limit:</strong> {overview?.rate_limit_per_min ?? 60} req/min</div>
          <div><strong>API Auth Enforced:</strong> {overview?.auth_enabled ? "Yes" : "No"}</div>
        </div>
      </div>
    </section>
  );
};
