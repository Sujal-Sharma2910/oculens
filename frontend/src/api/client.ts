import type {
  AnalyzeResponse,
  EvaluationsResponse,
  HealthResponse,
  HistoryListResponse,
  CaseListResponse,
  CaseSummary,
  EvaluationCurvesResponse,
  ModelAuditResponse,
  ModelsInfoResponse,
  OverviewStatsResponse,
} from "../types/api";

const STORAGE_KEY = "oculens_api_base_url";

function normalizeBaseUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    const params = new URLSearchParams(window.location.search);
    const fromQuery = params.get("api");
    if (fromQuery) {
      const clean = normalizeBaseUrl(fromQuery);
      window.localStorage.setItem(STORAGE_KEY, clean);
      return clean;
    }
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored) return normalizeBaseUrl(stored);
  }
  return normalizeBaseUrl(import.meta.env.VITE_API_BASE_URL || "");
}

export function setApiBaseUrl(url: string): void {
  if (typeof window === "undefined") return;
  const clean = normalizeBaseUrl(url);
  if (clean) {
    window.localStorage.setItem(STORAGE_KEY, clean);
  } else {
    window.localStorage.removeItem(STORAGE_KEY);
  }
}

const SESSION_KEY_STORAGE = "oculens_session_api_key";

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
  const res = await fetch(`${base}${path}`, { ...init, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getOverview: () => requestJson<OverviewStatsResponse>("/api/v1/overview"),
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
  getHealth: () => requestJson<HealthResponse>("/health"),
  getModels: () => requestJson<ModelsInfoResponse>("/api/v1/models"),
  getEvaluations: (splitType?: string) =>
    requestJson<EvaluationsResponse>(
      splitType ? `/api/v1/evaluations?split_type=${encodeURIComponent(splitType)}` : "/api/v1/evaluations"
    ),
  getHistory: (limit = 25) => requestJson<HistoryListResponse>(`/api/v1/history?limit=${limit}`),
  deleteHistoryItem: (requestId: string) =>
    requestJson<{ deleted: boolean }>(`/api/v1/history/${encodeURIComponent(requestId)}`, {
      method: "DELETE",
    }),
  clearHistory: () => requestJson<{ deleted: boolean; deleted_count: number }>("/api/v1/history", { method: "DELETE" }),
  exportEvaluationsUrl: (format: "csv" | "json", splitType?: string) => {
    const params = new URLSearchParams({ format });
    if (splitType) params.set("split_type", splitType);
    return `${getApiBaseUrl()}/api/v1/evaluations/export?${params.toString()}`;
  },
  analyzeFundus: async (
    file: File,
    options: {
      threshold: number;
      useTta: boolean;
      includeGradcam: boolean;
      includeSegmentation: boolean;
      caseId?: string;
      eyeLaterality?: "OD" | "OS" | "OU" | "Unspecified";
    }
  ): Promise<AnalyzeResponse> => {
    const form = new FormData();
    form.append("file", file);
    const params = new URLSearchParams({
      threshold: String(options.threshold),
      use_tta: String(options.useTta),
      include_gradcam: String(options.includeGradcam),
      include_segmentation: String(options.includeSegmentation),
    });
    if (options.caseId && options.caseId.trim()) params.set("case_id", options.caseId.trim());
    if (options.eyeLaterality) params.set("eye_laterality", options.eyeLaterality);
    return requestJson<AnalyzeResponse>(`/api/v1/analyze?${params.toString()}`, {
      method: "POST",
      body: form,
    });
  },
};
