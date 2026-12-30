import type {
  AuditSummaryResponse,
  AuditTraceListResponse,
  EvaluationReport,
  FeedbackSubmission,
  FeedbackSummaryResponse,
  HealthResponse,
  HeterogeneousInput,
  InputAgentResult,
  ModelListResponse,
  PipelineTrace,
  RoutingShiftResponse,
  SessionSummary,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") ?? "") + "/api/v1";

async function request<T>(path: string, options?: RequestInit, apiKey?: string): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...((options?.headers as Record<string, string>) || {}),
  };
  if (apiKey?.trim()) {
    headers["X-API-Key"] = apiKey.trim();
  }

  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers,
  });

  if (!res.ok) {
    let message = `Request failed (HTTP ${res.status})`;
    try {
      const data = (await res.json()) as {
        error?: { message?: string; code?: string };
        detail?: string;
      };
      if (data.error?.message) message = data.error.message;
      else if (data.detail) message = data.detail;
    } catch {
      // keep fallback message
    }
    throw new Error(message);
  }

  return (await res.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  analyze: (payload: HeterogeneousInput, apiKey?: string) =>
    request<PipelineTrace>(
      "/support/analyze",
      { method: "POST", body: JSON.stringify(payload) },
      apiKey
    ),

  classifyOnly: (payload: HeterogeneousInput, apiKey?: string) =>
    request<InputAgentResult>(
      "/input-agent/classify",
      { method: "POST", body: JSON.stringify(payload) },
      apiKey
    ),

  listModels: (apiKey?: string) => request<ModelListResponse>("/models", undefined, apiKey),

  activateModel: (modelId: string, branch: "auto" | "text" | "physiological" = "auto", apiKey?: string) =>
    request<ModelListResponse>(
      `/models/${encodeURIComponent(modelId)}/activate?branch=${branch}`,
      { method: "POST" },
      apiKey
    ),

  listSessions: (apiKey?: string) =>
    request<SessionSummary[]>("/sessions", undefined, apiKey),

  getSessionTurns: (sessionId: string, apiKey?: string) =>
    request<PipelineTrace[]>(`/sessions/${encodeURIComponent(sessionId)}/turns`, undefined, apiKey),

  submitFeedback: (payload: FeedbackSubmission, apiKey?: string) =>
    request<Record<string, unknown>>(
      "/feedback",
      { method: "POST", body: JSON.stringify(payload) },
      apiKey
    ),

  getFeedbackSummary: (apiKey?: string) =>
    request<FeedbackSummaryResponse>("/feedback/summary", undefined, apiKey),

  feedbackCsvUrl: () => `${BASE}/feedback/export.csv`,

  listTraces: (params: { routing_mode?: string; strategy?: string; limit?: number; offset?: number }, apiKey?: string) => {
    const qs = new URLSearchParams();
    if (params.routing_mode) qs.set("routing_mode", params.routing_mode);
    if (params.strategy) qs.set("strategy", params.strategy);
    qs.set("limit", String(params.limit ?? 25));
    qs.set("offset", String(params.offset ?? 0));
    return request<AuditTraceListResponse>(`/audit/traces?${qs.toString()}`, undefined, apiKey);
  },

  getTraceDetail: (traceId: string, apiKey?: string) =>
    request<PipelineTrace>(`/audit/traces/${encodeURIComponent(traceId)}`, undefined, apiKey),

  getAuditSummary: (apiKey?: string) =>
    request<AuditSummaryResponse>("/audit/summary", undefined, apiKey),

  getEvalReports: (apiKey?: string) =>
    request<EvaluationReport[]>("/eval/reports", undefined, apiKey),

  getRoutingShift: (apiKey?: string) =>
    request<RoutingShiftResponse>("/eval/routing-shift", undefined, apiKey),
};
