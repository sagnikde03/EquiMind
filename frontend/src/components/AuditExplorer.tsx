import { useEffect, useState } from "react";
import { RefreshCw, X } from "lucide-react";
import { api } from "../api";
import type { AuditSummaryResponse, AuditTraceSummaryItem, PipelineTrace } from "../types";

interface Props {
  apiKey: string;
}

export function AuditExplorer({ apiKey }: Props) {
  const [summary, setSummary] = useState<AuditSummaryResponse | null>(null);
  const [traces, setTraces] = useState<AuditTraceSummaryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [modeFilter, setModeFilter] = useState("");
  const [strategyFilter, setStrategyFilter] = useState("");
  const [selected, setSelected] = useState<PipelineTrace | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumData, listData] = await Promise.all([
        api.getAuditSummary(apiKey),
        api.listTraces(
          {
            routing_mode: modeFilter || undefined,
            strategy: strategyFilter || undefined,
            limit: 50,
          },
          apiKey
        ),
      ]);
      setSummary(sumData);
      setTraces(listData.items);
      setTotal(listData.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load audit traces.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [modeFilter, strategyFilter, apiKey]);

  const openDetail = async (traceId: string) => {
    try {
      const detail = await api.getTraceDetail(traceId, apiKey);
      setSelected(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch trace detail.");
    }
  };

  return (
    <div className="space-y-5">
      {/* Real aggregate KPI cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label="Total Audited Traces" value={String(summary?.total_traces ?? 0)} />
        <StatCard label="Crisis Escalations" value={String(summary?.crisis_escalations ?? 0)} />
        <StatCard
          label="Avg End-to-End Latency"
          value={
            summary?.avg_latency_ms != null ? `${summary.avg_latency_ms.toFixed(0)} ms` : "—"
          }
        />
        <StatCard
          label="Distinct Strategies"
          value={String(Object.keys(summary?.strategy_distribution ?? {}).length)}
        />
      </div>

      {/* Filters & table */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-base font-semibold text-slate-900">
            Persisted Pipeline Traces ({total})
          </h2>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={modeFilter}
              onChange={(e) => setModeFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              <option value="">All modes</option>
              <option value="conditioned">Conditioned</option>
              <option value="unconditioned">Unconditioned</option>
            </select>
            <select
              value={strategyFilter}
              onChange={(e) => setStrategyFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              <option value="">All strategies</option>
              <option value="reflective_support">reflective_support</option>
              <option value="structured_coping">structured_coping</option>
              <option value="de_escalation">de_escalation</option>
              <option value="clarifying_inquiry">clarifying_inquiry</option>
              <option value="professional_referral">professional_referral</option>
              <option value="crisis_escalation">crisis_escalation</option>
            </select>
            <button
              type="button"
              onClick={() => void load()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {error && (
          <div className="mb-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
            {error}
          </div>
        )}

        {traces.length === 0 ? (
          <p className="py-10 text-center text-sm text-slate-500">
            No persisted traces yet. Run a request in the Support Pipeline tab to record real audit
            data.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Timestamp</th>
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">Classifier</th>
                  <th className="py-2 pr-3">Agreement</th>
                  <th className="py-2 pr-3">Risk</th>
                  <th className="py-2 pr-3">Strategy</th>
                  <th className="py-2 pr-3 text-right">Latency</th>
                  <th className="py-2 text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {traces.map((t) => (
                  <tr key={t.trace_id} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-600">
                      {new Date(t.created_at).toLocaleString()}
                    </td>
                    <td className="py-2.5 pr-3">{t.routing_mode}</td>
                    <td className="py-2.5 pr-3">
                      {t.predicted_label ? (
                        <span>
                          {t.predicted_label}{" "}
                          <span className="text-slate-400">
                            ({t.classifier_confidence != null ? `${(t.classifier_confidence * 100).toFixed(0)}%` : "—"})
                          </span>
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="py-2.5 pr-3">{t.classifier_agreement ?? "—"}</td>
                    <td className="py-2.5 pr-3">{t.judge_risk_level ?? (t.status === "crisis_escalated" ? "crisis" : "—")}</td>
                    <td className="py-2.5 pr-3 font-medium text-teal-800">
                      {t.selected_strategy ?? "—"}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono">
                      {t.total_latency_ms.toFixed(0)} ms
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => void openDetail(t.trace_id)}
                        className="rounded-md bg-slate-100 px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-200"
                      >
                        JSON
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* JSON Inspector Drawer */}
      {selected && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/40">
          <div className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Audit Trace Replay</h3>
                <p className="font-mono text-[11px] text-slate-500">{selected.trace_id}</p>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <pre className="flex-1 overflow-auto bg-slate-950 p-5 text-[11px] leading-relaxed text-slate-100">
              {JSON.stringify(selected, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <p className="text-xs font-medium text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-slate-900">{value}</p>
    </div>
  );
}
