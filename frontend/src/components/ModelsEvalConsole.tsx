import { useEffect, useState } from "react";
import { CheckCircle2, Download, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type {
  EvaluationReport,
  FeedbackSummaryResponse,
  ModelListResponse,
  RoutingShiftResponse,
} from "../types";

interface Props {
  apiKey: string;
  onModelActivated: () => void;
}

export function ModelsEvalConsole({ apiKey, onModelActivated }: Props) {
  const [modelsData, setModelsData] = useState<ModelListResponse | null>(null);
  const [routingShift, setRoutingShift] = useState<RoutingShiftResponse | null>(null);
  const [reports, setReports] = useState<EvaluationReport[]>([]);
  const [feedback, setFeedback] = useState<FeedbackSummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, rs, reps, fb] = await Promise.all([
        api.listModels(apiKey),
        api.getRoutingShift(apiKey),
        api.getEvalReports(apiKey),
        api.getFeedbackSummary(apiKey),
      ]);
      setModelsData(m);
      setRoutingShift(rs);
      setReports(reps);
      setFeedback(fb);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load models/evaluation data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [apiKey]);

  const handleActivate = async (modelId: string, branch: "text" | "physiological") => {
    try {
      const updated = await api.activateModel(modelId, branch, apiKey);
      setModelsData(updated);
      onModelActivated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to activate model.");
    }
  };

  const routingChartData =
    routingShift?.categories.map((cat) => ({
      strategy: cat,
      conditioned: routingShift.conditioned_counts[cat] ?? 0,
      unconditioned: routingShift.unconditioned_counts[cat] ?? 0,
    })) ?? [];

  // Pull real structured comparison charts directly from persisted evaluation reports
  const compareReports = reports.filter(
    (r) =>
      r.report_type === "classifier_vs_zeroshot_llm" ||
      r.report_type === "wesad_classifier_vs_zeroshot_llm"
  );
  const wesadLoso = reports.find((r) => r.report_type === "wesad_loso_physiological_eval");
  const dreadditFull = reports.find((r) => r.report_type === "official_test_split_classical_eval");

  const losoSubjectData = wesadLoso
    ? Object.entries((wesadLoso.report_json.per_subject as Record<string, { macro_f1: number; n_windows: number }>) || {})
        .map(([subject, vals]) => ({
          subject: `S${subject}`,
          macroF1: Number((vals.macro_f1 * 100).toFixed(1)),
          windows: vals.n_windows,
        }))
        .sort((a, b) => a.macroF1 - b.macroF1)
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-slate-900">
          Dual-Branch Model Registry &amp; Evaluation Evidence
        </h2>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Dual-Branch Active Models */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Registered Classifiers (Input Agent Branches)
          </h3>
          <div className="flex flex-wrap gap-2 text-[11px]">
            <span className="rounded-full bg-teal-50 px-2.5 py-0.5 font-medium text-teal-800 ring-1 ring-teal-200">
              Text Branch: {modelsData?.active_model_id ?? "none"}
            </span>
            <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-medium text-indigo-800 ring-1 ring-indigo-200">
              Physiological Branch: {modelsData?.active_phys_model_id ?? "none"}
            </span>
          </div>
        </div>

        {!modelsData || modelsData.models.length === 0 ? (
          <p className="py-4 text-xs text-slate-500">No trained classifiers registered yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Model ID</th>
                  <th className="py-2 pr-3">Algorithm</th>
                  <th className="py-2 pr-3">Dataset (Mode)</th>
                  <th className="py-2 pr-3 text-right">CV F1</th>
                  <th className="py-2 pr-3 text-right">Split F1</th>
                  <th className="py-2 pr-3 text-right">ECE</th>
                  <th className="py-2 text-right">Branch</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {modelsData.models.map((m) => {
                  const isPhys = m.feature_mode === "tabular_only";
                  const isActive = isPhys
                    ? m.model_id === modelsData.active_phys_model_id
                    : m.model_id === modelsData.active_model_id;
                  return (
                    <tr key={m.model_id}>
                      <td className="py-2.5 pr-3 font-mono text-[11px]">{m.model_id}</td>
                      <td className="py-2.5 pr-3">{m.algorithm}</td>
                      <td className="py-2.5 pr-3">
                        {m.dataset_name} ({m.feature_mode})
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono">
                        {m.cv_metrics.mean_macro_f1 != null
                          ? m.cv_metrics.mean_macro_f1.toFixed(3)
                          : "—"}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono font-semibold">
                        {m.test_metrics.macro_f1 != null ? m.test_metrics.macro_f1.toFixed(3) : "—"}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono">
                        {m.test_metrics.ece != null ? m.test_metrics.ece.toFixed(3) : "—"}
                      </td>
                      <td className="py-2.5 text-right">
                        {isActive ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 font-medium text-emerald-700 ring-1 ring-emerald-200">
                            <CheckCircle2 className="h-3 w-3" /> Active ({isPhys ? "phys" : "text"})
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() =>
                              void handleActivate(m.model_id, isPhys ? "physiological" : "text")
                            }
                            className="rounded-md bg-slate-100 px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-200"
                          >
                            Set {isPhys ? "Phys" : "Text"}
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Classical vs Zero-Shot LLM Charts */}
      {compareReports.length > 0 && (
        <section className="grid gap-5 lg:grid-cols-2">
          {compareReports.map((rep) => {
            const cls = (rep.report_json.classifier as { model_id: string; metrics: Record<string, number> }) || null;
            const llm = (rep.report_json.zero_shot_llm as { model: string; errors: number; metrics: Record<string, number | null>; confusion_matrix?: number[][] }) || null;
            if (!cls || !llm) return null;
            const data = [
              {
                metric: "Macro F1",
                Classical: Number(((cls.metrics.macro_f1 ?? 0) * 100).toFixed(1)),
                ZeroShotLLM: llm.metrics.macro_f1 != null ? Number((llm.metrics.macro_f1 * 100).toFixed(1)) : 0,
              },
              {
                metric: "Accuracy",
                Classical: Number(((cls.metrics.accuracy ?? 0) * 100).toFixed(1)),
                ZeroShotLLM: llm.metrics.accuracy != null ? Number((llm.metrics.accuracy * 100).toFixed(1)) : 0,
              },
              {
                metric: "Bal. Acc",
                Classical: Number(((cls.metrics.balanced_accuracy ?? 0) * 100).toFixed(1)),
                ZeroShotLLM: llm.metrics.balanced_accuracy != null ? Number((llm.metrics.balanced_accuracy * 100).toFixed(1)) : 0,
              },
            ];
            return (
              <div key={rep.report_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <h3 className="text-sm font-semibold text-slate-900">{rep.title}</h3>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  {rep.summary_text}
                </p>
                <div className="mt-3 h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="Classical" fill="#0f766e" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="ZeroShotLLM" fill="#64748b" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            );
          })}
        </section>
      )}

      {/* Dreaddit 715-row Confusion Matrices + WESAD 15-Subject LOSO */}
      <section className="grid gap-5 lg:grid-cols-2">
        {dreadditFull && (
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">
              Official Dreaddit Test Split (n=715) — Confusion Matrices
            </h3>
            <div className="mt-3 grid gap-4 sm:grid-cols-2">
              {Object.entries(
                (dreadditFull.report_json.models as Record<
                  string,
                  { metrics: { macro_f1: number; ece: number; confusion_matrix: number[][]; labels: string[] } }
                >) || {}
              ).map(([mid, obj]) => (
                <ConfusionMatrixGrid
                  key={mid}
                  title={mid}
                  subtitle={`F1 ${obj.metrics.macro_f1.toFixed(3)} · ECE ${obj.metrics.ece.toFixed(3)}`}
                  matrix={obj.metrics.confusion_matrix}
                  labels={obj.metrics.labels}
                />
              ))}
            </div>
          </div>
        )}

        {losoSubjectData.length > 0 && wesadLoso && (
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">
              WESAD 15-Subject LOSO Macro F1 by Subject
            </h3>
            <p className="mt-0.5 text-[11px] text-slate-500">{wesadLoso.summary_text}</p>
            <div className="mt-3 h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={losoSubjectData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="subject" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <ReferenceLine
                    y={Number(((wesadLoso.report_json.mean_subject_macro_f1 as number) * 100).toFixed(1))}
                    stroke="#dc2626"
                    strokeDasharray="4 4"
                  />
                  <Bar dataKey="macroF1" fill="#0d9488" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </section>

      {/* Routing Shift + Pilot Study Feedback */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Routing Distribution (Conditioned vs. Unconditioned)
            </h3>
            {routingShift && (
              <span className="text-xs text-slate-600">
                JS Div: <strong className="font-mono">{routingShift.jensen_shannon_divergence.toFixed(4)}</strong>
              </span>
            )}
          </div>
          {routingChartData.length === 0 ? (
            <p className="py-8 text-center text-xs text-slate-500">
              Run traces in both modes to compare distributions.
            </p>
          ) : (
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={routingChartData}>
                  <XAxis dataKey="strategy" tick={{ fontSize: 10 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="conditioned" fill="#0f766e" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="unconditioned" fill="#64748b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Pilot Study Participant Feedback
            </h3>
            <a
              href={api.feedbackCsvUrl()}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" /> Export CSV
            </a>
          </div>
          {!feedback || feedback.total_ratings === 0 || !feedback.overall ? (
            <p className="py-8 text-center text-xs text-slate-500">
              No participant ratings recorded yet. Use <strong>Rate response</strong> under any
              assistant reply in the Support Pipeline chat tab.
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <MetricTile label="Satisfaction" value={`${feedback.overall.satisfaction_mean.toFixed(2)}/5`} />
              <MetricTile label="Helpfulness" value={`${feedback.overall.helpfulness_mean.toFixed(2)}/5`} />
              <MetricTile label="Empathy" value={`${feedback.overall.empathy_mean.toFixed(2)}/5`} />
              <MetricTile label="Relevance" value={`${feedback.overall.relevance_mean.toFixed(2)}/5`} />
            </div>
          )}
          {feedback && feedback.total_ratings > 0 && (
            <p className="mt-3 text-[11px] text-slate-500">
              Total ratings: {feedback.total_ratings}
              {feedback.by_routing_mode.conditioned
                ? ` · Conditioned n=${feedback.by_routing_mode.conditioned.count} (sat ${feedback.by_routing_mode.conditioned.satisfaction_mean.toFixed(2)})`
                : ""}
              {feedback.by_routing_mode.unconditioned
                ? ` · Unconditioned n=${feedback.by_routing_mode.unconditioned.count} (sat ${feedback.by_routing_mode.unconditioned.satisfaction_mean.toFixed(2)})`
                : ""}
            </p>
          )}
        </div>
      </section>
    </div>
  );
}

function ConfusionMatrixGrid({
  title,
  subtitle,
  matrix,
  labels,
}: {
  title: string;
  subtitle: string;
  matrix: number[][];
  labels: string[];
}) {
  return (
    <div className="rounded-xl border border-slate-200 p-3">
      <p className="truncate font-mono text-[11px] font-semibold text-slate-800">{title}</p>
      <p className="mb-2 text-[10px] text-slate-500">{subtitle}</p>
      <table className="w-full border-collapse text-center text-[11px]">
        <thead>
          <tr>
            <th className="p-1 text-[10px] text-slate-400">T\P</th>
            {labels.map((l) => (
              <th key={l} className="p-1 text-[10px] font-medium text-slate-600">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => {
            const rowSum = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={rIdx}>
                <td className="p-1 text-[10px] font-medium text-slate-600">{labels[rIdx]}</td>
                {row.map((val, cIdx) => {
                  const pct = val / rowSum;
                  const bg = rIdx === cIdx ? `rgba(15, 118, 110, ${0.15 + pct * 0.65})` : `rgba(220, 38, 38, ${0.08 + pct * 0.45})`;
                  return (
                    <td
                      key={cIdx}
                      className="rounded border border-white p-1.5 font-mono font-semibold"
                      style={{ backgroundColor: bg, color: pct > 0.55 ? "#fff" : "#0f172a" }}
                    >
                      {val}
                      <span className="block text-[9px] font-normal opacity-80">
                        {(pct * 100).toFixed(0)}%
                      </span>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function MetricTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-slate-50 p-3 text-center">
      <p className="text-[11px] text-slate-500">{label}</p>
      <p className="mt-0.5 text-lg font-bold text-slate-900">{value}</p>
    </div>
  );
}
