import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Star,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type {
  BehavioralFeatures,
  HealthResponse,
  HeterogeneousInput,
  InputAgentResult,
  PhysiologicalFeatures,
  PipelineTrace,
  RoutingMode,
  SessionSummary,
} from "../types";

interface Props {
  health: HealthResponse | null;
  apiKey: string;
}

function parseOptionalNumber(val: string): number | undefined {
  const trimmed = val.trim();
  if (!trimmed) return undefined;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : undefined;
}

function newSessionId(): string {
  return `sess-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

const TIER_SCORE: Record<string, number> = {
  low: 1,
  moderate: 2,
  high: 3,
  unknown: 2,
};

export function SupportWorkspace({ health, apiKey }: Props) {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionId, setSessionId] = useState<string>(() => newSessionId());
  const [turns, setTurns] = useState<PipelineTrace[]>([]);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [standaloneInput, setStandaloneInput] = useState<InputAgentResult | null>(null);

  const [text, setText] = useState("");
  const [routingMode, setRoutingMode] = useState<RoutingMode>("conditioned");
  const [contextTagsInput, setContextTagsInput] = useState("");
  const [showSignals, setShowSignals] = useState(false);

  const [heartRate, setHeartRate] = useState("");
  const [hrv, setHrv] = useState("");
  const [eda, setEda] = useState("");
  const [skinTemp, setSkinTemp] = useState("");
  const [respRate, setRespRate] = useState("");
  const [sleepHours, setSleepHours] = useState("");
  const [sleepQuality, setSleepQuality] = useState("");
  const [workHours, setWorkHours] = useState("");
  const [screenTime, setScreenTime] = useState("");
  const [caffeine, setCaffeine] = useState("");

  const [loading, setLoading] = useState<"full" | "input" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ratedTraces, setRatedTraces] = useState<Record<string, boolean>>({});
  const chatEndRef = useRef<HTMLDivElement>(null);

  const refreshSessions = async () => {
    try {
      const list = await api.listSessions(apiKey);
      setSessions(list);
    } catch {
      // ignore background list error
    }
  };

  useEffect(() => {
    void refreshSessions();
  }, [apiKey]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns.length]);

  const openSession = async (sid: string) => {
    setSessionId(sid);
    setStandaloneInput(null);
    setError(null);
    try {
      const history = await api.getSessionTurns(sid, apiKey);
      setTurns(history);
      setSelectedTraceId(history.length ? history[history.length - 1].trace_id : null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load session.");
    }
  };

  const startNewSession = () => {
    setSessionId(newSessionId());
    setTurns([]);
    setSelectedTraceId(null);
    setStandaloneInput(null);
    setError(null);
  };

  const buildPayload = (): HeterogeneousInput => {
    const physiological: PhysiologicalFeatures = {};
    const hrVal = parseOptionalNumber(heartRate);
    const hrvVal = parseOptionalNumber(hrv);
    const edaVal = parseOptionalNumber(eda);
    const tempVal = parseOptionalNumber(skinTemp);
    const respVal = parseOptionalNumber(respRate);
    if (hrVal !== undefined) physiological.heart_rate_bpm = hrVal;
    if (hrvVal !== undefined) physiological.hrv_rmssd_ms = hrvVal;
    if (edaVal !== undefined) physiological.eda_microsiemens = edaVal;
    if (tempVal !== undefined) physiological.skin_temp_celsius = tempVal;
    if (respVal !== undefined) physiological.respiration_rate_bpm = respVal;

    const behavioral: BehavioralFeatures = {};
    const slpVal = parseOptionalNumber(sleepHours);
    const slpQVal = parseOptionalNumber(sleepQuality);
    const wrkVal = parseOptionalNumber(workHours);
    const scrVal = parseOptionalNumber(screenTime);
    const cafVal = parseOptionalNumber(caffeine);
    if (slpVal !== undefined) behavioral.sleep_duration_hours = slpVal;
    if (slpQVal !== undefined) behavioral.sleep_quality_score = slpQVal;
    if (wrkVal !== undefined) behavioral.work_hours = wrkVal;
    if (scrVal !== undefined) behavioral.screen_time_hours = scrVal;
    if (cafVal !== undefined) behavioral.caffeine_mg = cafVal;

    return {
      text: text.trim(),
      physiological: Object.keys(physiological).length ? physiological : undefined,
      behavioral: Object.keys(behavioral).length ? behavioral : undefined,
      context_tags: contextTagsInput
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean),
      session_id: sessionId,
      routing_mode: routingMode,
    };
  };

  const handleSend = async () => {
    if (!text.trim() || loading) return;
    setLoading("full");
    setError(null);
    setStandaloneInput(null);
    try {
      const result = await api.analyze(buildPayload(), apiKey);
      setTurns((prev) => [...prev, result]);
      setSelectedTraceId(result.trace_id);
      setText("");
      void refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Pipeline execution failed.");
    } finally {
      setLoading(null);
    }
  };

  const handleClassifyOnly = async () => {
    if (!text.trim() || loading) return;
    setLoading("input");
    setError(null);
    try {
      const result = await api.classifyOnly(buildPayload(), apiKey);
      setStandaloneInput(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Input Agent classification failed.");
    } finally {
      setLoading(null);
    }
  };

  const activeTrace =
    turns.find((t) => t.trace_id === selectedTraceId) ?? (turns.length ? turns[turns.length - 1] : null);
  const activeInput = standaloneInput ?? activeTrace?.input_agent ?? null;

  const trajectoryData = turns
    .filter((t) => t.input_agent)
    .map((t, i) => ({
      turn: `T${i + 1}`,
      stressLevel: TIER_SCORE[t.input_agent?.stress_tier ?? "unknown"] ?? 2,
      confidence: Math.round((t.input_agent?.confidence ?? 0) * 100),
      tier: t.input_agent?.stress_tier ?? "unknown",
    }));

  return (
    <div className="space-y-4">
      {health && (!health.classifier_loaded || !health.llm_configured) && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
            <div className="space-y-1">
              <p className="font-semibold">Live service requires real model &amp; provider setup</p>
              <p className="text-xs text-amber-800">
                EquiMind never fabricates predictions or LLM replies. Train a classifier with{" "}
                <code className="rounded bg-amber-100 px-1">equimind train</code> and configure LLM
                credentials in <code className="rounded bg-amber-100 px-1">.env</code>.
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Sessions + Multi-Turn Conversation */}
        <section className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-sm lg:col-span-7">
          {/* Session Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={startNewSession}
                className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-teal-800"
              >
                <MessageSquarePlus className="h-3.5 w-3.5" />
                New Chat
              </button>
              <select
                value={sessions.some((s) => s.session_id === sessionId) ? sessionId : ""}
                onChange={(e) => {
                  if (e.target.value) void openSession(e.target.value);
                }}
                className="max-w-[200px] rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="">Current: {sessionId.slice(0, 12)}…</option>
                {sessions.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.session_id} ({s.turn_count} turns)
                  </option>
                ))}
              </select>
            </div>

            <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px] font-medium">
              <button
                type="button"
                onClick={() => setRoutingMode("conditioned")}
                className={`rounded-md px-2.5 py-1 transition ${
                  routingMode === "conditioned"
                    ? "bg-teal-700 text-white shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Conditioned
              </button>
              <button
                type="button"
                onClick={() => setRoutingMode("unconditioned")}
                className={`rounded-md px-2.5 py-1 transition ${
                  routingMode === "unconditioned"
                    ? "bg-slate-800 text-white shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Unconditioned
              </button>
            </div>
          </div>

          {/* Live Stress Trajectory Chart (when >= 2 turns) */}
          {trajectoryData.length >= 2 && (
            <div className="border-b border-slate-100 bg-slate-50/70 px-4 py-2.5">
              <div className="mb-1 flex items-center justify-between text-[11px] text-slate-600">
                <span className="font-semibold">Session Stress Trajectory</span>
                <span>1=low · 2=moderate · 3=high</span>
              </div>
              <div className="h-20 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={trajectoryData}>
                    <XAxis dataKey="turn" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0.5, 3.5]} ticks={[1, 2, 3]} tick={{ fontSize: 10 }} width={24} />
                    <Tooltip />
                    <Area
                      type="monotone"
                      dataKey="stressLevel"
                      stroke="#0f766e"
                      fill="#99f6e4"
                      fillOpacity={0.5}
                      strokeWidth={2}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Chat Thread */}
          <div className="flex-1 space-y-4 overflow-y-auto p-4" style={{ maxHeight: "480px", minHeight: "320px" }}>
            {turns.length === 0 && (
              <div className="flex h-full min-h-[260px] flex-col items-center justify-center text-center text-slate-500">
                <BrainCircuit className="mb-3 h-9 w-9 text-teal-600/50" />
                <p className="text-sm font-semibold text-slate-700">
                  Start a Stress-Aware Conversation
                </p>
                <p className="mt-1 max-w-sm text-xs">
                  Each turn persists session history into the Judge &amp; Output agents, runs
                  interpretable classifiers (dual-branch when sensor features match), and logs a
                  full auditable trace on the right.
                </p>
              </div>
            )}

            {turns.map((turn, idx) => {
              const isSelected = activeTrace?.trace_id === turn.trace_id && !standaloneInput;
              return (
                <div key={turn.trace_id} className="space-y-2">
                  {/* User Bubble */}
                  {turn.user_text && (
                    <div className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl rounded-tr-sm bg-teal-700 px-4 py-2.5 text-sm text-white shadow-sm">
                        <p className="whitespace-pre-line">{turn.user_text}</p>
                        <p className="mt-1 text-[10px] text-teal-100/80">
                          Turn {idx + 1} · {turn.routing_mode}
                        </p>
                      </div>
                    </div>
                  )}

                  {/* Assistant Bubble */}
                  <div className="flex justify-start">
                    <div
                      onClick={() => {
                        setStandaloneInput(null);
                        setSelectedTraceId(turn.trace_id);
                      }}
                      className={`max-w-[88%] cursor-pointer rounded-2xl rounded-tl-sm border px-4 py-3 text-sm transition ${
                        isSelected
                          ? "border-teal-500 bg-teal-50/40 ring-2 ring-teal-500/15"
                          : "border-slate-200 bg-slate-50 hover:border-slate-300"
                      } ${turn.status === "crisis_escalated" ? "border-rose-300 bg-rose-50" : ""}`}
                    >
                      {turn.status === "crisis_escalated" && (
                        <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-rose-700">
                          <ShieldAlert className="h-4 w-4" />
                          Crisis Safety Escalation
                        </div>
                      )}
                      <p className="whitespace-pre-line leading-relaxed text-slate-800">
                        {turn.final_response}
                      </p>

                      {turn.output_agent && turn.output_agent.actionable_suggestions.length > 0 && (
                        <ul className="mt-2.5 space-y-1 rounded-xl bg-white p-2.5 text-xs text-slate-700 ring-1 ring-slate-200/70">
                          {turn.output_agent.actionable_suggestions.map((s, i) => (
                            <li key={i} className="flex items-start gap-1.5">
                              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-600" />
                              <span>{s}</span>
                            </li>
                          ))}
                        </ul>
                      )}

                      {turn.output_agent?.follow_up_question && (
                        <p className="mt-2 border-l-2 border-teal-500 pl-2.5 text-xs italic text-slate-600">
                          {turn.output_agent.follow_up_question}
                        </p>
                      )}

                      <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[10px] text-slate-500">
                        {turn.judge_agent && (
                          <span className="rounded-full bg-white px-2 py-0.5 font-medium text-teal-800 ring-1 ring-teal-200">
                            {turn.judge_agent.routing_decision.strategy}
                          </span>
                        )}
                        {turn.input_agent && (
                          <span>
                            tier: <strong>{turn.input_agent.stress_tier}</strong> (
                            {(turn.input_agent.confidence * 100).toFixed(0)}%)
                          </span>
                        )}
                        <span>{turn.total_latency_ms.toFixed(0)} ms</span>
                        <span className="ml-auto font-medium text-teal-700">Inspect X-Ray →</span>
                      </div>

                      <div onClick={(e) => e.stopPropagation()}>
                        <InlineFeedbackWidget
                          traceId={turn.trace_id}
                          apiKey={apiKey}
                          submitted={Boolean(ratedTraces[turn.trace_id])}
                          onSubmitted={() =>
                            setRatedTraces((prev) => ({ ...prev, [turn.trace_id]: true }))
                          }
                        />
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
            <div ref={chatEndRef} />
          </div>

          {/* Composer + Optional Signals */}
          <div className="border-t border-slate-200 p-4">
            <div className="mb-2.5 rounded-xl border border-slate-200 bg-slate-50/70">
              <button
                type="button"
                onClick={() => setShowSignals((s) => !s)}
                className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium text-slate-700"
              >
                <span className="flex items-center gap-1.5">
                  <Activity className="h-3.5 w-3.5 text-teal-700" />
                  Attach Physiological, Behavioral &amp; Context Signals (Optional)
                </span>
                {showSignals ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              </button>

              {showSignals && (
                <div className="space-y-2.5 border-t border-slate-200 p-3">
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                    <SignalField label="HR (bpm)" value={heartRate} onChange={setHeartRate} placeholder="78" />
                    <SignalField label="HRV (ms)" value={hrv} onChange={setHrv} placeholder="35" />
                    <SignalField label="EDA (µS)" value={eda} onChange={setEda} placeholder="4.2" />
                    <SignalField label="Temp (°C)" value={skinTemp} onChange={setSkinTemp} placeholder="33.1" />
                    <SignalField label="Resp (/m)" value={respRate} onChange={setRespRate} placeholder="16" />
                  </div>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                    <SignalField label="Sleep (h)" value={sleepHours} onChange={setSleepHours} placeholder="6.5" />
                    <SignalField label="Qual (/10)" value={sleepQuality} onChange={setSleepQuality} placeholder="6" />
                    <SignalField label="Work (h)" value={workHours} onChange={setWorkHours} placeholder="9" />
                    <SignalField label="Screen (h)" value={screenTime} onChange={setScreenTime} placeholder="7" />
                    <SignalField label="Caff (mg)" value={caffeine} onChange={setCaffeine} placeholder="200" />
                  </div>
                  <input
                    type="text"
                    value={contextTagsInput}
                    onChange={(e) => setContextTagsInput(e.target.value)}
                    placeholder="Context tags (comma-separated, e.g. deadline, exam, commute)"
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs focus:border-teal-600 focus:outline-none"
                  />
                </div>
              )}
            </div>

            <div className="flex gap-2">
              <textarea
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
                rows={2}
                placeholder="Share how you're feeling or what's happening... (Enter to send)"
                className="flex-1 resize-none rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-600/20"
              />
              <div className="flex flex-col gap-1.5">
                <button
                  type="button"
                  disabled={!text.trim() || loading !== null}
                  onClick={() => void handleSend()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-teal-700 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-teal-800 disabled:opacity-50"
                >
                  <Send className="h-3.5 w-3.5" />
                  {loading === "full" ? "Sending…" : "Send"}
                </button>
                <button
                  type="button"
                  disabled={!text.trim() || loading !== null}
                  onClick={() => void handleClassifyOnly()}
                  className="inline-flex items-center justify-center gap-1 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  <Cpu className="h-3 w-3" />
                  {loading === "input" ? "…" : "Classify"}
                </button>
              </div>
            </div>

            {error && (
              <div className="mt-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                <strong>Error:</strong> {error}
              </div>
            )}
          </div>
        </section>

        {/* Right: Agent Trace X-Ray Panel */}
        <aside className="space-y-4 lg:col-span-5">
          {!activeTrace && !standaloneInput ? (
            <div className="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center text-slate-500">
              <Cpu className="mb-2 h-8 w-8 text-slate-300" />
              <p className="text-sm font-semibold text-slate-700">Agent Trace X-Ray</p>
              <p className="mt-1 text-xs">
                Send a message or click any assistant reply to inspect Input Agent branch fusion,
                exact signed linear attributions, Judge agreement, and deterministic routing rules.
              </p>
            </div>
          ) : (
            <>
              {/* Active Dual-Branch Status */}
              {activeInput && (
                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                      <Cpu className="h-4 w-4 text-slate-700" />
                      Agent 1 — Input Agent
                    </h3>
                    <span className="rounded-full bg-slate-900 px-2.5 py-0.5 text-[11px] font-medium text-white">
                      {activeInput.stress_tier} · {(activeInput.confidence * 100).toFixed(1)}%
                    </span>
                  </div>

                  {activeInput.fusion_applied && (
                    <p className="mt-1.5 rounded-lg bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800">
                      Dual-branch fusion active ({activeInput.fusion_method})
                    </p>
                  )}

                  {activeInput.branch_results && activeInput.branch_results.length > 0 && (
                    <div className="mt-2.5 space-y-1.5">
                      {activeInput.branch_results.map((b, i) => (
                        <div
                          key={i}
                          className="rounded-lg bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-700"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold">
                              [{b.branch}] {b.model_id}
                            </span>
                            <span className={b.status === "executed" ? "text-emerald-700" : "text-slate-400"}>
                              {b.status === "executed"
                                ? `${b.stress_tier} (${((b.confidence ?? 0) * 100).toFixed(0)}%)`
                                : "skipped"}
                            </span>
                          </div>
                          {b.skip_reason && (
                            <p className="mt-0.5 text-[10px] text-slate-500">{b.skip_reason}</p>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="mt-3 space-y-1.5">
                    {Object.entries(activeInput.probabilities).map(([label, prob]) => (
                      <div key={label} className="flex items-center gap-2 text-xs">
                        <span className="w-20 truncate font-medium text-slate-700">{label}</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
                          <div
                            className="h-full rounded-full bg-teal-600"
                            style={{ width: `${Math.max(1, prob * 100)}%` }}
                          />
                        </div>
                        <span className="w-11 text-right font-mono text-[11px] text-slate-600">
                          {(prob * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>

                  {activeInput.top_attributions.length > 0 && (
                    <div className="mt-3">
                      <p className="mb-1.5 text-[11px] font-semibold text-slate-700">
                        Exact Signed Feature Attributions
                      </p>
                      <div className="h-44 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={activeInput.top_attributions.map((a) => ({
                              name: a.feature_name,
                              contribution: a.contribution,
                            }))}
                            layout="vertical"
                            margin={{ left: 8, right: 12, top: 2, bottom: 2 }}
                          >
                            <XAxis type="number" tick={{ fontSize: 10 }} />
                            <YAxis type="category" dataKey="name" width={108} tick={{ fontSize: 10 }} />
                            <ReferenceLine x={0} stroke="#94a3b8" />
                            <Tooltip />
                            <Bar dataKey="contribution" radius={[3, 3, 3, 3]}>
                              {activeInput.top_attributions.map((entry, idx) => (
                                <Cell
                                  key={idx}
                                  fill={entry.direction === "increases_stress" ? "#dc2626" : "#0d9488"}
                                />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}

                  <div className="mt-2.5 rounded-lg bg-slate-50 p-2.5 text-[11px] text-slate-600">
                    <span className="font-semibold text-slate-700">Serialized NL Signals:</span>{" "}
                    {activeInput.serialized_features.structured_description}
                  </div>
                </div>
              )}

              {/* Judge Agent Card */}
              {activeTrace && activeTrace.judge_agent && !standaloneInput && (
                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                      <BrainCircuit className="h-4 w-4 text-indigo-700" />
                      Agent 2 — Judge &amp; Routing
                    </h3>
                    <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-800 ring-1 ring-indigo-200">
                      {activeTrace.judge_agent.assessment.classifier_agreement}
                    </span>
                  </div>
                  <p className="mt-2 text-xs text-slate-700">
                    {activeTrace.judge_agent.assessment.contextual_summary}
                  </p>
                  {activeTrace.judge_agent.assessment.disagreement_explanation && (
                    <p className="mt-2 rounded-lg bg-amber-50 p-2 text-[11px] text-amber-900">
                      <strong>Disagreement:</strong>{" "}
                      {activeTrace.judge_agent.assessment.disagreement_explanation}
                    </p>
                  )}
                  <div className="mt-2.5 grid gap-2 text-[11px] text-slate-600">
                    <div>
                      <strong>Risk:</strong> {activeTrace.judge_agent.assessment.risk_level} ·{" "}
                      <strong>Strategy:</strong>{" "}
                      <span className="font-semibold text-teal-800">
                        {activeTrace.judge_agent.routing_decision.strategy}
                      </span>
                    </div>
                    <div className="font-mono text-[10px] text-slate-500">
                      Rules: {activeTrace.judge_agent.routing_decision.triggered_rules.join(", ")}
                    </div>
                  </div>
                  {activeTrace.output_agent && (
                    <div className="mt-2.5 flex items-center justify-between border-t border-slate-100 pt-2 text-[11px]">
                      <span className="text-slate-500">
                        Output post-checks ({activeTrace.output_agent.model_name})
                      </span>
                      <span
                        className={
                          activeTrace.output_agent.post_checks.passed
                            ? "font-semibold text-emerald-700"
                            : "font-semibold text-rose-700"
                        }
                      >
                        {activeTrace.output_agent.post_checks.passed ? "PASSED" : "WARNING"}
                      </span>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}

function InlineFeedbackWidget({
  traceId,
  apiKey,
  submitted,
  onSubmitted,
}: {
  traceId: string;
  apiKey: string;
  submitted: boolean;
  onSubmitted: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [satisfaction, setSatisfaction] = useState(4);
  const [helpfulness, setHelpfulness] = useState(4);
  const [empathy, setEmpathy] = useState(4);
  const [relevance, setRelevance] = useState(4);
  const [saving, setSaving] = useState(false);

  if (submitted) {
    return (
      <p className="mt-2 border-t border-slate-200/70 pt-1.5 text-[10px] font-medium text-emerald-700">
        Thank you — study rating recorded.
      </p>
    );
  }

  const submit = async () => {
    setSaving(true);
    try {
      await api.submitFeedback(
        {
          trace_id: traceId,
          satisfaction_score: satisfaction,
          helpfulness_score: helpfulness,
          empathy_score: empathy,
          perceived_relevance: relevance,
        },
        apiKey
      );
      onSubmitted();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="mt-2 border-t border-slate-200/70 pt-1.5">
      {!open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="inline-flex items-center gap-1 text-[10px] font-medium text-slate-500 hover:text-teal-700"
        >
          <Star className="h-3 w-3" /> Rate response (pilot study)
        </button>
      ) : (
        <div className="space-y-1.5 pt-1 text-[10px]">
          <div className="grid grid-cols-2 gap-1.5">
            <RatingSelect label="Satisfaction" value={satisfaction} onChange={setSatisfaction} />
            <RatingSelect label="Helpfulness" value={helpfulness} onChange={setHelpfulness} />
            <RatingSelect label="Empathy" value={empathy} onChange={setEmpathy} />
            <RatingSelect label="Relevance" value={relevance} onChange={setRelevance} />
          </div>
          <div className="flex gap-1.5">
            <button
              type="button"
              disabled={saving}
              onClick={() => void submit()}
              className="rounded bg-teal-700 px-2 py-0.5 font-medium text-white hover:bg-teal-800 disabled:opacity-50"
            >
              {saving ? "Saving…" : "Save Rating"}
            </button>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded px-2 py-0.5 text-slate-500 hover:bg-slate-200"
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function RatingSelect({
  label,
  value,
  onChange,
}: {
  label: string;
  value: number;
  onChange: (n: number) => void;
}) {
  return (
    <label className="flex items-center justify-between gap-1 rounded bg-white px-1.5 py-0.5 ring-1 ring-slate-200">
      <span className="text-slate-600">{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="font-semibold text-teal-800 focus:outline-none"
      >
        {[1, 2, 3, 4, 5].map((n) => (
          <option key={n} value={n}>
            {n}
          </option>
        ))}
      </select>
    </label>
  );
}

function SignalField({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder: string;
}) {
  return (
    <label className="block">
      <span className="mb-0.5 block text-[10px] font-medium text-slate-600">{label}</span>
      <input
        type="number"
        step="any"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs focus:border-teal-600 focus:outline-none"
      />
    </label>
  );
}
