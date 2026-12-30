import { useEffect, useState } from "react";
import { Activity, BarChart3, KeyRound, ScrollText, ShieldCheck } from "lucide-react";
import { api } from "./api";
import { AuditExplorer } from "./components/AuditExplorer";
import { ModelsEvalConsole } from "./components/ModelsEvalConsole";
import { SupportWorkspace } from "./components/SupportWorkspace";
import type { HealthResponse } from "./types";

type Tab = "pipeline" | "audit" | "models";

export default function App() {
  const [tab, setTab] = useState<Tab>("pipeline");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [apiKey, setApiKey] = useState("");

  const refreshHealth = async () => {
    try {
      const h = await api.health();
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : "Backend API unreachable");
    }
  };

  useEffect(() => {
    void refreshHealth();
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-700 text-white shadow-sm">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">EquiMind</h1>
              <p className="text-[11px] text-slate-500">
                Auditable Multi-Agent Stress-Aware Support
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            {healthError ? (
              <span className="rounded-full bg-rose-50 px-3 py-1 font-medium text-rose-700 ring-1 ring-rose-200">
                API Offline
              </span>
            ) : health ? (
              <>
                <StatusPill
                  label={
                    health.active_phys_model_id
                      ? "Classifiers: Dual-Branch"
                      : `Classifier: ${health.classifier_loaded ? "Ready" : "Not Trained"}`
                  }
                  ok={health.classifier_loaded}
                />
                <StatusPill
                  label={`LLM (${health.llm_provider}): ${health.llm_configured ? "Configured" : "No Key"}`}
                  ok={health.llm_configured}
                />
              </>
            ) : null}

            {health?.auth_required && (
              <label className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1">
                <KeyRound className="h-3.5 w-3.5 text-slate-500" />
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="X-API-Key"
                  className="w-28 bg-transparent text-xs focus:outline-none"
                />
              </label>
            )}
          </div>
        </div>

        <nav className="mx-auto flex max-w-7xl gap-1 px-5">
          <TabButton
            active={tab === "pipeline"}
            onClick={() => setTab("pipeline")}
            icon={<Activity className="h-4 w-4" />}
            label="Support Pipeline"
          />
          <TabButton
            active={tab === "audit"}
            onClick={() => setTab("audit")}
            icon={<ScrollText className="h-4 w-4" />}
            label="Audit Explorer"
          />
          <TabButton
            active={tab === "models"}
            onClick={() => setTab("models")}
            icon={<BarChart3 className="h-4 w-4" />}
            label="Models & Evaluation"
          />
        </nav>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-6">
        {tab === "pipeline" && <SupportWorkspace health={health} apiKey={apiKey} />}
        {tab === "audit" && <AuditExplorer apiKey={apiKey} />}
        {tab === "models" && (
          <ModelsEvalConsole apiKey={apiKey} onModelActivated={() => void refreshHealth()} />
        )}
      </main>
    </div>
  );
}

function StatusPill({ label, ok }: { label: string; ok: boolean }) {
  return (
    <span
      className={`rounded-full px-2.5 py-1 font-medium ring-1 ${
        ok
          ? "bg-emerald-50 text-emerald-800 ring-emerald-200"
          : "bg-amber-50 text-amber-800 ring-amber-200"
      }`}
    >
      {label}
    </span>
  );
}

function TabButton({
  active,
  onClick,
  icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex items-center gap-2 border-b-2 px-3.5 py-2.5 text-sm font-medium transition ${
        active
          ? "border-teal-700 text-teal-800"
          : "border-transparent text-slate-600 hover:text-slate-900"
      }`}
    >
      {icon}
      {label}
    </button>
  );
}
