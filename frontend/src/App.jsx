import { useEffect, useMemo, useState } from "react";
import { Activity, Bug, ChartNoAxesCombined, Server } from "lucide-react";
import ChatInterface from "./components/ChatInterface.jsx";
import DebugPanel from "./components/DebugPanel.jsx";
import StatsCards from "./components/StatsCards.jsx";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const SAMPLE_QUERIES = [
  "How do I use list comprehensions in Python?",
  "What is the difference between list and tuple?",
  "Explain Python decorators",
  "How to handle exceptions in Python?",
];

export default function App() {
  const [showDebug, setShowDebug] = useState(true);
  const [showStats, setShowStats] = useState(true);
  const [stats, setStats] = useState(null);
  const [backendStatus, setBackendStatus] = useState("unknown");
  const [lastDebug, setLastDebug] = useState(null);

  const derivedStats = useMemo(() => {
    if (!stats) return null;
    const pipeline = stats.pipeline_stats || {};
    const embedding = stats.embedding_stats || {};
    const llm = stats.llm_stats || {};

    const avgLatency =
      (pipeline.avg_retrieval_time || 0) +
      (pipeline.avg_reranking_time || 0) +
      (pipeline.avg_generation_time || 0);

    return {
      totalQueries: pipeline.total_queries ?? 0,
      avgLatencyMs: Math.round(avgLatency * 1000),
      cacheHitRate: embedding.hit_rate ?? null,
      precisionAt5: lastDebug?.precision ?? null,
      totalCost: llm.total_cost ?? 0,
    };
  }, [stats, lastDebug]);

  useEffect(() => {
    let isMounted = true;

    const fetchHealth = async () => {
      try {
        const res = await fetch(`${API_BASE}/health`);
        if (!res.ok) throw new Error("Health check failed");
        if (isMounted) setBackendStatus("healthy");
      } catch (error) {
        if (isMounted) setBackendStatus("down");
      }
    };

    const fetchStats = async () => {
      try {
        const res = await fetch(`${API_BASE}/stats`);
        if (!res.ok) throw new Error("Stats failed");
        const data = await res.json();
        if (isMounted) setStats(data);
      } catch (error) {
        if (isMounted) setStats(null);
      }
    };

    fetchHealth();
    fetchStats();
    const interval = setInterval(fetchStats, 5000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100">
      <header className="border-b border-slate-800">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4">
          <div className="flex items-center gap-3">
            <ChartNoAxesCombined className="h-6 w-6 text-sky-400" />
            <div>
              <h1 className="text-lg font-semibold">RAG System Dashboard</h1>
              <p className="text-xs text-slate-400">
                Backend: {API_BASE} · Status:{" "}
                <span
                  className={
                    backendStatus === "healthy"
                      ? "text-emerald-400"
                      : backendStatus === "down"
                      ? "text-red-400"
                      : "text-slate-400"
                  }
                >
                  {backendStatus}
                </span>
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              className="flex items-center gap-2 rounded-md border border-slate-700 bg-slate-800 px-3 py-1 text-sm hover:bg-slate-700"
              onClick={() => setShowStats((prev) => !prev)}
            >
              <Activity className="h-4 w-4" />
              {showStats ? "Hide Stats" : "Show Stats"}
            </button>
            <button
              className="flex items-center gap-2 rounded-md border border-slate-700 bg-slate-800 px-3 py-1 text-sm hover:bg-slate-700"
              onClick={() => setShowDebug((prev) => !prev)}
            >
              <Bug className="h-4 w-4" />
              {showDebug ? "Hide Debug" : "Show Debug"}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6">
        {showStats && (
          <StatsCards
            stats={derivedStats}
            backendStatus={backendStatus}
            lastDebug={lastDebug}
          />
        )}

        <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
          <ChatInterface
            apiBase={API_BASE}
            sampleQueries={SAMPLE_QUERIES}
            onDebugUpdate={setLastDebug}
          />
          {showDebug && <DebugPanel debug={lastDebug} />}
        </div>
      </main>
    </div>
  );
}
