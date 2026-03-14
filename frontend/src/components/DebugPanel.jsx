import { Cpu, Database, Timer, Zap } from "lucide-react";

export default function DebugPanel({ debug }) {
  if (!debug) {
    return (
      <aside className="rounded-2xl border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-400">
        No debug data yet. Send a query to inspect retrieval details.
      </aside>
    );
  }

  const {
    retrievedDocs = [],
    latencyMs,
    cacheHit,
    coalesced,
    model,
    tokensIn,
    tokensOut,
    cost,
    timings,
  } = debug;

  const snippets = retrievedDocs.map((doc, index) => {
    if (typeof doc === "string") {
      return { id: index, name: doc, score: null, snippet: "" };
    }
    return {
      id: index,
      name: doc.metadata?.filename || doc.filename || doc.source || doc.chunk_id || `doc-${index + 1}`,
      score: doc.score ?? null,
      snippet: doc.content?.slice(0, 100) || doc.content_preview || "",
    };
  });

  return (
    <aside className="rounded-2xl border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-200">
      <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
        <Database className="h-4 w-4" />
        Debug Panel
      </h2>

      <div className="space-y-4">
        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase text-slate-400">
            Retrieved Documents
          </h3>
          <div className="space-y-2">
            {snippets.map((doc) => (
              <div
                key={doc.id}
                className="rounded-xl border border-slate-800 bg-slate-900/60 p-3"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-100">{doc.name}</span>
                  {doc.score != null && (
                    <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-emerald-200">
                      {doc.score.toFixed(2)}
                    </span>
                  )}
                </div>
                {doc.snippet && (
                  <p className="mt-2 text-xs text-slate-400">{doc.snippet}...</p>
                )}
              </div>
            ))}
          </div>
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase text-slate-400">
            Generation Metrics
          </h3>
          <div className="grid gap-2 rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-xs text-slate-300">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-sky-400" />
                Model
              </span>
              <span>{model || "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Tokens In</span>
              <span>{tokensIn ?? "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Tokens Out</span>
              <span>{tokensOut ?? "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Estimated Cost</span>
              <span>{cost ?? "N/A"}</span>
            </div>
          </div>
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase text-slate-400">
            Performance Breakdown
          </h3>
          <div className="grid gap-2 rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-xs text-slate-300">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2">
                <Timer className="h-4 w-4 text-sky-400" />
                Retrieval
              </span>
              <span>{timings?.retrieval ?? "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Generation</span>
              <span>{timings?.generation ?? "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Total</span>
              <span>{timings?.total ?? "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2">
                <Zap className="h-4 w-4 text-amber-400" />
                Latency
              </span>
              <span>{latencyMs ? `${latencyMs} ms` : "N/A"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Cache hit</span>
              <span>{cacheHit ? "Yes" : "No"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Coalesced</span>
              <span>{coalesced ? "Yes" : "No"}</span>
            </div>
          </div>
        </section>
      </div>
    </aside>
  );
}
