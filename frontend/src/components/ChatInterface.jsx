import { useEffect, useRef, useState } from "react";
import { Send, Loader2 } from "lucide-react";
import Message from "./Message.jsx";

const formatTimestamp = () =>
  new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

const extractSources = (response) => {
  if (!response) return [];
  if (Array.isArray(response.sources)) {
    if (response.sources.length && typeof response.sources[0] === "string") {
      return response.sources;
    }
    return response.sources
      .map((source) => source.filename || source.source || source.chunk_id || "Unknown")
      .filter(Boolean);
  }
  return [];
};

const buildDebugPayload = (response, latencyMs) => ({
  retrievedDocs: response?.retrieved_docs || response?.sources || [],
  latencyMs,
  cacheHit: response?.cache_hit ?? response?.cached ?? false,
  coalesced: response?.coalesced ?? false,
  model: response?.model ?? "gemini-2.0-flash",
  tokensIn: response?.tokens_in ?? response?.metadata?.tokens_in ?? null,
  tokensOut: response?.tokens_out ?? response?.metadata?.tokens_out ?? null,
  cost: response?.cost ?? response?.metadata?.cost ?? null,
  precision: response?.precision ?? null,
  timings: {
    retrieval: response?.retrieval_time ?? null,
    generation: response?.generation_time ?? null,
    total: response?.total_time ?? null,
  },
});

async function fetchWithRetry(url, options, retries = 1) {
  try {
    const res = await fetch(url, options);
    if (!res.ok) throw new Error(`Request failed: ${res.status}`);
    return res;
  } catch (error) {
    if (retries <= 0) throw error;
    await new Promise((resolve) => setTimeout(resolve, 500));
    return fetchWithRetry(url, options, retries - 1);
  }
}

export default function ChatInterface({ apiBase, sampleQueries, onDebugUpdate }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleSend = async (text) => {
    const query = text.trim();
    if (!query || loading) return;

    setError(null);
    setLoading(true);
    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: query,
      timestamp: formatTimestamp(),
    };
    setMessages((prev) => [...prev, userMessage]);
    setInput("");

    const start = performance.now();
    try {
      const res = await fetchWithRetry(`${apiBase}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          return_debug_info: true,
        }),
      });
      const data = await res.json();
      const latencyMs = Math.round(performance.now() - start);

      const assistantMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.answer || "No response received.",
        sources: extractSources(data),
        latencyMs,
        timestamp: formatTimestamp(),
      };
      setMessages((prev) => [...prev, assistantMessage]);
      onDebugUpdate(buildDebugPayload(data, latencyMs));
    } catch (err) {
      const errorMessage = {
        id: crypto.randomUUID(),
        role: "error",
        content:
          "Unable to reach the backend. Please confirm the API is running on port 8000.",
        timestamp: formatTimestamp(),
      };
      setMessages((prev) => [...prev, errorMessage]);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-950/50 p-4 shadow-lg">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-400">
          Chat
        </h2>
        <div className="flex flex-wrap gap-2">
          {sampleQueries.map((query) => (
            <button
              key={query}
              onClick={() => handleSend(query)}
              className="rounded-full border border-slate-700 bg-slate-800 px-3 py-1 text-xs text-slate-200 hover:bg-slate-700"
            >
              {query}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-4 flex h-[520px] flex-col gap-3 overflow-y-auto pr-1">
        {messages.length === 0 && (
          <div className="rounded-xl border border-dashed border-slate-800 p-6 text-center text-sm text-slate-500">
            Ask a question to get started.
          </div>
        )}
        {messages.map((message) => (
          <Message key={message.id} message={message} />
        ))}
        {loading && (
          <div className="flex items-center gap-2 text-sm text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin" />
            Waiting for response...
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="mt-4 flex items-center gap-2">
        <input
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") handleSend(input);
          }}
          placeholder="Ask your RAG system..."
          className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-4 py-3 text-sm text-slate-200 focus:outline-none focus:ring-2 focus:ring-sky-500"
        />
        <button
          onClick={() => handleSend(input)}
          className="flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-3 text-sm font-semibold text-slate-900 hover:bg-sky-400 disabled:opacity-50"
          disabled={loading}
        >
          <Send className="h-4 w-4" />
          Send
        </button>
      </div>

      {error && (
        <p className="mt-2 text-xs text-red-300">
          Error: {error}. Retrying is enabled once per request.
        </p>
      )}
    </section>
  );
}
