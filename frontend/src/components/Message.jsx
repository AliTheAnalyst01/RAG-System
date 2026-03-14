export default function Message({ message }) {
  const { role, content, sources, latencyMs, timestamp } = message;

  const styles = {
    user: "bg-blue-600 text-white ml-auto",
    assistant: "bg-slate-700 text-slate-100",
    system: "bg-slate-600 text-slate-100",
    error: "bg-red-900/20 border border-red-500 text-red-200",
  };

  return (
    <div className="flex flex-col gap-2">
      <div className={`rounded-2xl px-4 py-3 text-sm ${styles[role] || styles.system}`}>
        {content}
      </div>
      <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
        {sources?.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-500">Sources:</span>
            {sources.map((source) => (
              <span
                key={source}
                className="rounded-full bg-slate-800 px-2 py-1 text-slate-200"
              >
                {source}
              </span>
            ))}
          </div>
        )}
        {latencyMs != null && (
          <span className="rounded-full bg-slate-800 px-2 py-1">{latencyMs} ms</span>
        )}
        <span>{timestamp}</span>
      </div>
    </div>
  );
}
