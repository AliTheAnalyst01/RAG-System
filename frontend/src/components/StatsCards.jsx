import {
  Activity,
  BarChart3,
  Clock,
  Coins,
  Gauge,
  Server,
} from "lucide-react";

const cards = [
  {
    key: "totalQueries",
    label: "Total Queries",
    icon: BarChart3,
    gradient: "from-sky-500/20 to-sky-500/5",
  },
  {
    key: "avgLatencyMs",
    label: "Avg Latency (ms)",
    icon: Clock,
    gradient: "from-emerald-500/20 to-emerald-500/5",
  },
  {
    key: "cacheHitRate",
    label: "Cache Hit Rate",
    icon: Activity,
    gradient: "from-yellow-500/20 to-yellow-500/5",
  },
  {
    key: "precisionAt5",
    label: "Precision@5",
    icon: Gauge,
    gradient: "from-purple-500/20 to-purple-500/5",
  },
  {
    key: "totalCost",
    label: "Total Cost",
    icon: Coins,
    gradient: "from-rose-500/20 to-rose-500/5",
  },
];

const formatValue = (key, value) => {
  if (value == null) return "N/A";
  if (key === "cacheHitRate") return `${Math.round(value * 100)}%`;
  if (key === "precisionAt5") return typeof value === "number" ? value.toFixed(2) : value;
  if (key === "totalCost") return `$${Number(value).toFixed(2)}`;
  return value;
};

export default function StatsCards({ stats, backendStatus }) {
  return (
    <section className="grid gap-4 md:grid-cols-2 lg:grid-cols-5">
      {cards.map((card) => {
        const Icon = card.icon;
        const value = stats ? stats[card.key] : null;
        return (
          <div
            key={card.key}
            className={`rounded-2xl border border-slate-800 bg-gradient-to-br ${card.gradient} p-4`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-wide text-slate-400">
                {card.label}
              </span>
              <Icon className="h-4 w-4 text-slate-300" />
            </div>
            <div className="mt-3 text-2xl font-semibold text-slate-100">
              {formatValue(card.key, value)}
            </div>
            {card.key === "totalQueries" && (
              <div className="mt-1 text-xs text-slate-400">
                Backend: {backendStatus}
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}
