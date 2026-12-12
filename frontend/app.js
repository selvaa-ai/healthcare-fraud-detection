const { useState, useEffect, useCallback } = React;

// --- Small formatting helpers ---
const fmtPct = (v) => `${(v * 100).toFixed(1)}%`;
const fmtMoney = (v) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(v);
const fmtNum = (v) => new Intl.NumberFormat("en-US").format(v);

function RiskBadge({ isHighRisk, size = "sm" }) {
  const base =
    size === "lg"
      ? "px-3.5 py-1.5 text-sm font-semibold rounded-full inline-flex items-center gap-1.5"
      : "px-2.5 py-0.5 text-xs font-semibold rounded-full inline-flex items-center gap-1";

  if (isHighRisk) {
    return (
      <span className={`${base} bg-rose-500/15 text-rose-300 border border-rose-500/30`}>
        <span className="w-1.5 h-1.5 rounded-full bg-rose-400"></span>
        HIGH RISK
      </span>
    );
  }
  return (
    <span className={`${base} bg-emerald-500/15 text-emerald-300 border border-emerald-500/30`}>
      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
      LOW RISK
    </span>
  );
}

function KpiCard({ title, value, subtitle, accent = "indigo" }) {
  const accents = {
    indigo: "from-indigo-500/20 to-indigo-500/5 border-indigo-500/30 text-indigo-300",
    rose: "from-rose-500/20 to-rose-500/5 border-rose-500/30 text-rose-300",
    emerald: "from-emerald-500/20 to-emerald-500/5 border-emerald-500/30 text-emerald-300",
    amber: "from-amber-500/20 to-amber-500/5 border-amber-500/30 text-amber-300",
  };
  return (
    <div className={`rounded-2xl border bg-gradient-to-br p-5 ${accents[accent]}`}>
      <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
      <p className="mt-2 text-3xl font-bold text-white">{value}</p>
      {subtitle && <p className="mt-1 text-xs text-slate-400">{subtitle}</p>}
    </div>
  );
}

// --- Diverging Horizontal SHAP Chart ---
function ShapChart({ drivers }) {
  if (!drivers || drivers.length === 0) return null;
  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.shap_value)), 0.01);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500"></span>
          Decreases Fraud Risk (Negative SHAP)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-rose-500"></span>
          Increases Fraud Risk (Positive SHAP)
        </span>
      </div>

      <div className="space-y-2.5">
        {drivers.map((d) => {
          const widthPct = Math.min(100, (Math.abs(d.shap_value) / maxAbs) * 100);
          const isPos = d.shap_value >= 0;
          return (
            <div key={d.feature} className="bg-slate-900/70 border border-slate-800 rounded-xl p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-1.5">
                <div>
                  <span className="font-semibold text-slate-200">{d.label}</span>
                  <span className="ml-2 text-slate-500 font-mono">({d.feature})</span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-slate-400">
                    Value: <strong className="text-slate-200">{d.value}</strong>{" "}
                    <span className="text-slate-500">(med: {d.median})</span>
                  </span>
                  <span
                    className={`font-mono font-semibold ${
                      isPos ? "text-rose-400" : "text-emerald-400"
                    }`}
                  >
                    {d.shap_value >= 0 ? "+" : ""}
                    {d.shap_value.toFixed(3)}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1 items-center h-2.5 bg-slate-950 rounded-full overflow-hidden px-0.5">
                <div className="flex justify-end h-full">
                  {!isPos && (
                    <div
                      className="h-full bg-emerald-500 rounded-l-full transition-all duration-300"
                      style={{ width: `${widthPct}%` }}
                    />
                  )}
                </div>
                <div className="flex justify-start h-full">
                  {isPos && (
                    <div
                      className="h-full bg-rose-500 rounded-r-full transition-all duration-300"
                      style={{ width: `${widthPct}%` }}
                    />
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// --- RAG + Optional LLM Investigation Copilot ---
function RagCopilot({ providerId, manualInputs }) {
  const [data, setData] = useState(null);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState("");

  const runInvestigate = useCallback(
    async (customQuestion = null) => {
      if (customQuestion) {
        setAsking(true);
        setMessages((prev) => [...prev, { role: "user", text: customQuestion }]);
      } else {
        setLoading(true);
      }
      setError("");
      try {
        const res = await fetch("/api/investigate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider_id: providerId || null,
            manual_inputs: providerId ? null : manualInputs,
            question: customQuestion,
          }),
        });
        const json = await res.json();
        if (!res.ok) throw new Error(json.detail || "Investigation failed");
        setData(json);
        if (customQuestion) {
          setMessages((prev) => [
            ...prev,
            { role: "assistant", text: json.answer || json.brief, mode: json.mode },
          ]);
        }
      } catch (err) {
        setError(err.message);
        if (customQuestion) {
          setMessages((prev) => [
            ...prev,
            { role: "assistant", text: `Error: ${err.message}`, mode: "error" },
          ]);
        }
      } finally {
        setLoading(false);
        setAsking(false);
      }
    },
    [providerId, manualInputs]
  );

  useEffect(() => {
    setMessages([]);
    runInvestigate(null);
  }, [providerId]);

  const askQuestion = (qText) => {
    const clean = qText.trim();
    if (!clean || asking) return;
    setQuestion("");
    runInvestigate(clean);
  };

  const handleAsk = (e) => {
    e.preventDefault();
    askQuestion(question);
  };

  const quickQuestions = [
    "Why was this provider flagged?",
    "What documents should we audit first?",
    "Explain the F2 threshold",
  ];

  return (
    <div className="rounded-2xl border border-indigo-500/30 bg-slate-900/70 p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-white flex items-center gap-2">
            AI Investigation Copilot (RAG Policy Grounded)
          </h3>
          <p className="text-xs text-slate-400">
            Matches top SHAP triggers against Medicare fraud audit policies
          </p>
        </div>
        {data && (
          <span className="px-2.5 py-1 rounded-full text-xs font-mono bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
            Mode: {data.mode}
          </span>
        )}
      </div>

      {loading && <p className="text-sm text-indigo-300 animate-pulse">Generating audit brief...</p>}
      {error && <p className="text-sm text-rose-400">{error}</p>}

      {data && !loading && (
        <>
          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-4 text-sm text-slate-200 whitespace-pre-line leading-relaxed">
            {data.brief}
          </div>

          <div className="space-y-2">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Retrieved Medicare Audit Guidelines
            </p>
            <div className="grid gap-2.5 md:grid-cols-3">
              {data.matched_policies.map((p) => (
                <div
                  key={p.title}
                  className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-xs font-semibold text-indigo-300">{p.title}</p>
                    <span className="text-[10px] font-mono text-slate-400 shrink-0">
                      sim {p.relevance}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 line-clamp-4">{p.body}</p>
                </div>
              ))}
            </div>
          </div>
        </>
      )}

      {/* Q&A Chat History right above the input box */}
      <div className="border-t border-slate-800 pt-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Ask Copilot Q&A
          </p>
          <div className="flex flex-wrap gap-1.5">
            {quickQuestions.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => askQuestion(q)}
                className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] text-indigo-300 transition"
              >
                {q}
              </button>
            ))}
          </div>
        </div>

        {messages.length > 0 && (
          <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
            {messages.map((m, i) => (
              <div
                key={i}
                className={`rounded-xl p-3 text-sm whitespace-pre-line leading-relaxed ${
                  m.role === "user"
                    ? "bg-indigo-600/20 border border-indigo-500/30 text-indigo-100 ml-8"
                    : "bg-slate-950 border border-slate-700 text-slate-200 mr-8"
                }`}
              >
                <span className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                  {m.role === "user" ? "You" : `Copilot Answer (${m.mode})`}
                </span>
                {m.text}
              </div>
            ))}
          </div>
        )}

        {asking && (
          <p className="text-xs text-indigo-300 animate-pulse">Searching policies & drafting answer...</p>
        )}

        <form onSubmit={handleAsk} className="flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask copilot: e.g., What documents should we audit first?"
            className="flex-1 bg-slate-950 border border-slate-700 rounded-xl px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-indigo-500"
          />
          <button
            type="submit"
            disabled={asking || loading}
            className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-semibold text-white transition"
          >
            {asking ? "Asking..." : "Ask RAG"}
          </button>
        </form>
      </div>
    </div>
  );
}

// --- Tab 1: Executive Overview ---
function OverviewTab({ overview, onSelectTab }) {
  if (!overview) {
    return <div className="text-slate-400 py-12 text-center">Loading dashboard analytics...</div>;
  }

  const maxHist = Math.max(...overview.risk_histogram.map((h) => h.count), 1);
  const maxGlobal = Math.max(...overview.global_shap.map((g) => g.importance), 0.01);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          title="Total Providers Analyzed"
          value={fmtNum(overview.total_providers)}
          subtitle={`${overview.feature_count} engineered behavioral features`}
          accent="indigo"
        />
        <KpiCard
          title="Flagged High Risk"
          value={fmtNum(overview.high_risk_count)}
          subtitle={`${overview.high_risk_pct}% flagged at F2 threshold`}
          accent="rose"
        />
        <KpiCard
          title="F2 Decision Threshold"
          value={fmtPct(overview.threshold)}
          subtitle="Recall weighted 2x to cut false negatives"
          accent="amber"
        />
        <KpiCard
          title="Actual Dataset Fraud"
          value={fmtNum(overview.actual_fraud_count)}
          subtitle={`${overview.actual_fraud_pct}% class prevalence (imbalanced)`}
          accent="emerald"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Risk Score Distribution */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">
                Provider Risk Score Distribution
              </h2>
              <p className="text-xs text-slate-400">
                Buckets above F2 threshold ({fmtPct(overview.threshold)}) are highlighted in red
              </p>
            </div>
            <button
              onClick={() => onSelectTab("providers")}
              className="text-xs text-indigo-400 hover:text-indigo-300 font-medium"
            >
              View Queue →
            </button>
          </div>

          <div className="h-56 flex items-end gap-2 pt-6">
            {overview.risk_histogram.map((b) => {
              const hPct = Math.max(4, (b.count / maxHist) * 100);
              return (
                <div key={b.range} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end">
                  <span className="text-[10px] text-slate-400 font-mono">{b.count}</span>
                  <div
                    className={`w-full rounded-t-lg transition-all ${
                      b.flagged ? "bg-rose-500/80 hover:bg-rose-400" : "bg-indigo-500/70 hover:bg-indigo-400"
                    }`}
                    style={{ height: `${hPct}%` }}
                    title={`${b.range}: ${b.count} providers`}
                  />
                  <span className="text-[10px] text-slate-500 -rotate-45 origin-top-left translate-y-2 whitespace-nowrap">
                    {b.range}
                  </span>
                </div>
              );
            })}
          </div>
          <div className="h-4" />
        </div>

        {/* Top Global SHAP Importance */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-white">
              Top 10 Global Fraud Drivers (Mean |SHAP|)
            </h2>
            <p className="text-xs text-slate-400">
              Features with highest overall impact across all 5,410 providers
            </p>
          </div>
          <div className="space-y-2.5">
            {overview.global_shap.map((g) => (
              <div key={g.feature} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-200 font-medium">{g.label}</span>
                  <span className="text-indigo-300 font-mono">{g.importance.toFixed(3)}</span>
                </div>
                <div className="h-2 bg-slate-950 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-indigo-500 to-cyan-400 rounded-full"
                    style={{ width: `${(g.importance / maxGlobal) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Fraud vs Normal Behavior Comparison */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-white">
            Fraud vs Normal Providers — Average Behavioral Signals
          </h2>
          <p className="text-xs text-slate-400">
            Clear quantitative gap between honest providers and flagged fraud providers
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {overview.behavior_comparison.map((c) => {
            const ratio = c.normal_avg > 0 ? (c.fraud_avg / c.normal_avg).toFixed(1) : "—";
            return (
              <div key={c.feature} className="rounded-xl bg-slate-950 border border-slate-800 p-4 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-300">{c.label}</span>
                  <span className="text-xs px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-300 font-mono">
                    {ratio}x higher
                  </span>
                </div>
                <div className="flex items-baseline justify-between text-sm">
                  <div>
                    <p className="text-[11px] text-slate-500">Fraud Avg</p>
                    <p className="font-bold text-rose-400">{fmtNum(c.fraud_avg)}</p>
                  </div>
                  <div className="text-right">
                    <p className="text-[11px] text-slate-500">Normal Avg</p>
                    <p className="font-bold text-emerald-400">{fmtNum(c.normal_avg)}</p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

// --- Tab 2: Providers Queue + Inspector ---
function ProvidersTab({ selectedId, onSelectProvider }) {
  const [search, setSearch] = useState("");
  const [filterMode, setFilterMode] = useState("all");
  const [sortBy, setSortBy] = useState("risk_score");
  const [page, setPage] = useState(1);
  const [listData, setListData] = useState(null);
  const [detail, setDetail] = useState(null);
  const [showAllFeatures, setShowAllFeatures] = useState(false);

  const loadProviders = useCallback(async () => {
    const params = new URLSearchParams({
      search,
      filter_mode: filterMode,
      sort_by: sortBy,
      sort_dir: "desc",
      page: String(page),
      page_size: "12",
    });
    const res = await fetch(`/api/providers?${params}`);
    const json = await res.json();
    setListData(json);
  }, [search, filterMode, sortBy, page]);

  useEffect(() => {
    loadProviders();
  }, [loadProviders]);

  useEffect(() => {
    if (!selectedId) return;
    fetch(`/api/providers/${encodeURIComponent(selectedId)}`)
      .then((r) => r.json())
      .then((d) => setDetail(d));
  }, [selectedId]);

  return (
    <div className="space-y-6">
      {/* Search & Filters */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 flex flex-wrap items-center gap-3">
        <input
          type="text"
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            setPage(1);
          }}
          placeholder="Search Provider ID (e.g., PRV51003)..."
          className="flex-1 min-w-[200px] bg-slate-950 border border-slate-700 rounded-xl px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-indigo-500"
        />
        <select
          value={filterMode}
          onChange={(e) => {
            setFilterMode(e.target.value);
            setPage(1);
          }}
          className="bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-200"
        >
          <option value="all">All Providers</option>
          <option value="high_risk">High Risk Flagged</option>
          <option value="low_risk">Low Risk</option>
          <option value="actual_fraud">Actual Fraud Labels</option>
        </select>
        <select
          value={sortBy}
          onChange={(e) => setSortBy(e.target.value)}
          className="bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-sm text-slate-200"
        >
          <option value="risk_score">Sort: Risk Score</option>
          <option value="TotalClaims">Sort: Total Claims</option>
          <option value="TotalReimbursed">Sort: Total Reimbursed</option>
          <option value="AvgReimbursed">Sort: Avg Reimbursed</option>
          <option value="InpatientRatio">Sort: Inpatient Ratio</option>
        </select>
      </div>

      {/* Table */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-950/80 text-xs uppercase text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-4 py-3">Provider</th>
                <th className="px-4 py-3">Fraud Prob</th>
                <th className="px-4 py-3">Verdict</th>
                <th className="px-4 py-3">Actual</th>
                <th className="px-4 py-3 text-right">Claims</th>
                <th className="px-4 py-3 text-right">Avg Bill</th>
                <th className="px-4 py-3 text-right">Inpatient %</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {listData?.items.map((p) => (
                <tr
                  key={p.provider_id}
                  onClick={() => onSelectProvider(p.provider_id)}
                  className={`cursor-pointer transition ${
                    selectedId === p.provider_id
                      ? "bg-indigo-500/15"
                      : "hover:bg-slate-800/40"
                  }`}
                >
                  <td className="px-4 py-3 font-mono font-semibold text-white">{p.provider_id}</td>
                  <td className="px-4 py-3 font-mono font-semibold text-slate-200">
                    {fmtPct(p.risk_score)}
                  </td>
                  <td className="px-4 py-3">
                    <RiskBadge isHighRisk={p.is_high_risk} />
                  </td>
                  <td className="px-4 py-3 text-xs">
                    {p.actual_fraud === 1 ? (
                      <span className="text-rose-300 font-semibold">Fraud</span>
                    ) : (
                      <span className="text-slate-400">Normal</span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-right font-mono">{fmtNum(p.total_claims)}</td>
                  <td className="px-4 py-3 text-right font-mono">{fmtMoney(p.avg_reimbursed)}</td>
                  <td className="px-4 py-3 text-right font-mono">
                    {(p.inpatient_ratio * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-right">
                    <button className="text-xs font-semibold text-indigo-400 hover:text-indigo-300">
                      Inspect →
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {listData && (
          <div className="px-4 py-3 bg-slate-950/60 border-t border-slate-800 flex items-center justify-between text-xs text-slate-400">
            <span>
              Showing page {listData.page} of {listData.total_pages} ({fmtNum(listData.total)} providers)
            </span>
            <div className="flex gap-2">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-white"
              >
                Prev
              </button>
              <button
                disabled={page >= listData.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-white"
              >
                Next
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Selected Provider Inspector + SHAP + RAG */}
      {detail && (
        <div className="space-y-6 pt-2">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-slate-400">
                  Provider Investigation Report
                </p>
                <h2 className="text-2xl font-bold text-white font-mono mt-0.5">
                  {detail.provider_id}
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <div className="text-right">
                  <p className="text-xs text-slate-400">Fraud Probability</p>
                  <p className="text-2xl font-bold text-white">
                    {fmtPct(detail.fraud_probability)}
                  </p>
                </div>
                <RiskBadge isHighRisk={detail.is_high_risk} size="lg" />
                <div className="px-3 py-1.5 rounded-xl bg-slate-950 border border-slate-800 text-xs">
                  Dataset Label:{" "}
                  <strong className={detail.actual_fraud ? "text-rose-400" : "text-emerald-400"}>
                    {detail.actual_fraud ? "Fraud" : "Not Fraud"}
                  </strong>
                </div>
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-white mb-3">
                Why did XGBoost predict this? (Top 10 TreeSHAP Drivers)
              </h3>
              <ShapChart drivers={detail.shap_drivers} />
            </div>

            <div>
              <button
                onClick={() => setShowAllFeatures((s) => !s)}
                className="text-xs font-semibold text-indigo-400 hover:text-indigo-300"
              >
                {showAllFeatures ? "Hide" : "Show"} all 28 engineered features vs dataset medians
              </button>
              {showAllFeatures && (
                <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                  {detail.all_features.map((f) => (
                    <div
                      key={f.feature}
                      className="bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 flex justify-between text-xs"
                    >
                      <span className="text-slate-400 truncate pr-2">{f.label}</span>
                      <span className="font-mono text-white">
                        {f.value} <span className="text-slate-500">({f.median})</span>
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          <RagCopilot providerId={detail.provider_id} />
        </div>
      )}
    </div>
  );
}

// --- Tab 3: What-If Simulator ---
function SimulatorTab() {
  const [inputs, setInputs] = useState({
    TotalClaims: 180,
    UniqueBene: 70,
    UniquePhysicians: 12,
    AvgReimbursed: 2400,
    MaxReimbursed: 25000,
    AvgClaimDays: 4.5,
    InpatientRatio: 0.35,
    AvgDiagCodes: 4.8,
    DeceasedRatio: 0.01,
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const runSimulation = useCallback(async (payload) => {
    setLoading(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      setResult(json);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => runSimulation(inputs), 200);
    return () => clearTimeout(timer);
  }, [inputs, runSimulation]);

  const updateField = (key, value) => {
    setInputs((prev) => ({ ...prev, [key]: Number(value) }));
  };

  const sliders = [
    { key: "TotalClaims", label: "Total Claims Filed", min: 1, max: 2000, step: 10 },
    { key: "UniqueBene", label: "Unique Patients", min: 1, max: 1000, step: 5 },
    { key: "UniquePhysicians", label: "Unique Physicians", min: 1, max: 200, step: 1 },
    { key: "AvgReimbursed", label: "Avg Reimbursed ($)", min: 50, max: 15000, step: 50 },
    { key: "MaxReimbursed", label: "Max Single Claim ($)", min: 100, max: 80000, step: 500 },
    { key: "AvgClaimDays", label: "Avg Stay / Claim Days", min: 0, max: 30, step: 0.5 },
    { key: "InpatientRatio", label: "Inpatient Admission Ratio", min: 0, max: 1, step: 0.02 },
    { key: "AvgDiagCodes", label: "Avg Diagnosis Codes", min: 1, max: 10, step: 0.2 },
  ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Controls */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">What-If Billing Simulator</h2>
              <p className="text-xs text-slate-400">
                Adjust billing behavior to see live fraud risk & SHAP shifts
              </p>
            </div>
            <button
              onClick={() =>
                setInputs({
                  TotalClaims: 650,
                  UniqueBene: 140,
                  UniquePhysicians: 8,
                  AvgReimbursed: 5200,
                  MaxReimbursed: 57000,
                  AvgClaimDays: 6.5,
                  InpatientRatio: 0.58,
                  AvgDiagCodes: 6.2,
                  DeceasedRatio: 0.02,
                })
              }
              className="px-2.5 py-1 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/30 text-xs font-medium hover:bg-rose-500/25"
            >
              Load High-Risk Preset
            </button>
          </div>

          <div className="space-y-3.5">
            {sliders.map((s) => (
              <div key={s.key} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300 font-medium">{s.label}</span>
                  <span className="font-mono text-indigo-300 font-semibold">{inputs[s.key]}</span>
                </div>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={inputs[s.key]}
                  onChange={(e) => updateField(s.key, e.target.value)}
                  className="w-full accent-indigo-500 cursor-pointer"
                />
              </div>
            ))}
          </div>
        </div>

        {/* Live Result & SHAP */}
        <div className="lg:col-span-7 space-y-6">
          {result && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
                <div>
                  <p className="text-xs uppercase tracking-wider text-slate-400">
                    Simulated Fraud Score {loading ? "(Updating...)" : ""}
                  </p>
                  <p className="text-4xl font-extrabold text-white mt-1">
                    {fmtPct(result.fraud_probability)}
                  </p>
                  <p className="text-xs text-slate-400 mt-1">
                    Decision Threshold: {fmtPct(result.threshold)} | Claims/Patient:{" "}
                    <span className="font-mono text-slate-200">
                      {result.inputs_used.ClaimsPerBene}
                    </span>
                  </p>
                </div>
                <RiskBadge isHighRisk={result.is_high_risk} size="lg" />
              </div>

              <div>
                <h3 className="text-sm font-semibold text-white mb-3">
                  Live SHAP Feature Contributions
                </h3>
                <ShapChart drivers={result.shap_drivers.slice(0, 8)} />
              </div>
            </div>
          )}
        </div>
      </div>

      <RagCopilot manualInputs={inputs} />
    </div>
  );
}

// --- Tab 4: Batch CSV Upload ---
function BatchUploadTab() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/upload-predict", {
        method: "POST",
        body: formData,
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Upload failed");
      setResult(json);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const exportCsv = () => {
    if (!result) return;
    const headers = [
      "provider_id",
      "fraud_probability",
      "risk_level",
      "top_driver",
      "total_claims",
      "avg_reimbursed",
      "inpatient_ratio",
    ];
    const rows = result.results.map((r) => headers.map((h) => r[h]).join(","));
    const csv = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "fraud_predictions_report.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white">
              Batch CSV Fraud Detection
            </h2>
            <p className="text-xs text-slate-400">
              Upload a provider-features CSV file to score all providers using the trained XGBoost model
            </p>
          </div>
          <a
            href="/api/sample-csv"
            className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-indigo-300 transition"
          >
            Download Sample CSV (25 Providers)
          </a>
        </div>

        <form onSubmit={handleUpload} className="flex flex-wrap items-center gap-3">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
            className="flex-1 min-w-[240px] text-sm text-slate-300 file:mr-4 file:py-2 file:px-4 file:rounded-xl file:border-0 file:text-xs file:font-semibold file:bg-indigo-600 file:text-white hover:file:bg-indigo-500 cursor-pointer bg-slate-950 border border-slate-800 rounded-xl p-1.5"
          />
          <button
            type="submit"
            disabled={!file || loading}
            className="px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-sm font-semibold text-white transition"
          >
            {loading ? "Scoring CSV..." : "Run Fraud Scan"}
          </button>
        </form>

        {error && (
          <div className="rounded-xl bg-rose-500/15 border border-rose-500/30 p-3 text-sm text-rose-300">
            {error}
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <KpiCard
              title="Uploaded Rows Scored"
              value={fmtNum(result.total_rows)}
              subtitle={`${result.matched_features_count} matched features, ${result.missing_features_filled} median-filled`}
              accent="indigo"
            />
            <KpiCard
              title="Flagged High Risk"
              value={fmtNum(result.high_risk_count)}
              subtitle={`Above ${fmtPct(result.threshold)} F2 threshold`}
              accent="rose"
            />
            <KpiCard
              title="Cleared Low Risk"
              value={fmtNum(result.low_risk_count)}
              subtitle="Standard monitoring"
              accent="emerald"
            />
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Scored Providers (Sorted by Risk)</h3>
              <button
                onClick={exportCsv}
                className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
              >
                Export Results CSV
              </button>
            </div>
            <div className="overflow-x-auto max-h-[440px]">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-950 text-xs uppercase text-slate-400 sticky top-0">
                  <tr>
                    <th className="px-4 py-3">Provider ID</th>
                    <th className="px-4 py-3">Fraud Prob</th>
                    <th className="px-4 py-3">Verdict</th>
                    <th className="px-4 py-3">Top SHAP Driver</th>
                    <th className="px-4 py-3 text-right">Claims</th>
                    <th className="px-4 py-3 text-right">Avg Bill</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {result.results.map((r) => (
                    <tr key={r.provider_id} className="hover:bg-slate-800/40">
                      <td className="px-4 py-2.5 font-mono font-semibold text-white">
                        {r.provider_id}
                      </td>
                      <td className="px-4 py-2.5 font-mono">{fmtPct(r.fraud_probability)}</td>
                      <td className="px-4 py-2.5">
                        <RiskBadge isHighRisk={r.is_high_risk} />
                      </td>
                      <td className="px-4 py-2.5 text-xs text-slate-300">{r.top_driver}</td>
                      <td className="px-4 py-2.5 text-right font-mono">{r.total_claims}</td>
                      <td className="px-4 py-2.5 text-right font-mono">
                        {fmtMoney(r.avg_reimbursed)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// --- Main App ---
function App() {
  const [tab, setTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [selectedProvider, setSelectedProvider] = useState("PRV51003");

  useEffect(() => {
    fetch("/api/overview")
      .then((r) => r.json())
      .then((d) => setOverview(d));
  }, []);

  const tabs = [
    { id: "overview", label: "Dashboard Overview" },
    { id: "providers", label: "Provider Inspector & RAG" },
    { id: "simulator", label: "What-If Simulator" },
    { id: "upload", label: "Batch CSV Upload" },
  ];

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center font-extrabold text-white shadow-lg shadow-indigo-500/20">
              CG
            </div>
            <div>
              <h1 className="text-lg font-bold text-white leading-tight">
                ClaimGuard AI — Healthcare Fraud Platform
              </h1>
  
            </div>
          </div>

          <nav className="flex flex-wrap gap-1.5 bg-slate-900 p-1 rounded-xl border border-slate-800">
            {tabs.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition ${
                  tab === t.id
                    ? "bg-indigo-600 text-white shadow"
                    : "text-slate-400 hover:text-white hover:bg-slate-800"
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {tab === "overview" && <OverviewTab overview={overview} onSelectTab={setTab} />}
        {tab === "providers" && (
          <ProvidersTab
            selectedId={selectedProvider}
            onSelectProvider={(id) => setSelectedProvider(id)}
          />
        )}
        {tab === "simulator" && <SimulatorTab />}
        {tab === "upload" && <BatchUploadTab />}
      </main>

      <footer className="border-t border-slate-900 py-4 text-center text-xs text-slate-500">
        Decision-support platform for Medicare fraud triage. Flagged providers require human investigator audit.
      </footer>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
