import { useState } from "react";
import { Database, Play, CheckCircle2, AlertCircle } from "lucide-react";
import type { AlertPolicy, EvaluationResult, ExternalDataset, ModelId } from "../types/aegis";
import { api } from "../services/api";
import { AlertLevelBadge } from "../components/StatusBadges";
import { SelectField } from "../components/SelectField";

interface Props {
  datasets: ExternalDataset[];
}

export function ExternalEvaluationPage({ datasets }: Props) {
  const firstAvailable =
    datasets.find((d) => d.id === "insdn" && d.available)?.id ??
    datasets.find((d) => d.available)?.id ??
    datasets[0]?.id ??
    "diagnostic";
  const [datasetId, setDatasetId] = useState(firstAvailable);
  const [model, setModel] = useState<ModelId>("hybrid");
  const [policy, setPolicy] = useState<AlertPolicy>("hybrid_conservative");
  const [limit, setLimit] = useState(5000);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluationResult | null>(null);

  const handleRun = async () => {
    setError(null);
    setBusy(true);
    try {
      const res = await api.evaluateDataset({
        dataset_id: datasetId,
        model,
        policy: model === "hybrid" ? policy : "classifier_only",
        limit,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Evaluation failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-[#E6EDF3]">External Unseen Dataset Evaluation</h2>
          <p className="text-xs text-[#94A3B8] mt-0.5">
            Evaluates held-out datasets without training or tuning. Split isolation is verified against split_counts.csv.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          <div className="md:col-span-5">
            <SelectField
              label="Dataset"
              value={datasetId}
              onChange={setDatasetId}
              options={datasets.map((d) => ({
                value: d.id,
                label: d.name,
                description: d.description,
                badge: d.available ? `${((d.row_count ?? 0) / 1000).toFixed(0)}K rows` : "Not on disk",
                badgeTone: d.available ? "emerald" : "neutral",
                disabled: !d.available,
              }))}
            />
          </div>
          <div className="md:col-span-4">
            <SelectField
              label="Model"
              value={model}
              onChange={(v) => setModel(v as ModelId)}
              options={[
                {
                  value: "hybrid",
                  label: "Hybrid XGBoost + AE",
                  description: "Supervised classifier + Autoencoder novelty head",
                  badge: "Dual-Head",
                  badgeTone: "blue",
                },
                {
                  value: "xgboost",
                  label: "Champion XGBoost",
                  description: "Supervised Behavioral-21 classifier only",
                  badge: "Supervised",
                  badgeTone: "neutral",
                },
              ]}
            />
          </div>
          <div className="md:col-span-3">
            <label className="block text-xs font-medium text-[#94A3B8] mb-1.5">Sample Rows</label>
            <input
              type="number"
              min={10}
              max={25000}
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
            />
          </div>
        </div>

        {model === "hybrid" && (
          <div className="flex items-center gap-3 text-xs">
            <span className="text-[#94A3B8]">Hybrid Policy:</span>
            {(["hybrid_conservative", "hybrid_full"] as AlertPolicy[]).map((p) => (
              <button
                key={p}
                onClick={() => setPolicy(p)}
                className={`px-3 py-1 rounded-md border ${
                  policy === p
                    ? "bg-blue-600/20 border-blue-500/40 text-blue-300"
                    : "bg-[#0B0F14] border-[#232D3B] text-[#94A3B8]"
                }`}
              >
                {p}
              </button>
            ))}
          </div>
        )}

        <div className="flex justify-end pt-2 border-t border-[#232D3B]">
          <button
            onClick={handleRun}
            disabled={busy}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-sm font-medium"
          >
            <Play className="w-4 h-4" />
            {busy ? "Evaluating..." : "Run Evaluation"}
          </button>
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-xs text-red-300">{error}</div>
        )}
      </div>

      {result && (
        <div className="space-y-6">
          <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-blue-400" />
                <h3 className="text-sm font-semibold text-[#E6EDF3]">{result.dataset_name}</h3>
              </div>
              {result.split_isolation.isolated_from_train_val ? (
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-400">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Verified Unseen (0 Train/Val Overlap)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-500/10 border border-amber-500/30 text-xs text-amber-400">
                  <AlertCircle className="w-3.5 h-3.5" />
                  Overlap Detected: {result.split_isolation.overlapping_sources.join(", ")}
                </span>
              )}
            </div>

            {result.metrics.has_ground_truth && (
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-9 gap-3 text-xs">
                {[
                  ["AUROC", result.metrics.auroc !== undefined ? `${(result.metrics.auroc * 100).toFixed(2)}%` : "—"],
                  ["Precision", `${((result.metrics.precision ?? 0) * 100).toFixed(2)}%`],
                  ["Recall", `${((result.metrics.recall ?? 0) * 100).toFixed(2)}%`],
                  ["F1 Score", `${((result.metrics.f1 ?? 0) * 100).toFixed(2)}%`],
                  ["FPR", `${((result.metrics.fpr ?? 0) * 100).toFixed(2)}%`],
                  ["TP", result.metrics.tp ?? 0],
                  ["FP", result.metrics.fp ?? 0],
                  ["TN", result.metrics.tn ?? 0],
                  ["FN", result.metrics.fn ?? 0],
                ].map(([k, v]) => (
                  <div key={String(k)} className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
                    <div className="text-[#94A3B8]">{k}</div>
                    <div className="text-base font-mono font-semibold tabular-nums text-[#E6EDF3] mt-1">{v}</div>
                  </div>
                ))}
              </div>
            )}

            {result.schema_report.missing_optional_columns.length > 0 && (
              <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/25 rounded-lg p-3">
                Missing optional canonical columns (preserved via true-missingness NaN masking):{" "}
                <span className="font-mono">{result.schema_report.missing_optional_columns.join(", ")}</span>
              </div>
            )}
          </div>

          <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
            <h3 className="text-sm font-semibold text-[#E6EDF3] mb-3">
              Flow-Level Evaluation Sample ({result.flows.length} of {result.evaluated_rows} scored)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-[#94A3B8] border-b border-[#232D3B]">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Source → Destination</th>
                    <th className="py-2 pr-3 font-medium">Proto</th>
                    <th className="py-2 pr-3 font-medium">Ground Truth</th>
                    <th className="py-2 pr-3 font-medium">XGB Margin</th>
                    <th className="py-2 pr-3 font-medium">Novelty MSE</th>
                    <th className="py-2 font-medium">Decision</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#232D3B]">
                  {result.flows.slice(0, 50).map((f, idx) => (
                    <tr key={idx} className="hover:bg-[#1B2430]">
                      <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                        {f.src_ip ?? "—"} → {f.dst_ip ?? "—"}:{f.dst_port ?? "*"}
                      </td>
                      <td className="py-2 pr-3 uppercase font-mono text-[#94A3B8]">{f.protocol ?? "—"}</td>
                      <td className="py-2 pr-3 font-mono text-[#94A3B8]">
                        {f.ground_truth === 1 ? "Attack" : f.ground_truth === 0 ? "Benign" : "—"}
                      </td>
                      <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                        {f.attack_score.toFixed(3)}
                      </td>
                      <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                        {f.novelty_score !== null ? f.novelty_score.toFixed(4) : "—"}
                      </td>
                      <td className="py-2">
                        <AlertLevelBadge level={f.alert_level} />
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
