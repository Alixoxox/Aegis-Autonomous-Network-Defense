import { X, ShieldAlert, Cpu, Activity } from "lucide-react";
import type { FlowRecord } from "../types/aegis";
import { AlertLevelBadge, OriginBadge } from "./StatusBadges";

interface Props {
  flow: FlowRecord | null;
  xgbThreshold: number;
  noveltyThreshold: number | null;
  onClose: () => void;
}

export function FlowInspectorDrawer({ flow, xgbThreshold, noveltyThreshold, onClose }: Props) {
  if (!flow) return null;

  const xgbPct = Math.max(0, Math.min(100, ((flow.attack_score + 6) / 14) * 100));
  const xgbThrPct = Math.max(0, Math.min(100, ((xgbThreshold + 6) / 14) * 100));
  const novScore = flow.novelty_score;
  const novThr = noveltyThreshold ?? 0.108;
  const novPct = novScore !== null ? Math.max(0, Math.min(100, (novScore / (novThr * 3)) * 100)) : 0;
  const novThrPct = Math.max(0, Math.min(100, (novThr / (novThr * 3)) * 100));
  const guardrailOverride = flow.predicted_label === 1 && flow.attack_score < xgbThreshold;

  const features: Array<[string, string]> = [
    ["Timestamp", flow.timestamp ?? "—"],
    ["Source", `${flow.src_ip ?? "—"}:${flow.src_port ?? "—"}`],
    ["Destination", `${flow.dst_ip ?? "—"}:${flow.dst_port ?? "—"}`],
    ["Protocol", (flow.protocol ?? "—").toUpperCase()],
    ["Duration", flow.duration !== null ? `${flow.duration.toFixed(4)} s` : "Missing (NaN)"],
    ["Fwd / Bwd Packets", `${flow.fwd_packets ?? 0} / ${flow.bwd_packets ?? 0}`],
    ["Fwd / Bwd Bytes", `${flow.fwd_bytes ?? "—"} / ${flow.bwd_bytes ?? "—"}`],
    ["Packets / sec", flow.flow_packets_per_sec !== null ? flow.flow_packets_per_sec.toFixed(2) : "Missing (NaN)"],
    ["Bytes / sec", flow.flow_bytes_per_sec !== null ? flow.flow_bytes_per_sec.toFixed(2) : "Missing (NaN)"],
    ["TCP Flags (S/A/R/F)", `${flow.syn_flag ?? "—"} / ${flow.ack_flag ?? "—"} / ${flow.rst_flag ?? "—"} / ${flow.fin_flag ?? "—"}`],
    ["Inference Latency", flow.latency_ms !== undefined ? `${flow.latency_ms.toFixed(3)} ms` : "—"],
    ["Model & Policy", `${flow.model ?? "—"} (${flow.policy ?? "—"})`],
  ];

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/50" onClick={onClose}>
      <aside
        className="w-full max-w-lg bg-[#11161D] border-l border-[#232D3B] h-full overflow-y-auto p-6 flex flex-col gap-6"
        onClick={(e) => e.stopPropagation()}
        aria-label="Dual-Head Detection Inspector"
      >
        <div className="flex items-start justify-between gap-4 border-b border-[#232D3B] pb-4">
          <div>
            <h2 className="text-lg font-semibold text-[#E6EDF3]">Dual-Head Detection Inspector</h2>
            <p className="text-xs font-mono text-[#94A3B8] mt-1 tabular-nums">
              {flow.src_ip}:{flow.src_port ?? "*"} → {flow.dst_ip}:{flow.dst_port ?? "*"}
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-md text-[#94A3B8] hover:text-[#E6EDF3] hover:bg-[#1E293B] transition-colors"
            aria-label="Close inspector"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <AlertLevelBadge level={flow.alert_level} />
          <OriginBadge origin={flow.origin} />
          {flow.ground_truth !== undefined && flow.ground_truth !== null && (
            <span className="px-2 py-0.5 rounded text-xs font-mono border border-[#232D3B] bg-[#151C24] text-[#94A3B8]">
              Ground Truth: {flow.ground_truth === 1 ? "Attack (1)" : "Benign (0)"}
            </span>
          )}
        </div>

        {/* Independent Detection Heads */}
        <div className="grid grid-cols-1 gap-4">
          <div className="p-4 rounded-lg bg-[#151C24] border border-[#232D3B]">
            <div className="flex items-center justify-between mb-2">
              <span className="flex items-center gap-2 text-xs font-medium text-[#E6EDF3]">
                <ShieldAlert className="w-4 h-4 text-blue-400" />
                Supervised Head — Champion XGBoost
              </span>
              <span className="text-xs font-mono tabular-nums text-[#E6EDF3]">
                {flow.attack_score.toFixed(4)}
              </span>
            </div>
            <div className="relative h-2.5 bg-[#0B0F14] rounded overflow-hidden border border-[#232D3B]">
              <div
                className={`h-full transition-all duration-150 ${
                  flow.predicted_label === 1 ? "bg-red-500" : "bg-emerald-500"
                }`}
                style={{ width: `${xgbPct}%` }}
              />
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-white/80"
                style={{ left: `${xgbThrPct}%` }}
                title={`Threshold: ${xgbThreshold.toFixed(4)}`}
              />
            </div>
            <div className="flex justify-between text-[11px] font-mono text-[#94A3B8] mt-1.5 tabular-nums">
              <span>
                Decision:{" "}
                {flow.predicted_label === 1
                  ? guardrailOverride
                    ? "Known Threat (guardrail override)"
                    : "Known Threat"
                  : "Benign"}
              </span>
              <span>Cutoff: {xgbThreshold.toFixed(4)}</span>
            </div>
            {guardrailOverride && (
              <p className="text-[11px] text-amber-400 mt-1.5">
                Score is below cutoff; the short one-sided TCP behavioral guardrail flagged this flow.
              </p>
            )}
          </div>

          <div className="p-4 rounded-lg bg-[#151C24] border border-[#232D3B]">
            <div className="flex items-center justify-between mb-2">
              <span className="flex items-center gap-2 text-xs font-medium text-[#E6EDF3]">
                <Cpu className="w-4 h-4 text-amber-400" />
                Unsupervised Head — Autoencoder Novelty
              </span>
              <span className="text-xs font-mono tabular-nums text-[#E6EDF3]">
                {novScore !== null ? novScore.toFixed(5) : "Disabled (XGBoost-only)"}
              </span>
            </div>
            {novScore !== null ? (
              <>
                <div className="relative h-2.5 bg-[#0B0F14] rounded overflow-hidden border border-[#232D3B]">
                  <div
                    className={`h-full transition-all duration-150 ${
                      flow.is_unknown ? "bg-amber-500" : "bg-blue-500"
                    }`}
                    style={{ width: `${novPct}%` }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-white/80"
                    style={{ left: `${novThrPct}%` }}
                    title={`Novelty Threshold: ${novThr.toFixed(4)}`}
                  />
                </div>
                <div className="flex justify-between text-[11px] font-mono text-[#94A3B8] mt-1.5 tabular-nums">
                  <span>Decision: {flow.is_unknown ? "Novel Anomaly" : "In-Distribution"}</span>
                  <span>Cutoff: {novThr.toFixed(4)}</span>
                </div>
              </>
            ) : (
              <p className="text-xs text-[#94A3B8]">
                Switch model to Hybrid XGBoost + Autoencoder to enable reconstruction error scoring.
              </p>
            )}
          </div>
        </div>

        {/* Canonical Flow Features */}
        <div>
          <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#94A3B8] mb-3">
            <Activity className="w-3.5 h-3.5" />
            Extracted Behavioral Flow Features
          </h3>
          <dl className="divide-y divide-[#232D3B] border border-[#232D3B] rounded-lg bg-[#151C24]">
            {features.map(([k, v]) => (
              <div key={k} className="flex items-center justify-between px-3.5 py-2 text-xs gap-4">
                <dt className="text-[#94A3B8]">{k}</dt>
                <dd className="font-mono text-[#E6EDF3] tabular-nums text-right truncate">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </aside>
    </div>
  );
}
