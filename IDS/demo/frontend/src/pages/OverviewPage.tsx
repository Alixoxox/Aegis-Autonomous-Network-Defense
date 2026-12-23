import { Activity, Cpu, Network, Play, ShieldAlert, Square, Pause, AlertTriangle } from "lucide-react";
import type { FlowRecord, ModelStatus, MonitoringStatus, AgentStatus } from "../types/aegis";
import { AlertLevelBadge, OriginBadge } from "../components/StatusBadges";

interface Props {
  monitoring: MonitoringStatus | null;
  model: ModelStatus | null;
  agent: AgentStatus | null;
  flows: FlowRecord[];
  hostNote: string;
  actionBusy: boolean;
  onStart: () => void;
  onStop: () => void;
  onPause: () => void;
  onResume: () => void;
  onSelectFlow: (f: FlowRecord) => void;
  onNavigate: (tab: string) => void;
}

export function OverviewPage({
  monitoring,
  model,
  agent,
  flows,
  hostNote,
  actionBusy,
  onStart,
  onStop,
  onPause,
  onResume,
  onSelectFlow,
  onNavigate,
}: Props) {
  const status = monitoring?.status ?? "stopped";
  const stats = monitoring?.stats;
  const kpis = monitoring?.kpis;
  const recentAlerts = flows.filter((f) => f.alert || f.alert_level !== "none").slice(0, 8);

  const metrics = [
    { label: "Packets Captured", value: stats?.packets_captured.toLocaleString() ?? "0" },
    { label: "Active Flows", value: stats?.active_flows.toLocaleString() ?? "0" },
    { label: "Flows Processed", value: kpis?.total_flows_processed.toLocaleString() ?? "0" },
    { label: "Benign Flows", value: kpis?.benign_predictions.toLocaleString() ?? "0", tone: "text-emerald-400" },
    { label: "Known Threats", value: kpis?.known_threats.toLocaleString() ?? "0", tone: "text-red-400" },
    { label: "Novel Anomalies", value: kpis?.novel_anomalies.toLocaleString() ?? "0", tone: "text-amber-400" },
    { label: "Avg Inference Latency", value: `${(kpis?.avg_inference_latency_ms ?? 0).toFixed(2)} ms` },
    { label: "Agent Memory", value: agent ? `${agent.process.memory_mb.toFixed(0)} MB` : "—" },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                status === "running"
                  ? "bg-emerald-400"
                  : status === "paused"
                  ? "bg-amber-400"
                  : status === "error"
                  ? "bg-red-500"
                  : "bg-slate-500"
              }`}
            />
            <h2 className="text-base font-semibold text-[#E6EDF3]">
              Monitoring {status === "running" ? "Active" : status === "paused" ? "Paused" : status === "error" ? "Error" : "Standby"}
            </h2>
            {monitoring?.interface && (
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-[#0B0F14] border border-[#232D3B] text-[#94A3B8]">
                {monitoring.interface.name} ({monitoring.interface.ip ?? "no IP"})
              </span>
            )}
          </div>
          <p className="text-xs text-[#94A3B8] max-w-3xl">{hostNote}</p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {status === "stopped" || status === "error" ? (
            <button
              onClick={onStart}
              disabled={actionBusy}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-sm font-medium transition-colors"
            >
              <Play className="w-4 h-4" />
              Start Live Monitoring
            </button>
          ) : (
            <>
              {status === "running" ? (
                <button
                  onClick={onPause}
                  disabled={actionBusy}
                  className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#1E293B] hover:bg-[#2A374B] text-[#E6EDF3] text-sm font-medium border border-[#232D3B] transition-colors"
                >
                  <Pause className="w-4 h-4" />
                  Pause
                </button>
              ) : (
                <button
                  onClick={onResume}
                  disabled={actionBusy}
                  className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors"
                >
                  <Play className="w-4 h-4" />
                  Resume
                </button>
              )}
              <button
                onClick={onStop}
                disabled={actionBusy}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-red-600/90 hover:bg-red-500 text-white text-sm font-medium transition-colors"
              >
                <Square className="w-4 h-4" />
                Stop
              </button>
            </>
          )}
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {metrics.map((m) => (
          <div key={m.label} className="bg-[#151C24] border border-[#232D3B] rounded-xl p-4 flex flex-col justify-between">
            <div className="text-xs text-[#94A3B8]">{m.label}</div>
            <div className={`text-2xl font-semibold font-mono tabular-nums whitespace-nowrap mt-1 ${m.tone ?? "text-[#E6EDF3]"}`}>
              {m.value}
            </div>
          </div>
        ))}
      </div>

      {/* Model & Agent Summary + Recent Detections */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#E6EDF3] flex items-center gap-2">
            <Cpu className="w-4 h-4 text-blue-400" />
            Detection Engine & Agent
          </h3>
          <dl className="space-y-2.5 text-xs">
            <div className="flex justify-between">
              <dt className="text-[#94A3B8]">Active Model</dt>
              <dd className="font-mono text-[#E6EDF3]">
                {model?.active_model === "hybrid" ? "Hybrid XGBoost + AE" : "Champion XGBoost"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#94A3B8]">Alert Policy</dt>
              <dd className="font-mono text-[#E6EDF3]">{model?.active_policy ?? "—"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#94A3B8]">XGBoost Cutoff</dt>
              <dd className="font-mono tabular-nums text-[#E6EDF3]">{model?.threshold.toFixed(4) ?? "—"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#94A3B8]">Novelty Cutoff</dt>
              <dd className="font-mono tabular-nums text-[#E6EDF3]">
                {model?.novelty_threshold !== null && model?.novelty_threshold !== undefined
                  ? model.novelty_threshold.toFixed(4)
                  : "Disabled"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#94A3B8]">Agent PID / CPU</dt>
              <dd className="font-mono tabular-nums text-[#E6EDF3]">
                {agent ? `${agent.process.pid} (${agent.process.cpu_percent}%)` : "—"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#94A3B8]">Browser-Independent</dt>
              <dd className="font-mono text-emerald-400">{agent?.independent_of_browser ? "Yes" : "—"}</dd>
            </div>
          </dl>
          <div className="pt-2 flex gap-2">
            <button
              onClick={() => onNavigate("live")}
              className="flex-1 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#0B0F14] hover:bg-[#1E293B] border border-[#232D3B] text-[#E6EDF3] transition-colors"
            >
              Live Capture
            </button>
            <button
              onClick={() => onNavigate("simulation")}
              className="flex-1 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#0B0F14] hover:bg-[#1E293B] border border-[#232D3B] text-[#E6EDF3] transition-colors"
            >
              Run Simulation
            </button>
          </div>
        </div>

        <div className="lg:col-span-2 bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-[#E6EDF3] flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-red-400" />
              Recent Threat & Anomaly Detections
            </h3>
            <button
              onClick={() => onNavigate("flows")}
              className="text-xs text-blue-400 hover:text-blue-300 transition-colors"
            >
              View All Flows →
            </button>
          </div>

          {recentAlerts.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#94A3B8] border border-dashed border-[#232D3B] rounded-lg">
              <Network className="w-6 h-6 mx-auto mb-2 text-[#64748B]" />
              No alerts recorded yet. Start Live Monitoring or launch a Traffic Simulation to inspect detections.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-[#94A3B8] border-b border-[#232D3B]">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Endpoint</th>
                    <th className="py-2 pr-3 font-medium">Proto</th>
                    <th className="py-2 pr-3 font-medium">XGB Margin</th>
                    <th className="py-2 pr-3 font-medium">Novelty MSE</th>
                    <th className="py-2 pr-3 font-medium">Decision</th>
                    <th className="py-2 font-medium">Origin</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#232D3B]">
                  {recentAlerts.map((f, i) => (
                    <tr
                      key={f.id ?? i}
                      onClick={() => onSelectFlow(f)}
                      className="hover:bg-[#1B2430] cursor-pointer transition-colors"
                    >
                      <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                        {f.src_ip}:{f.src_port ?? "*"} → {f.dst_ip}:{f.dst_port ?? "*"}
                      </td>
                      <td className="py-2 pr-3 uppercase font-mono text-[#94A3B8]">{f.protocol}</td>
                      <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                        {f.attack_score.toFixed(3)}
                      </td>
                      <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                        {f.novelty_score !== null ? f.novelty_score.toFixed(4) : "—"}
                      </td>
                      <td className="py-2 pr-3">
                        <AlertLevelBadge level={f.alert_level} />
                      </td>
                      <td className="py-2">
                        <OriginBadge origin={f.origin} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {monitoring?.last_error && (
        <div className="flex items-center gap-3 p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-xs text-red-300">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{monitoring.last_error}</span>
        </div>
      )}
    </div>
  );
}
