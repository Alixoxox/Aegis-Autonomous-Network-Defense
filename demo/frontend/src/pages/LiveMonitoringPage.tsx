import { Play, Pause, Square, Radio, Wifi, RefreshCw } from "lucide-react";
import type { FlowRecord, MonitoringStatus, NetworkInterface } from "../types/aegis";
import { AlertLevelBadge, OriginBadge } from "../components/StatusBadges";
import { SelectField } from "../components/SelectField";
import { interfaceSelectOptions } from "../utils/options";

interface Props {
  monitoring: MonitoringStatus | null;
  interfaces: NetworkInterface[];
  selectedInterfaceId: string;
  onSelectInterface: (id: string) => void;
  onRefreshInterfaces: () => void;
  onStart: () => void;
  onStop: () => void;
  onPause: () => void;
  onResume: () => void;
  actionBusy: boolean;
  flows: FlowRecord[];
  onSelectFlow: (f: FlowRecord) => void;
}

export function LiveMonitoringPage({
  monitoring,
  interfaces,
  selectedInterfaceId,
  onSelectInterface,
  onRefreshInterfaces,
  onStart,
  onStop,
  onPause,
  onResume,
  actionBusy,
  flows,
  onSelectFlow,
}: Props) {
  const status = monitoring?.status ?? "stopped";
  const stats = monitoring?.stats;
  const workers = monitoring?.workers_alive;
  const liveFlows = flows.filter((f) => f.origin === "live").slice(0, 40);
  const selectedInterface = interfaces.find((iface) => iface.id === selectedInterfaceId);

  return (
    <div className="space-y-6">
      {/* Controls & Adapter Selection */}
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#E6EDF3]">Passive Live Network Capture</h2>
            <p className="text-xs text-[#94A3B8] mt-0.5">
              Captures packets via Npcap + Scapy AsyncSniffer, extracts bidirectional flows, and scores asynchronously.
            </p>
          </div>
          <div className="flex items-center gap-2">
            {status === "stopped" || status === "error" ? (
              <button
                onClick={onStart}
                disabled={actionBusy}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-sm font-medium transition-colors"
              >
                <Play className="w-4 h-4" />
                Start Capture
              </button>
            ) : (
              <>
                {status === "running" ? (
                  <button
                    onClick={onPause}
                    disabled={actionBusy}
                    className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#1E293B] hover:bg-[#2A374B] text-[#E6EDF3] text-sm font-medium border border-[#232D3B]"
                  >
                    <Pause className="w-4 h-4" />
                    Pause
                  </button>
                ) : (
                  <button
                    onClick={onResume}
                    disabled={actionBusy}
                    className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium"
                  >
                    <Play className="w-4 h-4" />
                    Resume
                  </button>
                )}
                <button
                  onClick={onStop}
                  disabled={actionBusy}
                  className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-red-600/90 hover:bg-red-500 text-white text-sm font-medium"
                >
                  <Square className="w-4 h-4" />
                  Stop
                </button>
              </>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-2 border-t border-[#232D3B]">
          <div>
            <div className="flex items-center justify-between mb-2">
              <label htmlFor="iface-select" className="text-xs font-medium text-[#94A3B8]">
                Network Interface
              </label>
              <button
                onClick={onRefreshInterfaces}
                className="inline-flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300"
              >
                <RefreshCw className="w-3 h-3" />
                Refresh
              </button>
            </div>
            <SelectField
              id="iface-select"
              value={selectedInterfaceId}
              disabled={status === "running" || status === "paused"}
              onChange={onSelectInterface}
              placeholder="Select network interface"
              options={interfaceSelectOptions(interfaces)}
            />
            {selectedInterface && (
              <p className="text-[11px] text-[#94A3B8] mt-1">
                {selectedInterface.is_loopback
                  ? "Captures localhost traffic only (127.0.0.1 / ::1)."
                  : "Captures traffic passing through this adapter. Localhost traffic does not appear here."}
              </p>
            )}
            {status !== "stopped" && (
              <p className="text-[11px] text-[#94A3B8] mt-1">Stop capture to switch network adapters.</p>
            )}
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
              <div className="text-[#94A3B8]">Sniffer</div>
              <div className={`font-mono mt-1 ${workers?.sniffer ? "text-emerald-400" : "text-[#64748B]"}`}>
                {workers?.sniffer ? "Running" : "Idle"}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
              <div className="text-[#94A3B8]">Flow Worker</div>
              <div className={`font-mono mt-1 ${workers?.flow_worker ? "text-emerald-400" : "text-[#64748B]"}`}>
                {workers?.flow_worker ? "Alive" : "Idle"}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
              <div className="text-[#94A3B8]">Infer Worker</div>
              <div className={`font-mono mt-1 ${workers?.inference_worker ? "text-emerald-400" : "text-[#64748B]"}`}>
                {workers?.inference_worker ? "Alive" : "Idle"}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Packet & Queue Telemetry */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {[
          ["Total Packets", stats?.packets_captured ?? 0],
          ["TCP", stats?.tcp_packets ?? 0],
          ["UDP", stats?.udp_packets ?? 0],
          ["ICMP", stats?.icmp_packets ?? 0],
          ["Queue Depth", (stats?.packet_queue_depth ?? 0) + (stats?.flow_queue_depth ?? 0)],
          ["Dropped / Errors", `${stats?.packets_dropped ?? 0} / ${stats?.capture_errors ?? 0}`],
        ].map(([label, val]) => (
          <div key={String(label)} className="bg-[#151C24] border border-[#232D3B] rounded-xl p-3.5">
            <div className="text-[11px] text-[#94A3B8]">{label}</div>
            <div className="text-lg font-mono font-semibold tabular-nums text-[#E6EDF3] mt-1">{val}</div>
          </div>
        ))}
      </div>

      {/* Live Stream Table */}
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-[#E6EDF3] flex items-center gap-2">
            <Radio className={`w-4 h-4 ${status === "running" ? "text-emerald-400" : "text-[#64748B]"}`} />
            Live Passive Flow Stream
          </h3>
          <span className="text-xs font-mono text-[#94A3B8] tabular-nums">
            Showing {liveFlows.length} most recent live flows
          </span>
        </div>

        {liveFlows.length === 0 ? (
          <div className="py-10 text-center text-xs text-[#94A3B8] border border-dashed border-[#232D3B] rounded-lg">
            <Wifi className="w-6 h-6 mx-auto mb-2 text-[#64748B]" />
            Waiting for finalized bidirectional flows from {monitoring?.interface?.name ?? "selected adapter"}.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-[#94A3B8] border-b border-[#232D3B]">
                <tr>
                  <th className="py-2 pr-3 font-medium">Source → Destination</th>
                  <th className="py-2 pr-3 font-medium">Proto</th>
                  <th className="py-2 pr-3 font-medium">Pkts (F/B)</th>
                  <th className="py-2 pr-3 font-medium">XGB Score</th>
                  <th className="py-2 pr-3 font-medium">Novelty MSE</th>
                  <th className="py-2 pr-3 font-medium">Decision</th>
                  <th className="py-2 font-medium">Origin</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#232D3B]">
                {liveFlows.map((f, i) => (
                  <tr
                    key={f.id ?? i}
                    onClick={() => onSelectFlow(f)}
                    className="hover:bg-[#1B2430] cursor-pointer transition-colors"
                  >
                    <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">
                      {f.src_ip}:{f.src_port ?? "*"} → {f.dst_ip}:{f.dst_port ?? "*"}
                    </td>
                    <td className="py-2 pr-3 uppercase font-mono text-[#94A3B8]">{f.protocol}</td>
                    <td className="py-2 pr-3 font-mono tabular-nums text-[#94A3B8]">
                      {f.fwd_packets ?? 0} / {f.bwd_packets ?? 0}
                    </td>
                    <td className="py-2 pr-3 font-mono tabular-nums text-[#E6EDF3]">{f.attack_score.toFixed(3)}</td>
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
  );
}
