import { useState } from "react";
import { Play, Square, FileCode, Terminal } from "lucide-react";
import type { FlowRecord, MonitoringStatus, SimulationScenario, SimulationStatus } from "../types/aegis";
import { api } from "../services/api";
import { SelectField } from "../components/SelectField";

interface Props {
  scenarios: SimulationScenario[];
  simStatus: SimulationStatus | null;
  monitoring: MonitoringStatus | null;
  onRefreshStatus: () => void;
}

export function TrafficSimulationPage({ scenarios, simStatus, monitoring, onRefreshStatus }: Props) {
  const [category, setCategory] = useState<"attack" | "benign">("attack");
  const filtered = scenarios.filter((s) => s.category === category);
  const [scenarioId, setScenarioId] = useState<string>("port_scan");
  const [packetCount, setPacketCount] = useState<number>(40);
  const [ratePps, setRatePps] = useState<number>(25);
  const [targetIp, setTargetIp] = useState<string>("127.0.0.1");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Offline PCAP replay state
  const [pcapPath, setPcapPath] = useState("");
  const [pcapResult, setPcapResult] = useState<{
    source: string;
    total_latency_ms: number;
    flows: FlowRecord[];
  } | null>(null);
  const [pcapBusy, setPcapBusy] = useState(false);

  const activeScenario = scenarios.find((s) => s.id === scenarioId) ?? filtered[0];

  const handleCategoryChange = (next: "attack" | "benign") => {
    setCategory(next);
    const first = scenarios.find((s) => s.category === next);
    if (first) {
      setScenarioId(first.id);
      setPacketCount(first.default_packets);
      setRatePps(first.default_rate_pps);
    }
  };

  const handleStart = async () => {
    setError(null);
    setBusy(true);
    try {
      await api.startSimulation({
        scenario_id: scenarioId,
        target_ip: targetIp,
        packet_count: packetCount,
        rate_pps: ratePps,
      });
      onRefreshStatus();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start simulation");
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await api.stopSimulation();
      onRefreshStatus();
    } finally {
      setBusy(false);
    }
  };

  const handlePcapEval = async () => {
    if (!pcapPath.trim()) return;
    setError(null);
    setPcapBusy(true);
    try {
      const res = await api.evaluatePcap(pcapPath.trim());
      setPcapResult({ source: res.source, total_latency_ms: res.total_latency_ms, flows: res.flows });
    } catch (e) {
      setError(e instanceof Error ? e.message : "PCAP evaluation failed");
    } finally {
      setPcapBusy(false);
    }
  };

  const metrics = simStatus?.metrics;
  const captureActive = monitoring?.status === "running" || monitoring?.status === "paused";
  const blockedByWifi = captureActive && !!monitoring?.interface && !monitoring.interface.is_loopback;

  return (
    <div className="space-y-6">
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#E6EDF3]">Controlled Traffic Simulation</h2>
            <p className="text-xs text-[#94A3B8] mt-0.5">
              Loopback-only simulation: generates traffic to 127.0.0.1 and does not generate Wi-Fi traffic. Stop Wi-Fi capture before running.
            </p>
          </div>
          <div className="inline-flex rounded-lg bg-[#0B0F14] p-1 border border-[#232D3B] shrink-0">
            <button
              onClick={() => handleCategoryChange("attack")}
              className={`px-3 py-1.5 rounded-md text-xs font-medium whitespace-nowrap transition-colors ${
                category === "attack" ? "bg-red-500/20 text-red-300" : "text-[#94A3B8] hover:text-[#E6EDF3]"
              }`}
            >
              Attack Scenarios
            </button>
            <button
              onClick={() => handleCategoryChange("benign")}
              className={`px-3 py-1.5 rounded-md text-xs font-medium whitespace-nowrap transition-colors ${
                category === "benign" ? "bg-emerald-500/20 text-emerald-300" : "text-[#94A3B8] hover:text-[#E6EDF3]"
              }`}
            >
              Benign Scenarios
            </button>
          </div>
        </div>

        {blockedByWifi && (
          <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/30 text-xs text-amber-300">
            Traffic Simulation is disabled while {monitoring?.interface?.name ?? "Wi-Fi"} capture is active. Stop capture in Live Monitoring, then run the simulation.
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          <div className="md:col-span-5">
            <SelectField
              label="Scenario"
              value={scenarioId}
              onChange={(nextId) => {
                setScenarioId(nextId);
                const found = scenarios.find((s) => s.id === nextId);
                if (found) {
                  setPacketCount(found.default_packets);
                  setRatePps(found.default_rate_pps);
                }
              }}
              options={filtered.map((s) => ({
                value: s.id,
                label: s.name,
                description: s.description,
                badge: `${s.default_packets} ops`,
                badgeTone: s.category === "attack" ? "red" : "emerald",
              }))}
            />
          </div>
          <div className="md:col-span-3">
            <label className="block text-xs text-[#94A3B8] mb-1.5 whitespace-nowrap">Target (Loopback)</label>
            <input
              type="text"
              value={targetIp}
              onChange={(e) => setTargetIp(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
            />
          </div>
          <div className="md:col-span-4 grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-[#94A3B8] mb-1.5">Count</label>
              <input
                type="number"
                min={1}
                max={500}
                value={packetCount}
                onChange={(e) => setPacketCount(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
              />
            </div>
            <div>
              <label className="block text-xs text-[#94A3B8] mb-1.5">Rate /s</label>
              <input
                type="number"
                min={1}
                max={100}
                value={ratePps}
                onChange={(e) => setRatePps(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
              />
            </div>
          </div>
        </div>

        <div className="flex items-center justify-between pt-2 border-t border-[#232D3B]">
          <div className="text-xs text-[#94A3B8]">
            {activeScenario && (
              <span>
                Ground Truth:{" "}
                <strong className="text-[#E6EDF3]">
                  {activeScenario.ground_truth === 1 ? "Attack (1)" : "Benign (0)"}
                </strong>{" "}
                — kept outside model inputs
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            {!simStatus?.running ? (
              <button
                onClick={handleStart}
                disabled={busy || blockedByWifi}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-sm font-medium"
              >
                <Play className="w-4 h-4" />
                Run Simulation
              </button>
            ) : (
              <button
                onClick={handleStop}
                disabled={busy}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white text-sm font-medium"
              >
                <Square className="w-4 h-4" />
                Stop Simulation
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-xs text-red-300">{error}</div>
        )}
      </div>

      {/* Simulation Ground-Truth Results & Execution Logs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#E6EDF3]">Ground-Truth Comparison</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
            {[
              ["Generated Ops", simStatus?.run?.packets_generated ?? 0],
              ["Flows Extracted", metrics?.flows_extracted ?? 0],
              ["Correct Attacks (TP)", metrics?.tp ?? 0],
              ["Missed Attacks (FN)", metrics?.fn ?? 0],
              ["False Positives (FP)", metrics?.fp ?? 0],
              ["Correct Benign (TN)", metrics?.tn ?? 0],
            ].map(([k, v]) => (
              <div key={String(k)} className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
                <div className="text-[#94A3B8]">{k}</div>
                <div className="text-lg font-mono font-semibold tabular-nums text-[#E6EDF3] mt-1">{v}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-3">
          <h3 className="text-sm font-semibold text-[#E6EDF3] flex items-center gap-2">
            <Terminal className="w-4 h-4 text-[#94A3B8]" />
            Execution Log
          </h3>
          <div className="h-44 overflow-y-auto rounded-lg bg-[#0B0F14] border border-[#232D3B] p-3 font-mono text-xs text-[#94A3B8] space-y-1">
            {(simStatus?.logs ?? []).length === 0 ? (
              <div>No simulation logs yet.</div>
            ) : (
              simStatus?.logs.map((line, i) => <div key={i}>{line}</div>)
            )}
          </div>
        </div>
      </div>

      {/* Offline PCAP Replay */}
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-[#E6EDF3] flex items-center gap-2">
              <FileCode className="w-4 h-4 text-blue-400" />
              Offline PCAP Replay Evaluation
            </h3>
            <p className="text-xs text-[#94A3B8] mt-0.5">
              Score an existing .pcap file through canonical flow extraction (labeled as offline_pcap_replay, not live monitoring).
            </p>
          </div>
        </div>
        <div className="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            placeholder="C:\path\to\capture.pcap"
            value={pcapPath}
            onChange={(e) => setPcapPath(e.target.value)}
            className="flex-1 px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
          />
          <button
            onClick={handlePcapEval}
            disabled={pcapBusy || !pcapPath.trim()}
            className="px-4 py-2 rounded-lg bg-[#1E293B] hover:bg-[#2A374B] disabled:opacity-50 text-sm font-medium text-[#E6EDF3] border border-[#232D3B]"
          >
            {pcapBusy ? "Evaluating..." : "Evaluate PCAP"}
          </button>
        </div>
        {pcapResult && (
          <div className="text-xs text-[#94A3B8] pt-2 border-t border-[#232D3B]">
            Evaluated <strong className="text-[#E6EDF3]">{pcapResult.flows.length}</strong> flows from{" "}
            <span className="font-mono">{pcapResult.source}</span> in{" "}
            <span className="font-mono">{pcapResult.total_latency_ms.toFixed(2)} ms</span>.
          </div>
        )}
      </div>
    </div>
  );
}
