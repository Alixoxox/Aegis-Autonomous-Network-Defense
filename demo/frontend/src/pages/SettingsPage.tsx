import { useState } from "react";
import { Trash2 } from "lucide-react";
import type { AgentStatus, AlertPolicy, ModelId, ModelStatus, NetworkInterface } from "../types/aegis";
import { api } from "../services/api";
import { SelectField } from "../components/SelectField";
import { interfaceSelectOptions } from "../utils/options";

interface Props {
  model: ModelStatus | null;
  agent: AgentStatus | null;
  interfaces: NetworkInterface[];
  selectedInterfaceId: string;
  onSelectInterface: (id: string) => void;
  onModelUpdated: (m: ModelStatus) => void;
  onRefreshStatus: () => void;
}

export function SettingsPage({
  model,
  agent,
  interfaces,
  selectedInterfaceId,
  onSelectInterface,
  onModelUpdated,
  onRefreshStatus,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [maxFlows, setMaxFlows] = useState(2000);
  const [maxDetections, setMaxDetections] = useState(1000);
  const [message, setMessage] = useState<string | null>(null);

  const handleModelChange = async (nextModel: ModelId, nextPolicy?: AlertPolicy) => {
    setBusy(true);
    setMessage(null);
    try {
      const updated = await api.selectModel(nextModel, nextPolicy);
      onModelUpdated(updated);
      setMessage(`Active detector set to ${updated.active_model} (${updated.active_policy}).`);
    } catch (e) {
      setMessage(e instanceof Error ? e.message : "Failed to switch model");
    } finally {
      setBusy(false);
    }
  };

  const handleStartupToggle = async (enabled: boolean) => {
    setBusy(true);
    try {
      await api.setStartupEnabled(enabled);
      onRefreshStatus();
      setMessage(`Windows startup auto-launch ${enabled ? "enabled" : "disabled"}.`);
    } finally {
      setBusy(false);
    }
  };

  const handleRetentionSave = async () => {
    setBusy(true);
    try {
      const res = await api.setRetention(maxFlows, maxDetections);
      setMessage(`Retention updated: ${res.max_flows} flows, ${res.max_detections} detections.`);
    } finally {
      setBusy(false);
    }
  };

  const handleClear = async () => {
    setBusy(true);
    try {
      await api.clearHistory();
      onRefreshStatus();
      setMessage("Cleared retained flow and detection history.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6 max-w-4xl">
      {/* Model Configuration */}
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
        <h2 className="text-base font-semibold text-[#E6EDF3]">Detection Model & Policy</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <button
            disabled={busy}
            onClick={() => handleModelChange("hybrid", "hybrid_conservative")}
            className={`p-4 rounded-lg border text-left transition-colors ${
              model?.active_model === "hybrid"
                ? "bg-blue-600/15 border-blue-500/50 text-[#E6EDF3]"
                : "bg-[#0B0F14] border-[#232D3B] text-[#94A3B8] hover:text-[#E6EDF3]"
            }`}
          >
            <div className="text-sm font-semibold">Hybrid XGBoost + Autoencoder</div>
            <div className="text-xs mt-1 text-[#94A3B8]">
              Activates both supervised known-threat margin and unsupervised novelty MSE head.
            </div>
          </button>
          <button
            disabled={busy}
            onClick={() => handleModelChange("xgboost", "classifier_only")}
            className={`p-4 rounded-lg border text-left transition-colors ${
              model?.active_model === "xgboost"
                ? "bg-blue-600/15 border-blue-500/50 text-[#E6EDF3]"
                : "bg-[#0B0F14] border-[#232D3B] text-[#94A3B8] hover:text-[#E6EDF3]"
            }`}
          >
            <div className="text-sm font-semibold">Champion XGBoost Only</div>
            <div className="text-xs mt-1 text-[#94A3B8]">
              Supervised Behavioral-21 XGBoost classifier with behavioral guardrails.
            </div>
          </button>
        </div>

        {model?.active_model === "hybrid" && (
          <div className="flex items-center gap-2 pt-2">
            <span className="text-xs text-[#94A3B8]">Hybrid Alert Policy:</span>
            {(["hybrid_conservative", "hybrid_full"] as AlertPolicy[]).map((p) => (
              <button
                key={p}
                disabled={busy}
                onClick={() => handleModelChange("hybrid", p)}
                className={`px-3 py-1.5 rounded-md text-xs border ${
                  model.active_policy === p
                    ? "bg-blue-600/20 border-blue-500/40 text-blue-300"
                    : "bg-[#0B0F14] border-[#232D3B] text-[#94A3B8]"
                }`}
              >
                {p}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Default Interface & Windows Agent */}
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
        <h2 className="text-base font-semibold text-[#E6EDF3]">Windows Background Agent & Interface</h2>
        <SelectField
          label="Preferred Capture Interface"
          value={selectedInterfaceId}
          onChange={onSelectInterface}
          placeholder="Select capture interface"
          options={interfaceSelectOptions(interfaces)}
        />

        <div className="flex items-center justify-between pt-2 border-t border-[#232D3B]">
          <div>
            <div className="text-sm font-medium text-[#E6EDF3]">Start Monitoring Agent on Windows Login</div>
            <div className="text-xs text-[#94A3B8]">
              Runs independently of the browser via HKCU Run registry key (or Windows Service when installed).
            </div>
          </div>
          <button
            disabled={busy}
            onClick={() => handleStartupToggle(!(agent?.startup_with_windows ?? false))}
            className={`px-4 py-1.5 rounded-lg text-xs font-medium border ${
              agent?.startup_with_windows
                ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                : "bg-[#0B0F14] border-[#232D3B] text-[#94A3B8]"
            }`}
          >
            {agent?.startup_with_windows ? "Enabled" : "Disabled"}
          </button>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs pt-2">
          <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
            <div className="text-[#94A3B8]">Service State</div>
            <div className="font-mono text-[#E6EDF3] mt-1">{agent?.windows_service.state ?? "—"}</div>
          </div>
          <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
            <div className="text-[#94A3B8]">Agent PID</div>
            <div className="font-mono tabular-nums text-[#E6EDF3] mt-1">{agent?.process.pid ?? "—"}</div>
          </div>
          <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
            <div className="text-[#94A3B8]">Memory (RSS)</div>
            <div className="font-mono tabular-nums text-[#E6EDF3] mt-1">
              {agent ? `${agent.process.memory_mb.toFixed(1)} MB` : "—"}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">
            <div className="text-[#94A3B8]">Threads</div>
            <div className="font-mono tabular-nums text-[#E6EDF3] mt-1">{agent?.process.threads ?? "—"}</div>
          </div>
        </div>
      </div>

      {/* Retention */}
      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
        <h2 className="text-base font-semibold text-[#E6EDF3]">Bounded Buffer Retention</h2>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-end">
          <div>
            <label className="block text-xs text-[#94A3B8] mb-1.5">Max Retained Flows</label>
            <input
              type="number"
              min={100}
              max={10000}
              value={maxFlows}
              onChange={(e) => setMaxFlows(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
            />
          </div>
          <div>
            <label className="block text-xs text-[#94A3B8] mb-1.5">Max Retained Detections</label>
            <input
              type="number"
              min={50}
              max={5000}
              value={maxDetections}
              onChange={(e) => setMaxDetections(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-sm font-mono text-[#E6EDF3]"
            />
          </div>
          <div className="flex gap-2">
            <button
              disabled={busy}
              onClick={handleRetentionSave}
              className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium"
            >
              Apply
            </button>
            <button
              disabled={busy}
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-red-600/20 hover:bg-red-600/30 border border-red-500/30 text-red-300 text-xs font-medium"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear History
            </button>
          </div>
        </div>
      </div>

      {message && (
        <div className="p-3 rounded-lg bg-blue-500/10 border border-blue-500/30 text-xs text-blue-300">{message}</div>
      )}
    </div>
  );
}
