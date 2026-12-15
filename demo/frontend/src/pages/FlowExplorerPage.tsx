import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import type { FlowRecord } from "../types/aegis";
import { AlertLevelBadge, OriginBadge } from "../components/StatusBadges";
import { SelectField } from "../components/SelectField";

interface Props {
  flows: FlowRecord[];
  onSelectFlow: (f: FlowRecord) => void;
}

export function FlowExplorerPage({ flows, onSelectFlow }: Props) {
  const [query, setQuery] = useState("");
  const [originFilter, setOriginFilter] = useState("all");
  const [decisionFilter, setDecisionFilter] = useState("all");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return flows.filter((f) => {
      if (originFilter !== "all" && f.origin !== originFilter) return false;
      if (decisionFilter !== "all" && f.alert_level !== decisionFilter) return false;
      if (!q) return true;
      return (
        (f.src_ip ?? "").toLowerCase().includes(q) ||
        (f.dst_ip ?? "").toLowerCase().includes(q) ||
        String(f.dst_port ?? "").includes(q) ||
        (f.protocol ?? "").toLowerCase().includes(q)
      );
    });
  }, [flows, query, originFilter, decisionFilter]);

  return (
    <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5 space-y-4">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-[#E6EDF3]">Flow Explorer</h2>
          <p className="text-xs text-[#94A3B8]">Click any flow row to open the Dual-Head Detection Inspector.</p>
        </div>

        <div className="flex flex-wrap lg:flex-nowrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Filter IP, port, proto..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded-lg bg-[#0B0F14] border border-[#232D3B] text-xs text-[#E6EDF3] w-44"
            />
          </div>
          <SelectField
            compact
            value={originFilter}
            onChange={setOriginFilter}
            className="w-32"
            options={[
              { value: "all", label: "All Origins" },
              { value: "live", label: "Live", badgeTone: "blue" },
              { value: "simulation_attack", label: "Sim Attack", badgeTone: "red" },
              { value: "simulation_benign", label: "Sim Benign", badgeTone: "emerald" },
            ]}
          />
          <SelectField
            compact
            value={decisionFilter}
            onChange={setDecisionFilter}
            className="w-36"
            options={[
              { value: "all", label: "All Decisions" },
              { value: "none", label: "Benign" },
              { value: "known_threat", label: "Known Threat" },
              { value: "novel_anomaly", label: "Novel Anomaly" },
              { value: "critical_hybrid", label: "Critical Hybrid" },
            ]}
          />
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="py-12 text-center text-xs text-[#94A3B8] border border-dashed border-[#232D3B] rounded-lg">
          No flows match the current filters.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-[#94A3B8] border-b border-[#232D3B]">
              <tr>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Time</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Source → Destination</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Proto</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Pkts</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">XGB</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Novelty</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Decision</th>
                <th className="py-2 pr-2 font-medium whitespace-nowrap">Origin</th>
                <th className="py-2 font-medium whitespace-nowrap">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232D3B]">
              {filtered.slice(0, 200).map((f, i) => (
                <tr
                  key={f.id ?? i}
                  onClick={() => onSelectFlow(f)}
                  className="hover:bg-[#1B2430] cursor-pointer transition-colors"
                >
                  <td className="py-2 pr-2 font-mono tabular-nums text-[#94A3B8] whitespace-nowrap">
                    {f.timestamp ? f.timestamp.slice(11, 19) : "—"}
                  </td>
                  <td className="py-2 pr-2 font-mono tabular-nums text-[#E6EDF3] whitespace-nowrap">
                    {f.src_ip}:{f.src_port ?? "*"} → {f.dst_ip}:{f.dst_port ?? "*"}
                  </td>
                  <td className="py-2 pr-2 uppercase font-mono text-[#94A3B8] whitespace-nowrap">{f.protocol}</td>
                  <td className="py-2 pr-2 font-mono tabular-nums text-[#94A3B8] whitespace-nowrap">
                    {f.fwd_packets ?? 0}/{f.bwd_packets ?? 0}
                  </td>
                  <td className="py-2 pr-2 font-mono tabular-nums text-[#E6EDF3] whitespace-nowrap">{f.attack_score.toFixed(2)}</td>
                  <td className="py-2 pr-2 font-mono tabular-nums text-[#E6EDF3] whitespace-nowrap">
                    {f.novelty_score !== null ? f.novelty_score.toFixed(4) : "—"}
                  </td>
                  <td className="py-2 pr-2 whitespace-nowrap">
                    <AlertLevelBadge level={f.alert_level} />
                  </td>
                  <td className="py-2 pr-2 whitespace-nowrap">
                    <OriginBadge origin={f.origin} />
                  </td>
                  <td className="py-2 font-mono tabular-nums text-[#94A3B8] whitespace-nowrap">
                    {f.latency_ms !== undefined ? `${f.latency_ms.toFixed(1)}ms` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
