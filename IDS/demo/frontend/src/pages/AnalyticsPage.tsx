import { useMemo } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
} from "recharts";
import type { FlowRecord, KpiSummary, SimulationStatus } from "../types/aegis";

interface Props {
  flows: FlowRecord[];
  kpis: KpiSummary | null;
  simStatus: SimulationStatus | null;
}

export function AnalyticsPage({ flows, kpis, simStatus }: Props) {
  const decisionData = [
    { name: "Benign", count: kpis?.benign_predictions ?? 0, color: "#10B981" },
    { name: "Known Threat", count: kpis?.known_threats ?? 0, color: "#EF4444" },
    { name: "Novel Anomaly", count: kpis?.novel_anomalies ?? 0, color: "#F59E0B" },
    { name: "Critical Hybrid", count: kpis?.critical_hybrid ?? 0, color: "#F97316" },
  ];

  const protocolData = useMemo(() => {
    const dist = kpis?.protocol_distribution ?? {};
    return Object.entries(dist).map(([proto, count]) => ({
      protocol: proto.toUpperCase(),
      count,
    }));
  }, [kpis]);

  const timelineData = useMemo(() => {
    const buckets: Record<string, { bucket: string; benign: number; malicious: number }> = {};
    for (const f of flows.slice(0, 200)) {
      const key = f.timestamp ? f.timestamp.slice(11, 19) : "Now";
      if (!buckets[key]) buckets[key] = { bucket: key, benign: 0, malicious: 0 };
      if (f.alert || f.alert_level !== "none") {
        buckets[key].malicious += 1;
      } else {
        buckets[key].benign += 1;
      }
    }
    return Object.values(buckets).slice(-20);
  }, [flows]);

  const simMetrics = simStatus?.metrics;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#E6EDF3] mb-4">Detection Tier Distribution</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={decisionData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#232D3B" />
                <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                <YAxis stroke="#94A3B8" fontSize={11} allowDecimals={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#11161D", border: "1px solid #232D3B", fontSize: 12 }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {decisionData.map((d, idx) => (
                    <Cell key={idx} fill={d.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#E6EDF3] mb-4">Protocol Distribution</h3>
          {protocolData.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-xs text-[#94A3B8]">
              No protocol telemetry recorded yet.
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={protocolData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#232D3B" />
                  <XAxis dataKey="protocol" stroke="#94A3B8" fontSize={11} />
                  <YAxis stroke="#94A3B8" fontSize={11} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#11161D", border: "1px solid #232D3B", fontSize: 12 }}
                  />
                  <Bar dataKey="count" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-[#E6EDF3] mb-4">Traffic & Alert Trend</h3>
        {timelineData.length === 0 ? (
          <div className="h-56 flex items-center justify-center text-xs text-[#94A3B8]">
            Capture or simulate traffic to populate the time-series trend.
          </div>
        ) : (
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={timelineData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#232D3B" />
                <XAxis dataKey="bucket" stroke="#94A3B8" fontSize={11} />
                <YAxis stroke="#94A3B8" fontSize={11} allowDecimals={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#11161D", border: "1px solid #232D3B", fontSize: 12 }}
                />
                <Bar dataKey="benign" stackId="a" fill="#10B981" name="Benign" />
                <Bar dataKey="malicious" stackId="a" fill="#EF4444" name="Threat / Anomaly" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {simMetrics && simMetrics.flows_extracted > 0 && (
        <div className="bg-[#151C24] border border-[#232D3B] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#E6EDF3] mb-3">Latest Simulation Ground-Truth Summary</h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">TP: {simMetrics.tp}</div>
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">TN: {simMetrics.tn}</div>
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">FP: {simMetrics.fp}</div>
            <div className="p-3 rounded-lg bg-[#0B0F14] border border-[#232D3B]">FN: {simMetrics.fn}</div>
          </div>
        </div>
      )}
    </div>
  );
}
