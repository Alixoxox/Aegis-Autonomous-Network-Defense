import type { AlertLevel } from "../types/aegis";

export function AlertLevelBadge({ level }: { level: AlertLevel }) {
  const styles: Record<AlertLevel, { label: string; cls: string }> = {
    none: {
      label: "Benign",
      cls: "bg-emerald-500/10 text-emerald-400 border-emerald-500/25",
    },
    known_threat: {
      label: "Known Threat",
      cls: "bg-red-500/15 text-red-400 border-red-500/30",
    },
    novel_anomaly: {
      label: "Novel Anomaly",
      cls: "bg-amber-500/15 text-amber-400 border-amber-500/30",
    },
    critical_hybrid: {
      label: "Critical Hybrid",
      cls: "bg-orange-500/20 text-orange-300 border-orange-500/40",
    },
  };
  const cfg = styles[level] ?? styles.none;
  return (
    <span className={`inline-flex items-center whitespace-nowrap px-2 py-0.5 rounded text-xs font-medium border ${cfg.cls}`}>
      {cfg.label}
    </span>
  );
}

export function OriginBadge({ origin }: { origin: string }) {
  const map: Record<string, { label: string; cls: string }> = {
    live: { label: "Live", cls: "bg-blue-500/10 text-blue-300 border-blue-500/25" },
    simulation_attack: { label: "Sim Attack", cls: "bg-red-500/10 text-red-300 border-red-500/25" },
    simulation_benign: { label: "Sim Benign", cls: "bg-emerald-500/10 text-emerald-300 border-emerald-500/25" },
    offline_pcap_replay: { label: "PCAP Replay", cls: "bg-slate-500/15 text-slate-300 border-slate-500/25" },
    offline_replay: { label: "Replay", cls: "bg-slate-500/15 text-slate-300 border-slate-500/25" },
  };
  const cfg = map[origin] ?? { label: origin, cls: "bg-slate-500/15 text-slate-300 border-slate-500/25" };
  return (
    <span className={`inline-flex items-center whitespace-nowrap px-2 py-0.5 rounded text-xs font-medium border ${cfg.cls}`}>
      {cfg.label}
    </span>
  );
}
