import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Database,
  LayoutDashboard,
  Radio,
  Settings,
  Shield,
  Zap,
  WifiOff,
  Loader2,
} from "lucide-react";
import { api } from "./services/api";
import { useAegisSocket } from "./hooks/useAegisSocket";
import type {
  AgentStatus,
  ExternalDataset,
  FlowRecord,
  ModelStatus,
  MonitoringStatus,
  NetworkInterface,
  SimulationScenario,
  SimulationStatus,
} from "./types/aegis";
import { FlowInspectorDrawer } from "./components/FlowInspectorDrawer";
import { OverviewPage } from "./pages/OverviewPage";
import { LiveMonitoringPage } from "./pages/LiveMonitoringPage";
import { TrafficSimulationPage } from "./pages/TrafficSimulationPage";
import { FlowExplorerPage } from "./pages/FlowExplorerPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { ExternalEvaluationPage } from "./pages/ExternalEvaluationPage";
import { SettingsPage } from "./pages/SettingsPage";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "live", label: "Live Monitoring", icon: Radio },
  { id: "simulation", label: "Traffic Simulation", icon: Zap },
  { id: "flows", label: "Flow Explorer", icon: Activity },
  { id: "analytics", label: "Detection Analytics", icon: BarChart3 },
  { id: "evaluation", label: "External Evaluation", icon: Database },
  { id: "settings", label: "Settings", icon: Settings },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState(false);

  const [monitoring, setMonitoring] = useState<MonitoringStatus | null>(null);
  const [model, setModel] = useState<ModelStatus | null>(null);
  const [agent, setAgent] = useState<AgentStatus | null>(null);
  const [simStatus, setSimStatus] = useState<SimulationStatus | null>(null);
  const [hostNote, setHostNote] = useState(
    "Host-based NIDS: passive Wi-Fi/Ethernet capture sees traffic entering and leaving the selected host adapter."
  );

  const [interfaces, setInterfaces] = useState<NetworkInterface[]>([]);
  const [selectedInterfaceId, setSelectedInterfaceId] = useState("");
  const [scenarios, setScenarios] = useState<SimulationScenario[]>([]);
  const [datasets, setDatasets] = useState<ExternalDataset[]>([]);
  const [flows, setFlows] = useState<FlowRecord[]>([]);
  const [inspectedFlow, setInspectedFlow] = useState<FlowRecord | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [statusRes, ifaceRes, flowRes, scenRes, dsRes] = await Promise.all([
        api.getStatus(),
        api.getInterfaces(),
        api.getFlows(undefined, 300),
        api.getScenarios(),
        api.getDatasets(),
      ]);
      setMonitoring(statusRes.monitoring);
      setModel(statusRes.model);
      setAgent(statusRes.agent);
      setSimStatus(statusRes.simulation);
      setHostNote(statusRes.host_only_visibility_note);
      setInterfaces(ifaceRes.interfaces);
      setFlows(flowRes.flows);
      setScenarios(scenRes.scenarios);
      setDatasets(dsRes.datasets);

      if (statusRes.monitoring.interface?.id) {
        setSelectedInterfaceId(statusRes.monitoring.interface.id);
      } else if (ifaceRes.interfaces.length > 0) {
        setSelectedInterfaceId((current) => current || ifaceRes.interfaces[0].id);
      }
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to connect to AEGIS local agent");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const connectionState = useAegisSocket({
    onSnapshot: (snap) => {
      setModel(snap.model);
      setMonitoring(snap.monitoring);
      setSimStatus(snap.simulation);
      if (snap.flows?.length) setFlows(snap.flows);
    },
    onFlowScored: (flow) => {
      setFlows((prev) => [flow, ...prev].slice(0, 500));
    },
    onMonitoringStatus: (st) => {
      setMonitoring(st);
      if (st.interface?.id) setSelectedInterfaceId(st.interface.id);
    },
    onModelStatus: (m) => {
      setModel(m);
    },
    onSimulationStatus: (sim) => {
      setSimStatus(sim);
    },
    onSimulationLog: (msg) => {
      setSimStatus((prev) =>
        prev ? { ...prev, logs: [...prev.logs.slice(-49), msg] } : prev
      );
    },
  });

  const handleStart = async () => {
    setActionBusy(true);
    setError(null);
    try {
      const st = await api.startMonitoring(selectedInterfaceId || undefined);
      setMonitoring(st);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start capture");
    } finally {
      setActionBusy(false);
    }
  };

  const handleStop = async () => {
    setActionBusy(true);
    try {
      const st = await api.stopMonitoring();
      setMonitoring(st);
    } finally {
      setActionBusy(false);
    }
  };

  const handlePause = async () => {
    setActionBusy(true);
    try {
      const st = await api.pauseMonitoring();
      setMonitoring(st);
    } finally {
      setActionBusy(false);
    }
  };

  const handleResume = async () => {
    setActionBusy(true);
    try {
      const st = await api.resumeMonitoring();
      setMonitoring(st);
    } finally {
      setActionBusy(false);
    }
  };

  const refreshInterfaces = async () => {
    try {
      const res = await api.getInterfaces();
      setInterfaces(res.interfaces);
    } catch {
      // ignore
    }
  };

  return (
    <div className="min-h-screen bg-[#0B0F14] text-[#E6EDF3] flex flex-col md:flex-row">
      {/* Sidebar */}
      <aside className="w-full md:w-60 shrink-0 bg-[#11161D] border-b md:border-b-0 md:border-r border-[#232D3B] flex flex-col md:sticky md:top-0 md:h-screen">
        <div className="px-5 py-4 border-b border-[#232D3B] flex items-center gap-2.5">
          <Shield className="w-5 h-5 text-blue-500" />
          <div>
            <div className="text-sm font-semibold tracking-tight text-[#E6EDF3]">AEGIS</div>
            <div className="text-[11px] text-[#94A3B8]">Host NIDS Agent</div>
          </div>
        </div>

        <nav className="p-2.5 flex md:flex-col gap-1 overflow-x-auto" aria-label="Main Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? "bg-blue-600/15 text-blue-300 border border-blue-500/30"
                    : "text-[#94A3B8] hover:text-[#E6EDF3] hover:bg-[#18202A] border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="mt-auto hidden md:block p-4 border-t border-[#232D3B] text-[11px] text-[#94A3B8] space-y-1.5">
          <div className="flex items-center justify-between">
            <span>WebSocket</span>
            <span
              className={`font-mono ${
                connectionState === "connected"
                  ? "text-emerald-400"
                  : connectionState === "connecting"
                  ? "text-amber-400"
                  : "text-red-400"
              }`}
            >
              {connectionState}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span>Detector</span>
            <span className="font-mono text-[#E6EDF3]">{model?.active_model ?? "—"}</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 px-6 border-b border-[#232D3B] bg-[#11161D] flex items-center justify-between">
          <h1 className="text-sm font-semibold text-[#E6EDF3]">
            {NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? "Overview"}
          </h1>
          <div className="flex items-center gap-3 text-xs">
            {connectionState === "disconnected" && (
              <span className="inline-flex items-center gap-1.5 text-red-400">
                <WifiOff className="w-3.5 h-3.5" />
                Agent Disconnected
              </span>
            )}
            <span className="font-mono text-[#94A3B8] hidden sm:inline">127.0.0.1:8000</span>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">
          {loading ? (
            <div className="flex items-center justify-center py-20 text-xs text-[#94A3B8] gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              Connecting to AEGIS monitoring agent...
            </div>
          ) : (
            <>
              {error && (
                <div className="mb-5 p-3.5 rounded-lg bg-red-500/10 border border-red-500/30 text-xs text-red-300 flex items-center justify-between">
                  <span>{error}</span>
                  <button onClick={loadAll} className="underline hover:text-red-200">
                    Retry
                  </button>
                </div>
              )}

              {activeTab === "overview" && (
                <OverviewPage
                  monitoring={monitoring}
                  model={model}
                  agent={agent}
                  flows={flows}
                  hostNote={hostNote}
                  actionBusy={actionBusy}
                  onStart={handleStart}
                  onStop={handleStop}
                  onPause={handlePause}
                  onResume={handleResume}
                  onSelectFlow={setInspectedFlow}
                  onNavigate={setActiveTab}
                />
              )}
              {activeTab === "live" && (
                <LiveMonitoringPage
                  monitoring={monitoring}
                  interfaces={interfaces}
                  selectedInterfaceId={selectedInterfaceId}
                  onSelectInterface={setSelectedInterfaceId}
                  onRefreshInterfaces={refreshInterfaces}
                  onStart={handleStart}
                  onStop={handleStop}
                  onPause={handlePause}
                  onResume={handleResume}
                  actionBusy={actionBusy}
                  flows={flows}
                  onSelectFlow={setInspectedFlow}
                />
              )}
              {activeTab === "simulation" && (
                <TrafficSimulationPage
                  scenarios={scenarios}
                  simStatus={simStatus}
                  monitoring={monitoring}
                  onRefreshStatus={loadAll}
                />
              )}
              {activeTab === "flows" && (
                <FlowExplorerPage flows={flows} onSelectFlow={setInspectedFlow} />
              )}
              {activeTab === "analytics" && (
                <AnalyticsPage
                  flows={flows}
                  kpis={monitoring?.kpis ?? null}
                  simStatus={simStatus}
                />
              )}
              {activeTab === "evaluation" && (
                <ExternalEvaluationPage datasets={datasets} />
              )}
              {activeTab === "settings" && (
                <SettingsPage
                  model={model}
                  agent={agent}
                  interfaces={interfaces}
                  selectedInterfaceId={selectedInterfaceId}
                  onSelectInterface={setSelectedInterfaceId}
                  onModelUpdated={setModel}
                  onRefreshStatus={loadAll}
                />
              )}
            </>
          )}
        </main>
      </div>

      <FlowInspectorDrawer
        flow={inspectedFlow}
        xgbThreshold={model?.threshold ?? 0.3836}
        noveltyThreshold={model?.novelty_threshold ?? null}
        onClose={() => setInspectedFlow(null)}
      />
    </div>
  );
}
