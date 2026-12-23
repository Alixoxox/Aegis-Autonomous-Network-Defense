import type {
  AlertPolicy,
  EvaluationResult,
  ExternalDataset,
  FlowRecord,
  KpiSummary,
  ModelId,
  ModelStatus,
  MonitoringStatus,
  NetworkInterface,
  SimulationScenario,
  SimulationStatus,
  SystemStatus,
} from "../types/aegis";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore non-json error
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getStatus: () => requestJson<SystemStatus>("/api/status"),
  getInterfaces: () => requestJson<{ interfaces: NetworkInterface[] }>("/api/interfaces"),
  startMonitoring: (interfaceId?: string) =>
    requestJson<MonitoringStatus>("/api/monitoring/start", {
      method: "POST",
      body: JSON.stringify({ interface_id: interfaceId || null }),
    }),
  stopMonitoring: () => requestJson<MonitoringStatus>("/api/monitoring/stop", { method: "POST" }),
  pauseMonitoring: () => requestJson<MonitoringStatus>("/api/monitoring/pause", { method: "POST" }),
  resumeMonitoring: () => requestJson<MonitoringStatus>("/api/monitoring/resume", { method: "POST" }),
  selectModel: (model: ModelId, policy?: AlertPolicy) =>
    requestJson<ModelStatus>("/api/models/select", {
      method: "POST",
      body: JSON.stringify({ model, policy: policy || null }),
    }),
  getFlows: (origin?: string, limit = 200) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (origin) qs.set("origin", origin);
    return requestJson<{ flows: FlowRecord[]; kpis: KpiSummary }>(`/api/flows?${qs}`);
  },
  getDetections: (limit = 200) =>
    requestJson<{ detections: FlowRecord[]; kpis: KpiSummary }>(`/api/detections?limit=${limit}`),
  clearHistory: () => requestJson<{ cleared: boolean; kpis: KpiSummary }>("/api/history/clear", { method: "POST" }),
  getScenarios: () => requestJson<{ scenarios: SimulationScenario[] }>("/api/simulation/scenarios"),
  getSimulationStatus: () => requestJson<SimulationStatus>("/api/simulation/status"),
  startSimulation: (payload: {
    scenario_id: string;
    target_ip?: string;
    packet_count?: number;
    rate_pps?: number;
    duration_sec?: number;
    interface_id?: string;
  }) =>
    requestJson<SimulationStatus>("/api/simulation/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  stopSimulation: () => requestJson<SimulationStatus>("/api/simulation/stop", { method: "POST" }),
  evaluatePcap: (pcapPath: string, model?: ModelId, policy?: AlertPolicy) =>
    requestJson<{
      source: string;
      origin: string;
      live_capture: boolean;
      model: ModelId;
      policy: AlertPolicy;
      total_latency_ms: number;
      diagnostics: Record<string, unknown>;
      flows: FlowRecord[];
    }>("/api/pcap/evaluate", {
      method: "POST",
      body: JSON.stringify({ pcap_path: pcapPath, model: model || null, policy: policy || null }),
    }),
  getDatasets: () => requestJson<{ datasets: ExternalDataset[] }>("/api/datasets"),
  evaluateDataset: (payload: {
    dataset_id: string;
    model?: ModelId;
    policy?: AlertPolicy;
    limit?: number;
  }) =>
    requestJson<EvaluationResult>("/api/evaluation/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  setStartupEnabled: (enabled: boolean) =>
    requestJson<{ enabled: boolean; error?: string }>("/api/agent/startup", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    }),
  setRetention: (maxFlows: number, maxDetections: number) =>
    requestJson<{ max_flows: number; max_detections: number }>("/api/settings/retention", {
      method: "POST",
      body: JSON.stringify({ max_flows: maxFlows, max_detections: maxDetections }),
    }),
};
