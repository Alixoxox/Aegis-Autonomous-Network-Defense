export type AlertLevel = "none" | "known_threat" | "novel_anomaly" | "critical_hybrid";
export type FlowStatus = "benign" | "attack" | "suspicious";
export type ModelId = "xgboost" | "hybrid";
export type AlertPolicy = "classifier_only" | "hybrid_full" | "hybrid_conservative";

export interface NetworkInterface {
  id: string;
  name: string;
  description: string;
  ip: string | null;
  mac: string | null;
  status: "up" | "down";
  is_up: boolean;
  is_loopback: boolean;
  kind: "wifi" | "ethernet" | "loopback" | "virtual";
  speed_mbps: number;
}

export interface FlowRecord {
  id?: number;
  timestamp: string | null;
  src_ip: string | null;
  src_port: number | null;
  dst_ip: string | null;
  dst_port: number | null;
  protocol: string | null;
  duration: number | null;
  fwd_packets: number | null;
  bwd_packets: number | null;
  fwd_bytes: number | null;
  bwd_bytes: number | null;
  flow_packets_per_sec: number | null;
  flow_bytes_per_sec: number | null;
  syn_flag: number | null;
  ack_flag: number | null;
  rst_flag: number | null;
  fin_flag: number | null;
  attack_score: number;
  novelty_score: number | null;
  predicted_label: number;
  is_unknown: boolean;
  alert: boolean;
  alert_level: AlertLevel;
  status: FlowStatus;
  model?: string;
  policy?: string;
  latency_ms?: number;
  origin: string;
  scenario?: string;
  ground_truth?: number | null;
}

export interface KpiSummary {
  total_flows_processed: number;
  benign_predictions: number;
  known_threats: number;
  novel_anomalies: number;
  critical_hybrid: number;
  avg_inference_latency_ms: number;
  retained_flows: number;
  retained_detections: number;
  protocol_distribution: Record<string, number>;
}

export interface MonitoringStatus {
  status: "stopped" | "running" | "paused" | "error";
  interface: NetworkInterface | null;
  started_at: number | null;
  uptime_seconds: number;
  last_error: string | null;
  last_heartbeat: number;
  workers_alive: {
    sniffer: boolean;
    flow_worker: boolean;
    inference_worker: boolean;
  };
  stats: {
    packets_captured: number;
    tcp_packets: number;
    udp_packets: number;
    icmp_packets: number;
    active_flows: number;
    completed_flows: number;
    flows_processed: number;
    packets_dropped: number;
    capture_errors: number;
    packet_queue_depth: number;
    flow_queue_depth: number;
    avg_inference_latency_ms: number;
  };
  kpis: KpiSummary;
}

export interface ModelStatus {
  loaded: boolean;
  load_error: string | null;
  active_model: ModelId;
  active_policy: AlertPolicy;
  novelty_available: boolean;
  threshold: number;
  novelty_threshold: number | null;
  feature_count: number;
}

export interface AgentStatus {
  service_name: string;
  process: {
    pid: number;
    cpu_percent: number;
    memory_mb: number;
    threads: number;
    uptime_seconds: number;
  };
  startup_with_windows: boolean;
  windows_service: {
    installed: boolean;
    state: string;
    pywin32: boolean;
  };
  independent_of_browser: boolean;
}

export interface SystemStatus {
  service: string;
  version: string;
  bound_host: string;
  host_only_visibility_note: string;
  model: ModelStatus;
  monitoring: MonitoringStatus;
  simulation: SimulationStatus;
  agent: AgentStatus;
}

export interface SimulationScenario {
  id: string;
  name: string;
  category: "attack" | "benign";
  ground_truth: number;
  description: string;
  default_packets: number;
  default_rate_pps: number;
}

export interface SimulationStatus {
  running: boolean;
  run: {
    run_id: string;
    scenario_id: string;
    scenario_name: string;
    category: "attack" | "benign";
    ground_truth: number;
    target_ip: string;
    target_packets: number;
    rate_pps: number;
    packets_generated: number;
    status: string;
    error?: string;
  } | null;
  logs: string[];
  metrics: {
    flows_extracted: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  };
}

export interface ExternalDataset {
  id: string;
  name: string;
  path: string;
  description: string;
  available: boolean;
  row_count: number | null;
}

export interface EvaluationResult {
  dataset_id: string;
  dataset_name: string;
  total_rows_in_file: number;
  evaluated_rows: number;
  model: ModelId;
  policy: AlertPolicy;
  total_latency_ms: number;
  per_flow_latency_ms: number;
  split_isolation: {
    isolated_from_train_val: boolean;
    overlapping_sources: string[];
  };
  schema_report: {
    missing_required_columns: string[];
    missing_optional_columns: string[];
  };
  metrics: {
    has_ground_truth: boolean;
    tp?: number;
    fp?: number;
    fn?: number;
    tn?: number;
    precision?: number;
    recall?: number;
    f1?: number;
    fpr?: number;
    auroc?: number;
  };
  flows: Array<{
    src_ip: string | null;
    dst_ip: string | null;
    dst_port: number | null;
    protocol: string | null;
    source_dataset: string | null;
    ground_truth: number | null;
    attack_score: number;
    novelty_score: number | null;
    predicted_label: number;
    is_unknown: boolean;
    alert: boolean;
    alert_level: AlertLevel;
    status: FlowStatus;
  }>;
}
