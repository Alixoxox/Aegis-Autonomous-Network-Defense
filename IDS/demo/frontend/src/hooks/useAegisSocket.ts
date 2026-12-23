import { useEffect, useRef, useState } from "react";
import type { FlowRecord, ModelStatus, MonitoringStatus, SimulationStatus } from "../types/aegis";

export type ConnectionState = "connecting" | "connected" | "disconnected";

interface SocketCallbacks {
  onSnapshot?: (data: {
    model: ModelStatus;
    monitoring: MonitoringStatus;
    simulation: SimulationStatus;
    flows: FlowRecord[];
    detections: FlowRecord[];
  }) => void;
  onFlowScored?: (flow: FlowRecord) => void;
  onMonitoringStatus?: (status: MonitoringStatus) => void;
  onModelStatus?: (status: ModelStatus) => void;
  onSimulationStatus?: (status: SimulationStatus) => void;
  onSimulationLog?: (message: string) => void;
}

export function useAegisSocket(callbacks: SocketCallbacks) {
  const [connectionState, setConnectionState] = useState<ConnectionState>("connecting");
  const cbRef = useRef(callbacks);
  cbRef.current = callbacks;

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (!active) return;
      setConnectionState("connecting");
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${window.location.host}/ws/events`);

      ws.onopen = () => {
        if (active) setConnectionState("connected");
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          switch (msg.type) {
            case "snapshot":
              cbRef.current.onSnapshot?.(msg.data);
              break;
            case "flow_scored":
              cbRef.current.onFlowScored?.(msg.data);
              break;
            case "monitoring_status":
            case "stats_tick":
              cbRef.current.onMonitoringStatus?.(msg.data);
              break;
            case "model_status":
              cbRef.current.onModelStatus?.(msg.data);
              break;
            case "simulation_status":
              cbRef.current.onSimulationStatus?.(msg.data);
              break;
            case "simulation_log":
              cbRef.current.onSimulationLog?.(msg.data.message);
              break;
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setConnectionState("disconnected");
        reconnectTimer = window.setTimeout(connect, 2500);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  return connectionState;
}
