"""AEGIS FastAPI local monitoring server (REST + WebSockets)."""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from demo.backend.agent.service import get_agent_status, set_startup_enabled
from demo.backend.capture.interfaces import list_network_interfaces
from demo.backend.capture.manager import CaptureManager
from demo.backend.evaluation.datasets import evaluate_external_dataset, list_external_datasets
from demo.backend.inference.engine import ModelEngine
from demo.backend.simulation.engine import SimulationManager
from demo.backend.state import EventBroadcaster, StateStore

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT / "demo/frontend/dist"
CANONICAL_DIR = Path(os.environ.get("AEGIS_CANONICAL_DIR", ROOT / "data/data_repair_v5/canonical")).expanduser()

ALLOWED_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")

model_engine = ModelEngine()
state_store = StateStore()
broadcaster = EventBroadcaster()
gateway_interface = os.environ.get("AEGIS_GATEWAY_SENSOR_INTERFACE")
capture_manager = CaptureManager(
    model_engine, state_store, broadcaster, gateway_interface=gateway_interface,
)
simulation_manager = SimulationManager(capture_manager, model_engine, state_store, broadcaster)


@asynccontextmanager
async def lifespan(app: FastAPI):
    broadcaster.attach_loop(asyncio.get_running_loop())
    try:
        model_engine.ensure_loaded()
    except Exception as exc:
        model_engine.load_error = str(exc)
    yield
    simulation_manager.stop()
    capture_manager.stop()


app = FastAPI(title="AEGIS Monitoring Agent API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def validate_local_origin(request: Request, call_next):
    server = request.scope.get("server")
    if gateway_interface and (
        request.scope.get("client") is not None or (server is not None and server[1] is not None)
    ):
        return JSONResponse(status_code=403, content={"detail": "Use the private sensor Unix socket."})
    origin = request.headers.get("origin")
    if origin and not ALLOWED_ORIGIN_RE.match(origin):
        return JSONResponse(status_code=403, content={"detail": "Forbidden external origin"})
    return await call_next(request)


# --- Pydantic request bodies ---

class MonitoringStartRequest(BaseModel):
    interface_id: Optional[str] = None


class ModelSelectRequest(BaseModel):
    model: str
    policy: Optional[str] = None


class SimulationStartRequest(BaseModel):
    scenario_id: str
    target_ip: str = "127.0.0.1"
    packet_count: Optional[int] = Field(default=None, ge=1, le=500)
    rate_pps: Optional[float] = Field(default=None, ge=1.0, le=100.0)
    duration_sec: float = Field(default=10.0, ge=1.0, le=30.0)
    interface_id: Optional[str] = None


class EvaluationStartRequest(BaseModel):
    dataset_id: str
    model: Optional[str] = None
    policy: Optional[str] = None
    limit: int = Field(default=5000, ge=10, le=25000)


class PcapEvaluateRequest(BaseModel):
    pcap_path: str
    model: Optional[str] = None
    policy: Optional[str] = None


class RetentionRequest(BaseModel):
    max_flows: int = Field(default=2000, ge=100, le=10000)
    max_detections: int = Field(default=1000, ge=50, le=5000)


class StartupToggleRequest(BaseModel):
    enabled: bool


# --- System & Health ---

@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    return {
        "service": "aegis-monitoring-agent",
        "version": "2.0.0",
        "bound_host": "127.0.0.1",
        "host_only_visibility_note": (
            "Host-based NIDS: passive Wi-Fi/Ethernet capture sees traffic entering and leaving "
            "the selected host adapter, not switched traffic between other LAN devices."
        ),
        "model": model_engine.get_status(),
        "monitoring": capture_manager.get_status(),
        "simulation": simulation_manager.get_status(),
        "agent": get_agent_status(),
    }


@app.get("/api/interfaces")
def api_interfaces() -> Dict[str, Any]:
    try:
        return {"interfaces": list_network_interfaces()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# --- Monitoring Controls ---

@app.get("/api/monitoring/status")
def api_monitoring_status() -> Dict[str, Any]:
    return capture_manager.get_status()


@app.post("/api/monitoring/start")
def api_monitoring_start(req: MonitoringStartRequest) -> Dict[str, Any]:
    try:
        return capture_manager.start(req.interface_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/monitoring/stop")
def api_monitoring_stop() -> Dict[str, Any]:
    return capture_manager.stop()


@app.post("/api/monitoring/pause")
def api_monitoring_pause() -> Dict[str, Any]:
    return capture_manager.pause()


@app.post("/api/monitoring/resume")
def api_monitoring_resume() -> Dict[str, Any]:
    return capture_manager.resume()


# --- Model Selection ---

@app.get("/api/models")
def api_models() -> Dict[str, Any]:
    try:
        model_engine.ensure_loaded()
    except Exception as exc:
        model_engine.load_error = str(exc)
    return model_engine.get_status()


@app.post("/api/models/select")
def api_models_select(req: ModelSelectRequest) -> Dict[str, Any]:
    try:
        model_engine.ensure_loaded()
        status = model_engine.select_model(req.model, req.policy)
        broadcaster.emit_sync("model_status", status)
        return status
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# --- Flows & Detections ---

@app.get("/api/flows")
def api_flows(origin: Optional[str] = None, limit: int = 200) -> Dict[str, Any]:
    limit = max(1, min(limit, 2000))
    return {
        "flows": state_store.get_flows(origin=origin, limit=limit),
        "kpis": state_store.get_kpis(),
    }


@app.get("/api/detections")
def api_detections(origin: Optional[str] = None, limit: int = 200) -> Dict[str, Any]:
    limit = max(1, min(limit, 1000))
    return {
        "detections": state_store.get_detections(origin=origin, limit=limit),
        "kpis": state_store.get_kpis(),
    }


@app.post("/api/history/clear")
def api_history_clear() -> Dict[str, Any]:
    state_store.clear_history()
    broadcaster.emit_sync("stats_tick", capture_manager.get_status())
    return {"cleared": True, "kpis": state_store.get_kpis()}


# --- Canonical Replay (fixed 66-col path) ---

_REPLAY_CACHE: Optional[tuple[pd.DataFrame, pd.DataFrame]] = None


def _get_replay_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    global _REPLAY_CACHE
    if _REPLAY_CACHE is not None:
        return _REPLAY_CACHE
    test_path = CANONICAL_DIR / "test.parquet"
    diag_path = CANONICAL_DIR / "diagnostic.parquet"
    if not test_path.is_file() or not diag_path.is_file():
        raise FileNotFoundError("Canonical replay parquet files not found.")
    pf = pq.ParquetFile(test_path)
    test_df = pf.read_row_group(0).to_pandas()
    test_df["split"] = "test"
    diag_pf = pq.ParquetFile(diag_path)
    diag_df = diag_pf.read_row_group(0).to_pandas()
    diag_df["split"] = "diagnostic_unseen"
    _REPLAY_CACHE = (test_df, diag_df)
    return _REPLAY_CACHE


@app.get("/api/replay")
def api_replay(model: str = "hybrid", policy: str = "hybrid_conservative", limit: int = 500) -> Dict[str, Any]:
    try:
        limit = max(1, min(limit, 2000))
        test_df, ext_df = _get_replay_pool()
        ext_n = min(int(limit * 0.25), len(ext_df))
        test_n = min(limit - ext_n, len(test_df))
        raw = pd.concat(
            [
                test_df.sample(n=test_n, random_state=431),
                ext_df.sample(n=ext_n, random_state=432),
            ],
            ignore_index=True,
        )
        scored = model_engine.score_flows(raw, model=model, policy=policy)
        preds = scored["predictions"]
        flows = []
        for idx, row in raw.iterrows():
            pred = preds.iloc[idx]
            flows.append({
                "src": None if pd.isna(row.get("src_ip")) else str(row.get("src_ip")),
                "dst": None if pd.isna(row.get("dst_ip")) else str(row.get("dst_ip")),
                "dport": None if pd.isna(row.get("dst_port")) else int(row.get("dst_port")),
                "protocol": None if pd.isna(row.get("protocol")) else str(row.get("protocol")),
                "ds": None if pd.isna(row.get("source_dataset")) else str(row.get("source_dataset")),
                "split": str(row.get("split")),
                "y": int(row.get("label")) if not pd.isna(row.get("label")) else 0,
                "attack_score": float(pred["attack_score"]),
                "novelty_score": None if pd.isna(pred["novelty_score"]) else float(pred["novelty_score"]),
                "predicted_label": int(pred["label"]),
                "is_unknown": bool(pred["is_unknown"]),
                "alert": bool(pred["alert"]),
                "alert_level": str(pred["alert_level"]),
                "status": str(pred["status"]),
                "origin": "offline_replay",
            })
        return {
            "meta": {
                "model": scored["model"],
                "alert_policy": scored["policy"],
                "threshold": scored["threshold"],
                "novelty_threshold": scored["novelty_threshold"],
                "total_latency_ms": scored["total_latency_ms"],
                "live_capture": False,
                "flow_count": len(flows),
            },
            "flows": flows,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# --- Traffic Simulation & Offline PCAP ---

@app.get("/api/simulation/scenarios")
def api_simulation_scenarios() -> Dict[str, Any]:
    return {"scenarios": simulation_manager.list_scenarios()}


@app.get("/api/simulation/status")
def api_simulation_status() -> Dict[str, Any]:
    return simulation_manager.get_status()


@app.post("/api/simulation/start")
def api_simulation_start(req: SimulationStartRequest) -> Dict[str, Any]:
    if gateway_interface:
        raise HTTPException(status_code=409, detail="Simulation is disabled on the gateway sensor.")
    try:
        return simulation_manager.start(
            scenario_id=req.scenario_id,
            target_ip=req.target_ip,
            packet_count=req.packet_count,
            rate_pps=req.rate_pps,
            duration_sec=req.duration_sec,
            interface_id=req.interface_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/simulation/stop")
def api_simulation_stop() -> Dict[str, Any]:
    return simulation_manager.stop()


@app.post("/api/pcap/evaluate")
def api_pcap_evaluate(req: PcapEvaluateRequest) -> Dict[str, Any]:
    try:
        p = Path(req.pcap_path).expanduser().resolve()
        return simulation_manager.evaluate_offline_pcap(p, model=req.model, policy=req.policy)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- External Unseen Datasets ---

@app.get("/api/datasets")
def api_datasets() -> Dict[str, Any]:
    return {"datasets": list_external_datasets()}


@app.post("/api/evaluation/start")
def api_evaluation_start(req: EvaluationStartRequest) -> Dict[str, Any]:
    try:
        return evaluate_external_dataset(
            req.dataset_id,
            model_engine,
            model=req.model,
            policy=req.policy,
            limit=req.limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# --- Agent & Settings ---

@app.get("/api/agent/status")
def api_agent_status() -> Dict[str, Any]:
    return get_agent_status()


@app.post("/api/agent/startup")
def api_agent_startup(req: StartupToggleRequest) -> Dict[str, Any]:
    return set_startup_enabled(req.enabled)


@app.post("/api/settings/retention")
def api_settings_retention(req: RetentionRequest) -> Dict[str, Any]:
    state_store.set_retention(req.max_flows, req.max_detections)
    return {"max_flows": state_store.max_flows, "max_detections": state_store.max_detections}


# --- WebSocket Live Stream ---

@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    server = websocket.scope.get("server")
    if gateway_interface and (
        websocket.scope.get("client") is not None or (server is not None and server[1] is not None)
    ):
        await websocket.close(code=1008)
        return
    origin = websocket.headers.get("origin")
    if origin and not ALLOWED_ORIGIN_RE.match(origin):
        await websocket.close(code=1008)
        return
    await broadcaster.connect(websocket)
    try:
        await websocket.send_json({
            "type": "snapshot",
            "data": {
                "model": model_engine.get_status(),
                "monitoring": capture_manager.get_status(),
                "simulation": simulation_manager.get_status(),
                "flows": state_store.get_flows(limit=100),
                "detections": state_store.get_detections(limit=100),
            },
        })
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        broadcaster.disconnect(websocket)
    except Exception:
        broadcaster.disconnect(websocket)


# --- Frontend Serving (no directory listing) ---

if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path.startswith("ws/"):
        raise HTTPException(status_code=404, detail="Not found")
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(candidate)
        return FileResponse(index_file)
    return HTMLResponse(
        status_code=503,
        content=(
            "<html><body style='font-family:sans-serif;padding:2rem;background:#0b1117;color:#e6edf3'>"
            "<h2>AEGIS Frontend Not Built</h2>"
            "<p>Run <code>npm install && npm run build</code> inside <code>demo/frontend</code>.</p>"
            "<p>Backend API is active at <a href='/api/status' style='color:#58a6ff'>/api/status</a>.</p>"
            "</body></html>"
        ),
    )
