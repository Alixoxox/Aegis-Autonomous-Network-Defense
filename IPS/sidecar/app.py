"""Standalone FastAPI + WebSocket service for the AEGIS Live Host IPS Sidecar."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Union
from urllib.parse import urlsplit

import websockets
from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from IPS.contracts.schemas import IDSAlertEvent
from IPS.sidecar.enforcer import BaseEnforcer, validate_ip
from IPS.sidecar.gateway import (
    GATEWAY_MODE,
    GatewayBackend,
    GatewayConfig,
    GatewayPrevention,
    NftablesGateway,
    capture_event_id,
    load_gateway_config,
)
from IPS.sidecar.guardrails import (
    GuardrailsConfig,
    GuardrailsManager,
    HostProtectionDetector,
    IPSMode,
    RollbackFailedError,
    VALID_IPS_MODES,
)
from IPS.sidecar.policy import PolicyConfig, PolicyEngine
from IPS.sidecar.store import IPSStore

logger = logging.getLogger("aegis.ips.sidecar")


def _is_tcp_connection(scope: Mapping[str, Any]) -> bool:
    server = scope.get("server")
    return scope.get("client") is not None or (server is not None and server[1] is not None)

ROOT = Path(__file__).resolve().parents[2]
IPS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS_DIR = IPS_DIR / "outputs"
DASHBOARD_HTML = IPS_DIR / "dashboard" / "index.html"
DEFAULT_IDS_WS_URL = os.environ.get("AEGIS_IDS_WS_URL", "ws://127.0.0.1:8000/ws/events")

ALLOWED_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")
SIDECAR_VERSION = "0.2.0"


class IPSBroadcaster:
    """Thread-safe WebSocket broadcaster for /ws/ips dashboard and API consumers."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.RLock()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, event_type: str, payload: Dict[str, Any]) -> None:
        message = {"type": event_type, "data": payload}
        with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        stale: List[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        if stale:
            with self._lock:
                for ws in stale:
                    self._clients.discard(ws)

    def emit_sync(self, event_type: str, payload: Dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is loop:
            loop.create_task(self.broadcast(event_type, payload))
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(event_type, payload), loop)
        except RuntimeError:
            pass


# --- Request models ---


class ModeChangeRequest(BaseModel):
    mode: str


class UnblockRequest(BaseModel):
    ip: str
    reason: str = "manual_unblock"


class GatewayRollbackRequest(BaseModel):
    lease_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class AllowlistAddRequest(BaseModel):
    entry: str
    note: str = ""


class AllowlistDeleteRequest(BaseModel):
    entry: Optional[str] = None


# --- CAGE benchmark reader ---


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes"}


def _relative_source_path(path: Path, outputs_dir: Path) -> str:
    try:
        rel = path.resolve().relative_to(outputs_dir.resolve())
        return rel.as_posix()
    except Exception:
        return path.as_posix()


def scan_cage_outputs(outputs_dir: Path, store: Optional[IPSStore] = None) -> Dict[str, Any]:
    """Scan IPS/outputs/ for CAGE evaluation summaries, manifests, and episodes (deduplicating CSV/JSON)."""
    runs: List[Dict[str, Any]] = []
    comparative_summaries: List[Dict[str, Any]] = []
    episodes: List[Dict[str, Any]] = []

    if not outputs_dir.is_dir():
        return {
            "outputs_dir": str(outputs_dir),
            "runs": runs,
            "comparative_summaries": comparative_summaries,
            "episodes": episodes,
        }

    eval_json_files = sorted(outputs_dir.rglob("eval_results.json"))
    eval_json_dirs: set[Path] = set()

    for json_path in eval_json_files:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("evaluation report must be an object")
            cfg = payload.get("config", {})
            raw_summary = payload.get("summary", [])
            if not isinstance(cfg, dict) or not isinstance(raw_summary, list):
                raise ValueError("invalid evaluation config or summary")
            raw_seeds = cfg.get("seeds", [])
            if not isinstance(raw_seeds, list):
                raise ValueError("evaluation seeds must be a list")
            seeds = [int(seed) for seed in raw_seeds]
            if not any(isinstance(row, dict) and row.get("agent_name") for row in raw_summary):
                raise ValueError("evaluation report has no agent summaries")
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            logger.warning("Skipping invalid evaluation report at %s: %s", json_path, exc)
            continue

        eval_json_dirs.add(json_path.parent.resolve())
        run_name = json_path.parent.name
        source_path = _relative_source_path(json_path, outputs_dir)
        env_name = str(cfg.get("env") or "mock")
        red_name = str(cfg.get("red") or "b_line")
        reward_mode = str(cfg.get("reward_mode") or "disruption_aware")
        max_steps = cfg.get("max_steps")
        smoke_timesteps = cfg.get("smoke_timesteps")

        manifests: List[Dict[str, Any]] = []
        for manifest_path in sorted(json_path.parent.glob("models/*/manifest.json")):
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_data["_source_path"] = _relative_source_path(manifest_path, outputs_dir)
                manifests.append(manifest_data)
            except Exception:
                continue

        summary_rows: List[Dict[str, Any]] = []
        for row in raw_summary:
            if not isinstance(row, Mapping):
                continue
            agent_name = str(row.get("agent_name") or "")
            item = {
                "run_name": run_name,
                "source_path": source_path,
                "env": env_name,
                "red": red_name,
                "reward_mode": reward_mode,
                "agent_name": agent_name,
                "num_episodes": _to_int(row.get("num_episodes")),
                "mean_reward": _to_float(row.get("mean_reward")),
                "std_reward": _to_float(row.get("std_reward")),
                "mean_standard_reward": _to_float(row.get("mean_standard_reward")),
                "std_standard_reward": _to_float(row.get("std_standard_reward")),
                "mean_compromise_count": _to_float(row.get("mean_compromise_count")),
                "mean_compromise_rate": _to_float(row.get("mean_compromise_rate")),
                "mean_total_restores": _to_float(row.get("mean_total_restores")),
                "mean_unnecessary_restores": _to_float(row.get("mean_unnecessary_restores")),
                "mean_restoration_disruption_rate": _to_float(
                    row.get("mean_restoration_disruption_rate")
                ),
                "mean_service_availability": _to_float(row.get("mean_service_availability")),
                "mean_response_latency_ms": _to_float(row.get("mean_response_latency_ms")),
                "p95_response_latency_ms": _to_float(row.get("p95_response_latency_ms")),
                "mean_ids_alerts": _to_float(row.get("mean_ids_alerts")),
            }
            summary_rows.append(dict(row))
            comparative_summaries.append(item)

            if store is not None:
                run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"eval:{source_path}:{agent_name}"))
                store.upsert_cage_run(
                    {
                        "id": run_id,
                        "run_name": run_name,
                        "source_path": source_path,
                        "env_backend": env_name,
                        "red_agent": red_name,
                        "reward_mode": reward_mode,
                        "agent_name": agent_name,
                        "use_ids_bridge": "ids_bridge" in agent_name,
                        "mean_reward": item["mean_reward"],
                        "mean_standard_reward": item["mean_standard_reward"],
                        "compromise_rate": item["mean_compromise_rate"],
                        "restoration_disruption_rate": item["mean_restoration_disruption_rate"],
                        "mean_service_availability": item["mean_service_availability"],
                        "mean_response_latency_ms": item["mean_response_latency_ms"],
                        "summary": item,
                        "recorded_at": json_path.stat().st_mtime,
                    }
                )

        runs.append(
            {
                "run_name": run_name,
                "source_path": source_path,
                "env": env_name,
                "red": red_name,
                "reward_mode": reward_mode,
                "seeds": seeds,
                "max_steps": max_steps,
                "smoke_timesteps": smoke_timesteps,
                "summary": summary_rows,
                "manifests": manifests,
            }
        )

        raw_episodes = payload.get("episodes") or {}
        if isinstance(raw_episodes, Mapping):
            for _agent_key, ep_list in raw_episodes.items():
                if not isinstance(ep_list, list):
                    continue
                for ep in ep_list:
                    if not isinstance(ep, Mapping):
                        continue
                    episodes.append(
                        {
                            "episode_id": str(ep.get("episode_id") or ""),
                            "source_path": source_path,
                            "agent_name": str(ep.get("agent_name") or ""),
                            "env_backend": str(ep.get("env_backend") or env_name),
                            "red_agent": str(ep.get("red_agent") or red_name),
                            "reward_mode": str(ep.get("reward_mode") or reward_mode),
                            "use_ids_bridge": bool(ep.get("use_ids_bridge", False)),
                            "seed": _to_int(ep.get("seed")),
                            "steps": _to_int(ep.get("steps")),
                            "total_reward": _to_float(ep.get("total_reward")),
                            "total_standard_reward": _to_float(ep.get("total_standard_reward")),
                            "mean_compromise_count": _to_float(ep.get("mean_compromise_count")),
                            "compromise_rate": _to_float(ep.get("compromise_rate")),
                            "total_restores": _to_int(ep.get("total_restores")),
                            "unnecessary_restores": _to_int(ep.get("unnecessary_restores")),
                            "restoration_disruption_rate": _to_float(
                                ep.get("restoration_disruption_rate")
                            ),
                            "mean_service_availability": _to_float(
                                ep.get("mean_service_availability")
                            ),
                            "mean_response_latency_ms": _to_float(
                                ep.get("mean_response_latency_ms")
                            ),
                            "p95_response_latency_ms": _to_float(
                                ep.get("p95_response_latency_ms")
                            ),
                            "total_ids_alerts": _to_int(ep.get("total_ids_alerts")),
                        }
                    )

    # Fall back to CSV when no valid evaluation JSON was accepted in that directory.
    for csv_path in sorted(outputs_dir.rglob("eval_summary.csv")):
        if csv_path.parent.resolve() in eval_json_dirs:
            continue
        source_path = _relative_source_path(csv_path, outputs_dir)
        run_name = csv_path.parent.name
        csv_summaries: List[Dict[str, Any]] = []
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    agent_name = str(row.get("agent_name") or "")
                    item = {
                        "run_name": run_name,
                        "source_path": source_path,
                        "env": "mock",
                        "red": "b_line",
                        "reward_mode": "disruption_aware",
                        "agent_name": agent_name,
                        "num_episodes": _to_int(row.get("num_episodes")),
                        "mean_reward": _to_float(row.get("mean_reward")),
                        "std_reward": _to_float(row.get("std_reward")),
                        "mean_standard_reward": _to_float(row.get("mean_standard_reward")),
                        "std_standard_reward": _to_float(row.get("std_standard_reward")),
                        "mean_compromise_count": _to_float(row.get("mean_compromise_count")),
                        "mean_compromise_rate": _to_float(row.get("mean_compromise_rate")),
                        "mean_total_restores": _to_float(row.get("mean_total_restores")),
                        "mean_unnecessary_restores": _to_float(row.get("mean_unnecessary_restores")),
                        "mean_restoration_disruption_rate": _to_float(
                            row.get("mean_restoration_disruption_rate")
                        ),
                        "mean_service_availability": _to_float(row.get("mean_service_availability")),
                        "mean_response_latency_ms": _to_float(row.get("mean_response_latency_ms")),
                        "p95_response_latency_ms": _to_float(row.get("p95_response_latency_ms")),
                        "mean_ids_alerts": _to_float(row.get("mean_ids_alerts")),
                    }
                    csv_summaries.append(item)
                    comparative_summaries.append(item)
                    if store is not None:
                        run_id = str(
                            uuid.uuid5(uuid.NAMESPACE_URL, f"eval_csv:{source_path}:{agent_name}")
                        )
                        store.upsert_cage_run(
                            {
                                "id": run_id,
                                "run_name": run_name,
                                "source_path": source_path,
                                "env_backend": item["env"],
                                "red_agent": item["red"],
                                "reward_mode": item["reward_mode"],
                                "agent_name": agent_name,
                                "use_ids_bridge": "ids_bridge" in agent_name,
                                "mean_reward": item["mean_reward"],
                                "mean_standard_reward": item["mean_standard_reward"],
                                "compromise_rate": item["mean_compromise_rate"],
                                "restoration_disruption_rate": item[
                                    "mean_restoration_disruption_rate"
                                ],
                                "mean_service_availability": item["mean_service_availability"],
                                "mean_response_latency_ms": item["mean_response_latency_ms"],
                                "summary": item,
                                "recorded_at": csv_path.stat().st_mtime,
                            }
                        )
        except Exception as exc:
            logger.warning("Failed reading %s: %s", csv_path, exc)
            continue

        if csv_summaries:
            runs.append(
                {
                    "run_name": run_name,
                    "source_path": source_path,
                    "env": "mock",
                    "red": "b_line",
                    "reward_mode": "disruption_aware",
                    "seeds": [],
                    "max_steps": None,
                    "smoke_timesteps": None,
                    "summary": csv_summaries,
                    "manifests": [],
                }
            )

    # Read standalone episode summary CSVs (e.g., smoke_episode/*_summary.csv).
    for ep_csv in sorted(outputs_dir.rglob("*_summary.csv")):
        if ep_csv.name == "eval_summary.csv":
            continue
        source_path = _relative_source_path(ep_csv, outputs_dir)
        try:
            with ep_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    ep_item = {
                        "episode_id": str(row.get("episode_id") or ep_csv.stem),
                        "source_path": source_path,
                        "agent_name": str(row.get("agent_name") or ""),
                        "env_backend": str(row.get("env_backend") or "mock"),
                        "red_agent": str(row.get("red_agent") or "b_line"),
                        "reward_mode": str(row.get("reward_mode") or "disruption_aware"),
                        "use_ids_bridge": _to_bool(row.get("use_ids_bridge")),
                        "seed": _to_int(row.get("seed")),
                        "steps": _to_int(row.get("steps")),
                        "total_reward": _to_float(row.get("total_reward")),
                        "total_standard_reward": _to_float(row.get("total_standard_reward")),
                        "mean_compromise_count": _to_float(row.get("mean_compromise_count")),
                        "compromise_rate": _to_float(row.get("compromise_rate")),
                        "total_restores": _to_int(row.get("total_restores")),
                        "unnecessary_restores": _to_int(row.get("unnecessary_restores")),
                        "restoration_disruption_rate": _to_float(
                            row.get("restoration_disruption_rate")
                        ),
                        "mean_service_availability": _to_float(
                            row.get("mean_service_availability")
                        ),
                        "mean_response_latency_ms": _to_float(
                            row.get("mean_response_latency_ms")
                        ),
                        "p95_response_latency_ms": _to_float(row.get("p95_response_latency_ms")),
                        "total_ids_alerts": _to_int(row.get("total_ids_alerts")),
                    }
                    episodes.append(ep_item)
                    if store is not None:
                        run_id = str(
                            uuid.uuid5(
                                uuid.NAMESPACE_URL,
                                f"episode:{source_path}:{ep_item['episode_id']}",
                            )
                        )
                        store.upsert_cage_run(
                            {
                                "id": run_id,
                                "run_name": ep_csv.parent.name,
                                "source_path": source_path,
                                "env_backend": ep_item["env_backend"],
                                "red_agent": ep_item["red_agent"],
                                "reward_mode": ep_item["reward_mode"],
                                "agent_name": ep_item["agent_name"],
                                "use_ids_bridge": ep_item["use_ids_bridge"],
                                "mean_reward": ep_item["total_reward"],
                                "mean_standard_reward": ep_item["total_standard_reward"],
                                "compromise_rate": ep_item["compromise_rate"],
                                "restoration_disruption_rate": ep_item[
                                    "restoration_disruption_rate"
                                ],
                                "mean_service_availability": ep_item[
                                    "mean_service_availability"
                                ],
                                "mean_response_latency_ms": ep_item["mean_response_latency_ms"],
                                "summary": ep_item,
                                "recorded_at": ep_csv.stat().st_mtime,
                            }
                        )
        except Exception as exc:
            logger.warning("Failed reading episode CSV %s: %s", ep_csv, exc)
            continue

    return {
        "outputs_dir": str(outputs_dir),
        "runs": runs,
        "comparative_summaries": comparative_summaries,
        "episodes": episodes,
    }


class SidecarRuntime:
    """Encapsulates sidecar policy, guardrails, persistence, WS link, and event ingestion."""

    def __init__(
        self,
        *,
        db_path: Optional[Union[Path, str]] = None,
        ids_ws_url: str = DEFAULT_IDS_WS_URL,
        enable_ids_subscriber: bool = True,
        outputs_dir: Optional[Union[Path, str]] = None,
        enforcer_factory: Optional[Callable[[IPSMode], BaseEnforcer]] = None,
        policy_config: Optional[PolicyConfig] = None,
        protected_ips: Optional[Sequence[str]] = None,
        protection_detector: Optional[HostProtectionDetector] = None,
        gateway_config: Optional[GatewayConfig] = None,
        gateway_backend: Optional[GatewayBackend] = None,
        enable_gateway: bool = False,
    ) -> None:
        self.ids_ws_url = ids_ws_url
        self.enable_ids_subscriber = enable_ids_subscriber
        self.outputs_dir = Path(outputs_dir) if outputs_dir is not None else DEFAULT_OUTPUTS_DIR

        self.store = IPSStore(db_path=db_path)

        self.policy_engine = PolicyEngine(config=policy_config)
        guardrails_cfg = GuardrailsConfig(
            default_mode="dry_run",
            protected_ips=list(protected_ips or ()),
        )
        detector = protection_detector or HostProtectionDetector(
            protected_ports=guardrails_cfg.protected_ports,
            extra_protected_ips=guardrails_cfg.protected_ips,
        )
        self.guardrails = GuardrailsManager(
            config=guardrails_cfg,
            detector=detector,
            enforcer_factory=enforcer_factory,
        )
        self.gateway = None
        self.gateway_is_injected = gateway_backend is not None
        if gateway_config is not None:
            if enable_gateway and gateway_backend is None and self.store.is_memory:
                raise ValueError("Active gateway deployment requires a durable journal.")
            self.gateway = GatewayPrevention(
                gateway_config, self.store, detector,
                gateway_backend or NftablesGateway(gateway_config), enabled=enable_gateway,
            )
        self.windows_is_injected = enforcer_factory is not None
        self.windows_enabled = self.windows_is_injected or (
            os.name == "nt" and os.environ.get("AEGIS_IPS_ENABLE_WINDOWS") == "1"
            and urlsplit(ids_ws_url).hostname in ("127.0.0.1", "::1")
        )
        self.broadcaster = IPSBroadcaster()
        self.startup_recovery_warnings: List[Dict[str, Any]] = []
        self._recovery_enforcer: Optional[BaseEnforcer] = None

        self._link_lock = threading.RLock()
        self._enforcement_lock = threading.RLock()
        self.ids_link: Dict[str, Any] = {
            "state": "disconnected",
            "url": str(gateway_config.ids_socket) if gateway_config else self.ids_ws_url,
            "last_event_at": None,
            "last_heartbeat": None,
            "reconnect_attempts": 0,
            "last_error": None,
            "upstream_model": None,
            "upstream_monitoring": None,
        }

    def get_ids_link_snapshot(self) -> Dict[str, Any]:
        with self._link_lock:
            return dict(self.ids_link)

    @contextmanager
    def gateway_writer_lock(self):
        if not self.gateway or not self.gateway.enabled or self.gateway_is_injected:
            yield
            return

        import fcntl

        journal = Path(self.store.db_path).resolve()
        with journal.with_name(f"{journal.name}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another gateway sidecar owns this lease journal.") from exc
            yield

    def _update_ids_link(self, **updates: Any) -> tuple[bool, Dict[str, Any]]:
        with self._link_lock:
            prev_state = self.ids_link.get("state")
            self.ids_link.update(updates)
            new_state = self.ids_link.get("state")
            snapshot = dict(self.ids_link)
        return prev_state != new_state, snapshot

    def build_status_payload(self) -> Dict[str, Any]:
        with self._enforcement_lock:
            metrics = self.store.get_metrics()
            active_blocks_count = metrics["active_blocks"]
            mode = self.gateway.mode if self.gateway else self.guardrails.mode
            gateway_status = None
            if self.gateway:
                open_leases = self.store.list_gateway_leases()
                active_blocks_count = sum(lease["status"] == "applied" for lease in open_leases)
                gateway_status = {
                    "ingress": self.gateway.config.ingress,
                    "egress": self.gateway.config.egress,
                    "open_lease_count": len(open_leases),
                    "cleanup_errors": dict(self.gateway.recovery_errors),
                }
        allowlist = self.guardrails.list_allowlist()
        return {
            "service": "aegis-ips-sidecar",
            "version": SIDECAR_VERSION,
            "bound_host": "127.0.0.1",
            "port": 8001,
            "mode": mode,
            "available_modes": list(self.available_modes),
            "gateway": gateway_status,
            "ids_link": self.get_ids_link_snapshot(),
            "policy_config": self.policy_engine.config.model_dump(),
            "counts": {
                "active_blocks": active_blocks_count,
                "total_alerts": metrics["total_alerts"],
                "total_decisions": metrics["total_decisions"],
                "allowlist_count": len(allowlist),
            },
            "startup_recovery_warnings": list(self.startup_recovery_warnings),
        }

    @property
    def available_modes(self) -> tuple[str, ...]:
        if self.gateway:
            return self.gateway.modes
        if self.windows_enabled and not self.startup_recovery_warnings:
            return VALID_IPS_MODES
        return tuple(mode for mode in VALID_IPS_MODES if mode != "active_windows_firewall")

    def _delete_recovery_rules(self, ip: str) -> Optional[str]:
        if not self.windows_enabled:
            return "Windows firewall recovery requires deployment opt-in."
        try:
            if self._recovery_enforcer is None:
                self._recovery_enforcer = self.guardrails._enforcer_factory("active_windows_firewall")
            result = self._recovery_enforcer.unblock_ip(ip)
            return None if result.success else result.message or "firewall_delete_failed"
        except Exception as exc:
            return str(exc) or type(exc).__name__

    def reconcile_startup_blocks(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        """Reconcile stale active blocks on startup without hiding live OS firewall rules.

        In-memory modes (dry_run/simulated) are marked rolled_back immediately.
        Stale active_windows_firewall rows are only marked rolled_back after the
        firewall enforcer confirms deletion; failures remain status='active' and
        are surfaced via startup_recovery_warnings.
        """
        ts = float(now if now is not None else time.time())
        reconciled_count = 0
        failed_ips: List[str] = []
        warnings: List[Dict[str, Any]] = []

        with self._enforcement_lock:
            if self.gateway:
                self.store.settle_unstarted_gateway_decisions()
                released = self.gateway.cleanup(ts, reason="startup_rollback")
                warnings = [
                    {"block_id": lease_id, "mode": GATEWAY_MODE, "error": error}
                    for lease_id, error in self.gateway.recovery_errors.items()
                ]
                self.startup_recovery_warnings = warnings
                return {
                    "reconciled_count": len(released),
                    "failed_count": len(warnings),
                    "failed_ips": [],
                }
            stale_rows = self.store.list_blocks(active_only=True, limit=None, now=ts)

            for row in stale_rows:
                mode = str(row.get("mode") or "")
                block_id = str(row["id"])
                ip = str(row["ip"])

                if mode != "active_windows_firewall":
                    self.store.mark_block_released(
                        block_id,
                        status="rolled_back",
                        released_at=ts,
                        release_reason="startup_reconcile",
                    )
                    reconciled_count += 1
                    continue

                err_msg = self._delete_recovery_rules(ip)

                if err_msg is None:
                    self.store.mark_block_released(
                        block_id,
                        status="rolled_back",
                        released_at=ts,
                        release_reason="startup_reconcile",
                    )
                    reconciled_count += 1
                else:
                    logger.warning(
                        "Startup recovery failed to delete stale firewall rule for %s (%s): %s",
                        ip,
                        block_id,
                        err_msg,
                    )
                    warnings.append(
                        {
                            "block_id": block_id,
                            "ip": ip,
                            "mode": mode,
                            "error": err_msg,
                        }
                    )
                    failed_ips.append(ip)

            self.startup_recovery_warnings = warnings

        return {
            "reconciled_count": reconciled_count,
            "failed_count": len(failed_ips),
            "failed_ips": failed_ips,
        }

    def set_mode(
        self,
        new_mode: str,
        *,
        now: Optional[float] = None,
    ) -> tuple[Dict[str, Any], int]:
        ts = float(now if now is not None else time.time())
        with self._enforcement_lock:
            if new_mode not in self.available_modes:
                raise ValueError(f"Mode {new_mode!r} is unavailable.")
            if self.gateway:
                rolled_back_count = self.gateway.set_mode(new_mode, ts)
                status_payload = self.build_status_payload()
                self.broadcaster.emit_sync(
                    "mode_changed",
                    {"mode": self.gateway.mode, "rolled_back_count": rolled_back_count,
                     "status": status_payload},
                )
                return status_payload, rolled_back_count
            try:
                previous_mode = self.guardrails.mode
                rolled_back = self.guardrails.set_mode(new_mode, now=ts)
            except RollbackFailedError as exc:
                for blk in exc.rolled_back:
                    self.store.mark_block_released(
                        blk.id,
                        status="rolled_back",
                        released_at=blk.released_at or ts,
                        release_reason="mode_change",
                    )
                    self.broadcaster.emit_sync("block_unblocked", blk.to_block_record(now=ts))
                raise
            if previous_mode != self.guardrails.mode:
                self.policy_engine.reset()
            for blk in rolled_back:
                self.store.mark_block_released(
                    blk.id,
                    status="rolled_back",
                    released_at=blk.released_at or ts,
                    release_reason="mode_change",
                )
            status_payload = self.build_status_payload()
            current_mode = self.guardrails.mode
        rolled_back_count = len(rolled_back)
        self.broadcaster.emit_sync(
            "mode_changed",
            {
                "mode": current_mode,
                "rolled_back_count": rolled_back_count,
                "status": status_payload,
            },
        )
        return status_payload, rolled_back_count

    def unblock_ip(
        self,
        norm_ip: str,
        *,
        reason: str = "manual_unblock",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = float(now if now is not None else time.time())
        block_record: Optional[Dict[str, Any]] = None
        with self._enforcement_lock:
            recovery_rows = [
                row for row in self.startup_recovery_warnings if row.get("ip") == norm_ip
            ]
            if recovery_rows:
                error = self._delete_recovery_rules(norm_ip)
                success = error is None
                message = error or reason
                if success:
                    for row in recovery_rows:
                        self.store.mark_block_released(
                            row["block_id"], status="unblocked", released_at=ts, release_reason=reason,
                        )
                    self.startup_recovery_warnings = [
                        row for row in self.startup_recovery_warnings if row.get("ip") != norm_ip
                    ]
                else:
                    for row in recovery_rows:
                        row["error"] = error
            else:
                outcome = self.guardrails.unblock_ip(norm_ip, reason=reason, now=ts)
                success = outcome.execution_status == "unblocked"
                message = outcome.reason
                if success and outcome.block is not None:
                    self.store.mark_block_released(
                        outcome.block.id, status="unblocked", released_at=ts, release_reason=reason,
                    )
                    block_record = outcome.block.to_block_record(now=ts)
            active_count = self.store.get_metrics()["active_blocks"]
        if success and block_record is not None:
            self.broadcaster.emit_sync("block_unblocked", block_record)
        return {
            "success": success,
            "ip": norm_ip,
            "status": "unblocked" if success else "failed",
            "message": message,
            "active_count": active_count,
        }

    def expire_due_blocks(
        self, *, now: Optional[float] = None, ip: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())
        expired_records: List[Dict[str, Any]] = []
        with self._enforcement_lock:
            if self.gateway:
                return self.gateway.cleanup(ts, reason="expired", due_only=True)
            expired = self.guardrails.expire_due(now=ts, ip=ip)
            for blk in expired:
                self.store.mark_block_released(
                    blk.id,
                    status="expired",
                    released_at=blk.released_at or ts,
                    release_reason=blk.release_reason or "ttl_expired",
                )
                expired_records.append(blk.to_block_record(now=ts))
        return expired_records

    def rollback_all_blocks(
        self,
        *,
        reason: str = "shutdown",
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())
        rolled_back_records: List[Dict[str, Any]] = []
        with self._enforcement_lock:
            if self.gateway:
                return self.gateway.cleanup(ts, reason=reason)
            rolled_back = self.guardrails.rollback_all(reason=reason, now=ts)
            for blk in rolled_back:
                self.store.mark_block_released(
                    blk.id,
                    status="rolled_back",
                    released_at=blk.released_at or ts,
                    release_reason=reason,
                )
                rolled_back_records.append(blk.to_block_record(now=ts))
        return rolled_back_records

    def process_ids_event(
        self,
        raw_payload: Mapping[str, Any],
        *,
        now: Optional[float] = None,
        _trusted_sensor: bool = False,
    ) -> Dict[str, Any]:
        ts = float(now if now is not None else time.time())
        event = IDSAlertEvent.from_aegis_record(raw_payload)
        origin_raw = raw_payload.get("origin")
        origin = str(origin_raw).strip() if origin_raw is not None else None
        if origin == "":
            origin = None

        capture_id = capture_event_id(raw_payload) if (
            self.gateway and _trusted_sensor and origin == "live"
        ) else None
        source_id = capture_id
        if source_id is None and event.event_id is not None:
            source_id = f"ids:{event.event_id}"
        alert_id = source_id or str(uuid.uuid4())
        capture_evidence = raw_payload.get("capture_evidence")
        event_timestamp = event.timestamp
        if capture_id and isinstance(capture_evidence, Mapping):
            first_packet = capture_evidence.get("first_packet_at")
            if type(first_packet) in (float, int) and 0 < first_packet <= ts + 1:
                event_timestamp = first_packet
        alert_record = {
            "id": alert_id,
            "received_at": ts,
            "event_timestamp": event_timestamp,
            "src_ip": event.src_ip,
            "src_port": event.src_port,
            "dst_ip": event.dst_ip,
            "dst_port": event.dst_port,
            "protocol": event.protocol,
            "tier": event.tier,
            "status": event.status,
            "attack_score": float(event.attack_score),
            "novelty_score": event.novelty_score,
            "alert": bool(event.alert),
            "model": raw_payload.get("model"),
            "policy": event.policy,
            "origin": origin,
            "raw_json": dict(raw_payload),
        }
        if self.store.record_alert(alert_record, deduplicate=source_id is not None) is None:
            return {"execution_status": "duplicate", "alert_id": alert_id, "block": None}

        alert_public = {
            "id": alert_id,
            "received_at": ts,
            "src_ip": event.src_ip,
            "src_port": event.src_port,
            "dst_ip": event.dst_ip,
            "dst_port": event.dst_port,
            "protocol": event.protocol,
            "tier": event.tier,
            "status": event.status,
            "attack_score": float(event.attack_score),
            "novelty_score": event.novelty_score,
            "alert": event.alert,
            "latency_ms": event.latency_ms,
            "origin": origin,
        }
        self.broadcaster.emit_sync("alert_ingested", alert_public)

        if self.gateway:
            with self._enforcement_lock:
                decision_record, lease = self.gateway.decide(
                    event, raw_payload, alert_id, trusted=_trusted_sensor,
                    now=time.time() if now is None else ts,
                )
            self.broadcaster.emit_sync("ips_decision", decision_record)
            self._update_ids_link(last_event_at=ts)
            return {
                "alert": alert_public,
                "decision": decision_record,
                "execution_status": decision_record["execution_status"],
                "block": lease,
            }

        block_record: Optional[Dict[str, Any]] = None
        block_ws_type: Optional[str] = None
        with self._enforcement_lock:
            windows_active = self.guardrails.mode == "active_windows_firewall"
            if windows_active and not self.windows_is_injected and (
                not _trusted_sensor or origin != "live"
                or (event.tier != "none" and raw_payload.get("alert") is not True)
            ):
                decision = self.policy_engine.evaluate(
                    event.model_copy(update={"tier": "novel_anomaly"}), now=ts, origin=origin,
                )
                decision.tier = event.tier
                decision.reason = "windows_requires_live_sensor_alert"
            else:
                decision = self.policy_engine.evaluate(event, now=ts, origin=origin)
            if decision.action == "TEMP_BLOCK_IP" and decision.target_ip:
                for expired_block in self.expire_due_blocks(now=ts, ip=decision.target_ip):
                    self.broadcaster.emit_sync("block_expired", expired_block)

            def record_intent(block):
                record = block.to_block_record(now=ts)
                record["reason"] = "awaiting_enforcement"
                self.store.upsert_active_block(record)

            outcome = self.guardrails.apply_decision(decision, now=ts, record_intent=record_intent)

            resolved_reason = (
                outcome.reason
                if outcome.execution_status
                in ("blocked_by_guard", "monitor_only_suppressed", "failed")
                else decision.reason
            )

            decision_record = {
                "decision_id": decision.decision_id,
                "alert_id": alert_id,
                "timestamp": decision.timestamp,
                "mode": self.guardrails.mode,
                "action": decision.action,
                "execution_status": outcome.execution_status,
                "tier": decision.tier,
                "target_ip": decision.target_ip,
                "src_port": decision.src_port,
                "dst_ip": decision.dst_ip,
                "dst_port": decision.dst_port,
                "protocol": decision.protocol,
                "attack_score": float(decision.attack_score),
                "novelty_score": decision.novelty_score,
                "ttl_sec": int(decision.ttl_sec),
                "rolling_alert_count": int(decision.rolling_alert_count),
                "reason": resolved_reason,
                "origin": decision.origin,
            }
            if outcome.block is not None:
                record = outcome.block.to_block_record(now=ts)
                self.store.upsert_active_block(record)
                if record["status"] == "active":
                    block_record = record
                    block_ws_type = (
                        "block_refreshed" if outcome.execution_status == "refreshed" else "block_created"
                    )
            self.store.record_decision(decision_record)

        if block_record is not None and block_ws_type is not None:
            self.broadcaster.emit_sync(block_ws_type, block_record)
        self.broadcaster.emit_sync("ips_decision", decision_record)
        self._update_ids_link(last_event_at=ts)

        return {
            "alert": alert_public,
            "decision": decision_record,
            "execution_status": outcome.execution_status,
            "block": block_record,
        }

    def handle_ws_message(self, raw_text: str, *, trusted_sensor: bool = False) -> None:
        """Parse and dispatch a single upstream IDS WebSocket frame safely."""
        try:
            frame = json.loads(raw_text)
            if not isinstance(frame, Mapping):
                raise ValueError("WebSocket frame must be a JSON object")
            event_type = str(frame.get("type") or "")
            data = frame.get("data")
            now = time.time()

            if event_type == "snapshot":
                if isinstance(data, Mapping):
                    self._update_ids_link(
                        last_event_at=now,
                        upstream_model=data.get("model"),
                        upstream_monitoring=data.get("monitoring"),
                    )
            elif event_type == "flow_scored":
                if not isinstance(data, Mapping):
                    raise ValueError("flow_scored data must be a JSON object")
                self.process_ids_event(data, _trusted_sensor=trusted_sensor)
            elif event_type == "stats_tick":
                if isinstance(data, Mapping):
                    self._update_ids_link(
                        last_event_at=now,
                        last_heartbeat=data.get("last_heartbeat") or now,
                        upstream_monitoring=data,
                    )
            elif event_type == "monitoring_status":
                self._update_ids_link(last_event_at=now, upstream_monitoring=data)
            elif event_type == "model_status":
                self._update_ids_link(last_event_at=now, upstream_model=data)
            elif event_type in ("simulation_status", "simulation_log"):
                self._update_ids_link(last_event_at=now)
        except Exception as exc:
            self._update_ids_link(last_error=str(exc))
            logger.warning("Isolated upstream IDS frame error: %s", exc)


def create_app(
    *,
    db_path: Optional[Union[Path, str]] = None,
    ids_ws_url: str = DEFAULT_IDS_WS_URL,
    enable_ids_subscriber: bool = True,
    outputs_dir: Optional[Union[Path, str]] = None,
    enforcer_factory: Optional[Callable[[IPSMode], BaseEnforcer]] = None,
    policy_config: Optional[PolicyConfig] = None,
    protected_ips: Optional[Sequence[str]] = None,
    gateway_config: Optional[GatewayConfig] = None,
    gateway_backend: Optional[GatewayBackend] = None,
    enable_gateway: bool = False,
) -> FastAPI:
    """Create and configure a standalone FastAPI application for the IPS sidecar."""
    runtime = SidecarRuntime(
        db_path=db_path,
        ids_ws_url=ids_ws_url,
        enable_ids_subscriber=enable_ids_subscriber,
        outputs_dir=outputs_dir,
        enforcer_factory=enforcer_factory,
        policy_config=policy_config,
        protected_ips=protected_ips,
        gateway_config=gateway_config,
        gateway_backend=gateway_backend,
        enable_gateway=enable_gateway,
    )

    stop_event = asyncio.Event()

    async def _sleep_or_stop(delay: float) -> bool:
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
            return True
        except asyncio.TimeoutError:
            return False

    async def _run_runtime(function, *args, **kwargs):
        worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            await worker
            raise

    async def _ttl_expiry_loop() -> None:
        while not stop_event.is_set():
            try:
                if await _sleep_or_stop(1.0):
                    break
                now = time.time()
                expired_records = await _run_runtime(runtime.expire_due_blocks, now=now)
                for block_dict in expired_records:
                    await runtime.broadcaster.broadcast("block_expired", block_dict)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("TTL expiry loop error: %s", exc)

    async def _ids_subscriber_loop() -> None:
        backoff = 1.0
        while not stop_event.is_set():
            try:
                changed, snap = runtime._update_ids_link(state="connecting")
                if changed:
                    await runtime.broadcaster.broadcast("ids_link_status", snap)

                if runtime.gateway:
                    connection = websockets.unix_connect(
                        path=runtime.gateway.config.private_sensor_socket(),
                        uri="ws://localhost/ws/events",
                    )
                else:
                    connection = websockets.connect(runtime.ids_ws_url)
                async with connection as ws:
                    backoff = 1.0
                    changed, snap = runtime._update_ids_link(
                        state="connected",
                        reconnect_attempts=0,
                        last_error=None,
                    )
                    if changed:
                        await runtime.broadcaster.broadcast("ids_link_status", snap)

                    async for raw_msg in ws:
                        if stop_event.is_set():
                            break
                        if isinstance(raw_msg, bytes):
                            raw_text = raw_msg.decode("utf-8", errors="replace")
                        else:
                            raw_text = str(raw_msg)
                        await _run_runtime(
                            runtime.handle_ws_message, raw_text,
                            trusted_sensor=runtime.gateway is not None or runtime.windows_enabled,
                        )

                if stop_event.is_set():
                    break
                attempts = int(runtime.get_ids_link_snapshot().get("reconnect_attempts") or 0) + 1
                changed, snap = runtime._update_ids_link(
                    state="disconnected",
                    reconnect_attempts=attempts,
                    last_error="upstream_closed",
                )
                if changed:
                    await runtime.broadcaster.broadcast("ids_link_status", snap)
                if await _sleep_or_stop(backoff):
                    break
                backoff = min(15.0, backoff * 2.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if stop_event.is_set():
                    break
                attempts = int(runtime.get_ids_link_snapshot().get("reconnect_attempts") or 0) + 1
                changed, snap = runtime._update_ids_link(
                    state="disconnected",
                    reconnect_attempts=attempts,
                    last_error=str(exc),
                )
                if changed:
                    await runtime.broadcaster.broadcast("ids_link_status", snap)
                if await _sleep_or_stop(backoff):
                    break
                backoff = min(15.0, backoff * 2.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        with runtime.gateway_writer_lock():
            stop_event.clear()
            runtime.broadcaster.attach_loop(asyncio.get_running_loop())
            tasks: List[asyncio.Task[Any]] = []
            try:
                await _run_runtime(runtime.store.init_db)
                await _run_runtime(runtime.reconcile_startup_blocks)
                try:
                    await _run_runtime(scan_cage_outputs, runtime.outputs_dir, runtime.store)
                except Exception as exc:
                    logger.warning("Initial CAGE outputs scan failed: %s", exc)

                tasks.append(asyncio.create_task(_ttl_expiry_loop()))
                if runtime.enable_ids_subscriber:
                    tasks.append(asyncio.create_task(_ids_subscriber_loop()))
                yield
            finally:
                stop_event.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                try:
                    if tasks:
                        await _run_runtime(runtime.rollback_all_blocks, reason="shutdown")
                finally:
                    runtime.store.close()

    app_instance = FastAPI(
        title="AEGIS Live Host IPS Sidecar",
        version=SIDECAR_VERSION,
        lifespan=lifespan,
    )
    app_instance.state.sidecar = runtime
    app_instance.state.process_ids_event = runtime.process_ids_event

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app_instance.middleware("http")
    async def validate_local_origin(request: Request, call_next):
        if runtime.gateway and not runtime.gateway_is_injected and _is_tcp_connection(request.scope):
            return JSONResponse(status_code=403, content={"detail": "Use the private IPS Unix socket."})
        origin = request.headers.get("origin")
        if origin and not ALLOWED_ORIGIN_RE.match(origin):
            return JSONResponse(status_code=403, content={"detail": "Forbidden external origin"})
        return await call_next(request)

    @app_instance.get("/", response_model=None)
    def serve_dashboard():
        if DASHBOARD_HTML.is_file():
            return FileResponse(DASHBOARD_HTML)
        return HTMLResponse(
            status_code=503,
            content=(
                "<html><body style='font-family:sans-serif;padding:2rem;background:#0b0f14;color:#e6edf3'>"
                "<h2>AEGIS IPS Dashboard Not Found</h2>"
                "<p>Expected <code>IPS/dashboard/index.html</code>. "
                "Sidecar API is active at <a href='/api/ips/status' style='color:#3b82f6'>/api/ips/status</a>.</p>"
                "</body></html>"
            ),
        )

    @app_instance.get("/api/ips/status")
    def api_ips_status() -> Dict[str, Any]:
        return runtime.build_status_payload()

    @app_instance.post("/api/ips/mode")
    def api_ips_mode(req: ModeChangeRequest) -> Dict[str, Any]:
        mode_raw = str(req.mode).strip()
        if mode_raw not in runtime.available_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mode {mode_raw!r}; expected one of {runtime.available_modes}",
            )
        try:
            status_payload, rolled_back_count = runtime.set_mode(mode_raw)
        except (RollbackFailedError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {**status_payload, "rolled_back_count": rolled_back_count}

    @app_instance.get("/api/ips/blocks")
    def api_ips_blocks(active_only: bool = False, limit: int = 200) -> Dict[str, Any]:
        lim = max(1, min(int(limit), 2000))
        with runtime._enforcement_lock:
            blocks = runtime.store.list_blocks(active_only=active_only, limit=lim)
            active_count = runtime.store.get_metrics()["active_blocks"]
        return {"blocks": blocks, "active_count": active_count}

    @app_instance.post("/api/ips/unblock")
    def api_ips_unblock(req: UnblockRequest) -> Dict[str, Any]:
        if runtime.gateway:
            raise HTTPException(status_code=409, detail="Use gateway lease rollback.")
        try:
            norm_ip = validate_ip(req.ip)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        return runtime.unblock_ip(norm_ip, reason=req.reason)

    @app_instance.get("/api/ips/gateway/leases")
    def api_gateway_leases(open_only: bool = True, limit: int = 200) -> Dict[str, Any]:
        if not runtime.gateway:
            raise HTTPException(status_code=404, detail="Gateway deployment is unavailable.")
        records = runtime.store.list_gateway_leases(open_only=open_only, limit=max(1, min(2000, limit)))
        return {"leases": records}

    @app_instance.post("/api/ips/gateway/rollback")
    def api_gateway_rollback(req: GatewayRollbackRequest) -> Dict[str, Any]:
        if not runtime.gateway or not runtime.gateway.enabled:
            raise HTTPException(status_code=409, detail="Gateway deployment opt-in is required.")
        with runtime._enforcement_lock:
            released = runtime.gateway.cleanup(time.time(), reason="manual_rollback", lease_id=req.lease_id)
            if req.lease_id in runtime.gateway.recovery_errors:
                raise HTTPException(status_code=409, detail=runtime.gateway.recovery_errors[req.lease_id])
        return {"released": released}

    @app_instance.get("/api/ips/decisions")
    def api_ips_decisions(limit: int = 200, action: Optional[str] = None) -> Dict[str, Any]:
        lim = max(1, min(int(limit), 2000))
        decisions = runtime.store.list_decisions(limit=lim, action=action)
        metrics = runtime.store.get_metrics()
        return {
            "decisions": decisions,
            "counts": {
                "total": metrics["total_decisions"],
                "by_action": metrics["decisions_by_action"],
                "by_execution_status": metrics["decisions_by_execution"],
                "by_tier": metrics["decisions_by_tier"],
            },
        }

    @app_instance.get("/api/ips/allowlist")
    def api_ips_allowlist_get() -> Dict[str, Any]:
        return {
            "allowlist": runtime.guardrails.list_allowlist(),
            "protected_ports": runtime.guardrails.get_protected_ports(),
        }

    @app_instance.post("/api/ips/allowlist")
    def api_ips_allowlist_add(req: AllowlistAddRequest) -> Dict[str, Any]:
        try:
            added = runtime.guardrails.add_manual_allowlist(req.entry, note=req.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "added": added.model_dump(),
            "allowlist": runtime.guardrails.list_allowlist(),
            "protected_ports": runtime.guardrails.get_protected_ports(),
        }

    @app_instance.delete("/api/ips/allowlist")
    def api_ips_allowlist_delete(
        entry: Optional[str] = Query(default=None),
        body: Optional[AllowlistDeleteRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        target_entry = entry if entry is not None else (body.entry if body is not None else None)
        if not target_entry or not str(target_entry).strip():
            raise HTTPException(status_code=400, detail="Missing allowlist entry to delete")
        try:
            removed = runtime.guardrails.remove_manual_allowlist(str(target_entry))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "removed": removed.model_dump(),
            "allowlist": runtime.guardrails.list_allowlist(),
            "protected_ports": runtime.guardrails.get_protected_ports(),
        }

    @app_instance.get("/api/ips/cage-runs")
    def api_ips_cage_runs() -> Dict[str, Any]:
        return scan_cage_outputs(runtime.outputs_dir, runtime.store)

    @app_instance.websocket("/ws/ips")
    async def ws_ips(websocket: WebSocket):
        if runtime.gateway and not runtime.gateway_is_injected and _is_tcp_connection(websocket.scope):
            await websocket.close(code=1008)
            return
        origin = websocket.headers.get("origin")
        if origin and not ALLOWED_ORIGIN_RE.match(origin):
            await websocket.close(code=1008)
            return
        await runtime.broadcaster.connect(websocket)
        try:
            with runtime._enforcement_lock:
                snapshot_payload = {
                    "status": runtime.build_status_payload(),
                    "blocks": runtime.store.list_blocks(active_only=False, limit=200),
                    "decisions": runtime.store.list_decisions(limit=200),
                    "allowlist": runtime.guardrails.list_allowlist(),
                    "protected_ports": runtime.guardrails.get_protected_ports(),
                }
            await websocket.send_json(
                {
                    "type": "ips_snapshot",
                    "data": snapshot_payload,
                }
            )
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            runtime.broadcaster.disconnect(websocket)
        except Exception:
            runtime.broadcaster.disconnect(websocket)

    return app_instance


app = create_app(
    db_path=os.environ.get("AEGIS_IPS_DB_PATH"),
    gateway_config=load_gateway_config(),
    enable_gateway=os.environ.get("AEGIS_IPS_ENABLE_GATEWAY") == "1",
)
