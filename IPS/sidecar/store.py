"""Thread-safe SQLite persistence layer for the AEGIS Host IPS Sidecar."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")
DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "outputs" / "ips_sidecar.db"


class IPSStore:
    """Thread-safe SQLite store initialized from portable SQLite/PostgreSQL DDL."""

    def __init__(self, db_path: Optional[Union[Path, str]] = None) -> None:
        self._lock = threading.RLock()
        if db_path is None:
            resolved_path: Union[Path, str] = DEFAULT_DB_PATH
        else:
            resolved_path = db_path

        self.is_memory = str(resolved_path) == ":memory:"
        if not self.is_memory:
            path_obj = Path(resolved_path)
            self.db_path = str(path_obj)
        else:
            self.db_path = ":memory:"

        self._conn: Optional[sqlite3.Connection] = None
        self._initialized = False

    def _ensure_conn_locked(self, *, init_schema: bool = True) -> sqlite3.Connection:
        if self._conn is None:
            if not self.is_memory:
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            if not self.is_memory:
                conn.execute("PRAGMA journal_mode=WAL;")
            self._conn = conn
        if init_schema and not self._initialized:
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            self._conn.executescript(schema_sql)
            self._conn.commit()
            self._initialized = True
        return self._conn

    def init_db(self) -> None:
        with self._lock:
            self._initialized = False
            self._ensure_conn_locked(init_schema=True)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._initialized = False

    def record_alert(self, alert_dict: Mapping[str, Any], *, deduplicate: bool = False) -> str | None:
        alert_id = str(alert_dict.get("id") or uuid.uuid4())
        received_at = float(alert_dict.get("received_at") or time.time())
        raw_json = alert_dict.get("raw_json")
        if raw_json is not None and not isinstance(raw_json, str):
            raw_json = json.dumps(raw_json, default=str)

        with self._lock:
            conn = self._ensure_conn_locked()
            conflict = "ON CONFLICT (id) DO NOTHING" if deduplicate else ""
            cursor = conn.execute(
                """
                INSERT INTO ingested_alerts (
                    id, received_at, event_timestamp, src_ip, src_port, dst_ip, dst_port,
                    protocol, tier, status, attack_score, novelty_score, alert,
                    model, policy, origin, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """ + conflict,
                (
                    alert_id,
                    received_at,
                    alert_dict.get("event_timestamp"),
                    alert_dict.get("src_ip"),
                    alert_dict.get("src_port"),
                    alert_dict.get("dst_ip"),
                    alert_dict.get("dst_port"),
                    alert_dict.get("protocol"),
                    str(alert_dict.get("tier") or "none"),
                    str(alert_dict.get("status") or "benign"),
                    float(alert_dict.get("attack_score") or 0.0),
                    alert_dict.get("novelty_score"),
                    1 if alert_dict.get("alert") else 0,
                    alert_dict.get("model"),
                    alert_dict.get("policy"),
                    alert_dict.get("origin"),
                    raw_json,
                ),
            )
            conn.commit()
            return alert_id if cursor.rowcount == 1 else None

    def plan_gateway_lease(self, lease: Mapping[str, Any]) -> bool:
        with self._lock:
            conn = self._ensure_conn_locked()
            cursor = conn.execute(
                """
                INSERT INTO gateway_leases (
                    id, decision_id, src_ip, dst_ip, dst_port, status,
                    created_at, expires_at, updated_at, detail
                ) VALUES (?, ?, ?, ?, ?, 'planned', ?, ?, ?, 'awaiting_nft')
                ON CONFLICT DO NOTHING
                """,
                (
                    lease["id"], lease["decision_id"], lease["src_ip"], lease["dst_ip"],
                    lease["dst_port"], lease["created_at"], lease["expires_at"], lease["created_at"],
                ),
            )
            conn.commit()
            return cursor.rowcount == 1

    def update_gateway_result(
        self, decision_id: str, status: str, detail: str, now: float, *, lease_id: str | None = None,
    ) -> None:
        with self._lock:
            conn = self._ensure_conn_locked()
            with conn:
                conn.execute(
                    "UPDATE ips_decisions SET execution_status = ?, reason = ? WHERE id = ?",
                    (status, detail, decision_id),
                )
                if lease_id:
                    conn.execute(
                        "UPDATE gateway_leases SET status = ?, detail = ?, updated_at = ? WHERE id = ?",
                        (status, detail, now, lease_id),
                    )

    def release_gateway_lease(self, lease_id: str, status: str, detail: str, now: float) -> None:
        with self._lock:
            conn = self._ensure_conn_locked()
            with conn:
                lease = conn.execute(
                    "SELECT status, decision_id FROM gateway_leases WHERE id = ?", (lease_id,),
                ).fetchone()
                conn.execute(
                    "UPDATE gateway_leases SET status = ?, detail = ?, updated_at = ? WHERE id = ?",
                    (status, detail, now, lease_id),
                )
                if lease["status"] in ("planned", "uncertain"):
                    conn.execute(
                        "UPDATE ips_decisions SET execution_status = ?, reason = ? WHERE id = ?",
                        ("reconciled_uncertain", detail, lease["decision_id"]),
                    )

    def list_gateway_leases(self, *, open_only: bool = True, limit: int | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM gateway_leases"
        if open_only:
            query += " WHERE status IN ('planned', 'applied', 'uncertain')"
        query += " ORDER BY created_at DESC"
        args = ()
        if limit is not None:
            query += " LIMIT ?"
            args = (limit,)
        with self._lock:
            rows = self._ensure_conn_locked().execute(query, args).fetchall()
        return [dict(row) for row in rows]

    def settle_unstarted_gateway_decisions(self) -> None:
        with self._lock:
            conn = self._ensure_conn_locked()
            with conn:
                conn.execute(
                    """
                    UPDATE ips_decisions SET execution_status = 'failed', reason = 'interrupted_before_intent'
                    WHERE mode = 'active_nftables_gateway' AND execution_status = 'planned'
                      AND NOT EXISTS (SELECT 1 FROM gateway_leases WHERE decision_id = ips_decisions.id)
                    """,
                )

    def record_decision(self, decision_dict: Mapping[str, Any]) -> str:
        decision_id = str(
            decision_dict.get("decision_id") or decision_dict.get("id") or uuid.uuid4()
        )
        created_at = float(
            decision_dict.get("timestamp") or decision_dict.get("created_at") or time.time()
        )
        with self._lock:
            conn = self._ensure_conn_locked()
            conn.execute(
                """
                INSERT INTO ips_decisions (
                    id, alert_id, created_at, mode, action, execution_status, tier,
                    target_ip, src_port, dst_ip, dst_port, protocol, attack_score,
                    novelty_score, ttl_sec, rolling_alert_count, reason, origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision_id,
                    decision_dict.get("alert_id"),
                    created_at,
                    str(decision_dict.get("mode") or "dry_run"),
                    str(decision_dict.get("action") or "ALLOW"),
                    str(decision_dict.get("execution_status") or "allowed"),
                    str(decision_dict.get("tier") or "none"),
                    decision_dict.get("target_ip"),
                    decision_dict.get("src_port"),
                    decision_dict.get("dst_ip"),
                    decision_dict.get("dst_port"),
                    decision_dict.get("protocol"),
                    float(decision_dict.get("attack_score") or 0.0),
                    decision_dict.get("novelty_score"),
                    int(decision_dict.get("ttl_sec") or 0),
                    int(decision_dict.get("rolling_alert_count") or 0),
                    str(decision_dict.get("reason") or ""),
                    decision_dict.get("origin"),
                ),
            )
            conn.commit()
        return decision_id

    def upsert_active_block(self, block_dict: Mapping[str, Any]) -> str:
        block_id = str(block_dict.get("id") or uuid.uuid4())
        rule_names = block_dict.get("rule_names") or []
        if isinstance(rule_names, str):
            rule_names_json = rule_names
        else:
            rule_names_json = json.dumps(list(rule_names))

        with self._lock:
            conn = self._ensure_conn_locked()
            conn.execute(
                """
                INSERT INTO ip_blocks (
                    id, ip, mode, status, rule_names_json, reason, tier, ttl_sec,
                    created_at, expires_at, released_at, release_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    mode = excluded.mode,
                    status = excluded.status,
                    rule_names_json = excluded.rule_names_json,
                    reason = excluded.reason,
                    tier = excluded.tier,
                    ttl_sec = excluded.ttl_sec,
                    expires_at = excluded.expires_at,
                    released_at = excluded.released_at,
                    release_reason = excluded.release_reason
                """,
                (
                    block_id,
                    str(block_dict["ip"]),
                    str(block_dict.get("mode") or "dry_run"),
                    str(block_dict.get("status") or "active"),
                    rule_names_json,
                    str(block_dict.get("reason") or ""),
                    str(block_dict.get("tier") or "known_threat"),
                    int(block_dict.get("ttl_sec") or 300),
                    float(block_dict.get("created_at") or time.time()),
                    float(block_dict.get("expires_at") or time.time()),
                    block_dict.get("released_at"),
                    block_dict.get("release_reason"),
                ),
            )
            conn.commit()
        return block_id

    def mark_block_released(
        self,
        ip_or_id: str,
        *,
        status: str,
        released_at: Optional[float] = None,
        release_reason: str = "",
    ) -> int:
        ts = float(released_at if released_at is not None else time.time())
        with self._lock:
            conn = self._ensure_conn_locked()
            cur = conn.execute(
                """
                UPDATE ip_blocks
                SET status = ?, released_at = ?, release_reason = ?
                WHERE (ip = ? OR id = ?) AND status = 'active'
                """,
                (str(status), ts, str(release_reason), str(ip_or_id), str(ip_or_id)),
            )
            conn.commit()
            return int(cur.rowcount)

    def reconcile_stale_active_blocks(self, *, now: Optional[float] = None) -> int:
        ts = float(now if now is not None else time.time())
        with self._lock:
            conn = self._ensure_conn_locked()
            cur = conn.execute(
                """
                UPDATE ip_blocks
                SET status = 'rolled_back',
                    released_at = ?,
                    release_reason = 'startup_reconcile'
                WHERE status = 'active'
                """,
                (ts,),
            )
            conn.commit()
            return int(cur.rowcount)

    def list_blocks(
        self,
        *,
        active_only: bool = False,
        limit: Optional[int] = 200,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())
        query = "SELECT * FROM ip_blocks"
        params: List[Any] = []
        if active_only:
            query += " WHERE status = 'active'"
        query += " ORDER BY created_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(max(1, min(int(limit), 2000)))

        with self._lock:
            conn = self._ensure_conn_locked()
            rows = conn.execute(query, params).fetchall()

        result: List[Dict[str, Any]] = []
        for row in rows:
            try:
                rule_names = json.loads(row["rule_names_json"] or "[]")
            except Exception:
                rule_names = []
            status = str(row["status"])
            expires_at = float(row["expires_at"])
            remaining_sec = (
                round(max(0.0, expires_at - ts), 3) if status == "active" else 0.0
            )
            result.append(
                {
                    "id": row["id"],
                    "ip": row["ip"],
                    "mode": row["mode"],
                    "status": status,
                    "rule_names": list(rule_names),
                    "reason": row["reason"],
                    "tier": row["tier"],
                    "ttl_sec": int(row["ttl_sec"]),
                    "created_at": float(row["created_at"]),
                    "expires_at": expires_at,
                    "remaining_sec": remaining_sec,
                    "released_at": row["released_at"],
                    "release_reason": row["release_reason"],
                }
            )
        return result

    def list_decisions(
        self,
        *,
        limit: int = 200,
        action: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        lim = max(1, min(int(limit), 2000))
        query = "SELECT * FROM ips_decisions"
        params: List[Any] = []
        if action:
            query += " WHERE action = ?"
            params.append(str(action))
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(lim)

        with self._lock:
            conn = self._ensure_conn_locked()
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "decision_id": row["id"],
                "alert_id": row["alert_id"],
                "timestamp": float(row["created_at"]),
                "mode": row["mode"],
                "action": row["action"],
                "execution_status": row["execution_status"],
                "tier": row["tier"],
                "target_ip": row["target_ip"],
                "src_port": row["src_port"],
                "dst_ip": row["dst_ip"],
                "dst_port": row["dst_port"],
                "protocol": row["protocol"],
                "attack_score": float(row["attack_score"]),
                "novelty_score": row["novelty_score"],
                "ttl_sec": int(row["ttl_sec"]),
                "rolling_alert_count": int(row["rolling_alert_count"]),
                "reason": row["reason"],
                "origin": row["origin"],
            }
            for row in rows
        ]

    def list_alerts(self, *, limit: int = 200) -> List[Dict[str, Any]]:
        lim = max(1, min(int(limit), 2000))
        with self._lock:
            conn = self._ensure_conn_locked()
            rows = conn.execute(
                "SELECT * FROM ingested_alerts ORDER BY received_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "received_at": float(row["received_at"]),
                "event_timestamp": row["event_timestamp"],
                "src_ip": row["src_ip"],
                "src_port": row["src_port"],
                "dst_ip": row["dst_ip"],
                "dst_port": row["dst_port"],
                "protocol": row["protocol"],
                "tier": row["tier"],
                "status": row["status"],
                "attack_score": float(row["attack_score"]),
                "novelty_score": row["novelty_score"],
                "alert": bool(row["alert"]),
                "model": row["model"],
                "policy": row["policy"],
                "origin": row["origin"],
            }
            for row in rows
        ]

    def upsert_cage_run(self, run_dict: Mapping[str, Any]) -> str:
        run_id = str(run_dict.get("id") or uuid.uuid4())
        summary_json = run_dict.get("summary_json")
        if summary_json is None:
            summary_json = json.dumps(run_dict.get("summary") or {}, default=str)
        elif not isinstance(summary_json, str):
            summary_json = json.dumps(summary_json, default=str)

        with self._lock:
            conn = self._ensure_conn_locked()
            conn.execute(
                """
                INSERT INTO cage_runs (
                    id, run_name, source_path, env_backend, red_agent, reward_mode,
                    agent_name, use_ids_bridge, mean_reward, mean_standard_reward,
                    compromise_rate, restoration_disruption_rate,
                    mean_service_availability, mean_response_latency_ms,
                    summary_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    run_name = excluded.run_name,
                    source_path = excluded.source_path,
                    env_backend = excluded.env_backend,
                    red_agent = excluded.red_agent,
                    reward_mode = excluded.reward_mode,
                    agent_name = excluded.agent_name,
                    use_ids_bridge = excluded.use_ids_bridge,
                    mean_reward = excluded.mean_reward,
                    mean_standard_reward = excluded.mean_standard_reward,
                    compromise_rate = excluded.compromise_rate,
                    restoration_disruption_rate = excluded.restoration_disruption_rate,
                    mean_service_availability = excluded.mean_service_availability,
                    mean_response_latency_ms = excluded.mean_response_latency_ms,
                    summary_json = excluded.summary_json,
                    recorded_at = excluded.recorded_at
                """,
                (
                    run_id,
                    str(run_dict.get("run_name") or ""),
                    str(run_dict.get("source_path") or ""),
                    str(run_dict.get("env_backend") or "mock"),
                    str(run_dict.get("red_agent") or "b_line"),
                    str(run_dict.get("reward_mode") or "disruption_aware"),
                    str(run_dict.get("agent_name") or ""),
                    1 if run_dict.get("use_ids_bridge") else 0,
                    run_dict.get("mean_reward"),
                    run_dict.get("mean_standard_reward"),
                    run_dict.get("compromise_rate"),
                    run_dict.get("restoration_disruption_rate"),
                    run_dict.get("mean_service_availability"),
                    run_dict.get("mean_response_latency_ms"),
                    summary_json,
                    float(run_dict.get("recorded_at") or time.time()),
                ),
            )
            conn.commit()
        return run_id

    def list_cage_runs(self, *, limit: int = 200) -> List[Dict[str, Any]]:
        lim = max(1, min(int(limit), 2000))
        with self._lock:
            conn = self._ensure_conn_locked()
            rows = conn.execute(
                "SELECT * FROM cage_runs ORDER BY recorded_at DESC LIMIT ?",
                (lim,),
            ).fetchall()

        out: List[Dict[str, Any]] = []
        for row in rows:
            try:
                summary = json.loads(row["summary_json"] or "{}")
            except Exception:
                summary = {}
            out.append(
                {
                    "id": row["id"],
                    "run_name": row["run_name"],
                    "source_path": row["source_path"],
                    "env_backend": row["env_backend"],
                    "red_agent": row["red_agent"],
                    "reward_mode": row["reward_mode"],
                    "agent_name": row["agent_name"],
                    "use_ids_bridge": bool(row["use_ids_bridge"]),
                    "mean_reward": row["mean_reward"],
                    "mean_standard_reward": row["mean_standard_reward"],
                    "compromise_rate": row["compromise_rate"],
                    "restoration_disruption_rate": row["restoration_disruption_rate"],
                    "mean_service_availability": row["mean_service_availability"],
                    "mean_response_latency_ms": row["mean_response_latency_ms"],
                    "summary": summary,
                    "recorded_at": float(row["recorded_at"]),
                }
            )
        return out

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            conn = self._ensure_conn_locked()
            total_alerts = int(
                conn.execute("SELECT COUNT(*) FROM ingested_alerts").fetchone()[0]
            )
            total_decisions = int(
                conn.execute("SELECT COUNT(*) FROM ips_decisions").fetchone()[0]
            )
            active_blocks = int(
                conn.execute(
                    "SELECT COUNT(*) FROM ip_blocks WHERE status = 'active'"
                ).fetchone()[0]
            )
            decision_rows = conn.execute(
                "SELECT action, COUNT(*) AS cnt FROM ips_decisions GROUP BY action"
            ).fetchall()
            exec_rows = conn.execute(
                "SELECT execution_status, COUNT(*) AS cnt FROM ips_decisions GROUP BY execution_status"
            ).fetchall()
            tier_rows = conn.execute(
                "SELECT tier, COUNT(*) AS cnt FROM ips_decisions GROUP BY tier"
            ).fetchall()

        decisions_by_action = {str(r["action"]): int(r["cnt"]) for r in decision_rows}
        decisions_by_execution = {
            str(r["execution_status"]): int(r["cnt"]) for r in exec_rows
        }
        decisions_by_tier = {str(r["tier"]): int(r["cnt"]) for r in tier_rows}
        return {
            "total_alerts": total_alerts,
            "total_decisions": total_decisions,
            "active_blocks": active_blocks,
            "decisions_by_action": decisions_by_action,
            "decisions_by_execution": decisions_by_execution,
            "decisions_by_tier": decisions_by_tier,
        }
