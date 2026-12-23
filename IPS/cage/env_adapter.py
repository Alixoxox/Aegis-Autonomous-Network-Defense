"""CAGE Challenge 2 Gymnasium adapter (MockCAGEEnv + lazy CybORGCAGE2Adapter)."""

from __future__ import annotations

import inspect
import random
from contextlib import contextmanager
from threading import RLock
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Set, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from IPS.contracts.schemas import (
    AEGIS_DEFAULT_NOVELTY_THRESHOLD,
    AEGIS_DEFAULT_POLICY,
    AEGIS_DEFAULT_THRESHOLD,
    IDSAlertEvent,
)

CAGE2_HOSTS: Tuple[str, ...] = (
    "Defender",
    "Enterprise0",
    "Enterprise1",
    "Enterprise2",
    "Op_Host0",
    "Op_Host1",
    "Op_Host2",
    "Op_Server0",
    "User0",
    "User1",
    "User2",
    "User3",
    "User4",
)

HOST_TO_INDEX: Dict[str, int] = {host: idx for idx, host in enumerate(CAGE2_HOSTS)}

HOST_IP_MAP: Dict[str, str] = {
    "Defender": "10.0.0.10",
    "Enterprise0": "10.0.2.10",
    "Enterprise1": "10.0.2.11",
    "Enterprise2": "10.0.2.12",
    "Op_Host0": "10.0.3.10",
    "Op_Host1": "10.0.3.11",
    "Op_Host2": "10.0.3.12",
    "Op_Server0": "10.0.3.20",
    "User0": "10.0.1.10",
    "User1": "10.0.1.11",
    "User2": "10.0.1.12",
    "User3": "10.0.1.13",
    "User4": "10.0.1.14",
}

IP_HOST_MAP: Dict[str, str] = {ip: host for host, ip in HOST_IP_MAP.items()}

NUM_HOSTS = len(CAGE2_HOSTS)
OBS_FEATURES_PER_HOST = 4
OBS_SPACE_DIM = NUM_HOSTS * OBS_FEATURES_PER_HOST  # 52
ACTION_SPACE_SIZE = 54

_HOST_STANDARD_WEIGHTS: Dict[str, float] = {
    "Defender": 0.0,
    "User0": 0.0,
    "User1": 0.1,
    "User2": 0.1,
    "User3": 0.1,
    "User4": 0.1,
    "Op_Host0": 0.1,
    "Op_Host1": 0.1,
    "Op_Host2": 0.1,
    "Enterprise0": 1.0,
    "Enterprise1": 1.0,
    "Enterprise2": 1.0,
    "Op_Server0": 1.0,
}

_BLINE_CHAIN: Tuple[str, ...] = (
    "User0",
    "User1",
    "Enterprise0",
    "Enterprise1",
    "Enterprise2",
    "Op_Server0",
)

_MEANDER_TARGETS: Tuple[str, ...] = (
    "User1",
    "User2",
    "User3",
    "User4",
    "Enterprise0",
    "Enterprise1",
    "Enterprise2",
    "Op_Host0",
    "Op_Host1",
    "Op_Host2",
    "Op_Server0",
)


def normalize_red_agent_name(red_agent: str) -> Literal["b_line", "meander", "sleep"]:
    """Normalize Red agent aliases to canonical names ('b_line', 'meander', 'sleep')."""
    key = str(red_agent).strip().lower().replace("-", "_")
    if key in {"b_line", "b_lineagent", "bline", "blineagent"}:
        return "b_line"
    if key in {"meander", "redmeanderagent", "meanderagent"}:
        return "meander"
    if key in {"sleep", "sleepagent"}:
        return "sleep"
    raise ValueError(
        f"Unsupported red agent {red_agent!r}. Expected one of: b_line, meander, sleep."
    )


def decode_action(action_id: int) -> Tuple[str, Optional[str]]:
    """Decode Discrete(54) action ID into (verb, target_host)."""
    idx = int(action_id)
    if idx < 0 or idx >= ACTION_SPACE_SIZE:
        raise ValueError(f"action_id must be in [0, {ACTION_SPACE_SIZE - 1}], got {action_id!r}")
    if idx == 0:
        return ("Sleep", None)
    if idx == 1:
        return ("Monitor", None)
    if 2 <= idx <= 14:
        return ("Analyse", CAGE2_HOSTS[idx - 2])
    if 15 <= idx <= 27:
        return ("Remove", CAGE2_HOSTS[idx - 15])
    if 28 <= idx <= 40:
        return ("Restore", CAGE2_HOSTS[idx - 28])
    return ("Decoy", CAGE2_HOSTS[idx - 41])


def encode_action(verb: str, target_host: Optional[str] = None) -> int:
    """Encode (verb, target_host) into Discrete(54) action ID."""
    v = str(verb).strip()
    v_lower = v.lower()
    if v_lower == "sleep":
        if target_host is not None:
            raise ValueError("Sleep does not accept a target_host")
        return 0
    if v_lower == "monitor":
        if target_host is not None:
            raise ValueError("Monitor does not accept a target_host")
        return 1

    if target_host not in HOST_TO_INDEX:
        raise ValueError(f"Unknown target_host {target_host!r}; expected one of {CAGE2_HOSTS}")
    host_idx = HOST_TO_INDEX[target_host]

    if v_lower == "analyse":
        return 2 + host_idx
    if v_lower == "remove":
        return 15 + host_idx
    if v_lower == "restore":
        return 28 + host_idx
    if v_lower == "decoy" or v_lower.startswith("decoy"):
        return 41 + host_idx
    raise ValueError(f"Unsupported Blue action verb: {verb!r}")


class MockCAGEEnv(gym.Env):
    """Deterministic Gymnasium environment mirroring CAGE Challenge 2 Scenario 2."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        red_agent: str = "b_line",
        max_steps: int = 100,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.red_agent: Literal["b_line", "meander", "sleep"] = normalize_red_agent_name(red_agent)
        self.max_steps = int(max_steps)
        self._initial_seed = seed
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(OBS_SPACE_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)

        self._step_count = 0
        self._true_state: Dict[str, int] = {h: 0 for h in CAGE2_HOSTS}
        self._decoy_ttl: Dict[str, int] = {h: 0 for h in CAGE2_HOSTS}
        self._restoring_down: Dict[str, int] = {h: 0 for h in CAGE2_HOSTS}
        self._obs = np.zeros(OBS_SPACE_DIM, dtype=np.float32)
        self._op_server_impacted = False
        self._bline_scanned: Set[str] = set()
        self._meander_scanned: Set[str] = set()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        effective_seed = seed if seed is not None else self._initial_seed
        if effective_seed is not None:
            self._rng = np.random.default_rng(effective_seed)
            self._initial_seed = effective_seed

        self._step_count = 0
        self._true_state = {h: 0 for h in CAGE2_HOSTS}
        if self.red_agent in {"b_line", "meander"}:
            self._true_state["User0"] = 1
        self._decoy_ttl = {h: 0 for h in CAGE2_HOSTS}
        self._restoring_down = {h: 0 for h in CAGE2_HOSTS}
        self._obs = np.zeros(OBS_SPACE_DIM, dtype=np.float32)
        self._op_server_impacted = False
        self._bline_scanned = set()
        self._meander_scanned = set()

        info = self._build_info(
            ids_alerts=[],
            standard_reward=0.0,
            active_reward=0.0,
            restore_executed=False,
            unnecessary_restore=False,
            foothold_cleared=False,
            action_verb=None,
            target_host=None,
        )
        return self._obs.copy(), info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        verb, target_host = decode_action(action)
        self._step_count += 1
        self._op_server_impacted = False

        # Decrement transient timers
        for h in CAGE2_HOSTS:
            if self._restoring_down[h] > 0:
                self._restoring_down[h] -= 1
            if self._decoy_ttl[h] > 0:
                self._decoy_ttl[h] -= 1

        # Decay transient activity flags (+0 scan, +1 exploit) unless refreshed by Monitor/current events
        if verb != "Monitor":
            for i in range(NUM_HOSTS):
                base = 4 * i
                self._obs[base + 0] = 0.5 if self._obs[base + 0] >= 0.99 else 0.0
                self._obs[base + 1] = 0.5 if self._obs[base + 1] >= 0.99 else 0.0

        restore_executed = False
        unnecessary_restore = False
        foothold_cleared = False

        # 1. Execute Blue action
        if verb == "Analyse" and target_host is not None:
            idx = HOST_TO_INDEX[target_host]
            base = 4 * idx
            state_val = self._true_state[target_host]
            if state_val == 0:
                self._obs[base + 2] = 0.0
                self._obs[base + 3] = 0.0
            elif state_val == 1:
                self._obs[base + 2] = 1.0
                self._obs[base + 3] = 0.0
            else:
                self._obs[base + 2] = 1.0
                self._obs[base + 3] = 1.0

        elif verb == "Remove" and target_host is not None:
            idx = HOST_TO_INDEX[target_host]
            base = 4 * idx
            state_val = self._true_state[target_host]
            if state_val == 1:
                self._true_state[target_host] = 0
                self._obs[base : base + 4] = 0.0
                foothold_cleared = True
                self._bline_scanned.discard(target_host)
                self._meander_scanned.discard(target_host)
            elif state_val == 2:
                # Privileged persistence: Remove fails and reveals confirmed priv
                self._obs[base + 2] = 1.0
                self._obs[base + 3] = 1.0

        elif verb == "Restore" and target_host is not None:
            idx = HOST_TO_INDEX[target_host]
            base = 4 * idx
            prior_state = self._true_state[target_host]
            restore_executed = True
            unnecessary_restore = prior_state == 0
            foothold_cleared = prior_state >= 1
            self._true_state[target_host] = 0
            self._obs[base : base + 4] = 0.0
            self._restoring_down[target_host] = 1
            self._bline_scanned.discard(target_host)
            self._meander_scanned.discard(target_host)

        elif verb == "Decoy" and target_host is not None:
            self._decoy_ttl[target_host] = 5

        # 2. Execute Red turn & generate observable network events
        ids_alerts: List[Dict[str, Any]] = []
        self._emit_benign_background(ids_alerts)

        if self.red_agent == "b_line":
            self._step_red_bline(ids_alerts)
        elif self.red_agent == "meander":
            self._step_red_meander(ids_alerts)
        else:
            self._step_red_sleep(ids_alerts)

        # Keep Defender immune
        self._true_state["Defender"] = 0

        # 3. Compute standard CAGE reward & availability
        compromise_penalty = sum(
            _HOST_STANDARD_WEIGHTS[h]
            for h in CAGE2_HOSTS
            if self._true_state[h] >= 1
        )
        impact_penalty = 10.0 if self._op_server_impacted else 0.0
        restore_cost = 1.0 if restore_executed else 0.0
        standard_reward = float(-(compromise_penalty + impact_penalty + restore_cost))

        terminated = False
        truncated = self._step_count >= self.max_steps

        info = self._build_info(
            ids_alerts=ids_alerts,
            standard_reward=standard_reward,
            active_reward=standard_reward,
            restore_executed=restore_executed,
            unnecessary_restore=unnecessary_restore,
            foothold_cleared=foothold_cleared,
            action_verb=verb,
            target_host=target_host,
        )
        return self._obs.copy(), standard_reward, terminated, truncated, info

    def _step_red_bline(self, ids_alerts: List[Dict[str, Any]]) -> None:
        # Persistent initial entry point on User0
        if self._true_state["User0"] < 1:
            self._true_state["User0"] = 1

        furthest_idx = 0
        for idx, host in enumerate(_BLINE_CHAIN):
            if self._true_state[host] >= 1:
                furthest_idx = idx
            else:
                break

        curr_host = _BLINE_CHAIN[furthest_idx]
        if curr_host == "Op_Server0":
            if self._true_state["Op_Server0"] < 2:
                self._escalate_host("Enterprise2", "Op_Server0", ids_alerts)
            else:
                self._impact_op_server("Op_Server0", ids_alerts)
            return

        # Escalate current stepping stone once before pivoting onward
        if curr_host != "User0" and self._true_state[curr_host] == 1:
            src = _BLINE_CHAIN[max(0, furthest_idx - 1)]
            self._escalate_host(src, curr_host, ids_alerts)
            return

        next_host = _BLINE_CHAIN[furthest_idx + 1]
        if next_host not in self._bline_scanned:
            self._bline_scanned.add(next_host)
            self._scan_host(curr_host, next_host, ids_alerts)
        else:
            self._exploit_host(curr_host, next_host, ids_alerts)

    def _step_red_meander(self, ids_alerts: List[Dict[str, Any]]) -> None:
        if self._true_state["User0"] < 1:
            self._true_state["User0"] = 1

        compromised_non_entry = [
            h for h in _MEANDER_TARGETS if self._true_state[h] >= 1
        ]
        user_compromised = [
            h for h in compromised_non_entry if self._true_state[h] == 1
        ]

        if self._true_state["Op_Server0"] == 2 and self._rng.random() < 0.65:
            self._impact_op_server("Op_Server0", ids_alerts)
            return

        if user_compromised and self._rng.random() < 0.45:
            target = str(self._rng.choice(user_compromised))
            src = "User0" if not compromised_non_entry else str(self._rng.choice(compromised_non_entry))
            self._escalate_host(src, target, ids_alerts)
            return

        clean_targets = [h for h in _MEANDER_TARGETS if self._true_state[h] == 0]
        if not clean_targets:
            self._impact_op_server("Op_Server0", ids_alerts)
            return

        # Prefer earlier subnets before Op_Server0, with broad exploration
        early_clean = [h for h in clean_targets if not h.startswith("Op_")]
        pool = early_clean if early_clean and self._rng.random() < 0.85 else clean_targets
        target = str(self._rng.choice(pool))
        src = "User0" if not compromised_non_entry else str(self._rng.choice(compromised_non_entry))

        if target not in self._meander_scanned:
            self._meander_scanned.add(target)
            self._scan_host(src, target, ids_alerts)
        else:
            self._exploit_host(src, target, ids_alerts)

    def _step_red_sleep(self, ids_alerts: List[Dict[str, Any]]) -> None:
        # Sleep mode keeps all hosts clean; emits occasional low-rate sensor noise (~2%)
        if self._rng.random() < 0.02:
            target = str(self._rng.choice(_MEANDER_TARGETS))
            idx = HOST_TO_INDEX[target]
            self._obs[4 * idx + 0] = 1.0
            ids_alerts.append(
                self._make_alert_dict(
                    src_host="User0",
                    dst_host=target,
                    tier="novel_anomaly",
                    status="suspicious",
                    attack_score=float(self._rng.uniform(-0.4, 0.2)),
                    novelty_score=float(self._rng.uniform(0.115, 0.165)),
                    alert=False,
                    dst_port=int(self._rng.choice([22, 80, 443, 445])),
                    protocol="tcp",
                    predicted_label=0,
                    is_unknown=True,
                )
            )

    def _scan_host(
        self, src_host: str, dst_host: str, ids_alerts: List[Dict[str, Any]]
    ) -> None:
        idx = HOST_TO_INDEX[dst_host]
        self._obs[4 * idx + 0] = 1.0
        is_known = bool(self._rng.random() < 0.55)
        tier = "known_threat" if is_known else "novel_anomaly"
        status = "attack" if is_known else "suspicious"
        score = (
            float(self._rng.uniform(0.45, 1.35))
            if is_known
            else float(self._rng.uniform(-0.1, 0.35))
        )
        novelty = (
            float(self._rng.uniform(0.03, 0.095))
            if is_known
            else float(self._rng.uniform(0.12, 0.24))
        )
        ids_alerts.append(
            self._make_alert_dict(
                src_host=src_host,
                dst_host=dst_host,
                tier=tier,
                status=status,
                attack_score=score,
                novelty_score=novelty,
                alert=True,
                dst_port=int(self._rng.choice([22, 80, 445, 3389])),
                protocol="tcp",
                predicted_label=1 if is_known else 0,
                is_unknown=not is_known,
            )
        )

    def _exploit_host(
        self, src_host: str, dst_host: str, ids_alerts: List[Dict[str, Any]]
    ) -> None:
        idx = HOST_TO_INDEX[dst_host]
        base = 4 * idx
        if self._decoy_ttl[dst_host] > 0:
            # Decoy absorbs/blocks exploit without compromising host or setting +2 suspicion
            self._decoy_ttl[dst_host] = max(0, self._decoy_ttl[dst_host] - 1)
            self._obs[base + 1] = 1.0
            ids_alerts.append(
                self._make_alert_dict(
                    src_host=src_host,
                    dst_host=dst_host,
                    tier="critical_hybrid",
                    status="attack",
                    attack_score=float(self._rng.uniform(1.8, 3.5)),
                    novelty_score=float(self._rng.uniform(0.15, 0.30)),
                    alert=True,
                    dst_port=int(self._rng.choice([22, 445, 8080])),
                    protocol="tcp",
                    predicted_label=1,
                    is_unknown=True,
                )
            )
            return

        self._true_state[dst_host] = max(self._true_state[dst_host], 1)
        self._obs[base + 1] = 1.0
        self._obs[base + 2] = max(float(self._obs[base + 2]), 0.5)

        hybrid = bool(self._rng.random() < 0.4)
        tier = "critical_hybrid" if hybrid else "known_threat"
        novelty = (
            float(self._rng.uniform(0.12, 0.28))
            if hybrid
            else float(self._rng.uniform(0.02, 0.09))
        )
        ids_alerts.append(
            self._make_alert_dict(
                src_host=src_host,
                dst_host=dst_host,
                tier=tier,
                status="attack",
                attack_score=float(self._rng.uniform(1.2, 3.8)),
                novelty_score=novelty,
                alert=True,
                dst_port=int(self._rng.choice([22, 445, 3389, 8080])),
                protocol="tcp",
                predicted_label=1,
                is_unknown=hybrid,
            )
        )

    def _escalate_host(
        self, src_host: str, dst_host: str, ids_alerts: List[Dict[str, Any]]
    ) -> None:
        idx = HOST_TO_INDEX[dst_host]
        base = 4 * idx
        self._true_state[dst_host] = 2
        self._obs[base + 1] = 1.0
        self._obs[base + 2] = max(float(self._obs[base + 2]), 0.5)
        # Note: +3 (compromise_confirmed_priv) is NOT set here; only Analyse or failed Remove confirms it.
        ids_alerts.append(
            self._make_alert_dict(
                src_host=src_host,
                dst_host=dst_host,
                tier="critical_hybrid",
                status="attack",
                attack_score=float(self._rng.uniform(2.2, 4.5)),
                novelty_score=float(self._rng.uniform(0.14, 0.32)),
                alert=True,
                dst_port=445,
                protocol="tcp",
                predicted_label=1,
                is_unknown=True,
            )
        )

    def _impact_op_server(
        self, src_host: str, ids_alerts: List[Dict[str, Any]]
    ) -> None:
        self._op_server_impacted = True
        idx = HOST_TO_INDEX["Op_Server0"]
        base = 4 * idx
        self._obs[base + 1] = 1.0
        self._obs[base + 2] = max(float(self._obs[base + 2]), 0.5)
        ids_alerts.append(
            self._make_alert_dict(
                src_host=src_host,
                dst_host="Op_Server0",
                tier="critical_hybrid",
                status="attack",
                attack_score=float(self._rng.uniform(3.2, 5.5)),
                novelty_score=float(self._rng.uniform(0.20, 0.38)),
                alert=True,
                dst_port=502,
                protocol="tcp",
                predicted_label=1,
                is_unknown=True,
            )
        )

    def _emit_benign_background(self, ids_alerts: List[Dict[str, Any]]) -> None:
        src_host = str(self._rng.choice(["User1", "User2", "User3", "User4"]))
        dst_host = str(self._rng.choice(["Enterprise0", "Enterprise1", "Enterprise2"]))
        ids_alerts.append(
            self._make_alert_dict(
                src_host=src_host,
                dst_host=dst_host,
                tier="none",
                status="benign",
                attack_score=float(self._rng.uniform(-2.6, 0.15)),
                novelty_score=float(self._rng.uniform(0.01, 0.085)),
                alert=False,
                dst_port=int(self._rng.choice([80, 443, 53])),
                protocol="tcp",
                predicted_label=0,
                is_unknown=False,
            )
        )

    def _make_alert_dict(
        self,
        *,
        src_host: str,
        dst_host: str,
        tier: str,
        status: str,
        attack_score: float,
        novelty_score: Optional[float],
        alert: bool,
        dst_port: int,
        protocol: str,
        predicted_label: int,
        is_unknown: bool,
    ) -> Dict[str, Any]:
        event = IDSAlertEvent(
            tier=tier,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            attack_score=attack_score,
            novelty_score=novelty_score,
            alert=alert,
            src_ip=HOST_IP_MAP.get(src_host, "10.0.1.10"),
            dst_ip=HOST_IP_MAP.get(dst_host, "10.0.2.10"),
            src_port=int(self._rng.integers(1024, 65000)),
            dst_port=dst_port,
            protocol=protocol,
            timestamp=float(self._step_count),
            target_host=dst_host,
            step=self._step_count,
            is_unknown=is_unknown,
            predicted_label=predicted_label,
            policy=AEGIS_DEFAULT_POLICY,
            latency_ms=0.05,
        )
        return event.model_dump()

    def _compute_service_availability(self) -> float:
        total_weight = 0.0
        available_weight = 0.0
        for host in CAGE2_HOSTS:
            weight = max(_HOST_STANDARD_WEIGHTS[host], 0.1)
            total_weight += weight
            if self._restoring_down[host] > 0 or (
                host == "Op_Server0" and self._op_server_impacted
            ):
                host_avail = 0.0
            elif self._true_state[host] >= 2:
                host_avail = 0.25
            elif self._true_state[host] == 1:
                host_avail = 0.6
            else:
                host_avail = 1.0
            available_weight += weight * host_avail
        return float(np.clip(available_weight / max(total_weight, 1e-9), 0.0, 1.0))

    def _build_info(
        self,
        *,
        ids_alerts: List[Dict[str, Any]],
        standard_reward: float,
        active_reward: float,
        restore_executed: bool,
        unnecessary_restore: bool,
        foothold_cleared: bool,
        action_verb: Optional[str],
        target_host: Optional[str],
    ) -> Dict[str, Any]:
        # Exclude User0 persistent entry point from compromise_count per SPEC §5.2
        compromised_hosts = [
            h for h in CAGE2_HOSTS if h != "User0" and self._true_state[h] >= 1
        ]
        priv_compromised = [
            h for h in CAGE2_HOSTS if h != "User0" and self._true_state[h] >= 2
        ]
        return {
            "step": self._step_count,
            "standard_reward": float(standard_reward),
            "active_reward": float(active_reward),
            "compromise_count": len(compromised_hosts),
            "privileged_compromise_count": len(priv_compromised),
            "compromised_hosts": compromised_hosts,
            "service_availability": self._compute_service_availability(),
            "restore_executed": bool(restore_executed),
            "unnecessary_restore": bool(unnecessary_restore),
            "foothold_cleared": bool(foothold_cleared),
            "action_verb": action_verb,
            "target_host": target_host,
            "ids_alerts": ids_alerts,
            "env_backend": "mock",
            "red_agent": self.red_agent,
        }


class CybORGCAGE2Adapter(gym.Env):
    """Gymnasium adapter around CAGE Challenge 2 Scenario 2 (lazy-imports CybORG)."""

    metadata = {"render_modes": []}
    _random_lock = RLock()

    def __init__(
        self,
        *,
        red_agent: str = "b_line",
        max_steps: int = 100,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.red_agent: Literal["b_line", "meander", "sleep"] = normalize_red_agent_name(red_agent)
        self.max_steps = int(max_steps)
        self._random = random.Random(seed)

        try:
            from CybORG import CybORG
            from CybORG.Agents import B_lineAgent, RedMeanderAgent, SleepAgent
            from CybORG.Agents.Wrappers import BlueTableWrapper
            from CybORG.Shared.Actions import (
                Analyse,
                DecoyApache,
                Monitor,
                Remove,
                Restore,
                Sleep,
            )
        except ImportError as exc:
            raise ImportError(
                "CybORG is not available in this Python environment. "
                "Use '--env mock' on Windows to run against MockCAGEEnv, or run "
                "inside WSL/Ubuntu Linux with CAGE Challenge 2 CybORG installed for '--env cyborg'."
            ) from exc

        scenario_path = (
            Path(inspect.getfile(CybORG)).parent / "Shared" / "Scenarios" / "Scenario2.yaml"
        )
        red_map = {
            "b_line": B_lineAgent,
            "meander": RedMeanderAgent,
            "sleep": SleepAgent,
        }
        self._red_cls = red_map[self.red_agent]
        self._scenario_path = str(scenario_path)
        self._cyborg_cls = CybORG
        self._blue_table_wrapper_cls = BlueTableWrapper
        self._actions_mod = {
            "Sleep": Sleep,
            "Monitor": Monitor,
            "Analyse": Analyse,
            "Remove": Remove,
            "Restore": Restore,
            "Decoy": DecoyApache,
        }

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(OBS_SPACE_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)

        self._wrapped_env: Any = None
        self._step_count = 0
        self._create_cyborg()

    def _create_cyborg(self) -> None:
        with self._cyborg_random_state():
            raw_env = self._cyborg_cls(
                self._scenario_path,
                "sim",
                agents={"Red": self._red_cls},
            )
        self._wrapped_env = self._blue_table_wrapper_cls(env=raw_env, output_mode="table")

    @contextmanager
    def _cyborg_random_state(self) -> Iterator[None]:
        # CAGE 2 uses the module-level Python RNG during setup and simulation.
        with self._random_lock:
            caller_state = random.getstate()
            random.setstate(self._random.getstate())
            try:
                yield
            finally:
                self._random.setstate(random.getstate())
                random.setstate(caller_state)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._random.seed(seed)
            self._create_cyborg()
        self._step_count = 0
        with self._cyborg_random_state():
            results = self._wrapped_env.reset(agent="Blue")
        obs = self._format_obs(getattr(results, "observation", results))
        info = self._build_info(
            obs=obs,
            standard_reward=0.0,
            restore_executed=False,
            unnecessary_restore=False,
            action_verb=None,
            target_host=None,
        )
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        verb, target_host = decode_action(action)
        self._step_count += 1

        prior_compromised = set(self._get_true_compromised_hosts())
        cyborg_action = self._to_cyborg_action(verb, target_host)
        with self._cyborg_random_state():
            results = self._wrapped_env.step(agent="Blue", action=cyborg_action)
        obs = self._format_obs(getattr(results, "observation", results))
        standard_reward = float(getattr(results, "reward", 0.0))

        restore_executed = verb == "Restore"
        unnecessary_restore = (
            restore_executed and target_host is not None and target_host not in prior_compromised
        )
        terminated = bool(getattr(results, "done", False))
        truncated = self._step_count >= self.max_steps

        info = self._build_info(
            obs=obs,
            standard_reward=standard_reward,
            restore_executed=restore_executed,
            unnecessary_restore=unnecessary_restore,
            action_verb=verb,
            target_host=target_host,
        )
        return obs, standard_reward, terminated, truncated, info

    def _to_cyborg_action(self, verb: str, target_host: Optional[str]) -> Any:
        if verb == "Sleep":
            return self._actions_mod["Sleep"]()
        if verb == "Monitor":
            return self._actions_mod["Monitor"](session=0, agent="Blue")
        if verb in {"Analyse", "Remove", "Restore", "Decoy"} and target_host is not None:
            return self._actions_mod[verb](hostname=target_host, session=0, agent="Blue")
        return self._actions_mod["Monitor"](session=0, agent="Blue")

    def _format_obs(self, table: Any) -> np.ndarray:
        hostname, activity, compromise = (
            table.field_names.index(field) for field in ("Hostname", "Activity", "Compromised")
        )
        suspicion = {"No": 0.0, "Unknown": 0.5, "User": 1.0, "Privileged": 1.0}
        obs = np.zeros((NUM_HOSTS, OBS_FEATURES_PER_HOST), dtype=np.float32)
        for row in table.rows:
            index = HOST_TO_INDEX.get(row[hostname])
            if index is not None:
                obs[index] = (
                    row[activity] == "Scan",
                    row[activity] == "Exploit",
                    suspicion[row[compromise]],
                    row[compromise] == "Privileged",
                )
        return obs.ravel()

    def _get_true_compromised_hosts(self) -> List[str]:
        try:
            true_state = self._wrapped_env.get_agent_state("True")
        except Exception:
            return []
        compromised: List[str] = []
        if isinstance(true_state, dict):
            for host in CAGE2_HOSTS:
                if host == "User0":
                    continue
                host_info = true_state.get(host, {})
                sessions = host_info.get("Sessions", []) if isinstance(host_info, dict) else []
                if any(
                    isinstance(s, dict) and s.get("Agent") == "Red"
                    for s in sessions
                ):
                    compromised.append(host)
        return compromised

    def _obs_to_ids_alerts(self, obs: np.ndarray) -> List[Dict[str, Any]]:
        alerts: List[Dict[str, Any]] = []
        for idx, host in enumerate(CAGE2_HOSTS):
            base = 4 * idx
            scan = float(obs[base + 0])
            exploit = float(obs[base + 1])
            user_susp = float(obs[base + 2])
            priv_conf = float(obs[base + 3])
            if scan <= 0.0 and exploit <= 0.0 and user_susp <= 0.0 and priv_conf <= 0.0:
                continue
            if priv_conf >= 0.99:
                tier = "critical_hybrid"
                status = "attack"
                score = 3.0
                novelty = 0.22
                alert = True
            elif exploit >= 0.5 or user_susp >= 0.5:
                tier = "known_threat"
                status = "attack"
                score = max(AEGIS_DEFAULT_THRESHOLD + 0.8, 1.5)
                novelty = 0.06
                alert = True
            else:
                tier = "novel_anomaly"
                status = "suspicious"
                score = 0.1
                novelty = AEGIS_DEFAULT_NOVELTY_THRESHOLD + 0.05
                alert = True
            alerts.append(
                IDSAlertEvent(
                    tier=tier,  # type: ignore[arg-type]
                    status=status,  # type: ignore[arg-type]
                    attack_score=score,
                    novelty_score=novelty,
                    alert=alert,
                    src_ip=HOST_IP_MAP["User0"],
                    dst_ip=HOST_IP_MAP[host],
                    dst_port=445,
                    protocol="tcp",
                    timestamp=float(self._step_count),
                    target_host=host,
                    step=self._step_count,
                    is_unknown=(tier in {"novel_anomaly", "critical_hybrid"}),
                    predicted_label=1 if status == "attack" else 0,
                    policy=AEGIS_DEFAULT_POLICY,
                ).model_dump()
            )
        return alerts

    def _build_info(
        self,
        *,
        obs: np.ndarray,
        standard_reward: float,
        restore_executed: bool,
        unnecessary_restore: bool,
        action_verb: Optional[str],
        target_host: Optional[str],
    ) -> Dict[str, Any]:
        compromised_hosts = self._get_true_compromised_hosts()
        avail = max(0.0, 1.0 - (len(compromised_hosts) / float(NUM_HOSTS)))
        return {
            "step": self._step_count,
            "standard_reward": float(standard_reward),
            "active_reward": float(standard_reward),
            "compromise_count": len(compromised_hosts),
            "privileged_compromise_count": 0,
            "compromised_hosts": compromised_hosts,
            "service_availability": float(avail),
            "restore_executed": bool(restore_executed),
            "unnecessary_restore": bool(unnecessary_restore),
            "foothold_cleared": False,
            "action_verb": action_verb,
            "target_host": target_host,
            "ids_alerts": self._obs_to_ids_alerts(obs),
            "env_backend": "cyborg",
            "red_agent": self.red_agent,
        }


def make_cage_env(
    env_type: str = "mock",
    *,
    red_agent: str = "b_line",
    max_steps: int = 100,
    seed: Optional[int] = None,
) -> gym.Env:
    """Create either MockCAGEEnv ('mock') or CybORGCAGE2Adapter ('cyborg')."""
    backend = str(env_type).strip().lower()
    if backend == "mock":
        return MockCAGEEnv(red_agent=red_agent, max_steps=max_steps, seed=seed)
    if backend == "cyborg":
        return CybORGCAGE2Adapter(red_agent=red_agent, max_steps=max_steps, seed=seed)
    raise ValueError(f"Unsupported env_type {env_type!r}. Expected 'mock' or 'cyborg'.")
