"""Baseline Blue agents for CAGE Challenge 2 (strictly observable inputs only)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, List, Mapping, Optional, Set

import numpy as np

from IPS.cage.env_adapter import (
    ACTION_SPACE_SIZE,
    CAGE2_HOSTS,
    HOST_TO_INDEX,
    IP_HOST_MAP,
    NUM_HOSTS,
    encode_action,
)
from IPS.cage.rewards import HOST_IMPACT_WEIGHTS
from IPS.contracts.schemas import IPSActionDecision

_FORBIDDEN_INFO_KEYS = frozenset(
    {"compromised_hosts", "compromise_count", "privileged_compromise_count"}
)


class BaseBlueAgent(ABC):
    """Abstract base class for Blue defensive agents using only observable inputs."""

    name: str = "base"
    mode: str = "base"

    def reset(self) -> None:
        """Reset per-episode agent internal state."""

    @abstractmethod
    def _select_action(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> tuple[int, str, str]:
        """Return (action_id, reason, status) using only observable inputs."""

    def act(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> int:
        action_id, _, _ = self._select_action(obs, info)
        return int(action_id)

    def decide(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> IPSActionDecision:
        t0 = time.perf_counter()
        action_id, reason, status = self._select_action(obs, info)
        latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        from IPS.cage.env_adapter import decode_action

        verb, target = decode_action(action_id)
        step_num = int(info["step"]) if info is not None and "step" in info else None
        return IPSActionDecision(
            mode=self.mode,
            action=verb,
            target=target,
            reason=reason,
            status=status,  # type: ignore[arg-type]
            latency_ms=latency_ms,
            action_id=int(action_id),
            step=step_num,
        )


class NoDefenseAgent(BaseBlueAgent):
    """Passive baseline that always chooses Sleep (action 0)."""

    name = "no_defense"
    mode = "no_defense"

    def _select_action(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> tuple[int, str, str]:
        return (0, "Passive baseline (Sleep)", "noop")


class RandomValidAgent(BaseBlueAgent):
    """Seeded uniform random valid action baseline over Discrete(54)."""

    name = "random"
    mode = "random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _select_action(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> tuple[int, str, str]:
        action_id = int(self._rng.integers(0, ACTION_SPACE_SIZE))
        return (action_id, "Random valid Discrete(54) action", "executed")


class RuleBasedBlueAgent(BaseBlueAgent):
    """Causal heuristic: Monitor -> Analyse -> Remove -> Restore with anti-redundant-restore guard."""

    name = "rule_based"
    mode = "rule_based"

    def __init__(
        self,
        restore_cooldown: int = 5,
        remove_cooldown: int = 2,
        analyse_cooldown: int = 2,
    ) -> None:
        self.restore_cooldown = int(restore_cooldown)
        self.remove_cooldown = int(remove_cooldown)
        self.analyse_cooldown = int(analyse_cooldown)
        self.restore_cd: List[int] = [0] * NUM_HOSTS
        self.remove_cd: List[int] = [0] * NUM_HOSTS
        self.analyse_cd: List[int] = [0] * NUM_HOSTS
        self.last_analysed_step: List[int] = [-999] * NUM_HOSTS
        self._step = 0

    def reset(self) -> None:
        self.restore_cd = [0] * NUM_HOSTS
        self.remove_cd = [0] * NUM_HOSTS
        self.analyse_cd = [0] * NUM_HOSTS
        self.last_analysed_step = [-999] * NUM_HOSTS
        self._step = 0

    @staticmethod
    def _extract_observable_alert_hosts(
        info: Optional[Mapping[str, Any]],
    ) -> Set[str]:
        hosts: Set[str] = set()
        if info is None:
            return hosts
        raw_alerts = info.get("ids_alerts")
        if not raw_alerts:
            return hosts
        for item in raw_alerts:
            if isinstance(item, Mapping):
                tier = item.get("tier") or item.get("alert_level") or "none"
                alert_flag = bool(item.get("alert", False))
                if not alert_flag and tier == "none":
                    continue
                host = item.get("target_host")
                if not host and item.get("dst_ip"):
                    host = IP_HOST_MAP.get(str(item["dst_ip"]))
            else:
                tier = getattr(item, "tier", "none")
                alert_flag = bool(getattr(item, "alert", False))
                if not alert_flag and tier == "none":
                    continue
                host = getattr(item, "target_host", None)
                if not host and getattr(item, "dst_ip", None):
                    host = IP_HOST_MAP.get(str(item.dst_ip))
            if host in HOST_TO_INDEX:
                hosts.add(str(host))
        return hosts

    @staticmethod
    def _host_priority(idx: int) -> tuple[float, int]:
        host = CAGE2_HOSTS[idx]
        return (-HOST_IMPACT_WEIGHTS.get(host, 0.0), idx)

    def _select_action(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> tuple[int, str, str]:
        self._step += 1
        for i in range(NUM_HOSTS):
            if self.restore_cd[i] > 0:
                self.restore_cd[i] -= 1
            if self.remove_cd[i] > 0:
                self.remove_cd[i] -= 1
            if self.analyse_cd[i] > 0:
                self.analyse_cd[i] -= 1

        # Strictly observe only the 52-dim base telemetry and optional IDSAlertEvents.
        base_obs = np.asarray(obs, dtype=np.float32).reshape(-1)[: NUM_HOSTS * 4].reshape(NUM_HOSTS, 4)
        alert_hosts = self._extract_observable_alert_hosts(info)
        ordered_indices = sorted(range(NUM_HOSTS), key=self._host_priority)

        # 1. Restore ONLY if privileged compromise is confirmed and cooldown elapsed.
        for i in ordered_indices:
            if float(base_obs[i, 3]) >= 0.99 and self.restore_cd[i] == 0:
                host = CAGE2_HOSTS[i]
                self.restore_cd[i] = self.restore_cooldown
                return (
                    encode_action("Restore", host),
                    f"Confirmed privileged compromise on {host}; executing Restore",
                    "executed",
                )

        # 2. Suspected/user compromise: Analyse first if not recently analysed, else Remove.
        for i in ordered_indices:
            if float(base_obs[i, 2]) >= 0.5 and self.remove_cd[i] == 0:
                host = CAGE2_HOSTS[i]
                recently_analysed = (self._step - self.last_analysed_step[i]) <= self.analyse_cooldown
                if not recently_analysed and self.analyse_cd[i] == 0:
                    self.analyse_cd[i] = self.analyse_cooldown
                    self.last_analysed_step[i] = self._step
                    return (
                        encode_action("Analyse", host),
                        f"Suspected compromise on {host}; running Analyse before remediation",
                        "executed",
                    )
                if float(base_obs[i, 3]) < 0.99:
                    self.remove_cd[i] = self.remove_cooldown
                    return (
                        encode_action("Remove", host),
                        f"User-level compromise on {host}; executing non-disruptive Remove",
                        "executed",
                    )

        # 3. Scan/exploit activity or observable IDS alert: Analyse host.
        for i in ordered_indices:
            host = CAGE2_HOSTS[i]
            active_signal = (
                float(base_obs[i, 0]) >= 0.5
                or float(base_obs[i, 1]) >= 0.5
                or host in alert_hosts
            )
            if active_signal and self.analyse_cd[i] == 0:
                self.analyse_cd[i] = self.analyse_cooldown
                self.last_analysed_step[i] = self._step
                return (
                    encode_action("Analyse", host),
                    f"Observable activity/alert on {host}; executing Analyse",
                    "executed",
                )

        # 4. Periodic Monitor vs Sleep.
        if self._step % 3 == 0:
            return (1, "Periodic Monitor telemetry refresh", "executed")
        return (0, "No active threat; Sleep", "noop")
