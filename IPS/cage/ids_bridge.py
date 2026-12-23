"""Causal IDS-to-IPS observation bridge for AEGIS Autonomous IPS.

Maps observable 4-tier AEGIS ``IDSAlertEvent`` telemetry into compact, causal
per-host threat features appended to the 52-dimensional CAGE Challenge 2 Blue
observation vector, producing a 117-dimensional ``Box(0.0, 1.0, (117,), float32)``
observation space without any ground-truth leakage.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np

from IPS.cage.env_adapter import CAGE2_HOSTS, HOST_IP_MAP
from IPS.contracts.schemas import IDSAlertEvent

IDS_FEATURES_PER_HOST: int = 5
BASE_OBS_DIM: int = len(CAGE2_HOSTS) * 4  # 52
BRIDGE_OBS_DIM: int = BASE_OBS_DIM + len(CAGE2_HOSTS) * IDS_FEATURES_PER_HOST  # 117

NOVELTY_NORM_SCALE: float = 0.216065  # 2 * novelty_threshold (0.10803255438804626)
DEFAULT_EMA_ALPHA: float = 0.5
DEFAULT_DECAY: float = 0.7

TIER_SEVERITY: Dict[str, float] = {
    "none": 0.0,
    "novel_anomaly": 0.45,
    "known_threat": 0.75,
    "critical_hybrid": 1.0,
}

HOST_INDEX: Dict[str, int] = {host: idx for idx, host in enumerate(CAGE2_HOSTS)}
DEFAULT_IP_TO_HOST: Dict[str, str] = {ip: host for host, ip in HOST_IP_MAP.items()}


def _coerce_event(raw: Union[IDSAlertEvent, Mapping[str, Any]]) -> IDSAlertEvent:
    if isinstance(raw, IDSAlertEvent):
        return raw
    return IDSAlertEvent.model_validate(raw)


def _sigmoid_clipped(score: float) -> float:
    clipped = max(-10.0, min(10.0, float(score)))
    return 1.0 / (1.0 + math.exp(-clipped))


def resolve_event_host(
    event: IDSAlertEvent,
    ip_to_host: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve an observable IDSAlertEvent to a canonical CAGE host name."""
    if event.target_host and event.target_host in HOST_INDEX:
        return event.target_host
    lookup = ip_to_host if ip_to_host is not None else DEFAULT_IP_TO_HOST
    if event.dst_ip and event.dst_ip in lookup:
        return lookup[event.dst_ip]
    return None


def synthesize_alerts_from_obs(
    base_obs: np.ndarray,
    *,
    step: Optional[int] = None,
    hosts: Sequence[str] = CAGE2_HOSTS,
) -> List[IDSAlertEvent]:
    """Fallback adapter converting ONLY the 52-dim observable Blue vector to IDSAlertEvents.

    Used when running against CybORG or an unwrapped environment that does not
    supply ``info["ids_alerts"]``. Never inspects ground-truth state.
    """
    obs_arr = np.asarray(base_obs, dtype=np.float32).reshape(-1)
    events: List[IDSAlertEvent] = []
    for idx, host in enumerate(hosts):
        offset = 4 * idx
        if offset + 3 >= obs_arr.shape[0]:
            break
        scan = float(obs_arr[offset])
        exploit = float(obs_arr[offset + 1])
        suspected_user = float(obs_arr[offset + 2])
        confirmed_priv = float(obs_arr[offset + 3])

        dst_ip = HOST_IP_MAP.get(host)
        if confirmed_priv >= 0.99 or (exploit >= 0.5 and suspected_user >= 0.5):
            is_priv = confirmed_priv >= 0.99
            events.append(
                IDSAlertEvent(
                    tier="critical_hybrid" if is_priv else "known_threat",
                    status="attack",
                    attack_score=2.5 if is_priv else 1.2,
                    novelty_score=0.18 if is_priv else 0.05,
                    alert=True,
                    dst_ip=dst_ip,
                    target_host=host,
                    step=step,
                    protocol="tcp",
                    predicted_label=1,
                )
            )
        elif exploit >= 0.5 or suspected_user >= 0.5:
            events.append(
                IDSAlertEvent(
                    tier="known_threat",
                    status="attack",
                    attack_score=1.0,
                    novelty_score=0.05,
                    alert=True,
                    dst_ip=dst_ip,
                    target_host=host,
                    step=step,
                    protocol="tcp",
                    predicted_label=1,
                )
            )
        elif scan >= 0.5:
            events.append(
                IDSAlertEvent(
                    tier="novel_anomaly",
                    status="suspicious",
                    attack_score=0.1,
                    novelty_score=0.15,
                    alert=True,
                    dst_ip=dst_ip,
                    target_host=host,
                    step=step,
                    protocol="tcp",
                    is_unknown=True,
                    predicted_label=0,
                )
            )
    return events


def extract_ids_features(
    events: Sequence[Union[IDSAlertEvent, Mapping[str, Any]]],
    *,
    prev_ema_attack: Optional[np.ndarray] = None,
    prev_ema_novelty: Optional[np.ndarray] = None,
    prev_tier_severity: Optional[np.ndarray] = None,
    hosts: Sequence[str] = CAGE2_HOSTS,
    ip_to_host: Optional[Mapping[str, str]] = None,
    alpha: float = DEFAULT_EMA_ALPHA,
    decay: float = DEFAULT_DECAY,
    return_state: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute the 65-dim (13 x 5) causal IDS feature vector from observable alerts.

    Per-host features in ``[0.0, 1.0]``:
      0. ``ema_attack_prob``: EMA of ``sigmoid(clip(attack_score, -10, 10))``
      1. ``ema_novelty_norm``: EMA of ``clip(novelty_score / 0.216065, 0, 1)``
      2. ``tier_severity``: decayed max tier severity over step alerts
      3. ``alert_rate_norm``: ``min(non_benign_count / 5.0, 1.0)``
      4. ``alert_active_flag``: ``1.0`` if any alert for host has ``alert=True``
    """
    num_hosts = len(hosts)
    host_to_idx = {host: idx for idx, host in enumerate(hosts)}

    ema_attack = (
        np.zeros(num_hosts, dtype=np.float64)
        if prev_ema_attack is None
        else np.asarray(prev_ema_attack, dtype=np.float64).copy()
    )
    ema_novelty = (
        np.zeros(num_hosts, dtype=np.float64)
        if prev_ema_novelty is None
        else np.asarray(prev_ema_novelty, dtype=np.float64).copy()
    )
    tier_sev = (
        np.zeros(num_hosts, dtype=np.float64)
        if prev_tier_severity is None
        else np.asarray(prev_tier_severity, dtype=np.float64).copy()
    )

    per_host_events: List[List[IDSAlertEvent]] = [[] for _ in range(num_hosts)]
    for raw in events:
        event = _coerce_event(raw)
        host = resolve_event_host(event, ip_to_host=ip_to_host)
        if host is not None and host in host_to_idx:
            per_host_events[host_to_idx[host]].append(event)

    features = np.zeros((num_hosts, IDS_FEATURES_PER_HOST), dtype=np.float32)

    for idx in range(num_hosts):
        host_events = per_host_events[idx]
        if host_events:
            cur_atk = float(ema_attack[idx])
            cur_nov = float(ema_novelty[idx])
            step_max_tier = 0.0
            non_benign_count = 0
            any_active = False

            for ev in host_events:
                atk_prob = _sigmoid_clipped(ev.attack_score)
                cur_atk = alpha * atk_prob + (1.0 - alpha) * cur_atk

                if ev.novelty_score is None:
                    nov_norm = 0.0
                else:
                    nov_norm = min(1.0, max(0.0, float(ev.novelty_score) / NOVELTY_NORM_SCALE))
                cur_nov = alpha * nov_norm + (1.0 - alpha) * cur_nov

                sev = TIER_SEVERITY.get(ev.tier, 0.0)
                if sev > step_max_tier:
                    step_max_tier = sev

                if ev.alert or ev.tier != "none":
                    non_benign_count += 1
                if ev.alert:
                    any_active = True

            ema_attack[idx] = cur_atk
            ema_novelty[idx] = cur_nov
            tier_sev[idx] = max(decay * float(tier_sev[idx]), step_max_tier)

            alert_rate = min(float(non_benign_count) / 5.0, 1.0)
            active_flag = 1.0 if any_active else 0.0
        else:
            ema_attack[idx] = decay * float(ema_attack[idx])
            ema_novelty[idx] = decay * float(ema_novelty[idx])
            tier_sev[idx] = decay * float(tier_sev[idx])
            alert_rate = 0.0
            active_flag = 0.0

        features[idx, 0] = np.float32(min(1.0, max(0.0, ema_attack[idx])))
        features[idx, 1] = np.float32(min(1.0, max(0.0, ema_novelty[idx])))
        features[idx, 2] = np.float32(min(1.0, max(0.0, tier_sev[idx])))
        features[idx, 3] = np.float32(min(1.0, max(0.0, alert_rate)))
        features[idx, 4] = np.float32(active_flag)

    flat = np.clip(features.reshape(-1), 0.0, 1.0).astype(np.float32)
    if return_state:
        return flat, ema_attack, ema_novelty, tier_sev
    return flat


class IDSBridgeWrapper(gym.ObservationWrapper):
    """Causal observation wrapper appending 65 IDS features to the 52-dim CAGE obs."""

    def __init__(
        self,
        env: gym.Env,
        *,
        alpha: float = DEFAULT_EMA_ALPHA,
        decay: float = DEFAULT_DECAY,
        alert_source: Optional[Any] = None,
    ) -> None:
        super().__init__(env)
        if env.observation_space.shape != (BASE_OBS_DIM,):
            raise ValueError(
                f"IDSBridgeWrapper requires base observation shape ({BASE_OBS_DIM},), "
                f"got {env.observation_space.shape}"
            )
        self.alpha = float(alpha)
        self.decay = float(decay)
        self.alert_source = alert_source
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(BRIDGE_OBS_DIM,),
            dtype=np.float32,
        )
        self._ema_attack = np.zeros(len(CAGE2_HOSTS), dtype=np.float64)
        self._ema_novelty = np.zeros(len(CAGE2_HOSTS), dtype=np.float64)
        self._tier_severity = np.zeros(len(CAGE2_HOSTS), dtype=np.float64)
        self._cached_ids_features = np.zeros(
            len(CAGE2_HOSTS) * IDS_FEATURES_PER_HOST, dtype=np.float32
        )
        self.last_step_events: List[IDSAlertEvent] = []

    def _reset_bridge_state(self) -> None:
        self._ema_attack.fill(0.0)
        self._ema_novelty.fill(0.0)
        self._tier_severity.fill(0.0)
        self._cached_ids_features.fill(0.0)
        self.last_step_events = []

    def _is_cyborg_env(self, info: Mapping[str, Any]) -> bool:
        if info.get("env_backend") == "cyborg":
            return True
        return "cyborg" in type(self.env.unwrapped).__name__.lower()

    def _resolve_step_events(
        self,
        base_obs: np.ndarray,
        info: Mapping[str, Any],
    ) -> List[IDSAlertEvent]:
        if self.alert_source is not None:
            return [
                _coerce_event(item)
                for item in self.alert_source.generate_alerts(
                    base_obs, step=info.get("step")
                )
            ]
        raw_alerts = info.get("ids_alerts")
        if raw_alerts is None or ("ids_alerts" not in info):
            return synthesize_alerts_from_obs(base_obs, step=info.get("step"))
        parsed = [_coerce_event(item) for item in raw_alerts]
        if not parsed and self._is_cyborg_env(info):
            return synthesize_alerts_from_obs(base_obs, step=info.get("step"))
        return parsed

    def _build_bridged_obs(
        self,
        base_obs: np.ndarray,
        info: Mapping[str, Any],
    ) -> np.ndarray:
        base_arr = np.clip(np.asarray(base_obs, dtype=np.float32).reshape(-1), 0.0, 1.0)
        events = self._resolve_step_events(base_arr, info)
        self.last_step_events = events

        ids_feats, self._ema_attack, self._ema_novelty, self._tier_severity = (
            extract_ids_features(
                events,
                prev_ema_attack=self._ema_attack,
                prev_ema_novelty=self._ema_novelty,
                prev_tier_severity=self._tier_severity,
                alpha=self.alpha,
                decay=self.decay,
                return_state=True,
            )
        )
        self._cached_ids_features = ids_feats
        combined = np.concatenate([base_arr, ids_feats]).astype(np.float32)
        return np.clip(combined, 0.0, 1.0).astype(np.float32)

    def extract_ids_features(
        self,
        base_obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
    ) -> np.ndarray:
        """Compute the 117-dim bridged observation from an observable base obs and info."""
        return self._build_bridged_obs(base_obs, info or {})

    def observation(self, obs: np.ndarray) -> np.ndarray:
        base_arr = np.clip(np.asarray(obs, dtype=np.float32).reshape(-1), 0.0, 1.0)
        combined = np.concatenate([base_arr, self._cached_ids_features]).astype(np.float32)
        return np.clip(combined, 0.0, 1.0).astype(np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._reset_bridge_state()
        if self.alert_source is not None and hasattr(self.alert_source, "reset"):
            self.alert_source.reset(seed=seed)
        obs, info = self.env.reset(seed=seed, options=options)
        return self._build_bridged_obs(obs, info), info

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._build_bridged_obs(obs, info), float(reward), terminated, truncated, info
