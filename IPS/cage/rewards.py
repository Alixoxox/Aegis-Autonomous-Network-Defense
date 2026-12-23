"""Reward wrappers for CAGE Challenge 2 autonomous IPS training and evaluation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym

HOST_IMPACT_WEIGHTS: Dict[str, float] = {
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


class DisruptionAwareRewardWrapper(gym.RewardWrapper):
    """Shaped reward rewarding uptime/mitigation and penalizing unnecessary restores.

    Always preserves ``info["standard_reward"]`` unmodified for fair cross-mode
    comparison and records the shaped value in ``info["active_reward"]``.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._prev_compromise_count = 0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._prev_compromise_count = int(info.get("compromise_count", 0))
        info = dict(info)
        info.setdefault("standard_reward", 0.0)
        info["active_reward"] = float(info["standard_reward"])
        return obs, info

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        standard_reward = float(info.get("standard_reward", reward))
        info["standard_reward"] = standard_reward

        service_availability = float(info.get("service_availability", 1.0))
        curr_compromise_count = int(info.get("compromise_count", 0))
        verb = info.get("action_verb")
        unnecessary_restore = bool(info.get("unnecessary_restore", False))
        foothold_cleared = bool(info.get("foothold_cleared", False))

        mitigated = (
            verb in {"Remove", "Restore"}
            and not unnecessary_restore
            and (foothold_cleared or curr_compromise_count < self._prev_compromise_count)
        )
        mitigation_bonus = 0.75 if mitigated else 0.0
        unnecessary_restore_penalty = 2.5 if unnecessary_restore else 0.0

        active_reward = float(
            standard_reward
            + 0.5 * service_availability
            + mitigation_bonus
            - unnecessary_restore_penalty
        )
        self._prev_compromise_count = curr_compromise_count
        info["active_reward"] = active_reward
        return obs, active_reward, terminated, truncated, info

    def reward(self, reward: float) -> float:
        return float(reward)


def apply_reward_mode(
    env: gym.Env, reward_mode: str = "disruption_aware"
) -> gym.Env:
    """Apply 'standard' or 'disruption_aware' reward mode to a CAGE environment."""
    mode = str(reward_mode).strip().lower()
    if mode == "standard":
        return env
    if mode == "disruption_aware":
        return DisruptionAwareRewardWrapper(env)
    raise ValueError(
        f"Unsupported reward_mode {reward_mode!r}. Expected 'standard' or 'disruption_aware'."
    )
