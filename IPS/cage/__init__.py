"""Core CAGE Challenge 2 adapters, rewards, baselines, and episode runner.

Note: Do NOT eagerly import `ids_bridge`, `train_ppo`, or `evaluate` here so
core modules stay cleanly decoupled and testable independently.
"""

from IPS.cage.baselines import (
    BaseBlueAgent,
    NoDefenseAgent,
    RandomValidAgent,
    RuleBasedBlueAgent,
)
from IPS.cage.env_adapter import (
    ACTION_SPACE_SIZE,
    CAGE2_HOSTS,
    HOST_IP_MAP,
    CybORGCAGE2Adapter,
    MockCAGEEnv,
    decode_action,
    encode_action,
    make_cage_env,
    normalize_red_agent_name,
)
from IPS.cage.rewards import (
    HOST_IMPACT_WEIGHTS,
    DisruptionAwareRewardWrapper,
    apply_reward_mode,
)
from IPS.cage.run_episode import run_single_episode

__all__ = [
    "ACTION_SPACE_SIZE",
    "BaseBlueAgent",
    "CAGE2_HOSTS",
    "CybORGCAGE2Adapter",
    "DisruptionAwareRewardWrapper",
    "HOST_IMPACT_WEIGHTS",
    "HOST_IP_MAP",
    "MockCAGEEnv",
    "NoDefenseAgent",
    "RandomValidAgent",
    "RuleBasedBlueAgent",
    "apply_reward_mode",
    "decode_action",
    "encode_action",
    "make_cage_env",
    "normalize_red_agent_name",
    "run_single_episode",
]
