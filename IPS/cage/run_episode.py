"""Single-episode CLI runner emitting structured JSONL step logs and CSV summary."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from IPS.cage.baselines import (
    BaseBlueAgent,
    NoDefenseAgent,
    RandomValidAgent,
    RuleBasedBlueAgent,
)
from IPS.cage.env_adapter import CAGE2_HOSTS, decode_action, make_cage_env
from IPS.cage.rewards import apply_reward_mode
from IPS.contracts.schemas import (
    EpisodeStepLog,
    EpisodeSummary,
    IDSAlertEvent,
    IPSActionDecision,
)

SUPPORTED_AGENTS = ("no_defense", "rule_based", "random", "ppo", "ppo_ids_bridge")


def _coerce_ids_alerts(raw_alerts: Any) -> List[IDSAlertEvent]:
    if not raw_alerts:
        return []
    events: List[IDSAlertEvent] = []
    for item in raw_alerts:
        if isinstance(item, IDSAlertEvent):
            events.append(item)
        elif isinstance(item, dict):
            events.append(IDSAlertEvent.model_validate(item))
    return events


def _build_baseline_agent(agent_name: str, seed: int) -> BaseBlueAgent:
    if agent_name == "no_defense":
        return NoDefenseAgent()
    if agent_name == "rule_based":
        return RuleBasedBlueAgent()
    if agent_name == "random":
        return RandomValidAgent(seed=seed)
    raise ValueError(f"Unsupported baseline agent: {agent_name!r}")


def run_single_episode(
    *,
    env_type: str = "mock",
    red_agent: str = "b_line",
    agent_name: str = "rule_based",
    reward_mode: str = "disruption_aware",
    use_ids_bridge: bool = False,
    ids_score_bank: Optional[Union[str, Path]] = None,
    model_path: Optional[Union[str, Path]] = None,
    seed: int = 42,
    max_steps: int = 100,
    output_dir: Union[str, Path] = "IPS/outputs/episodes",
    write_outputs: bool = True,
    episode_id: Optional[str] = None,
) -> Tuple[EpisodeSummary, List[EpisodeStepLog]]:
    """Run one complete IPS episode and optionally write JSONL step logs + CSV summary."""
    if agent_name not in SUPPORTED_AGENTS:
        raise ValueError(
            f"Unsupported agent {agent_name!r}. Expected one of {SUPPORTED_AGENTS}."
        )

    effective_bridge = bool(
        use_ids_bridge or agent_name == "ppo_ids_bridge" or ids_score_bank is not None
    )
    env = make_cage_env(
        env_type=env_type,
        red_agent=red_agent,
        max_steps=max_steps,
        seed=seed,
    )
    env = apply_reward_mode(env, reward_mode=reward_mode)

    if effective_bridge:
        from IPS.cage.ids_bridge import IDSBridgeWrapper

        alert_source = None
        if ids_score_bank is not None:
            from IPS.cage.detector_stream import RealAEGISAlertSource

            alert_source = RealAEGISAlertSource.from_file(ids_score_bank, seed=seed)
        env = IDSBridgeWrapper(env, alert_source=alert_source)

    ppo_model = None
    baseline_agent: Optional[BaseBlueAgent] = None

    if agent_name in {"ppo", "ppo_ids_bridge"}:
        if not model_path:
            raise ValueError(
                f"Agent {agent_name!r} requires --model-path pointing to a trained PPO .zip model."
            )
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"PPO model file not found: {model_file}")

        from stable_baselines3 import PPO

        ppo_model = PPO.load(str(model_file), device="cpu")
        model_obs_shape = tuple(ppo_model.observation_space.shape or ())
        env_obs_shape = tuple(env.observation_space.shape or ())
        if model_obs_shape != env_obs_shape:
            raise ValueError(
                f"PPO model observation_space shape {model_obs_shape} does not match "
                f"environment observation_space shape {env_obs_shape} "
                f"(use_ids_bridge={effective_bridge})."
            )
    else:
        baseline_agent = _build_baseline_agent(agent_name, seed=seed)
        baseline_agent.reset()

    obs, info = env.reset(seed=seed)
    canonical_red = str(info.get("red_agent", red_agent))
    canonical_backend = str(info.get("env_backend", env_type))
    resolved_episode_id = (
        episode_id
        or f"{canonical_backend}_{canonical_red}_{agent_name}_{reward_mode}_seed{seed}"
    )

    step_logs: List[EpisodeStepLog] = []
    cumulative_reward = 0.0
    cumulative_standard_reward = 0.0
    total_restores = 0
    total_unnecessary_restores = 0
    total_ids_alerts = 0
    compromise_counts: List[int] = []
    availabilities: List[float] = []
    latencies_ms: List[float] = []

    terminated = False
    truncated = False
    step_idx = 0

    while not (terminated or truncated):
        step_idx += 1
        if baseline_agent is not None:
            decision = baseline_agent.decide(obs, info)
            action_id = int(decision.action_id or 0)
        else:
            assert ppo_model is not None
            t0 = time.perf_counter()
            raw_action, _ = ppo_model.predict(obs, deterministic=True)
            latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            action_id = int(np.asarray(raw_action).item())
            verb, target = decode_action(action_id)
            decision = IPSActionDecision(
                mode=agent_name,
                action=verb,
                target=target,
                reason=f"PPO policy inference ({'with' if effective_bridge else 'without'} IDS bridge)",
                status="executed",
                latency_ms=latency_ms,
                action_id=action_id,
                step=step_idx,
            )

        obs, reward, terminated, truncated, info = env.step(action_id)
        step_reward = float(reward)
        step_std_reward = float(info.get("standard_reward", step_reward))
        cumulative_reward += step_reward
        cumulative_standard_reward += step_std_reward

        comp_count = int(info.get("compromise_count", 0))
        priv_comp_count = int(info.get("privileged_compromise_count", 0))
        restore_exec = bool(info.get("restore_executed", False))
        unnec_restore = bool(info.get("unnecessary_restore", False))
        if restore_exec:
            total_restores += 1
        if unnec_restore:
            total_unnecessary_restores += 1

        availability = float(info.get("service_availability", 1.0))
        ids_alerts = _coerce_ids_alerts(info.get("ids_alerts", []))
        total_ids_alerts += len(ids_alerts)

        compromise_counts.append(comp_count)
        availabilities.append(availability)
        latencies_ms.append(float(decision.latency_ms))

        step_logs.append(
            EpisodeStepLog(
                episode_id=resolved_episode_id,
                step=int(info.get("step", step_idx)),
                red_agent=canonical_red,  # type: ignore[arg-type]
                env_backend=canonical_backend,  # type: ignore[arg-type]
                reward=step_reward,
                standard_reward=step_std_reward,
                cumulative_reward=cumulative_reward,
                cumulative_standard_reward=cumulative_standard_reward,
                compromise_count=comp_count,
                privileged_compromise_count=priv_comp_count,
                step_unnecessary_restore=unnec_restore,
                unnecessary_restores=total_unnecessary_restores,
                restores_count=total_restores,
                service_availability=availability,
                response_latency_ms=float(decision.latency_ms),
                decision=decision,
                ids_alerts=ids_alerts,
                ids_alert_count=len(ids_alerts),
            )
        )

    env.close()

    steps = len(step_logs)
    mean_comp = float(np.mean(compromise_counts)) if compromise_counts else 0.0
    max_comp = int(max(compromise_counts)) if compromise_counts else 0
    final_comp = int(compromise_counts[-1]) if compromise_counts else 0
    comp_rate = float(np.clip(mean_comp / float(len(CAGE2_HOSTS)), 0.0, 1.0))
    disruption_rate = float(
        np.clip(total_unnecessary_restores / float(max(steps, 1)), 0.0, 1.0)
    )
    mean_avail = float(np.mean(availabilities)) if availabilities else 1.0
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    summary = EpisodeSummary(
        episode_id=resolved_episode_id,
        agent_name=agent_name,
        env_backend=canonical_backend,  # type: ignore[arg-type]
        red_agent=canonical_red,  # type: ignore[arg-type]
        reward_mode=str(reward_mode),  # type: ignore[arg-type]
        use_ids_bridge=effective_bridge,
        seed=int(seed),
        steps=max(steps, 1),
        total_reward=cumulative_reward,
        total_standard_reward=cumulative_standard_reward,
        mean_compromise_count=mean_comp,
        max_compromise_count=max_comp,
        final_compromise_count=final_comp,
        compromise_rate=comp_rate,
        total_restores=total_restores,
        unnecessary_restores=total_unnecessary_restores,
        restoration_disruption_rate=disruption_rate,
        mean_service_availability=mean_avail,
        mean_response_latency_ms=mean_lat,
        p95_response_latency_ms=p95_lat,
        total_ids_alerts=total_ids_alerts,
    )

    if write_outputs:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_path / f"{resolved_episode_id}_steps.jsonl"
        csv_path = out_path / f"{resolved_episode_id}_summary.csv"

        with jsonl_path.open("w", encoding="utf-8") as f:
            for row in step_logs:
                f.write(row.model_dump_json() + "\n")

        summary_dict = summary.model_dump()
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_dict.keys()))
            writer.writeheader()
            writer.writerow(summary_dict)

    return summary, step_logs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a single AEGIS CAGE Challenge 2 IPS evaluation episode."
    )
    parser.add_argument("--env", choices=["mock", "cyborg"], default="mock")
    parser.add_argument("--red", choices=["b_line", "meander", "sleep"], default="b_line")
    parser.add_argument("--agent", choices=list(SUPPORTED_AGENTS), default="rule_based")
    parser.add_argument(
        "--reward-mode", choices=["standard", "disruption_aware"], default="disruption_aware"
    )
    parser.add_argument("--use-ids-bridge", action="store_true")
    parser.add_argument("--ids-score-bank", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--output-dir", type=str, default="IPS/outputs/episodes")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    summary, _ = run_single_episode(
        env_type=args.env,
        red_agent=args.red,
        agent_name=args.agent,
        reward_mode=args.reward_mode,
        use_ids_bridge=args.use_ids_bridge,
        ids_score_bank=args.ids_score_bank,
        model_path=args.model_path,
        seed=args.seed,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        write_outputs=True,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
