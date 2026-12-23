"""Multi-seed comparative benchmark evaluator for AEGIS Autonomous IPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from IPS.cage.run_episode import run_single_episode
from IPS.cage.train_ppo import train_ppo

SUPPORTED_AGENTS = ("no_defense", "rule_based", "random", "ppo", "ppo_ids_bridge")


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def _aggregate_agent_metrics(
    agent_name: str, episode_dicts: List[Dict[str, Any]]
) -> Dict[str, Any]:
    mean_reward, std_reward = _mean_std([ep["total_reward"] for ep in episode_dicts])
    mean_std_rew, std_std_rew = _mean_std(
        [ep["total_standard_reward"] for ep in episode_dicts]
    )
    mean_comp_cnt, std_comp_cnt = _mean_std(
        [ep["mean_compromise_count"] for ep in episode_dicts]
    )
    mean_comp_rate, std_comp_rate = _mean_std(
        [ep["compromise_rate"] for ep in episode_dicts]
    )
    mean_total_rest, _ = _mean_std([ep["total_restores"] for ep in episode_dicts])
    mean_unnec_rest, std_unnec_rest = _mean_std(
        [ep["unnecessary_restores"] for ep in episode_dicts]
    )
    mean_disrupt, std_disrupt = _mean_std(
        [ep["restoration_disruption_rate"] for ep in episode_dicts]
    )
    mean_avail, std_avail = _mean_std(
        [ep["mean_service_availability"] for ep in episode_dicts]
    )
    mean_lat, _ = _mean_std([ep["mean_response_latency_ms"] for ep in episode_dicts])
    p95_lat, _ = _mean_std([ep["p95_response_latency_ms"] for ep in episode_dicts])
    mean_alerts, _ = _mean_std([ep["total_ids_alerts"] for ep in episode_dicts])

    return {
        "agent_name": agent_name,
        "num_episodes": len(episode_dicts),
        "mean_reward": round(mean_reward, 4),
        "std_reward": round(std_reward, 4),
        "mean_standard_reward": round(mean_std_rew, 4),
        "std_standard_reward": round(std_std_rew, 4),
        "mean_compromise_count": round(mean_comp_cnt, 4),
        "std_compromise_count": round(std_comp_cnt, 4),
        "mean_compromise_rate": round(mean_comp_rate, 4),
        "std_compromise_rate": round(std_comp_rate, 4),
        "mean_total_restores": round(mean_total_rest, 4),
        "mean_unnecessary_restores": round(mean_unnec_rest, 4),
        "std_unnecessary_restores": round(std_unnec_rest, 4),
        "mean_restoration_disruption_rate": round(mean_disrupt, 4),
        "std_restoration_disruption_rate": round(std_disrupt, 4),
        "mean_service_availability": round(mean_avail, 4),
        "std_service_availability": round(std_avail, 4),
        "mean_response_latency_ms": round(mean_lat, 4),
        "p95_response_latency_ms": round(p95_lat, 4),
        "mean_ids_alerts": round(mean_alerts, 4),
    }


def _render_markdown_report(
    config: Dict[str, Any],
    summary_rows: List[Dict[str, Any]],
) -> str:
    lines: List[str] = [
        "# AEGIS Autonomous IPS — Comparative Evaluation Report",
        "",
        "## Experiment Configuration",
        f"- **Environment Backend**: `{config['env']}`",
        f"- **Red Agent**: `{config['red']}`",
        f"- **Reward Mode**: `{config['reward_mode']}`",
        f"- **Seeds**: `{config['seeds']}`",
        f"- **Max Steps / Episode**: `{config['max_steps']}`",
        f"- **Smoke Auto-Train Timesteps**: `{config['smoke_timesteps']}`",
        f"- **IDS Score Bank**: `{config.get('ids_score_bank') or 'simulator-derived'}`",
        "",
        "## Comparative Benchmark Summary",
        "",
        "| Agent | Mean Reward (std) | Std CAGE Reward (std) | Compromise Rate | Unnecessary Restores | Disruption Rate | Availability | Latency Mean / p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| `{row['agent_name']}` | "
            f"{row['mean_reward']:.3f} ({row['std_reward']:.3f}) | "
            f"{row['mean_standard_reward']:.3f} ({row['std_standard_reward']:.3f}) | "
            f"{row['mean_compromise_rate']:.4f} | "
            f"{row['mean_unnecessary_restores']:.2f} | "
            f"{row['mean_restoration_disruption_rate']:.4f} | "
            f"{row['mean_service_availability']:.4f} | "
            f"{row['mean_response_latency_ms']:.3f} / {row['p95_response_latency_ms']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "- All episodes are executed via `IPS.cage.run_episode.run_single_episode(..., write_outputs=False)` for identical metric and latency instrumentation.",
            "- `Std CAGE Reward` logs the unmodified CAGE Challenge 2 reward alongside the active `disruption_aware` objective for fair cross-mode comparison.",
            "- `ppo_ids_bridge` consumes the causal 117-dim observation vector (`52` CAGE base + `65` observable 4-tier IDS features).",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_benchmark(
    env_type: str = "mock",
    red_agent: str = "b_line",
    reward_mode: str = "disruption_aware",
    seeds: Sequence[int] = (42, 43, 44),
    max_steps: int = 100,
    agents: Sequence[str] = ("no_defense", "rule_based", "ppo", "ppo_ids_bridge"),
    ppo_model: Optional[Union[str, Path]] = None,
    ppo_bridge_model: Optional[Union[str, Path]] = None,
    ids_score_bank: Optional[Union[str, Path]] = None,
    smoke_timesteps: int = 0,
    output_dir: Union[str, Path] = Path("IPS/outputs/eval"),
    *,
    env: Optional[str] = None,
    red: Optional[str] = None,
) -> Dict[str, Any]:
    """Run multi-seed comparative evaluation across baseline and PPO agents."""
    active_env_type = env if env is not None else env_type
    active_red = red if red is not None else red_agent
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed")

    agent_list = list(agents)
    unknown = [a for a in agent_list if a not in SUPPORTED_AGENTS]
    if unknown:
        raise ValueError(
            f"Unsupported agent(s): {unknown}. Supported: {list(SUPPORTED_AGENTS)}"
        )

    resolved_ppo_model = Path(ppo_model) if ppo_model is not None else None
    resolved_bridge_model = Path(ppo_bridge_model) if ppo_bridge_model is not None else None

    if "ppo" in agent_list and resolved_ppo_model is None and smoke_timesteps <= 0:
        raise ValueError(
            "Agent 'ppo' was requested without --ppo-model. "
            "Pass --ppo-model PATH or set --smoke-timesteps > 0 for smoke auto-training."
        )
    if (
        "ppo_ids_bridge" in agent_list
        and resolved_bridge_model is None
        and smoke_timesteps <= 0
    ):
        raise ValueError(
            "Agent 'ppo_ids_bridge' was requested without --ppo-bridge-model. "
            "Pass --ppo-bridge-model PATH or set --smoke-timesteps > 0 for smoke auto-training."
        )

    if resolved_ppo_model is not None and not resolved_ppo_model.exists():
        raise FileNotFoundError(f"PPO model not found: {resolved_ppo_model}")
    if resolved_bridge_model is not None and not resolved_bridge_model.exists():
        raise FileNotFoundError(f"PPO+IDS-Bridge model not found: {resolved_bridge_model}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "ppo" in agent_list and resolved_ppo_model is None:
        smoke_n_steps = min(256, max(16, int(smoke_timesteps)))
        resolved_ppo_model = train_ppo(
            env_type=active_env_type,
            red_agent=active_red,
            reward_mode=reward_mode,
            use_ids_bridge=False,
            seed=seed_list[0],
            total_timesteps=int(smoke_timesteps),
            max_steps=int(max_steps),
            n_steps=smoke_n_steps,
            batch_size=min(64, smoke_n_steps),
            checkpoint_freq=max(64, int(smoke_timesteps) // 2),
            checkpoint_dir=out_dir / "models" / "ppo",
            run_name="smoke_ppo",
        )

    if "ppo_ids_bridge" in agent_list and resolved_bridge_model is None:
        smoke_n_steps = min(256, max(16, int(smoke_timesteps)))
        resolved_bridge_model = train_ppo(
            env_type=active_env_type,
            red_agent=active_red,
            reward_mode=reward_mode,
            use_ids_bridge=True,
            ids_score_bank=ids_score_bank,
            seed=seed_list[0],
            total_timesteps=int(smoke_timesteps),
            max_steps=int(max_steps),
            n_steps=smoke_n_steps,
            batch_size=min(64, smoke_n_steps),
            checkpoint_freq=max(64, int(smoke_timesteps) // 2),
            checkpoint_dir=out_dir / "models" / "ppo_ids_bridge",
            run_name="smoke_ppo_ids_bridge",
        )

    episodes_by_agent: Dict[str, List[Dict[str, Any]]] = {}
    summary_rows: List[Dict[str, Any]] = []
    agents_map: Dict[str, Dict[str, Any]] = {}

    for agent_name in agent_list:
        use_bridge = agent_name == "ppo_ids_bridge"
        model_path: Optional[Path] = None
        if agent_name == "ppo":
            model_path = resolved_ppo_model
        elif agent_name == "ppo_ids_bridge":
            model_path = resolved_bridge_model

        ep_dicts: List[Dict[str, Any]] = []
        for seed in seed_list:
            summary, _ = run_single_episode(
                env_type=active_env_type,
                red_agent=active_red,
                agent_name=agent_name,
                reward_mode=reward_mode,
                use_ids_bridge=use_bridge,
                ids_score_bank=ids_score_bank if use_bridge else None,
                model_path=model_path,
                seed=seed,
                max_steps=int(max_steps),
                write_outputs=False,
            )
            ep_dicts.append(summary.model_dump())

        agg = _aggregate_agent_metrics(agent_name, ep_dicts)
        episodes_by_agent[agent_name] = ep_dicts
        summary_rows.append(agg)
        agents_map[agent_name] = {
            **agg,
            "episodes": ep_dicts,
        }

    config = {
        "env": active_env_type,
        "red": active_red,
        "reward_mode": reward_mode,
        "seeds": seed_list,
        "max_steps": int(max_steps),
        "agents": agent_list,
        "ppo_model": str(resolved_ppo_model) if resolved_ppo_model is not None else None,
        "ppo_bridge_model": (
            str(resolved_bridge_model) if resolved_bridge_model is not None else None
        ),
        "ids_score_bank": str(ids_score_bank) if ids_score_bank is not None else None,
        "smoke_timesteps": int(smoke_timesteps),
    }

    results: Dict[str, Any] = {
        "config": config,
        "summary": summary_rows,
        "agents": agents_map,
        "episodes": episodes_by_agent,
    }

    (out_dir / "eval_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    pd.DataFrame(summary_rows).to_csv(out_dir / "eval_summary.csv", index=False)
    (out_dir / "eval_report.md").write_text(
        _render_markdown_report(config, summary_rows), encoding="utf-8"
    )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-seed comparative benchmark evaluator for AEGIS Autonomous IPS."
    )
    parser.add_argument("--env", choices=["mock", "cyborg"], default="mock")
    parser.add_argument("--red", choices=["b_line", "meander", "sleep"], default="b_line")
    parser.add_argument(
        "--reward-mode",
        choices=["standard", "disruption_aware"],
        default="disruption_aware",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["no_defense", "rule_based", "ppo", "ppo_ids_bridge"],
    )
    parser.add_argument("--ppo-model", type=Path, default=None)
    parser.add_argument("--ppo-bridge-model", type=Path, default=None)
    parser.add_argument("--ids-score-bank", type=Path, default=None)
    parser.add_argument("--smoke-timesteps", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("IPS/outputs/eval"))
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    evaluate_benchmark(
        env_type=args.env,
        red_agent=args.red,
        reward_mode=args.reward_mode,
        seeds=args.seeds,
        max_steps=args.max_steps,
        agents=args.agents,
        ppo_model=args.ppo_model,
        ppo_bridge_model=args.ppo_bridge_model,
        ids_score_bank=args.ids_score_bank,
        smoke_timesteps=args.smoke_timesteps,
        output_dir=args.output_dir,
    )
    print(f"Evaluation artifacts written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
