"""Resumable Stable-Baselines3 PPO training script for AEGIS Autonomous IPS."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from IPS.cage.env_adapter import make_cage_env
from IPS.cage.ids_bridge import IDSBridgeWrapper
from IPS.cage.rewards import apply_reward_mode

_STEP_RE = re.compile(r"(\d+)")


def _find_latest_checkpoint(search_dir: Path) -> Optional[Path]:
    if not search_dir.exists():
        return None
    zips = list(search_dir.glob("*.zip"))
    if not zips:
        return None

    def _sort_key(path: Path) -> Tuple[int, float]:
        matches = _STEP_RE.findall(path.stem)
        step_num = int(matches[-1]) if matches else -1
        return (step_num, path.stat().st_mtime)

    zips.sort(key=_sort_key)
    return zips[-1]


def _load_manifest(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_resume_source(
    resume_from: Path,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    target = Path(resume_from)
    if not target.exists():
        raise FileNotFoundError(f"Resume path does not exist: {target}")

    if target.is_file():
        if target.suffix.lower() != ".zip":
            raise ValueError(f"Resume file must be a .zip model checkpoint: {target}")
        manifest = _load_manifest(target.parent / "manifest.json")
        if manifest is None and target.parent.name == "checkpoints":
            manifest = _load_manifest(target.parent.parent / "manifest.json")
        return target, manifest

    manifest = _load_manifest(target / "manifest.json")
    candidates: List[Path] = []
    if manifest is not None:
        for key in ("final_model", "latest_checkpoint"):
            raw = manifest.get(key)
            if raw:
                p = Path(raw)
                if p.exists():
                    candidates.append(p)
                elif (target / p.name).exists():
                    candidates.append(target / p.name)
    if (target / "final_model.zip").exists():
        candidates.append(target / "final_model.zip")

    if candidates:
        return candidates[0], manifest

    latest_ckpt = _find_latest_checkpoint(target / "checkpoints") or _find_latest_checkpoint(target)
    if latest_ckpt is not None:
        return latest_ckpt, manifest

    raise FileNotFoundError(
        f"No .zip model checkpoint or final_model.zip found under resume directory: {target}"
    )


def _build_training_env(
    *,
    env_type: str,
    red_agent: str,
    reward_mode: str,
    use_ids_bridge: bool,
    ids_score_bank: Optional[Union[str, Path]] = None,
    max_steps: int,
    seed: int,
) -> Any:
    base_env = make_cage_env(
        env_type=env_type,
        red_agent=red_agent,
        max_steps=max_steps,
        seed=seed,
    )
    rewarded_env = apply_reward_mode(base_env, reward_mode=reward_mode)
    if use_ids_bridge or ids_score_bank is not None:
        alert_source = None
        if ids_score_bank is not None:
            from IPS.cage.detector_stream import RealAEGISAlertSource

            alert_source = RealAEGISAlertSource.from_file(ids_score_bank, seed=seed)
        rewarded_env = IDSBridgeWrapper(rewarded_env, alert_source=alert_source)
    return Monitor(rewarded_env)


def train_ppo(
    env_type: str = "mock",
    red_agent: str = "b_line",
    reward_mode: str = "disruption_aware",
    use_ids_bridge: bool = False,
    ids_score_bank: Optional[Union[str, Path]] = None,
    seed: int = 42,
    total_timesteps: int = 10_000,
    max_steps: int = 100,
    learning_rate: float = 3e-4,
    n_steps: int = 256,
    batch_size: int = 64,
    checkpoint_freq: int = 2_000,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    run_name: Optional[str] = None,
    resume_from: Optional[Union[str, Path]] = None,
    *,
    env: Optional[str] = None,
    red: Optional[str] = None,
) -> Path:
    """Train or resume a Stable-Baselines3 PPO policy and return ``final_model.zip``."""
    active_env_type = env if env is not None else env_type
    active_red = red if red is not None else red_agent
    effective_bridge = bool(use_ids_bridge or ids_score_bank is not None)

    if total_timesteps <= 0:
        raise ValueError(f"total_timesteps must be > 0, got {total_timesteps}")
    if checkpoint_freq <= 0:
        raise ValueError(f"checkpoint_freq must be > 0, got {checkpoint_freq}")

    resolved_run_name = run_name or (
        f"ppo_{'bridge_' if effective_bridge else ''}"
        f"{active_env_type}_{active_red}_{reward_mode}_seed{seed}"
    )
    out_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else Path("IPS/outputs/checkpoints") / resolved_run_name
    )
    checkpoints_subdir = out_dir / "checkpoints"
    checkpoints_subdir.mkdir(parents=True, exist_ok=True)

    set_random_seed(int(seed))
    torch.manual_seed(int(seed))

    wrapped_env = _build_training_env(
        env_type=active_env_type,
        red_agent=active_red,
        reward_mode=reward_mode,
        use_ids_bridge=effective_bridge,
        ids_score_bank=ids_score_bank,
        max_steps=int(max_steps),
        seed=int(seed),
    )

    try:
        resumed_path: Optional[Path] = None
        if resume_from is not None:
            ckpt_path, prev_manifest = _resolve_resume_source(Path(resume_from))
            resumed_path = ckpt_path
            if prev_manifest is not None and "use_ids_bridge" in prev_manifest:
                if bool(prev_manifest["use_ids_bridge"]) != effective_bridge:
                    raise ValueError(
                        f"Incompatible --use-ids-bridge={effective_bridge} for checkpoint "
                        f"{ckpt_path} trained with use_ids_bridge={prev_manifest['use_ids_bridge']}"
                    )
            model = PPO.load(str(ckpt_path), device="cpu")
            if tuple(model.observation_space.shape) != tuple(wrapped_env.observation_space.shape):
                raise ValueError(
                    f"Observation space mismatch on resume: model expects "
                    f"{model.observation_space.shape}, environment provides "
                    f"{wrapped_env.observation_space.shape} (use_ids_bridge={effective_bridge})"
                )
            model.set_env(wrapped_env)
            reset_num_timesteps = False
        else:
            effective_n_steps = min(int(n_steps), int(total_timesteps)) if total_timesteps < n_steps else int(n_steps)
            effective_n_steps = max(2, effective_n_steps)
            effective_batch_size = min(int(batch_size), effective_n_steps)
            model = PPO(
                policy="MlpPolicy",
                env=wrapped_env,
                learning_rate=float(learning_rate),
                n_steps=effective_n_steps,
                batch_size=effective_batch_size,
                seed=int(seed),
                verbose=0,
                device="cpu",
            )
            reset_num_timesteps = True

        callback = CheckpointCallback(
            save_freq=max(1, int(checkpoint_freq)),
            save_path=str(checkpoints_subdir),
            name_prefix="ppo_step",
            verbose=0,
        )

        model.learn(
            total_timesteps=int(total_timesteps),
            reset_num_timesteps=reset_num_timesteps,
            callback=callback,
            progress_bar=False,
        )

        final_model_path = out_dir / "final_model.zip"
        model.save(str(final_model_path))

        latest_ckpt = _find_latest_checkpoint(checkpoints_subdir)
        manifest = {
            "run_name": resolved_run_name,
            "env": active_env_type,
            "red": active_red,
            "reward_mode": reward_mode,
            "use_ids_bridge": effective_bridge,
            "ids_score_bank": str(ids_score_bank) if ids_score_bank is not None else None,
            "seed": int(seed),
            "max_steps": int(max_steps),
            "obs_shape": list(wrapped_env.observation_space.shape),
            "action_space_size": int(wrapped_env.action_space.n),
            "learning_rate": float(learning_rate),
            "n_steps": int(n_steps),
            "batch_size": int(batch_size),
            "checkpoint_freq": int(checkpoint_freq),
            "requested_additional_timesteps": int(total_timesteps),
            "completed_timesteps": int(model.num_timesteps),
            "latest_checkpoint": str(latest_ckpt) if latest_ckpt is not None else None,
            "final_model": str(final_model_path),
            "resumed_from": str(resumed_path) if resumed_path is not None else None,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return final_model_path
    finally:
        wrapped_env.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable PPO training for AEGIS Autonomous IPS (CAGE Challenge 2)."
    )
    parser.add_argument("--env", choices=["mock", "cyborg"], default="mock")
    parser.add_argument("--red", choices=["b_line", "meander", "sleep"], default="b_line")
    parser.add_argument(
        "--reward-mode",
        choices=["standard", "disruption_aware"],
        default="disruption_aware",
    )
    parser.add_argument("--use-ids-bridge", action="store_true")
    parser.add_argument("--ids-score-bank", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=10_000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint-freq", type=int, default=2_000)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    final_model = train_ppo(
        env_type=args.env,
        red_agent=args.red,
        reward_mode=args.reward_mode,
        use_ids_bridge=args.use_ids_bridge,
        ids_score_bank=args.ids_score_bank,
        seed=args.seed,
        total_timesteps=args.total_timesteps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        checkpoint_freq=args.checkpoint_freq,
        checkpoint_dir=args.checkpoint_dir,
        run_name=args.run_name,
        resume_from=args.resume_from,
    )
    print(f"Saved trained PPO model to {final_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
