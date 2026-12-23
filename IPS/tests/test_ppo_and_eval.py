"""Black-box integration tests for run_episode, train_ppo, and evaluate."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from IPS.cage import evaluate, run_episode, train_ppo
from IPS.contracts.schemas import EpisodeStepLog


class TestRunEpisode:
    def test_run_single_episode_outputs_jsonl_and_csv(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "episodes"
        summary, logs = run_episode.run_single_episode(
            env_type="mock",
            red_agent="b_line",
            agent_name="rule_based",
            reward_mode="disruption_aware",
            use_ids_bridge=False,
            seed=42,
            max_steps=15,
            output_dir=out_dir,
            write_outputs=True,
        )
        assert summary.steps == 15
        assert len(logs) == 15
        assert summary.agent_name == "rule_based"

        jsonl_path = out_dir / f"{summary.episode_id}_steps.jsonl"
        csv_path = out_dir / f"{summary.episode_id}_summary.csv"
        assert jsonl_path.exists()
        assert csv_path.exists()

        lines = [line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 15
        for line in lines:
            parsed = EpisodeStepLog.model_validate_json(line)
            assert parsed.episode_id == summary.episode_id

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert rows[0]["episode_id"] == summary.episode_id
        assert int(rows[0]["steps"]) == 15

    def test_run_single_episode_no_write_outputs(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "no_write"
        summary, logs = run_episode.run_single_episode(
            env_type="mock",
            red_agent="sleep",
            agent_name="no_defense",
            reward_mode="standard",
            seed=7,
            max_steps=10,
            output_dir=out_dir,
            write_outputs=False,
        )
        assert summary.steps == 10
        assert len(logs) == 10
        assert not out_dir.exists()

    def test_run_episode_cli_main(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "cli_ep"
        rc = run_episode.main(
            [
                "--env",
                "mock",
                "--red",
                "b_line",
                "--agent",
                "rule_based",
                "--reward-mode",
                "disruption_aware",
                "--seed",
                "42",
                "--max-steps",
                "10",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        assert any(out_dir.glob("*_steps.jsonl"))
        assert any(out_dir.glob("*_summary.csv"))


class TestTrainPPOAndResume:
    @pytest.mark.parametrize("use_ids_bridge", [False, True])
    def test_train_ppo_smoke_and_resume_with_obs_mismatch_guard(
        self, tmp_path: Path, use_ids_bridge: bool
    ) -> None:
        run_dir = tmp_path / f"ppo_run_{'bridge' if use_ids_bridge else 'base'}"
        final_model = train_ppo.train_ppo(
            env_type="mock",
            red_agent="b_line",
            reward_mode="disruption_aware",
            use_ids_bridge=use_ids_bridge,
            seed=42,
            total_timesteps=256,
            max_steps=20,
            n_steps=64,
            batch_size=32,
            checkpoint_freq=128,
            checkpoint_dir=run_dir,
        )
        assert final_model.exists()
        manifest_path = run_dir / "manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["use_ids_bridge"] is use_ids_bridge
        assert manifest["obs_shape"] == ([117] if use_ids_bridge else [52])
        first_completed = int(manifest["completed_timesteps"])
        assert first_completed >= 256
        assert any((run_dir / "checkpoints").glob("ppo_step_*.zip"))

        # Resume training from saved run_dir / checkpoint
        resumed_model = train_ppo.train_ppo(
            env_type="mock",
            red_agent="b_line",
            reward_mode="disruption_aware",
            use_ids_bridge=use_ids_bridge,
            seed=42,
            total_timesteps=128,
            max_steps=20,
            n_steps=64,
            batch_size=32,
            checkpoint_freq=128,
            checkpoint_dir=run_dir,
            resume_from=run_dir,
        )
        assert resumed_model.exists()
        manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert int(manifest_after["completed_timesteps"]) > first_completed

        # Verify model runs in run_single_episode with matching observation mode
        agent_name = "ppo_ids_bridge" if use_ids_bridge else "ppo"
        summary, logs = run_episode.run_single_episode(
            env_type="mock",
            red_agent="b_line",
            agent_name=agent_name,
            reward_mode="disruption_aware",
            use_ids_bridge=use_ids_bridge,
            model_path=resumed_model,
            seed=42,
            max_steps=10,
            write_outputs=False,
        )
        assert summary.steps == 10
        assert len(logs) == 10

        # Mismatched bridge flag vs model observation space must raise ValueError
        wrong_agent = "ppo" if use_ids_bridge else "ppo_ids_bridge"
        with pytest.raises(ValueError):
            run_episode.run_single_episode(
                env_type="mock",
                red_agent="b_line",
                agent_name=wrong_agent,
                reward_mode="disruption_aware",
                use_ids_bridge=not use_ids_bridge,
                model_path=resumed_model,
                seed=42,
                max_steps=5,
                write_outputs=False,
            )


class TestEvaluateBenchmark:
    def test_evaluate_missing_ppo_model_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            evaluate.evaluate_benchmark(
                env_type="mock",
                red_agent="b_line",
                reward_mode="disruption_aware",
                seeds=[42],
                max_steps=10,
                agents=["no_defense", "ppo"],
                smoke_timesteps=0,
                output_dir=tmp_path / "missing_model_eval",
            )

    def test_evaluate_smoke_generates_json_csv_and_markdown(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "smoke_eval"
        results = evaluate.evaluate_benchmark(
            env_type="mock",
            red_agent="b_line",
            reward_mode="disruption_aware",
            seeds=[42, 43],
            max_steps=20,
            agents=["no_defense", "rule_based", "ppo", "ppo_ids_bridge"],
            smoke_timesteps=256,
            output_dir=out_dir,
        )

        json_path = out_dir / "eval_results.json"
        csv_path = out_dir / "eval_summary.csv"
        md_path = out_dir / "eval_report.md"

        assert json_path.exists()
        assert csv_path.exists()
        assert md_path.exists()

        parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
        assert isinstance(results, dict)
        assert "agents" in parsed_json or "summary" in parsed_json

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        assert len(csv_rows) == 4
        assert {row["agent_name"] for row in csv_rows} == {
            "no_defense",
            "rule_based",
            "ppo",
            "ppo_ids_bridge",
        }

        md_text = md_path.read_text(encoding="utf-8")
        assert "rule_based" in md_text
        assert "ppo_ids_bridge" in md_text
