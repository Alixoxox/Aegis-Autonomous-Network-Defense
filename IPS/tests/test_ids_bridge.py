"""Black-box acceptance tests for IPS/cage/ids_bridge.py."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from IPS.cage.env_adapter import CAGE2_HOSTS, MockCAGEEnv
from IPS.cage.ids_bridge import BRIDGE_OBS_DIM, IDSBridgeWrapper, IDS_FEATURES_PER_HOST


class _DummyNoAlertsEnv(gym.Env):
    """Minimal 52-dim env omitting info['ids_alerts'] to verify observable fallback."""

    def __init__(self) -> None:
        super().__init__()
        self.action_space = gym.spaces.Discrete(54)
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(52,), dtype=np.float32)
        self._step = 0
        self._true_state = {"Enterprise0": 2}  # Hidden state that must NOT leak

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        obs = np.zeros(52, dtype=np.float32)
        return obs, {"step": 0, "compromised_hosts": ["Enterprise0"], "compromise_count": 1}

    def step(self, action):
        self._step += 1
        obs = np.zeros(52, dtype=np.float32)
        if self._step == 1:
            # Only observable activity on User1 (index 9), NOT Enterprise0
            u1_idx = CAGE2_HOSTS.index("User1")
            obs[4 * u1_idx + 1] = 1.0
        return (
            obs,
            0.0,
            False,
            False,
            {"step": self._step, "compromised_hosts": ["Enterprise0"], "compromise_count": 1},
        )


class TestIDSBridgeWrapper:
    def test_dimensions_and_bounds(self) -> None:
        assert IDS_FEATURES_PER_HOST == 5
        assert BRIDGE_OBS_DIM == 117

        env = IDSBridgeWrapper(MockCAGEEnv(red_agent="b_line", max_steps=15))
        assert env.observation_space.shape == (117,)
        assert env.observation_space.dtype == np.float32

        obs, _ = env.reset(seed=42)
        assert obs.shape == (117,)
        assert obs.dtype == np.float32
        assert np.all((obs >= 0.0) & (obs <= 1.0))

        for _ in range(10):
            obs, _, _, _, _ = env.step(1)
            assert obs.shape == (117,)
            assert obs.dtype == np.float32
            assert np.all((obs >= 0.0) & (obs <= 1.0))
            assert np.all(np.isfinite(obs))

    def test_ema_update_and_decay_semantics(self) -> None:
        env = IDSBridgeWrapper(MockCAGEEnv(red_agent="sleep", max_steps=10))
        env.reset(seed=42)

        ent0_idx = CAGE2_HOSTS.index("Enterprise0")
        base_obs = np.zeros(52, dtype=np.float32)
        alert_info = {
            "ids_alerts": [
                {
                    "tier": "critical_hybrid",
                    "status": "attack",
                    "attack_score": 4.0,
                    "novelty_score": 0.25,
                    "alert": True,
                    "target_host": "Enterprise0",
                    "step": 1,
                }
            ]
        }

        obs_1 = env.extract_ids_features(base_obs, alert_info)
        assert len(env.last_step_events) == 1
        sl = slice(52 + 5 * ent0_idx, 52 + 5 * (ent0_idx + 1))
        feat_1 = obs_1[sl]

        # Expected: ema_attack_prob > 0, ema_novelty_norm > 0, tier_severity == 1.0, alert_rate == 0.2, active == 1.0
        assert feat_1[0] > 0.4
        assert feat_1[1] > 0.4
        assert feat_1[2] == pytest.approx(1.0)
        assert feat_1[3] == pytest.approx(0.2)
        assert feat_1[4] == pytest.approx(1.0)

        # Next step with zero alerts decays EMA & tier_severity by 0.7 and clears active/rate
        obs_2 = env.extract_ids_features(base_obs, {"ids_alerts": []})
        feat_2 = obs_2[sl]
        assert feat_2[0] == pytest.approx(feat_1[0] * 0.7, rel=1e-4)
        assert feat_2[1] == pytest.approx(feat_1[1] * 0.7, rel=1e-4)
        assert feat_2[2] == pytest.approx(feat_1[2] * 0.7, rel=1e-4)
        assert feat_2[3] == pytest.approx(0.0)
        assert feat_2[4] == pytest.approx(0.0)

    def test_strict_causality_no_true_state_leakage(self) -> None:
        base_clean = MockCAGEEnv(red_agent="sleep", max_steps=10)
        base_mutated = MockCAGEEnv(red_agent="sleep", max_steps=10)

        bridge_clean = IDSBridgeWrapper(base_clean)
        bridge_mutated = IDSBridgeWrapper(base_mutated)

        obs_a, _ = bridge_clean.reset(seed=77)
        obs_b, _ = bridge_mutated.reset(seed=77)
        assert np.array_equal(obs_a[52:], obs_b[52:])

        # Mutate hidden _true_state WITHOUT altering network ids_alerts
        base_mutated._true_state["Enterprise0"] = 2
        base_mutated._true_state["Op_Server0"] = 2

        obs_a1, _, _, _, info_a = bridge_clean.step(0)
        obs_b1, _, _, _, info_b = bridge_mutated.step(0)
        assert info_a["ids_alerts"] == info_b["ids_alerts"]
        assert np.array_equal(obs_a1[52:], obs_b1[52:])

    def test_missing_alerts_fallback_uses_only_observable_base_vector(self) -> None:
        bridge = IDSBridgeWrapper(_DummyNoAlertsEnv())
        obs0, _ = bridge.reset(seed=1)
        # Hidden Enterprise0 compromise must NOT appear in IDS features
        ent0_idx = CAGE2_HOSTS.index("Enterprise0")
        assert np.all(obs0[52 + 5 * ent0_idx : 52 + 5 * (ent0_idx + 1)] == 0.0)

        obs1, _, _, _, _ = bridge.step(1)
        u1_idx = CAGE2_HOSTS.index("User1")
        # Observable activity on User1 triggers synthetic alert feature on User1 only
        assert np.any(obs1[52 + 5 * u1_idx : 52 + 5 * (u1_idx + 1)] > 0.0)
        assert np.all(obs1[52 + 5 * ent0_idx : 52 + 5 * (ent0_idx + 1)] == 0.0)


class TestRealAEGISAlertSource:
    @staticmethod
    def _sample_bank() -> dict:
        return {
            "provenance": {"threshold": 0.3836, "classifier_sha256": "deadbeef"},
            "buckets": {
                "benign": [
                    {
                        "attack_score": 1.15,
                        "predicted_label": 1,
                        "alert": True,
                        "tier": "known_threat",
                        "status": "attack",
                        "dst_port": 443,
                        "protocol": "tcp",
                        "source_dataset": "test_benign_fp",
                    }
                ],
                "scan": [
                    {
                        "attack_score": -0.45,
                        "predicted_label": 0,
                        "alert": False,
                        "tier": "none",
                        "status": "benign",
                        "dst_port": 80,
                        "protocol": "tcp",
                        "source_dataset": "test_scan_fn",
                    }
                ],
                "exploit": [
                    {
                        "attack_score": 2.4,
                        "predicted_label": 1,
                        "alert": True,
                        "tier": "known_threat",
                        "status": "attack",
                        "dst_port": 445,
                        "protocol": "tcp",
                        "source_dataset": "test_exploit_tp",
                    }
                ],
                "critical": [
                    {
                        "attack_score": 3.8,
                        "predicted_label": 1,
                        "alert": True,
                        "tier": "known_threat",
                        "status": "attack",
                        "dst_port": 445,
                        "protocol": "tcp",
                        "source_dataset": "test_critical_tp",
                    }
                ],
            },
        }

    def test_determinism_causality_and_authentic_fp_fn_injection(self) -> None:
        from IPS.cage.detector_stream import RealAEGISAlertSource

        bank = self._sample_bank()
        src_a = RealAEGISAlertSource(bank, seed=123, background_benign_per_step=1)
        src_b = RealAEGISAlertSource(bank, seed=123, background_benign_per_step=1)

        bridge_a = IDSBridgeWrapper(_DummyNoAlertsEnv(), alert_source=src_a)
        bridge_b = IDSBridgeWrapper(_DummyNoAlertsEnv(), alert_source=src_b)

        obs_a0, _ = bridge_a.reset(seed=55)
        obs_b0, _ = bridge_b.reset(seed=55)
        assert np.array_equal(obs_a0, obs_b0)
        assert obs_a0.shape == (117,)
        assert np.all((obs_a0 >= 0.0) & (obs_a0 <= 1.0))

        # Step 1 has observable exploit on User1 and hidden compromise on Enterprise0.
        obs_a1, _, _, _, _ = bridge_a.step(1)
        obs_b1, _, _, _, _ = bridge_b.step(1)
        assert np.array_equal(obs_a1, obs_b1)
        user1_events = [e for e in bridge_a.last_step_events if e.target_host == "User1"]
        assert len(user1_events) == 1
        assert user1_events[0].attack_score == pytest.approx(2.4)
        assert user1_events[0].alert is True

        # Confirm authentic benign FP record from the score bank appears in the alert stream.
        fp_events = [e for e in bridge_a.last_step_events if e.attack_score == pytest.approx(1.15)]
        assert len(fp_events) == 1
        assert fp_events[0].alert is True

        # Confirm scan bucket delivers authentic missed-attack score (alert=False).
        scan_obs = np.zeros(52, dtype=np.float32)
        u2_idx = CAGE2_HOSTS.index("User2")
        scan_obs[4 * u2_idx] = 1.0
        scan_events = src_a.generate_alerts(scan_obs, step=2)
        u2_ev = [e for e in scan_events if e.target_host == "User2"]
        assert len(u2_ev) == 1
        assert u2_ev[0].alert is False
        assert u2_ev[0].attack_score == pytest.approx(-0.45)

    def test_run_single_episode_with_score_bank_file(self, tmp_path) -> None:
        import json
        from IPS.cage.run_episode import run_single_episode

        bank_file = tmp_path / "score_bank.json"
        bank_file.write_text(json.dumps(self._sample_bank()), encoding="utf-8")

        summary, logs = run_single_episode(
            env_type="mock",
            red_agent="b_line",
            agent_name="rule_based",
            reward_mode="disruption_aware",
            use_ids_bridge=True,
            ids_score_bank=bank_file,
            seed=42,
            max_steps=15,
            write_outputs=False,
        )
        assert summary.use_ids_bridge is True
        assert summary.steps == 15
        assert len(logs) == 15
