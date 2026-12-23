"""Black-box acceptance tests for IPS/cage/env_adapter.py and IPS/cage/rewards.py."""

from __future__ import annotations

import importlib.util
import random
from types import SimpleNamespace
import numpy as np
import pytest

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
from IPS.cage.rewards import DisruptionAwareRewardWrapper, HOST_IMPACT_WEIGHTS, apply_reward_mode
from IPS.contracts.schemas import IDSAlertEvent


class TestInventoryAndActionEncoding:
    def test_canonical_hosts_and_ip_map(self) -> None:
        expected_hosts = (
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
        assert tuple(CAGE2_HOSTS) == expected_hosts
        assert len(HOST_IP_MAP) == 13
        for host in CAGE2_HOSTS:
            assert host in HOST_IP_MAP
            assert isinstance(HOST_IP_MAP[host], str)

    def test_action_encode_decode_roundtrip_all_54(self) -> None:
        assert ACTION_SPACE_SIZE == 54
        seen = set()
        for action_id in range(ACTION_SPACE_SIZE):
            verb, target = decode_action(action_id)
            seen.add((verb, target))
            assert encode_action(verb, target) == action_id
        assert len(seen) == 54
        assert decode_action(0) == ("Sleep", None)
        assert decode_action(1) == ("Monitor", None)

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("b_line", "b_line"),
            ("B_lineAgent", "b_line"),
            ("bline", "b_line"),
            ("meander", "meander"),
            ("Meander", "meander"),
            ("sleep", "sleep"),
            ("Sleep", "sleep"),
        ],
    )
    def test_normalize_red_agent_name(self, raw: str, expected: str) -> None:
        assert normalize_red_agent_name(raw) == expected

    def test_normalize_invalid_red_agent_raises(self) -> None:
        with pytest.raises(ValueError):
            normalize_red_agent_name("unknown_red")


class TestMockCAGEEnv:
    def test_spaces_and_deterministic_reset(self) -> None:
        env_a = MockCAGEEnv(red_agent="b_line", max_steps=20)
        env_b = MockCAGEEnv(red_agent="b_line", max_steps=20)

        assert env_a.action_space.n == 54
        assert env_a.observation_space.shape == (52,)
        assert env_a.observation_space.dtype == np.float32

        obs_a, info_a = env_a.reset(seed=123)
        obs_b, info_b = env_b.reset(seed=123)

        assert obs_a.shape == (52,)
        assert obs_a.dtype == np.float32
        assert np.all((obs_a >= 0.0) & (obs_a <= 1.0))
        assert np.array_equal(obs_a, obs_b)

        required_reset_keys = {
            "step",
            "ids_alerts",
            "compromise_count",
            "privileged_compromise_count",
            "compromised_hosts",
            "service_availability",
            "restore_executed",
            "unnecessary_restore",
            "standard_reward",
            "active_reward",
        }
        assert required_reset_keys.issubset(info_a.keys())
        assert info_a["step"] == 0
        assert info_a["restore_executed"] is False
        assert info_a["unnecessary_restore"] is False

        for step_idx in range(1, 10):
            sa = env_a.step(1)
            sb = env_b.step(1)
            assert np.array_equal(sa[0], sb[0])
            assert sa[1] == sb[1]
            assert sa[2] is False
            assert sa[3] is False
            assert sa[4]["step"] == step_idx

    def test_truncation_at_max_steps(self) -> None:
        env = MockCAGEEnv(red_agent="sleep", max_steps=5)
        env.reset(seed=42)
        for idx in range(1, 6):
            obs, reward, terminated, truncated, info = env.step(0)
            assert obs.shape == (52,)
            assert obs.dtype == np.float32
            assert terminated is False
            assert truncated is (idx == 5)
            assert info["step"] == idx
            for alert_dict in info["ids_alerts"]:
                ev = IDSAlertEvent.model_validate(alert_dict)
                assert ev.tier in {"none", "known_threat", "novel_anomaly", "critical_hybrid"}

    def test_sleep_red_never_compromises(self) -> None:
        env = MockCAGEEnv(red_agent="sleep", max_steps=25)
        _, info = env.reset(seed=7)
        assert info["compromise_count"] == 0
        for _ in range(25):
            _, _, _, _, info = env.step(0)
            assert info["compromise_count"] == 0
            assert info["privileged_compromise_count"] == 0
            assert info["compromised_hosts"] == []

    @pytest.mark.parametrize("red_agent", ["b_line", "meander"])
    def test_offensive_red_progresses_and_user0_rule(self, red_agent: str) -> None:
        env = MockCAGEEnv(red_agent=red_agent, max_steps=30)
        _, info = env.reset(seed=42)
        # User0 is excluded from compromise_count
        assert "User0" not in info["compromised_hosts"]
        assert HOST_IMPACT_WEIGHTS["User0"] == 0.0

        max_comp = 0
        for step_idx in range(30):
            # Even if Blue tries Remove("User0"), Red must re-acquire User0 and keep progressing
            action = encode_action("Remove", "User0") if step_idx == 2 else 0
            _, _, _, _, info = env.step(action)
            assert "User0" not in info["compromised_hosts"]
            max_comp = max(max_comp, info["compromise_count"])
        assert max_comp >= 1

    def test_analyse_remove_restore_and_decoy_mechanics(self) -> None:
        env = MockCAGEEnv(red_agent="sleep", max_steps=20)
        env.reset(seed=11)

        # Simulate user foothold on Enterprise0 (index 1)
        ent0_idx = CAGE2_HOSTS.index("Enterprise0")
        env._true_state["Enterprise0"] = 1

        # Analyse confirms user compromise (suspected_user=1.0, confirmed_priv=0.0)
        obs, _, _, _, _ = env.step(encode_action("Analyse", "Enterprise0"))
        assert obs[4 * ent0_idx + 2] == pytest.approx(1.0)
        assert obs[4 * ent0_idx + 3] == pytest.approx(0.0)

        # Remove clears user foothold without restore disruption
        obs, _, _, _, info = env.step(encode_action("Remove", "Enterprise0"))
        assert info["restore_executed"] is False
        assert info["unnecessary_restore"] is False
        assert info["compromise_count"] == 0
        assert np.all(obs[4 * ent0_idx : 4 * ent0_idx + 4] == 0.0)

        # Simulate privileged compromise on Enterprise0
        env._true_state["Enterprise0"] = 2
        obs, _, _, _, info = env.step(encode_action("Remove", "Enterprise0"))
        # Remove fails on privileged compromise and reveals confirmed_priv=1.0
        assert info["compromise_count"] == 1
        assert obs[4 * ent0_idx + 2] == pytest.approx(1.0)
        assert obs[4 * ent0_idx + 3] == pytest.approx(1.0)

        # Restore clears privileged compromise and obs flags
        obs, _, _, _, info = env.step(encode_action("Restore", "Enterprise0"))
        assert info["restore_executed"] is True
        assert info["unnecessary_restore"] is False
        assert info["compromise_count"] == 0
        assert np.all(obs[4 * ent0_idx : 4 * ent0_idx + 4] == 0.0)

        # Restoring an already-clean host triggers unnecessary_restore=True
        _, _, _, _, info = env.step(encode_action("Restore", "Enterprise0"))
        assert info["restore_executed"] is True
        assert info["unnecessary_restore"] is True

    def test_decoy_blocks_and_alerts_without_leaking_on_clean_sleep_env(self) -> None:
        env = MockCAGEEnv(red_agent="b_line", max_steps=20)
        env.reset(seed=42)
        # Place decoy on User1 (first target of b_line)
        _, _, _, _, info = env.step(encode_action("Decoy", "User1"))
        saw_alert = False
        for _ in range(8):
            _, _, _, _, info = env.step(encode_action("Monitor", None))
            if any(ev.get("alert") and ev.get("target_host") == "User1" for ev in info["ids_alerts"]):
                saw_alert = True
            if "User1" in info["compromised_hosts"]:
                break
        assert saw_alert or "User1" not in info["compromised_hosts"]

    def test_cyborg_backend_actionable_error_when_missing(self) -> None:
        if importlib.util.find_spec("CybORG") is not None:
            pytest.skip("CybORG is installed in this environment")
        with pytest.raises((ImportError, RuntimeError)) as exc_info:
            make_cage_env("cyborg", red_agent="b_line", max_steps=10, seed=42)
        msg = str(exc_info.value).lower()
        assert "mock" in msg or "cyborg" in msg


def test_cyborg_table_maps_by_hostname_and_decodes_status():
    table = SimpleNamespace(
        field_names=["Hostname", "Activity", "Compromised"],
        rows=[["User2", "Exploit", "User"], ["Enterprise1", "None", "Privileged"],
              ["User1", "Scan", "Unknown"]],
    )
    adapter = object.__new__(CybORGCAGE2Adapter)
    obs = adapter._format_obs(table).reshape(len(CAGE2_HOSTS), 4)
    np.testing.assert_array_equal(obs[CAGE2_HOSTS.index("User2")], [0, 1, 1, 0])
    np.testing.assert_array_equal(obs[CAGE2_HOSTS.index("Enterprise1")], [0, 0, 1, 1])
    np.testing.assert_array_equal(obs[CAGE2_HOSTS.index("User1")], [1, 0, 0.5, 0])
    np.testing.assert_array_equal(obs[CAGE2_HOSTS.index("User0")], [0, 0, 0, 0])


@pytest.mark.skipif(importlib.util.find_spec("CybORG") is None, reason="requires Scenario 2")
def test_cyborg_scenario2_seeded_reset_and_defensive_steps():
    adapter = CybORGCAGE2Adapter(max_steps=4, seed=1001)
    try:
        def trace():
            obs, _ = adapter.reset(seed=1001)
            assert adapter.observation_space.contains(obs)
            result = [(obs.tolist(), None)]
            for step in range(4):
                obs, reward, terminated, truncated, info = adapter.step(encode_action("Monitor"))
                assert adapter.observation_space.contains(obs)
                assert not terminated
                assert truncated == (step == 3)
                assert info["env_backend"] == "cyborg"
                result.append((obs.tolist(), reward))
            return result

        caller_rng = random.getstate()
        assert trace() == trace()
        assert random.getstate() == caller_rng
    finally:
        adapter.close()


class TestRewardsWrapper:
    def test_standard_mode_preserves_standard_reward(self) -> None:
        base = MockCAGEEnv(red_agent="b_line", max_steps=10)
        env = apply_reward_mode(base, "standard")
        env.reset(seed=42)
        for _ in range(5):
            _, reward, _, _, info = env.step(0)
            assert reward == pytest.approx(info["standard_reward"])

    def test_disruption_aware_penalizes_unnecessary_restore_and_preserves_standard_reward(self) -> None:
        env_clean = DisruptionAwareRewardWrapper(MockCAGEEnv(red_agent="sleep", max_steps=10))
        env_waste = DisruptionAwareRewardWrapper(MockCAGEEnv(red_agent="sleep", max_steps=10))
        env_clean.reset(seed=99)
        env_waste.reset(seed=99)

        _, r_sleep, _, _, info_sleep = env_clean.step(encode_action("Sleep", None))
        _, r_waste, _, _, info_waste = env_waste.step(encode_action("Restore", "Enterprise0"))

        assert info_sleep["standard_reward"] == pytest.approx(0.0)
        assert info_waste["unnecessary_restore"] is True
        assert info_waste["standard_reward"] < 0.0
        assert info_waste["active_reward"] == pytest.approx(r_waste)
        # Disruption-aware penalty makes unnecessary restore substantially worse than Sleep
        assert r_waste < r_sleep - 2.0
        # Standard reward remains logged separately and strictly greater than disruption-aware penalty
        assert info_waste["standard_reward"] > r_waste

    def test_disruption_aware_rewards_mitigation(self) -> None:
        base = MockCAGEEnv(red_agent="sleep", max_steps=10)
        env = DisruptionAwareRewardWrapper(base)
        env.reset(seed=42)
        base._true_state["Enterprise0"] = 1
        _, r_remove, _, _, info_remove = env.step(encode_action("Remove", "Enterprise0"))
        assert info_remove["compromise_count"] == 0
        assert info_remove["active_reward"] == pytest.approx(r_remove)
        assert r_remove > info_remove["standard_reward"]
