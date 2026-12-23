"""Black-box acceptance tests for IPS/cage/baselines.py."""

from __future__ import annotations

import numpy as np
import pytest

from IPS.cage.baselines import NoDefenseAgent, RandomValidAgent, RuleBasedBlueAgent
from IPS.cage.env_adapter import CAGE2_HOSTS, MockCAGEEnv, decode_action, encode_action


class TestBaselineAgents:
    def test_no_defense_agent_always_sleeps(self) -> None:
        agent = NoDefenseAgent()
        obs = np.zeros(52, dtype=np.float32)
        assert agent.act(obs) == 0
        dec = agent.decide(obs)
        assert dec.mode == "no_defense"
        assert dec.action == "Sleep"
        assert dec.target is None

    def test_random_valid_agent_deterministic_and_in_range(self) -> None:
        a1 = RandomValidAgent(seed=123)
        a2 = RandomValidAgent(seed=123)
        obs = np.zeros(52, dtype=np.float32)
        acts1 = [a1.act(obs) for _ in range(25)]
        acts2 = [a2.act(obs) for _ in range(25)]
        assert acts1 == acts2
        assert all(0 <= act < 54 for act in acts1)

        dec = a1.decide(obs)
        assert dec.mode == "random"
        assert 0 <= (dec.action_id or 0) < 54

    def test_rule_based_escalation_monitor_analyse_remove_restore(self) -> None:
        agent = RuleBasedBlueAgent(restore_cooldown=5, remove_cooldown=2, analyse_cooldown=2)
        ent0 = CAGE2_HOSTS.index("Enterprise0")

        # 1. Scan/exploit signal -> Analyse(Enterprise0)
        obs_scan = np.zeros(52, dtype=np.float32)
        obs_scan[4 * ent0 + 0] = 1.0
        act1 = agent.act(obs_scan, {"step": 1, "ids_alerts": []})
        assert decode_action(act1) == ("Analyse", "Enterprise0")

        # 2. Confirmed privileged compromise -> Restore(Enterprise0)
        agent.reset()
        obs_priv = np.zeros(52, dtype=np.float32)
        obs_priv[4 * ent0 + 2] = 1.0
        obs_priv[4 * ent0 + 3] = 1.0
        act2 = agent.act(obs_priv, {"step": 1, "ids_alerts": []})
        assert decode_action(act2) == ("Restore", "Enterprise0")

        # 3. Suspected user compromise after recent Analyse (priv=0) -> Remove(Enterprise0)
        agent.reset()
        obs_susp = np.zeros(52, dtype=np.float32)
        obs_susp[4 * ent0 + 2] = 0.5
        act_analyse = agent.act(obs_susp, {"step": 1, "ids_alerts": []})
        assert decode_action(act_analyse) == ("Analyse", "Enterprise0")
        obs_user_confirmed = np.zeros(52, dtype=np.float32)
        obs_user_confirmed[4 * ent0 + 2] = 1.0
        obs_user_confirmed[4 * ent0 + 3] = 0.0
        act_remove = agent.act(obs_user_confirmed, {"step": 2, "ids_alerts": []})
        assert decode_action(act_remove) == ("Remove", "Enterprise0")

    def test_anti_redundant_restore_zero_unnecessary_on_sleep_mode(self) -> None:
        env = MockCAGEEnv(red_agent="sleep", max_steps=60)
        agent = RuleBasedBlueAgent()
        agent.reset()
        obs, info = env.reset(seed=42)

        unnecessary_restores = 0
        for _ in range(60):
            action = agent.act(obs, info)
            obs, _, _, _, info = env.step(action)
            if info["unnecessary_restore"]:
                unnecessary_restores += 1

        assert unnecessary_restores == 0

    def test_rule_based_beats_naive_restorer_on_disruption(self) -> None:
        def run_with_agent(agent_fn) -> tuple[int, int]:
            env = MockCAGEEnv(red_agent="b_line", max_steps=40)
            obs, info = env.reset(seed=42)
            unnecessary = 0
            total_restores = 0
            for step_i in range(40):
                action = agent_fn(obs, info, step_i)
                obs, _, _, _, info = env.step(action)
                if info["restore_executed"]:
                    total_restores += 1
                if info["unnecessary_restore"]:
                    unnecessary += 1
            return total_restores, unnecessary

        rb = RuleBasedBlueAgent()
        rb.reset()
        _, rb_unnecessary = run_with_agent(lambda o, i, _: rb.act(o, i))

        # Naive restorer that immediately restores Enterprise0..2 in round-robin
        naive_targets = ["Enterprise0", "Enterprise1", "Enterprise2", "Op_Server0"]
        _, naive_unnecessary = run_with_agent(
            lambda _o, _i, s: encode_action("Restore", naive_targets[s % len(naive_targets)])
        )
        assert rb_unnecessary < naive_unnecessary

    def test_strict_observability_no_ground_truth_leakage(self) -> None:
        agent = RuleBasedBlueAgent()
        agent.reset()
        clean_obs = np.zeros(52, dtype=np.float32)
        poisoned_info = {
            "step": 1,
            "ids_alerts": [],
            "compromised_hosts": ["Enterprise0", "Op_Server0"],
            "compromise_count": 2,
            "privileged_compromise_count": 2,
        }
        for step_idx in range(1, 7):
            poisoned_info["step"] = step_idx
            dec = agent.decide(clean_obs, poisoned_info)
            assert dec.action in {"Sleep", "Monitor"}
            assert dec.target is None
