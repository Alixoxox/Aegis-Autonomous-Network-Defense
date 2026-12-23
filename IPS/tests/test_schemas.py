"""Black-box contract tests for IPS/contracts/schemas.py."""

from __future__ import annotations

import math
import pytest
from pydantic import ValidationError

from IPS.contracts.schemas import (
    EpisodeStepLog,
    EpisodeSummary,
    IDSAlertEvent,
    IPSActionDecision,
)


class TestIDSAlertEvent:
    @pytest.mark.parametrize("tier", ["none", "known_threat", "novel_anomaly", "critical_hybrid"])
    def test_valid_tiers_and_sync_from_tier(self, tier: str) -> None:
        ev = IDSAlertEvent(tier=tier)
        assert ev.tier == tier
        assert ev.alert_level == tier

    @pytest.mark.parametrize("alert_level", ["none", "known_threat", "novel_anomaly", "critical_hybrid"])
    def test_sync_from_alert_level_only(self, alert_level: str) -> None:
        ev = IDSAlertEvent(alert_level=alert_level)
        assert ev.tier == alert_level
        assert ev.alert_level == alert_level

    def test_matching_tier_and_alert_level_succeeds(self) -> None:
        ev = IDSAlertEvent(tier="critical_hybrid", alert_level="critical_hybrid", status="attack", alert=True)
        assert ev.tier == "critical_hybrid"
        assert ev.alert_level == "critical_hybrid"

    def test_mismatched_tier_and_alert_level_raises(self) -> None:
        with pytest.raises(ValidationError):
            IDSAlertEvent(tier="known_threat", alert_level="novel_anomaly")

    @pytest.mark.parametrize("status", ["benign", "attack", "suspicious"])
    def test_valid_statuses(self, status: str) -> None:
        ev = IDSAlertEvent(status=status)
        assert ev.status == status

    def test_invalid_tier_or_status_rejected(self) -> None:
        with pytest.raises(ValidationError):
            IDSAlertEvent(tier="unknown_tier")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            IDSAlertEvent(status="compromised")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
    def test_non_finite_scores_rejected(self, bad_val: float) -> None:
        with pytest.raises(ValidationError):
            IDSAlertEvent(attack_score=bad_val)
        with pytest.raises(ValidationError):
            IDSAlertEvent(novelty_score=bad_val)

    def test_negative_novelty_or_invalid_ports_rejected(self) -> None:
        with pytest.raises(ValidationError):
            IDSAlertEvent(novelty_score=-0.01)
        with pytest.raises(ValidationError):
            IDSAlertEvent(dst_port=70000)
        with pytest.raises(ValidationError):
            IDSAlertEvent(src_port=-1)

    def test_protocol_normalization(self) -> None:
        ev = IDSAlertEvent(protocol="TCP")
        assert ev.protocol == "tcp"

    def test_from_aegis_record_coerces_nan_novelty(self) -> None:
        record = {
            "timestamp": 1700000000.5,
            "src_ip": "10.0.1.10",
            "src_port": 51234,
            "dst_ip": "10.0.2.10",
            "dst_port": 445,
            "protocol": "TCP",
            "attack_score": 2.45,
            "novelty_score": float("nan"),
            "predicted_label": 1,
            "is_unknown": False,
            "alert": True,
            "alert_level": "known_threat",
            "status": "attack",
            "policy": "hybrid_conservative",
            "latency_ms": 0.42,
        }
        ev = IDSAlertEvent.from_aegis_record(record, target_host="Enterprise0", step=7)
        assert ev.tier == "known_threat"
        assert ev.alert_level == "known_threat"
        assert ev.status == "attack"
        assert ev.novelty_score is None
        assert ev.protocol == "tcp"
        assert ev.target_host == "Enterprise0"
        assert ev.step == 7
        assert ev.alert is True


class TestIPSActionDecision:
    @pytest.mark.parametrize("action", ["Sleep", "Monitor", "Analyse", "Remove", "Restore", "Decoy", "DecoyApache"])
    def test_valid_actions(self, action: str) -> None:
        dec = IPSActionDecision(
            mode="rule_based",
            action=action,
            target=None if action in {"Sleep", "Monitor"} else "Enterprise0",
            reason="unit test",
            ttl_sec=60,
            status="executed",
            latency_ms=0.25,
            action_id=1,
            step=0,
        )
        assert dec.action == action

    def test_invalid_action_or_empty_mode_rejected(self) -> None:
        with pytest.raises(ValidationError):
            IPSActionDecision(mode="rule_based", action="Exploit")
        with pytest.raises(ValidationError):
            IPSActionDecision(mode="", action="Sleep")
        with pytest.raises(ValidationError):
            IPSActionDecision(mode="ppo", action="Sleep", action_id=54)


class TestEpisodeLogsAndSummary:
    def test_episode_step_log_and_summary_json_roundtrip(self) -> None:
        ev = IDSAlertEvent(
            tier="critical_hybrid",
            status="attack",
            attack_score=3.1,
            novelty_score=0.25,
            alert=True,
            target_host="Enterprise0",
            step=1,
        )
        dec = IPSActionDecision(
            mode="rule_based",
            action="Analyse",
            target="Enterprise0",
            reason="exploit detected",
            status="executed",
            latency_ms=0.15,
            action_id=3,
            step=1,
        )
        step_log = EpisodeStepLog(
            episode_id="ep_001",
            step=1,
            red_agent="b_line",
            env_backend="mock",
            reward=0.45,
            standard_reward=-0.1,
            cumulative_reward=0.45,
            cumulative_standard_reward=-0.1,
            compromise_count=1,
            privileged_compromise_count=0,
            step_unnecessary_restore=False,
            unnecessary_restores=0,
            restores_count=0,
            service_availability=1.0,
            response_latency_ms=0.15,
            decision=dec,
            ids_alerts=[ev],
            ids_alert_count=1,
        )
        restored = EpisodeStepLog.model_validate_json(step_log.model_dump_json())
        assert restored.episode_id == "ep_001"
        assert restored.ids_alerts[0].tier == "critical_hybrid"

        summary = EpisodeSummary(
            episode_id="ep_001",
            agent_name="rule_based",
            env_backend="mock",
            red_agent="b_line",
            reward_mode="disruption_aware",
            use_ids_bridge=False,
            seed=42,
            steps=10,
            total_reward=3.5,
            total_standard_reward=-1.0,
            mean_compromise_count=0.5,
            max_compromise_count=1,
            final_compromise_count=0,
            compromise_rate=0.5 / 13.0,
            total_restores=1,
            unnecessary_restores=0,
            restoration_disruption_rate=0.0,
            mean_service_availability=0.98,
            mean_response_latency_ms=0.2,
            p95_response_latency_ms=0.4,
            total_ids_alerts=4,
        )
        summary_rt = EpisodeSummary.model_validate_json(summary.model_dump_json())
        assert summary_rt.steps == 10
        assert summary_rt.use_ids_bridge is False

    def test_non_finite_reward_or_out_of_range_availability_rejected(self) -> None:
        dec = IPSActionDecision(mode="no_defense", action="Sleep", latency_ms=0.01)
        with pytest.raises(ValidationError):
            EpisodeStepLog(
                episode_id="ep_bad",
                step=0,
                red_agent="sleep",
                env_backend="mock",
                reward=float("nan"),
                standard_reward=0.0,
                cumulative_reward=0.0,
                cumulative_standard_reward=0.0,
                compromise_count=0,
                privileged_compromise_count=0,
                unnecessary_restores=0,
                restores_count=0,
                service_availability=1.0,
                response_latency_ms=0.01,
                decision=dec,
            )
        with pytest.raises(ValidationError):
            EpisodeStepLog(
                episode_id="ep_bad2",
                step=0,
                red_agent="sleep",
                env_backend="mock",
                reward=0.0,
                standard_reward=0.0,
                cumulative_reward=0.0,
                cumulative_standard_reward=0.0,
                compromise_count=0,
                privileged_compromise_count=0,
                unnecessary_restores=0,
                restores_count=0,
                service_availability=1.2,
                response_latency_ms=0.01,
                decision=dec,
            )
