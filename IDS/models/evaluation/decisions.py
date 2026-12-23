"""Harness-owned decision policies for benchmark scores."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd


DST_PORT_MEAN = 10729.013605496308
DST_PORT_STD = 18345.44973036683


@dataclass(frozen=True)
class DecisionPolicy:
    threshold: float | None
    guardrail: dict[str, Any] | None = field(default=None)
    model_features: tuple[str, ...] = ()
    numeric_clip: float | None = None
    true_missing_to_nan: bool = True
    zero_byte_threshold: float | None = None
    mask_zero_bytes: bool = False

    def apply(
        self,
        scores: Sequence[float] | np.ndarray,
        frame: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> np.ndarray:
        resolved = self.threshold if threshold is None else float(threshold)
        if resolved is None:
            raise ValueError("A decision threshold is required")
        values = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Decision scores must be finite")
        attack = values >= resolved
        if not self.guardrail or not self.guardrail.get("enabled", False):
            return attack

        if not self.model_features:
            raise ValueError("Guardrail decisions require model_features")
        missing = sorted(set(self.model_features).difference(frame.columns))
        if missing:
            raise ValueError(f"Guardrail frame is missing model features: {missing}")

        from models.xgboost_final.features import apply_true_missingness

        raw = apply_true_missingness(
            frame,
            self.model_features,
            numeric_clip=self.numeric_clip,
            true_missing_to_nan=self.true_missing_to_nan,
            zero_byte_threshold=self.zero_byte_threshold,
            mask_zero_bytes=self.mask_zero_bytes,
        )
        return attack | self._guardrail_mask(raw, frame, values)

    def _guardrail_mask(
        self,
        raw: np.ndarray,
        frame: pd.DataFrame,
        scores: np.ndarray,
    ) -> np.ndarray:
        guardrail = self.guardrail or {}
        names = list(self.model_features)
        low_threshold = float(guardrail.get("low_threshold", -2.0))
        fraction_max = float(guardrail.get("fwd_packet_fraction_max", -0.70))
        protocol_feature = guardrail.get("protocol_feature", "protocol__protocol_tcp")
        duration_max = guardrail.get("duration_max")
        excluded_ports = guardrail.get("exclude_dst_ports") or []
        excluded_src_ports = guardrail.get("exclude_src_ports") or []
        raw_fraction_max = guardrail.get("raw_fwd_packet_fraction_max")

        tcp_index = names.index(protocol_feature) if protocol_feature in names else None
        fraction_index = (
            names.index("numeric__fwd_packet_fraction")
            if "numeric__fwd_packet_fraction" in names
            else None
        )
        duration_index = (
            names.index("numeric__duration")
            if "numeric__duration" in names and duration_max is not None
            else None
        )
        dst_index = (
            names.index("numeric__dst_port")
            if "numeric__dst_port" in names and excluded_ports
            else None
        )
        if tcp_index is None or fraction_index is None:
            return np.zeros(len(scores), dtype=bool)

        condition = (
            (scores >= low_threshold)
            & (raw[:, tcp_index] == 1.0)
            & (raw[:, fraction_index] <= fraction_max)
        )
        if duration_index is not None:
            condition &= raw[:, duration_index] <= float(duration_max)

        if raw_fraction_max is not None and {"fwd_packets", "bwd_packets"}.issubset(frame.columns):
            fwd = pd.to_numeric(frame["fwd_packets"], errors="coerce").to_numpy(dtype=np.float64)
            bwd = pd.to_numeric(frame["bwd_packets"], errors="coerce").to_numpy(dtype=np.float64)
            total = fwd + bwd
            valid = np.isfinite(fwd) & np.isfinite(bwd) & (total > 0)
            raw_fraction = fwd / np.where(valid, total, 1.0)
            condition &= valid & (raw_fraction <= float(raw_fraction_max))

        if excluded_ports:
            if "dst_port" in frame.columns:
                ports = pd.to_numeric(frame["dst_port"], errors="coerce").to_numpy()
                condition &= ~np.isin(ports, excluded_ports)
            elif dst_index is not None:
                for port in excluded_ports:
                    target = (float(port) - DST_PORT_MEAN) / DST_PORT_STD
                    condition &= ~(np.abs(raw[:, dst_index] - target) < 1e-3)

        if excluded_src_ports and "src_port" in frame.columns:
            src_ports = pd.to_numeric(frame["src_port"], errors="coerce").to_numpy()
            condition &= ~np.isin(src_ports, excluded_src_ports)
        return condition


def policy_from_manifest(
    manifest: dict[str, Any],
    *,
    model_features: Sequence[str] | None = None,
) -> DecisionPolicy:
    decision = manifest.get("decision_policy", {})
    protocol = manifest.get("evaluation_protocol", {})
    contract = manifest.get("model_contract") or {}
    threshold = decision.get("frozen_threshold", protocol.get("frozen_threshold"))
    guardrail = decision.get("guardrail", protocol.get("guardrail"))
    features = model_features or contract.get("model_features") or ()
    return DecisionPolicy(
        threshold=float(threshold) if threshold is not None else None,
        guardrail=guardrail,
        model_features=tuple(features),
        numeric_clip=contract.get("numeric_clip"),
        true_missing_to_nan=bool(contract.get("true_missing_to_nan", True)),
        zero_byte_threshold=contract.get("zero_byte_threshold"),
        mask_zero_bytes=bool(contract.get("mask_zero_bytes", False)),
    )
