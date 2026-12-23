"""Build and validate immutable benchmark manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import (
    DEVELOPMENT_SPLITS,
    EVALUATION_MODES,
    METADATA_COLUMNS,
    SPLIT_NAMES,
    feature_columns,
    parquet_metadata,
    split_path,
)

BENCHMARK_VERSION = "benchmark_v2"

SPLIT_ROLES = {
    "train": "fit",
    "selection": "checkpoint_selection",
    "calibration": "threshold_calibration",
    "test": "final_test_read_once",
    "diagnostic": "diagnostic_late_ton_development_exposed",
    "external_test": "external_generalization_author_labels",
}

SPLIT_SCORING = {
    "train": False,
    "selection": False,
    "calibration": False,
    "test": True,
    "diagnostic": False,
    "external_test": False,
}

SPLIT_EVALUATION_MODES = {
    "train": "development",
    "selection": "development",
    "calibration": "development",
    "test": "supervised_unseen_capture",
    "diagnostic": "open_set_unseen_family",
    "external_test": "external_author_labels",
}

ALLOWED_THRESHOLD_POLICIES = {
    "external_frozen",
    "calibration_macro_median_fpr",
    "calibration_calibrated_fpr",
    "calibration_optimal_flow_balanced",
}

OBSERVATION_GROUPED_SOURCES = (
    "ALLFLOWMETER_HIKARI2021.csv",
    "HIKARI2022/ALLFLOWMETER_HIKARI2022.csv",
    "bccc-cpacket-cloud-ddos-2024/merged_CSVs.csv",
    "enterprise_malware_capture",
    "fortinet_fortigate",
    "splunk_botsv1",
    "splunk_corporate_tcp",
    "splunk_enterprise_ad_firewall",
    "splunk_enterprise_smb",
    "splunk_enterprise_tcp",
    "splunk_http",
    "splunk_ldap",
    "splunk_smb",
    "splunk_suricata_ids",
    "usnw-nb15-[CIC-Version-Update-2024]\\CICFlowMeter_out.csv",
)

DEVELOPMENT_EXPOSED = {
    "diagnostic": "family-disjoint late-ToN captures informed earlier model and guardrail development",
    "external_test": "PDMFC author labels contain a known inverted attacker-IP segment",
    "test": "captures were previously described as unseen and were used in miss autopsies",
}


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_preparation(experiment_dir: Path) -> dict[str, Any]:
    path = experiment_dir / "preparation.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _split_entry(experiment_dir: Path, split: str, preparation: dict[str, Any]) -> dict[str, Any]:
    path = split_path(experiment_dir, split)
    metadata = parquet_metadata(path)
    feature_meta = preparation.get("features", {}).get(path.name, {})
    return {
        "role": SPLIT_ROLES[split],
        "scoring": SPLIT_SCORING[split],
        "evaluation_mode": SPLIT_EVALUATION_MODES[split],
        "path": str(path.relative_to(experiment_dir)),
        "rows": metadata["rows"],
        "row_groups": metadata["row_groups"],
        "footer_sha256": feature_meta.get("footer_sha256"),
        "development": split in DEVELOPMENT_SPLITS,
        "development_exposed": (
            DEVELOPMENT_EXPOSED.get(split) if split in DEVELOPMENT_EXPOSED else None
        ),
        "read_policy": "single_read" if split == "test" else "allowed",
    }


def build_manifest(
    experiment_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    benchmark_version: str = BENCHMARK_VERSION,
    threshold_policy: str = "calibration_macro_median_fpr",
    frozen_threshold: float | None = None,
    guardrail: dict[str, Any] | None = None,
    model_contract: str | Path | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    experiment_dir = Path(experiment_dir)
    preparation = _read_preparation(experiment_dir)
    splits = {name: _split_entry(experiment_dir, name, preparation) for name in SPLIT_NAMES}

    reference_path = split_path(experiment_dir, "train")
    features = feature_columns(reference_path)
    for name, entry in splits.items():
        split_features = feature_columns(split_path(experiment_dir, name))
        if split_features != features:
            raise ValueError(f"{name} feature schema does not match train")

    contract: dict[str, Any] | None = None
    if model_contract is not None:
        with Path(model_contract).open("r", encoding="utf-8") as handle:
            contract = json.load(handle)

    if guardrail is None and contract is not None:
        guardrail = contract.get("behavioral_guardrail")

    decision_policy = {
        "threshold_policy": threshold_policy,
        "frozen_threshold": frozen_threshold,
        "guardrail": guardrail,
        "postprocessing": (
            "behavioral_guardrail"
            if guardrail and guardrail.get("enabled")
            else "none"
        ),
        "selection_rule": "selection split only; test is never used for checkpoint selection",
        "calibration_rule": "calibration split only; operating point is frozen before test",
    }
    decision_policy["policy_sha256"] = stable_hash(decision_policy)

    split_label_policy = {
        "external_test": "external_author_labels"
    }

    manifest = {
        "benchmark_version": benchmark_version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(experiment_dir),
        "dataset_policy": preparation.get("policy"),
        "split_policy": preparation.get("split_policy", {}),
        "features": {
            "feature_columns": features,
            "n_features": len(features),
            "metadata_columns": list(METADATA_COLUMNS),
        },
        "model_contract": contract,
        "splits": {
            name: {
                **entry,
                "label_policy": split_label_policy.get(name, "benchmark_labels"),
            }
            for name, entry in splits.items()
        },
        "capture_policy": {
            "default": "source_dataset",
            "observation_grouped_sources": list(OBSERVATION_GROUPED_SOURCES),
            "day_grouped_sources": ["Processed_Network_dataset\\Network_dataset_*.csv"],
            "note": (
                "source_dataset is capture-level for CIC/UWF/DAPT file or day splits. "
                "HIKARI, UNSW, BCCC, and enterprise sources are observation-grouped. "
                "ToN is calendar-day-grouped within source."
            ),
            "map_artifact": "reports/benchmark_v2/capture_map.json",
        },
        "label_policy": {
            "default": "benchmark_labels",
            "external_test": "external_author_labels",
            "known_inversions": [
                {
                    "dataset": "PDMFC",
                    "attacker_ips": ["192.168.61.51"],
                    "rule": "attacker_ip_is_attack",
                    "scoring": False,
                }
            ],
        },
        "decision_policy": decision_policy,
        "evaluation_protocol": {
            "development_splits": list(DEVELOPMENT_SPLITS),
            "final_test_split": "test",
            "diagnostic_split": "diagnostic",
            "external_split": "external_test",
            "test_read_policy": "single_read",
            "threshold_policy": threshold_policy,
            "frozen_threshold": frozen_threshold,
            "guardrail": guardrail,
            "selection_rule": decision_policy["selection_rule"],
            "calibration_rule": decision_policy["calibration_rule"],
        },
        "leakage_policy": {
            "hard_gate": "exact_full_row_overlap_across_splits == 0",
            "reported_risks": [
                "near_duplicate_feature_space_overlap",
                "observation_grouped_not_capture_grouped_sources",
                "development_exposed_diagnostic_and_test_captures",
                "guardrail_cutoffs_developed_with_test_error_autopsies",
            ],
            "development_exposed": DEVELOPMENT_EXPOSED,
        },
        "notes": notes or [],
    }
    manifest["content_hash"] = stable_hash({
        key: value for key, value in manifest.items()
        if key not in {"created_utc", "content_hash"}
    })

    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("; ".join(errors))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    version = manifest.get("benchmark_version")
    if not isinstance(version, str) or not version.strip():
        errors.append("benchmark_version must be a nonempty string")
    splits = manifest.get("splits", {})
    for name in SPLIT_NAMES:
        if name not in splits:
            errors.append(f"missing split: {name}")
    if splits.get("test", {}).get("role") != "final_test_read_once":
        errors.append("test split must have final_test_read_once role")
    if splits.get("test", {}).get("development"):
        errors.append("test split cannot be marked development")
    if splits.get("test", {}).get("read_policy") != "single_read":
        errors.append("test split must declare single_read")

    for name, entry in splits.items():
        mode = entry.get("evaluation_mode")
        if mode is not None and mode not in EVALUATION_MODES:
            errors.append(f"{name} has unsupported evaluation_mode: {mode}")
        if name == "external_test" and entry.get("scoring") is True:
            errors.append("external_test must be non-scoring when scores are author labels")
        if name in DEVELOPMENT_SPLITS and entry.get("scoring") is True:
            errors.append(f"development split {name} cannot be scoring")

    decision = manifest.get("decision_policy", {})
    protocol = manifest.get("evaluation_protocol", {})
    policy = decision.get("threshold_policy", protocol.get("threshold_policy"))
    if policy not in ALLOWED_THRESHOLD_POLICIES:
        errors.append(f"unsupported threshold policy: {policy}")
    frozen = decision.get("frozen_threshold", protocol.get("frozen_threshold"))
    if policy == "external_frozen" and frozen is None:
        errors.append("external_frozen policy requires frozen_threshold")
    if decision and decision.get("policy_sha256") is None:
        errors.append("decision_policy requires policy_sha256")

    features = manifest.get("features", {})
    if features.get("n_features") != len(features.get("feature_columns", [])):
        errors.append("n_features does not match feature_columns")

    if "content_hash" in manifest:
        expected = stable_hash({
            key: value for key, value in manifest.items()
            if key not in {"created_utc", "content_hash"}
        })
        if manifest["content_hash"] != expected:
            errors.append("content_hash does not match manifest contents")
    return errors


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("; ".join(errors))
    return manifest
