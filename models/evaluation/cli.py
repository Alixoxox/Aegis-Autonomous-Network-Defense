"""Command line entry points for the Aegis benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapters import ChampionAdapter
from .evaluate import evaluate_benchmark
from .manifest import BENCHMARK_VERSION, OBSERVATION_GROUPED_SOURCES, build_manifest
from .overlap import audit_overlaps, build_capture_map, write_audit


def _contract(path: str | None) -> dict:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_manifest_command(args: argparse.Namespace) -> None:
    contract = _contract(args.model_contract)
    frozen_threshold = args.frozen_threshold
    if frozen_threshold is None:
        frozen_threshold = contract.get("threshold")
    guardrail = contract.get("behavioral_guardrail")
    manifest = build_manifest(
        args.experiment_dir,
        args.output,
        benchmark_version=args.benchmark_version,
        threshold_policy=args.threshold_policy,
        frozen_threshold=frozen_threshold,
        guardrail=guardrail,
        model_contract=args.model_contract,
    )
    print(json.dumps({"manifest": str(args.output), "splits": manifest["splits"]}, indent=2))


def audit_command(args: argparse.Namespace) -> None:
    contract = _contract(args.model_contract)
    report = audit_overlaps(
        args.experiment_dir,
        model_features=contract.get("model_features"),
        batch_size=args.batch_size,
        include_label_conflicts=not args.no_label_conflicts,
        include_source_overlap=not args.no_source_overlap,
    )
    write_audit(report, args.output)
    print(json.dumps({"audit": str(args.output), "gate": report["gate"]}, indent=2))


def capture_map_command(args: argparse.Namespace) -> None:
    report = build_capture_map(
        args.experiment_dir,
        batch_size=args.batch_size,
        observation_grouped_sources=tuple(args.observation_grouped_sources),
    )
    write_audit(report, args.output)
    print(json.dumps({
        "capture_map": str(args.output),
        "sources": len(report["sources"]),
        "warnings": report["warnings"],
    }, indent=2))


def evaluate_command(args: argparse.Namespace) -> None:
    if args.adapter != "champion":
        raise SystemExit(f"Unknown adapter: {args.adapter}")
    adapter = ChampionAdapter(args.bundle_dir)
    report = evaluate_benchmark(
        args.manifest,
        adapter,
        args.output,
        batch_size=args.batch_size,
        bootstrap_iterations=args.bootstrap_iterations,
        splits=tuple(args.splits),
        allow_reread=args.allow_reread,
        train_disjoint=not args.no_train_disjoint,
    )
    print(json.dumps({
        "report": str(args.output),
        "threshold": report["resolved_threshold"],
        "splits": list(report["splits"]),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Aegis model-agnostic evaluation benchmark")
    parser.add_argument("--version", action="version", version=BENCHMARK_VERSION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("build-manifest")
    manifest_parser.add_argument("--experiment-dir", default="data/data_repair_v5")
    manifest_parser.add_argument("--output", default="reports/benchmark_v1/benchmark_manifest.json")
    manifest_parser.add_argument("--model-contract", default="models/champion/contract.json")
    manifest_parser.add_argument("--threshold-policy", default="external_frozen")
    manifest_parser.add_argument("--frozen-threshold", type=float)
    manifest_parser.add_argument("--benchmark-version", default=BENCHMARK_VERSION)
    manifest_parser.set_defaults(func=build_manifest_command)

    audit_parser = subparsers.add_parser("audit-overlap")
    audit_parser.add_argument("--experiment-dir", default="data/data_repair_v5")
    audit_parser.add_argument("--model-contract", default="models/champion/contract.json")
    audit_parser.add_argument("--output", default="reports/benchmark_v1/overlap_audit.json")
    audit_parser.add_argument("--batch-size", type=int, default=250_000)
    audit_parser.add_argument("--no-label-conflicts", action="store_true")
    audit_parser.add_argument("--no-source-overlap", action="store_true")
    audit_parser.set_defaults(func=audit_command)

    capture_parser = subparsers.add_parser("capture-map")
    capture_parser.add_argument("--experiment-dir", default="data/data_repair_v5")
    capture_parser.add_argument("--output", default="reports/benchmark_v2/capture_map.json")
    capture_parser.add_argument("--batch-size", type=int, default=250_000)
    capture_parser.add_argument(
        "--observation-grouped-sources",
        nargs="+",
        default=list(OBSERVATION_GROUPED_SOURCES),
    )
    capture_parser.set_defaults(func=capture_map_command)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--manifest", default="reports/benchmark_v1/benchmark_manifest.json")
    evaluate_parser.add_argument("--adapter", default="champion")
    evaluate_parser.add_argument("--bundle-dir", default="models/champion")
    evaluate_parser.add_argument("--output", default="reports/benchmark_v1/champion_evaluation.json")
    evaluate_parser.add_argument("--batch-size", type=int, default=200_000)
    evaluate_parser.add_argument("--bootstrap-iterations", type=int, default=200)
    evaluate_parser.add_argument("--splits", nargs="+", default=["test"])
    evaluate_parser.add_argument("--allow-reread", action="store_true")
    evaluate_parser.add_argument("--no-train-disjoint", action="store_true")
    evaluate_parser.set_defaults(func=evaluate_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
