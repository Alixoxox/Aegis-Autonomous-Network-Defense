"""External unseen dataset discovery, split-isolation verification, and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from demo.backend.inference.engine import ModelEngine
from models.hybrid.evaluate import compute_metrics
from models.xgboost_final.features import UNIVERSAL_REQUIRED_RAW_COLS

ROOT = Path(__file__).resolve().parents[3]
SPLIT_COUNTS_PATH = ROOT / "data/data_repair_v5/split_counts.csv"
DIAGNOSTIC_PATH = Path(
    os.environ.get("AEGIS_CANONICAL_DIR", ROOT / "data/data_repair_v5/canonical")
).expanduser() / "diagnostic.parquet"
USER_SYNTHETIC_PATH = Path(r"C:\Users\Sufyan_Ali\Downloads\synthetic.parquet")

_EXCLUDED_ROOTS = [
    Path(os.environ.get("AEGIS_DATASETS_DIR", r"C:\Materials\FYDP - Datasets\excluded_academic")),
    ROOT / "data/excluded_academic",
]


def _resolve_excluded(filename: str) -> Path:
    for base in _EXCLUDED_ROOTS:
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return _EXCLUDED_ROOTS[0] / filename


CANDIDATE_DATASETS = [
    {
        "id": "diagnostic",
        "name": "Zero-Day Diagnostic Split (Unseen)",
        "path": DIAGNOSTIC_PATH,
        "description": "3.68M-row held-out zero-day diagnostic capture (0 train/val overlap)",
    },
    {
        "id": "insdn",
        "name": "InSDN (Excluded Academic)",
        "path": _resolve_excluded("insdn.parquet"),
        "description": "343K-row SDN intrusion dataset completely excluded from training splits",
    },
    {
        "id": "aci_iot_2023",
        "name": "ACI-IoT-2023 (Excluded Academic)",
        "path": _resolve_excluded("aci_iot_2023.parquet"),
        "description": "1.23M-row IoT intrusion dataset excluded from training splits",
    },
    {
        "id": "usb_ids_1",
        "name": "USB-IDS-1 (Excluded Academic)",
        "path": _resolve_excluded("usb_ids_1.parquet"),
        "description": "1.14M-row university intrusion dataset excluded from training splits",
    },
    {
        "id": "synthetic_local",
        "name": "Synthetic Benchmark Parquet",
        "path": USER_SYNTHETIC_PATH,
        "description": "Balanced synthetic network flow parquet (30.7K rows, 50/50 attack/benign)",
    },
]


def _load_train_val_sources() -> set[str]:
    if not SPLIT_COUNTS_PATH.is_file():
        return set()
    df = pd.read_csv(SPLIT_COUNTS_PATH)
    if "split" not in df.columns or "source_dataset" not in df.columns:
        return set()
    mask = df["split"].astype(str).str.lower().isin({"train", "val", "validation"})
    return set(df.loc[mask, "source_dataset"].dropna().astype(str).tolist())


def _truth_array(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0).to_numpy() != 0).astype(np.int8)
    lowered = series.astype(str).str.strip().str.lower()
    return (~lowered.isin({"", "0", "benign", "normal", "0.0", "false", "nan", "none"})).to_numpy(dtype=np.int8)


def _sample_balanced_parquet(path: Path, limit: int) -> pd.DataFrame:
    """Read a stratified benign/attack sample across row groups without loading multi-million-row files whole."""
    pf = pq.ParquetFile(path)
    n_groups = pf.metadata.num_row_groups
    if n_groups == 0:
        return pf.read().to_pandas()

    # Sample evenly across up to 8 row groups to capture diverse sources and both classes
    group_indices = sorted(set(round(i * (n_groups - 1) / min(7, max(n_groups - 1, 1))) for i in range(min(8, n_groups))))
    per_group = max(200, (limit * 2) // len(group_indices))
    chunks: List[pd.DataFrame] = []
    for gi in group_indices:
        part = pf.read_row_group(gi).to_pandas()
        if len(part) > per_group:
            part = part.sample(n=per_group, random_state=42 + gi)
        chunks.append(part)
    df = pd.concat(chunks, ignore_index=True)

    if "label" in df.columns and len(df) > limit:
        y = _truth_array(df["label"])
        benign = df[y == 0]
        attack = df[y == 1]
        if len(benign) > 0 and len(attack) > 0:
            half = limit // 2
            n_b = min(len(benign), half)
            n_a = min(len(attack), limit - n_b)
            n_b = min(len(benign), limit - n_a)
            df = pd.concat(
                [benign.sample(n=n_b, random_state=42), attack.sample(n=n_a, random_state=42)],
                ignore_index=True,
            ).sample(frac=1.0, random_state=42).reset_index(drop=True)
            return df

    if len(df) > limit:
        df = df.sample(n=limit, random_state=42).reset_index(drop=True)
    return df


def list_external_datasets() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for cand in CANDIDATE_DATASETS:
        p = Path(cand["path"])
        available = p.is_file()
        row_count = None
        if available:
            try:
                row_count = pq.ParquetFile(p).metadata.num_rows
            except Exception:
                row_count = None
        items.append({
            "id": cand["id"],
            "name": cand["name"],
            "path": str(p),
            "description": cand["description"],
            "available": available,
            "row_count": row_count,
        })
    return items


def evaluate_external_dataset(
    dataset_id: str,
    model_engine: ModelEngine,
    *,
    model: Optional[str] = None,
    policy: Optional[str] = None,
    limit: int = 5000,
) -> Dict[str, Any]:
    """Evaluate an unseen external dataset without using it for training or tuning."""
    match = next((c for c in CANDIDATE_DATASETS if c["id"] == dataset_id), None)
    if match is None:
        raise ValueError(f"Unknown dataset id: {dataset_id!r}")
    path = Path(match["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file is not present on disk: {path}")

    limit = max(10, min(int(limit), 25000))
    total_rows = pq.ParquetFile(path).metadata.num_rows
    df = _sample_balanced_parquet(path, limit)

    # Verify split isolation against split_counts.csv
    train_val_sources = _load_train_val_sources()
    dataset_sources = set()
    if "source_dataset" in df.columns:
        dataset_sources = set(df["source_dataset"].dropna().astype(str).unique().tolist())
    overlap = sorted(dataset_sources.intersection(train_val_sources))

    missing_required = [c for c in UNIVERSAL_REQUIRED_RAW_COLS if c not in df.columns]
    optional_behavioral = [
        "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
        "syn_flag", "ack_flag", "rst_flag", "fin_flag",
    ]
    missing_optional = [c for c in optional_behavioral if c not in df.columns]

    has_label = "label" in df.columns
    y_true = _truth_array(df["label"]) if has_label else None
    feature_df = df.drop(columns=["label"], errors="ignore")

    scored = model_engine.score_flows(feature_df, model=model, policy=policy)
    preds = scored["predictions"]
    y_pred = preds["alert"].to_numpy(dtype=bool)
    scores = preds["attack_score"].to_numpy(dtype=np.float64)

    metrics: Dict[str, Any] = {"has_ground_truth": has_label}
    if y_true is not None:
        raw_metrics = compute_metrics(y_true, y_pred, scores)
        metrics.update({
            "tp": raw_metrics["tp"],
            "fp": raw_metrics["fp"],
            "fn": raw_metrics["fn"],
            "tn": raw_metrics["tn"],
            "precision": round(raw_metrics["precision"], 4),
            "recall": round(raw_metrics["recall"], 4),
            "f1": round(raw_metrics["f1"], 4),
            "fpr": round(raw_metrics["fpr"], 4),
            "auroc": round(raw_metrics["auroc"], 4),
        })

    sample_flows: List[Dict[str, Any]] = []
    for idx in range(min(len(df), 200)):
        row = df.iloc[idx]
        pred = preds.iloc[idx]
        sample_flows.append({
            "src_ip": None if pd.isna(row.get("src_ip")) else str(row.get("src_ip")),
            "dst_ip": None if pd.isna(row.get("dst_ip")) else str(row.get("dst_ip")),
            "dst_port": None if pd.isna(row.get("dst_port")) else int(row.get("dst_port")),
            "protocol": None if pd.isna(row.get("protocol")) else str(row.get("protocol")),
            "source_dataset": None if pd.isna(row.get("source_dataset")) else str(row.get("source_dataset")),
            "ground_truth": int(y_true[idx]) if y_true is not None else None,
            "attack_score": float(pred["attack_score"]),
            "novelty_score": None if pd.isna(pred["novelty_score"]) else float(pred["novelty_score"]),
            "predicted_label": int(pred["label"]),
            "is_unknown": bool(pred["is_unknown"]),
            "alert": bool(pred["alert"]),
            "alert_level": str(pred["alert_level"]),
            "status": str(pred["status"]),
        })

    return {
        "dataset_id": dataset_id,
        "dataset_name": match["name"],
        "total_rows_in_file": total_rows,
        "evaluated_rows": len(df),
        "model": scored["model"],
        "policy": scored["policy"],
        "total_latency_ms": scored["total_latency_ms"],
        "per_flow_latency_ms": scored["per_flow_latency_ms"],
        "split_isolation": {
            "isolated_from_train_val": len(overlap) == 0,
            "overlapping_sources": overlap,
        },
        "schema_report": {
            "missing_required_columns": missing_required,
            "missing_optional_columns": missing_optional,
        },
        "metrics": metrics,
        "flows": sample_flows,
    }
