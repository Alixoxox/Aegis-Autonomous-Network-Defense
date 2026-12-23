"""Real AEGIS Champion detector score-bank exporter & causal alert source.

Allows CAGE Challenge 2 (including WSL Ubuntu CybORG where xgboost/sklearn/pyarrow
are not installed) to inject *authentic* AEGIS Champion XGBoost score distributions
(true detections, missed attacks, and real benign false positives) causally from
only the 52-dim observable Blue vector — never reading hidden ground-truth state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from aegis_ids_paths import CANONICAL_DIR, CHAMPION_DIR

from IPS.cage.env_adapter import CAGE2_HOSTS, HOST_IP_MAP
from IPS.contracts.schemas import AEGIS_DEFAULT_THRESHOLD, IDSAlertEvent

DEFAULT_TEST_PARQUET = CANONICAL_DIR / "test.parquet"
DEFAULT_CHAMPION_DIR = CHAMPION_DIR
DEFAULT_SCORE_BANK_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "verification"


def _new_score_bank_path() -> Path:
    return DEFAULT_SCORE_BANK_ROOT / f"score-bank-{uuid.uuid4().hex}" / "aegis_champion_score_bank.json"


_SCAN_TOKENS = ("scan", "recon")
_CRITICAL_TOKENS = (
    "malware",
    "ransom",
    "backdoor",
    "bot",
    "c2",
    "infilt",
    "fortinet",
    "suricata",
    "botsv1",
)


def _classify_attack_bucket(row: Mapping[str, Any]) -> str:
    label_val = row.get("label")
    if label_val == 0:
        return "benign"
    haystack = " ".join(
        str(row.get(col) or "").lower()
        for col in ("source_dataset", "attack_category", "attack_family", "attack_technique")
    )
    if any(tok in haystack for tok in _SCAN_TOKENS):
        return "scan"
    if any(tok in haystack for tok in _CRITICAL_TOKENS):
        return "critical"
    return "exploit"


def _file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_champion_score_bank(
    parquet_path: Union[str, Path] = DEFAULT_TEST_PARQUET,
    *,
    champion_dir: Union[str, Path] = DEFAULT_CHAMPION_DIR,
    output_path: Optional[Union[str, Path]] = None,
    max_per_bucket: int = 400,
    max_row_groups: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """Score canonical flows with the frozen Champion XGBoost and save a portable JSON bank."""
    import pandas as pd
    import pyarrow.parquet as pq

    from models.xgboost_final.inference import load_detector, predict_flows

    pq_path = Path(parquet_path)
    champ_path = Path(champion_dir)
    out_path = Path(output_path) if output_path is not None else _new_score_bank_path()

    if not pq_path.is_file():
        raise FileNotFoundError(f"Canonical test parquet not found: {pq_path}")

    champion = load_detector(champ_path)
    contract = champion["contract"]
    threshold = float(contract.get("threshold", AEGIS_DEFAULT_THRESHOLD))
    classifier_sha = _file_sha256(champ_path / "classifier.ubj")

    pf = pq.ParquetFile(pq_path)
    num_rgs = pf.num_row_groups
    selected_rgs = sorted(
        {int(round(i)) for i in np.linspace(0, num_rgs - 1, min(num_rgs, max_row_groups))}
    )

    rng = np.random.default_rng(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "benign": [],
        "scan": [],
        "exploit": [],
        "critical": [],
    }
    bucket_caps = {k: int(max_per_bucket) for k in buckets}
    per_rg_take = 200

    for rg_idx in selected_rgs:
        if all(len(buckets[b]) >= bucket_caps[b] for b in buckets):
            break
        df_rg = pf.read_row_group(rg_idx).to_pandas()
        if "label" not in df_rg.columns or df_rg.empty:
            continue

        # Assign bucket tags vectorized so scanning dozens of row groups stays fast.
        df_rg = df_rg[df_rg["label"].isin([0, 1])].copy()
        if df_rg.empty:
            continue
        text_cols = [
            col
            for col in ("source_dataset", "attack_category", "attack_family", "attack_technique")
            if col in df_rg.columns
        ]
        if text_cols:
            haystack = (
                df_rg[text_cols[0]].fillna("").astype(str).str.lower()
            )
            for col in text_cols[1:]:
                haystack = haystack + " " + df_rg[col].fillna("").astype(str).str.lower()
        else:
            haystack = pd.Series("", index=df_rg.index)
        is_attack = df_rg["label"] == 1
        scan_pat = "|".join(_SCAN_TOKENS)
        crit_pat = "|".join(_CRITICAL_TOKENS)
        is_scan = is_attack & haystack.str.contains(scan_pat, regex=True)
        is_crit = is_attack & (~is_scan) & haystack.str.contains(crit_pat, regex=True)
        df_rg["_bucket"] = np.select(
            [~is_attack, is_scan, is_crit],
            ["benign", "scan", "critical"],
            default="exploit",
        )

        sampled_parts: List[pd.DataFrame] = []
        for b_name, cap in bucket_caps.items():
            need = cap - len(buckets[b_name])
            if need <= 0:
                continue
            sub = df_rg[df_rg["_bucket"] == b_name]
            if sub.empty:
                continue
            take = min(len(sub), max(25, need), per_rg_take)
            sampled_parts.append(
                sub.sample(n=take, random_state=int(rng.integers(0, 1_000_000)))
            )

        if not sampled_parts:
            continue

        batch = pd.concat(sampled_parts, ignore_index=True)
        preds = predict_flows(batch, champion)

        for idx in range(len(batch)):
            row = batch.iloc[idx]
            b_name = str(row["_bucket"])
            if len(buckets[b_name]) >= bucket_caps[b_name]:
                continue
            pred = preds.iloc[idx]
            alert_flag = bool(pred["alert"])
            dst_port_raw = row.get("dst_port")
            dst_port = None if pd.isna(dst_port_raw) else int(float(dst_port_raw))
            proto_raw = row.get("protocol")
            proto = "tcp" if pd.isna(proto_raw) else str(proto_raw).lower()
            src_ds = str(row.get("source_dataset") or "unknown")

            buckets[b_name].append(
                {
                    "attack_score": round(float(pred["attack_score"]), 6),
                    "predicted_label": int(pred["label"]),
                    "alert": alert_flag,
                    "tier": "known_threat" if alert_flag else "none",
                    "status": "attack" if alert_flag else "benign",
                    "dst_port": dst_port,
                    "protocol": proto,
                    "source_dataset": src_ds,
                }
            )

    def _rate(items: Sequence[Mapping[str, Any]]) -> Optional[float]:
        if not items:
            return None
        return round(sum(1 for it in items if it.get("alert")) / float(len(items)), 4)

    all_attacks = buckets["scan"] + buckets["exploit"] + buckets["critical"]
    bank: Dict[str, Any] = {
        "provenance": {
            "champion_dir": str(champ_path),
            "classifier_sha256": classifier_sha,
            "threshold": threshold,
            "source_parquet": str(pq_path),
            "row_groups_sampled": len(selected_rgs),
            "seed": int(seed),
            "bucket_counts": {k: len(v) for k, v in buckets.items()},
            "empirical_metrics": {
                "benign_fpr": _rate(buckets["benign"]),
                "scan_recall": _rate(buckets["scan"]),
                "exploit_recall": _rate(buckets["exploit"]),
                "critical_recall": _rate(buckets["critical"]),
                "overall_attack_recall": _rate(all_attacks),
            },
        },
        "buckets": buckets,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as handle:
        json.dump(bank, handle, indent=2)
    return bank


class RealAEGISAlertSource:
    """Causal alert generator backed by real scored AEGIS Champion XGBoost flows.

    Reads ONLY the 52-dimensional observable CAGE Blue vector (scan, exploit,
    suspected_user, confirmed_priv per host). Never inspects hidden ground truth.
    """

    def __init__(
        self,
        bank: Mapping[str, Any],
        *,
        seed: Optional[int] = None,
        background_benign_per_step: int = 1,
    ) -> None:
        raw_buckets = bank.get("buckets")
        if not isinstance(raw_buckets, Mapping):
            raise ValueError("Score bank JSON must contain a 'buckets' mapping")
        self.provenance: Dict[str, Any] = dict(bank.get("provenance") or {})
        self.buckets: Dict[str, List[Dict[str, Any]]] = {
            name: [dict(item) for item in (raw_buckets.get(name) or [])]
            for name in ("benign", "scan", "exploit", "critical")
        }
        if not any(self.buckets.values()):
            raise ValueError("Score bank contains zero scored records across all buckets")
        self.background_benign_per_step = max(0, int(background_benign_per_step))
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_file(
        cls,
        path: Union[str, Path],
        *,
        seed: Optional[int] = None,
        background_benign_per_step: int = 1,
    ) -> "RealAEGISAlertSource":
        bank_path = Path(path)
        if not bank_path.is_file():
            raise FileNotFoundError(f"AEGIS score bank not found: {bank_path}")
        payload = json.loads(bank_path.read_text(encoding="utf-8"))
        return cls(
            payload,
            seed=seed,
            background_benign_per_step=background_benign_per_step,
        )

    def reset(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def _draw(self, bucket: str, fallback: str = "exploit") -> Optional[Dict[str, Any]]:
        pool = self.buckets.get(bucket) or []
        if not pool and fallback:
            pool = self.buckets.get(fallback) or []
        if not pool:
            for alt in ("exploit", "critical", "scan", "benign"):
                if self.buckets.get(alt):
                    pool = self.buckets[alt]
                    break
        if not pool:
            return None
        idx = int(self._rng.integers(0, len(pool)))
        return pool[idx]

    def _record_to_event(
        self,
        rec: Mapping[str, Any],
        *,
        host: str,
        step: Optional[int],
    ) -> IDSAlertEvent:
        alert_flag = bool(rec.get("alert", False))
        tier = str(rec.get("tier") or ("known_threat" if alert_flag else "none"))
        status = str(rec.get("status") or ("attack" if alert_flag else "benign"))
        return IDSAlertEvent(
            tier=tier,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            attack_score=float(rec.get("attack_score", 0.0)),
            novelty_score=None,
            alert=alert_flag,
            dst_ip=HOST_IP_MAP.get(host),
            dst_port=rec.get("dst_port"),
            protocol=str(rec.get("protocol") or "tcp"),
            target_host=host,
            step=step,
            predicted_label=int(rec.get("predicted_label", 1 if alert_flag else 0)),
            is_unknown=False,
            policy="classifier_only",
        )

    def generate_alerts(
        self,
        base_obs: np.ndarray,
        *,
        step: Optional[int] = None,
        hosts: Sequence[str] = CAGE2_HOSTS,
    ) -> List[IDSAlertEvent]:
        obs_arr = np.asarray(base_obs, dtype=np.float32).reshape(-1)
        events: List[IDSAlertEvent] = []
        quiet_hosts: List[str] = []

        for idx, host in enumerate(hosts):
            offset = 4 * idx
            if offset + 3 >= obs_arr.shape[0]:
                break
            scan = float(obs_arr[offset])
            exploit = float(obs_arr[offset + 1])
            suspected_user = float(obs_arr[offset + 2])
            confirmed_priv = float(obs_arr[offset + 3])

            bucket: Optional[str] = None
            if confirmed_priv >= 0.99:
                bucket = "critical"
            elif exploit >= 0.5 or suspected_user >= 0.5:
                bucket = "exploit"
            elif scan >= 0.5:
                bucket = "scan"

            if bucket is not None:
                rec = self._draw(bucket, fallback="exploit")
                if rec is not None:
                    events.append(self._record_to_event(rec, host=host, step=step))
            else:
                quiet_hosts.append(host)

        # Sample authentic Champion benign background scores (including real FPRs).
        if self.background_benign_per_step > 0 and quiet_hosts and self.buckets["benign"]:
            count = min(self.background_benign_per_step, len(quiet_hosts))
            chosen = self._rng.choice(quiet_hosts, size=count, replace=False)
            for host in chosen:
                rec = self._draw("benign", fallback="")
                if rec is not None:
                    events.append(self._record_to_event(rec, host=str(host), step=step))

        return events


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export real AEGIS Champion XGBoost score bank for CAGE 2 IDS bridge."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="Score canonical test.parquet and write JSON score bank.")
    exp.add_argument("--parquet", type=Path, default=DEFAULT_TEST_PARQUET)
    exp.add_argument("--champion-dir", type=Path, default=DEFAULT_CHAMPION_DIR)
    exp.add_argument("--output", type=Path, help="Path for a new score bank")
    exp.add_argument("--max-per-bucket", type=int, default=400)
    exp.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "export":
        output = args.output if args.output is not None else _new_score_bank_path()
        bank = export_champion_score_bank(
            parquet_path=args.parquet,
            champion_dir=args.champion_dir,
            output_path=output,
            max_per_bucket=args.max_per_bucket,
            seed=args.seed,
        )
        print(f"Exported AEGIS Champion score bank to {output}")
        print(json.dumps(bank["provenance"], indent=2))
        return 0
    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
