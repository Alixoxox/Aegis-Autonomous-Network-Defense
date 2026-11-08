"""Label and feature audit of LOIC HTTP DDoS: unseen CIC17 Friday afternoon and CIC18 Tuesday 20-02 training rows.

Reads labels and features only: no model score is opened and no label is edited. Liu et al. (CNS 2022)
mark LOIC HTTP flows with no forward payload as "Attempted"; this counts how many of our attack rows
are such flows, and how often attack rows share a flow or a feature vector with benign rows.

Run from the repository root: python -m model.xgb_study.ddos_audit
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model.xgb_study.audit_unseen_labels import attack_windows
from model.xgb_study.liu_compare import COUNTERS, FEATURES, HOLDOUT, ceilings, hashed
from model.xgb_study.thu_twins import load_split

OUTPUT = Path(__file__).parent / "output/ddos_audit"
CAPTURES = {
    "cic17_fri_ddos_unseen": (r"cic-2017\GeneratedLabelledFlows\TrafficLabelling\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
                              {"unseen": HOLDOUT}),
    "cic18_tue_loic_http_train_validation": (r"cic-2018\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
                                             {"train": FEATURES / "train.parquet", "validation": FEATURES / "validation.parquet"}),
}


def describe(rows, vectors):
    labels = rows.label.to_numpy()
    rows = rows.assign(key=hashed(rows, ["local_s", "dst_port", "protocol", *COUNTERS, "duration_us"]))
    windows, inside = attack_windows(pd.to_datetime(rows.local_s, unit="s"), labels)
    by_label = {}
    for value, name in ((1, "attack"), (0, "benign")):
        part = rows[labels == value]
        by_label[name] = dict(
            rows=int(len(part)), no_forward_payload=int((part.fwd_bytes == 0).sum()),
            no_forward_payload_share=float((part.fwd_bytes == 0).mean()),
            inside_attack_windows=int(inside[labels == value].sum()),
            top_dst_ports={str(k): int(v) for k, v in part.dst_port.value_counts().head(5).items()},
            median_fwd_packets=float(part.fwd_packets.median()), median_duration_us=float(part.duration_us.median()))
    attack = rows[labels == 1]
    no_payload = attack.fwd_bytes == 0
    groupings = dict(exact_vector=pd.util.hash_pandas_object(vectors, index=False).to_numpy(),
                     vector_rounded_1e7=pd.util.hash_pandas_object(vectors.round(7), index=False).to_numpy(),
                     same_flow=rows.key.to_numpy())
    return dict(rows=int(len(rows)), attacks=int(labels.sum()), windows=windows, by_label=by_label,
                attack_no_payload_by_protocol={str(k): int(v) for k, v in attack[no_payload].protocol.value_counts().items()},
                ceilings={name: ceilings(group, labels) for name, group in groupings.items()})


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features = json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))["model_features"]
    fitted = joblib.load(FEATURES / "preprocessor.joblib")
    report = {}
    for name, (source, paths) in CAPTURES.items():
        loaded = [load_split(split, path, fitted, features, source=source) for split, path in paths.items()]
        rows = pd.concat([part[0] for part in loaded], ignore_index=True)
        vectors = pd.concat([part[1] for part in loaded], ignore_index=True)
        report[name] = dict(source=source, splits={split: int((rows.split == split).sum()) for split in paths}, **describe(rows, vectors))
        print(name, json.dumps(report[name]["by_label"], indent=2), flush=True)
    report.update(model_scores_read=False, labels_edited=False)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    print(json.dumps({k: v["ceilings"] for k, v in report.items() if isinstance(v, dict) and "ceilings" in v}, indent=2), flush=True)


if __name__ == "__main__":
    main()
