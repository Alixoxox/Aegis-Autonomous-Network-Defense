"""Compare CIC18 Thu 01-03 labels in train, validation and test with Liu et al.'s corrected labels.

Labels and flow metadata only: no model score is opened and no label is edited. The matching, tiers
and controls are those of liu_compare.py; conclusions use tier 1 (exact) matches only.

Run from the repository root: python -m model.xgb_study.liu_compare_thu
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model.xgb_study import liu_compare as lc
from model.xgb_study.thu_twins import SOURCE, SPLITS, load_split

OUTPUT = Path(__file__).parent / "output/liu_compare_thu"
CORRECTED = Path(r"D:\datasets\liu2022\Thursday-01-03-2018.csv")
VICTIM = "172.31.69.13"
# Attack windows of our labels, as written in the file (output/thu_twins/summary.json).
WINDOWS = (("02:00:00", "03:36:59"), ("09:57:00", "10:54:59"))


def load_ours():
    features = json.loads((lc.FEATURES / "preprocessor.json").read_text(encoding="utf-8"))["model_features"]
    fitted = joblib.load(lc.FEATURES / "preprocessor.joblib")
    ours = pd.concat([load_split(name, path, fitted, features)[0] for name, path in SPLITS.items()], ignore_index=True)
    plan = pd.read_csv(lc.FEATURES.parent / "split_plan/source_split_assignment.csv")
    plan = plan[plan.source_dataset == SOURCE].set_index("split")
    for name in SPLITS:
        if (ours.split == name).sum() != plan.loc[name, "total_rows"] or ours[ours.split == name].label.sum() != plan.loc[name, "label_1_rows"]:
            raise ValueError(f"{name}: Thu rows do not match the split plan")
    return ours


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ours = load_ours()
    corrected = lc.load_corrected(CORRECTED)
    print(f"Ours {len(ours):,} rows; corrected {len(corrected):,} rows", flush=True)
    labels = corrected.groupby([corrected.label.astype(str), "attempted"]).size().rename("flows").reset_index()
    labels.to_csv(OUTPUT / "corrected_labels.csv", index=False)
    print(labels.to_string(index=False), flush=True)

    clock = lc.clock_test(ours, corrected, OUTPUT)
    print(clock.head(4).to_string(index=False), flush=True)
    best = clock.iloc[0]
    ours["utc_s"] = lc.to_utc(ours.local_s, bool(best.twelve_hour), int(best.offset_hours))
    result = lc.match(ours, corrected, WINDOWS)

    table = (result.groupby(["tier", "split", "label", "in_our_window", "liu_binary", "liu_label"]).size().rename("rows")
             .reset_index().sort_values(["split", "label", "tier", "rows"], ascending=[True, False, True, False]))
    table.to_csv(OUTPUT / "crosstab.csv", index=False)
    exact = result[result.tier == 1]
    per_split = {}
    for name in SPLITS:
        part = result[result.split == name]
        hits = exact[exact.split == name]
        per_split[name] = dict(
            rows=int(len(part)), attacks=int(part.label.sum()),
            match_share_of_our_attack=float((part[part.label == 1].tier == 1).mean()),
            match_share_of_our_benign=float((part[part.label == 0].tier == 1).mean()),
            all_rows=lc.agreement(hits), inside_our_windows=lc.agreement(hits[hits.in_our_window]),
            outside_our_windows=lc.agreement(hits[~hits.in_our_window]))
    controls = lc.controls(ours, corrected, OUTPUT)
    types = lc.traffic_types(result, corrected, OUTPUT, by=("split",))
    hosts = lc.host_table(result, corrected, OUTPUT, victim=VICTIM)
    cover = lc.coverage(ours, corrected, OUTPUT)
    flagged = corrected[corrected.label.astype(str).str.upper() != "BENIGN"]
    report = dict(
        ours=dict(rows=len(ours), attacks=int(ours.label.sum()), by_split={n: int((ours.split == n).sum()) for n in SPLITS}),
        corrected=dict(rows=len(corrected), first_utc=str(pd.to_datetime(corrected.ts_us.min(), unit="us")),
                       last_utc=str(pd.to_datetime(corrected.ts_us.max(), unit="us"))),
        clock=dict(twelve_hour=bool(best.twelve_hour), offset_hours=int(best.offset_hours), match_share=float(best.match_share),
                   runner_up_share=float(clock.iloc[1].match_share)),
        by_tier={str(k): int(v) for k, v in result.tier.value_counts().sort_index().items()},
        tier1=lc.strict_view(result), tier1_by_split=per_split,
        false_match_controls=controls.to_dict(orient="records"), hosts=hosts,
        corrected_flagged_flows=dict(total=len(flagged), from_victim=int((flagged.src_ip.astype(str) == VICTIM).sum())),
        model_scores_read=False, labels_edited=False)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 60)
    print(table.to_string(index=False), flush=True)
    print(controls.to_string(index=False), flush=True)
    print(types.to_string(index=False), flush=True)
    print(cover.to_string(index=False), flush=True)
    print(json.dumps(report, indent=2, default=int), flush=True)


if __name__ == "__main__":
    main()
