"""
cleanup.py — Aegis Model Repository Cleanup Script
====================================================
Reproduces the cleanup performed on 2026-11-11.

Run from the repo root:
    python model/cleanup.py

What it does:
  1. Moves data/quality manifests from model/neural/output/data_quality_v2_final/
     to data/quality/data_quality_v2_final/ (if not already moved).
  2. Deletes stale XGBoost ablation runs, small study outputs (lodo, lodo_ae,
     label_audit, label_forensics, relabel, split_audit, final_eval, pilot/census JSONs),
     and unused one-off study scripts (gpu_check, pilot, mlp, ae_lodo, lodo, final_eval, etc.).
  3. Deletes superseded neural/output runs (data_repair_v1, repair_log_bytes,
     generalization_combined, main, selection_pilot_v1/v2, data_quality_v1/v2,
     audit, data_repair_v2/tree_r57_backup, data_repair_v2/canonical/chunks),
     duplicate checkpoints/logs (best.ubj, pilot.json, evaluation_results.json, tree/cache),
     and unused model/neural/ids.ipynb.
  4. Deletes non-selected base experiments (raw_aug, raw_scapy, raw_scapy_aug).
  5. Removes intermediate round checkpoints (round-000299.ubj).

KEEP list (never touched):
  - model/neural/output/data_repair_v2/features/, tree/ (model.ubj, round-000295/300,
    evaluation_results_300.json, completed.json, resume.json), ambiguity/, config/manifests
  - model/neural/output/data_repair_v2/canonical/*.parquet (merged canonical files)
  - model/neural/output/intake/ (raw hikari2022/pdmfc inputs referenced in preparation.json)
  - model/xgb_study/output/runs/final_rAS_no_missing_col05/best.ubj
  - model/xgb_study/{common.py,train.py,calibrate.py,label_forensics.py,relabel.py,audit_splits.py,DIAGNOSIS.md,summary.md,tests/}
  - model/base/output/final_model.joblib and raw/
"""

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent  # fydp/

def move_quality_data():
    src = REPO / "model/neural/output/data_quality_v2_final"
    dst = REPO / "data/quality/data_quality_v2_final"
    if not src.exists():
        print(f"[skip] {src.relative_to(REPO)} already moved or missing")
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if not target.exists():
            shutil.move(str(item), str(target))
            print(f"  moved {item.name} -> data/quality/data_quality_v2_final/")
    if not any(src.iterdir()):
        src.rmdir()
        print("  removed empty data_quality_v2_final/ from neural/output/")


def delete_xgb_ablations():
    keep = {"final_rAS_no_missing_col05"}
    runs_dir = REPO / "model/xgb_study/output/runs"
    if not runs_dir.exists():
        print("[skip] xgb_study/output/runs/ missing"); return
    for run in list(runs_dir.iterdir()):
        if run.is_dir() and run.name not in keep:
            shutil.rmtree(run, ignore_errors=True)
            print(f"  deleted xgb runs/{run.name}")


def _rmtree_report(path: Path, rel: str):
    """Remove directory tree while reporting any OS/OneDrive file locks."""
    errors = []

    def _on_err(func, p, exc_info):
        errors.append((p, exc_info[1]))

    shutil.rmtree(path, onerror=_on_err)
    if errors:
        print(f"  [partial] {rel} ({len(errors)} locked item(s)):")
        for ep, err in errors[:5]:
            print(f"    - {ep}: {err}")
    else:
        print(f"  deleted {rel}")


def delete_dirs(*rel_paths):
    for rel in rel_paths:
        p = REPO / rel
        if p.exists():
            _rmtree_report(p, rel)
        else:
            print(f"  [skip] {rel} missing")


def delete_files(*rel_paths):
    for rel in rel_paths:
        p = REPO / rel
        if p.exists():
            try:
                p.unlink()
                print(f"  deleted {rel}")
            except OSError as exc:
                print(f"  [locked] {rel}: {exc}")
        else:
            print(f"  [skip] {rel} missing")


def write_quality_readme():
    dst = REPO / "data/quality/README.md"
    if dst.exists():
        print(f"  [skip] data/quality/README.md already exists")
        return
    dst.write_text(
        "# Data Quality & Quarantine Files\n\n"
        "See model/MODELS.md for full documentation.\n"
    )
    print("  wrote data/quality/README.md")


def main():
    print("=== Aegis Model Cleanup ===\n")

    print("[1] Move data_quality_v2_final to data/quality/")
    move_quality_data()

    print("\n[2] Delete stale XGBoost ablation runs, score caches, and small study clutter")
    delete_xgb_ablations()
    delete_dirs(
        "model/xgb_study/output/calibration",
        "model/xgb_study/output/calibration_probe",
        "model/xgb_study/output/final_eval",
        "model/xgb_study/output/label_audit",
        "model/xgb_study/output/label_forensics",
        "model/xgb_study/output/lodo",
        "model/xgb_study/output/lodo_ae",
        "model/xgb_study/output/relabel",
        "model/xgb_study/output/split_audit",
    )
    delete_files(
        "model/xgb_study/output/census.json",
        "model/xgb_study/output/gpu_check.json",
        "model/xgb_study/output/pilot_stride3.json",
        "model/xgb_study/output/pilot_stride10.json",
        "model/xgb_study/ae_lodo.py",
        "model/xgb_study/audit_unseen_labels.py",
        "model/xgb_study/final_eval.py",
        "model/xgb_study/gpu_check.py",
        "model/xgb_study/lodo.py",
        "model/xgb_study/lodo_report.py",
        "model/xgb_study/mlp.py",
        "model/xgb_study/pilot.py",
    )

    print("\n[3] Delete superseded pipeline outputs, audit clutter, & intermediate staging chunks")
    delete_dirs(
        "model/neural/output/data_repair_v1",
        "model/neural/output/repair_log_bytes",
        "model/neural/output/generalization_combined",
        "model/neural/output/main",
        "model/neural/output/selection_pilot_v1",
        "model/neural/output/selection_pilot_v2",
        "model/neural/output/data_quality_v1",
        "model/neural/output/data_quality_v2",
        "model/neural/output/audit",
        "model/neural/output/data_repair_v2/tree_r57_backup",
        "model/neural/output/data_repair_v2/tree/cache",
        "model/neural/output/data_repair_v2/canonical/chunks",
    )

    print("\n[4] Delete non-selected base experiments")
    delete_dirs(
        "model/base/output/raw_aug",
        "model/base/output/raw_scapy",
        "model/base/output/raw_scapy_aug",
    )

    print("\n[5] Delete duplicate/intermediate checkpoints, stale logs, and unused notebook")
    delete_files(
        "model/neural/ids.ipynb",
        "model/neural/output/data_repair_v2/tree/best.ubj",
        "model/neural/output/data_repair_v2/tree/evaluation_results.json",
        "model/neural/output/data_repair_v2/tree/pilot.json",
        "model/neural/output/data_repair_v2/tree/round-000299.ubj",
        "model/neural/output/execution.log",
        "model/neural/output/data_repair_v1.run.log",
        "model/neural/output/raw_only.log",
        "model/neural/output/repair_log_bytes.log",
        "model/neural/output/repair_log_bytes.err.log",
    )

    print("\n[6] Write data/quality/README.md")
    write_quality_readme()

    print("\n=== Done. See model/MODELS.md for the full model registry. ===")


if __name__ == "__main__":
    main()

