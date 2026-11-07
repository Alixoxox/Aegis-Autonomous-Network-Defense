"""Collect saved leave-one-dataset-out folds into one table; reads no data partition."""
import json

import pandas as pd

from model.xgb_study import common

FOLD_COUNT = 6


def main():
    root = common.OUTPUT / "lodo"
    rows = []
    for path in sorted(root.glob("*/*/*.json")):
        if "_smoke" in path.parts[-3]:
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        for row in saved["operating"]:
            rows.append(dict(run=path.parts[-3], config=saved["config"], fold=saved["fold"], best_round=saved["best_round"],
                             seconds=saved["seconds"], **{k: row[k] for k in
                             ("budget", "threshold", "precision", "recall", "f1", "fpr", "auroc", "rows", "attacks", "benign")}))
    table = pd.DataFrame(rows)
    table.to_csv(root / "folds.csv", index=False)
    keys = ["run", "config", "budget"]
    summary = table.groupby(keys).agg(folds=("fold", "nunique"), mean_f1=("f1", "mean"), mean_recall=("recall", "mean"),
                                      mean_precision=("precision", "mean"), mean_fpr=("fpr", "mean"), max_fpr=("fpr", "max"),
                                      mean_auroc=("auroc", "mean"), min_f1=("f1", "min")).reset_index()
    summary = summary[summary.folds == FOLD_COUNT]
    summary.to_csv(root / "summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)
    print(summary.round(4).to_string(index=False))
    at_one = table[table.budget == .01]
    print(at_one[["run", "config", "fold", "best_round", "precision", "recall", "f1", "fpr", "auroc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
