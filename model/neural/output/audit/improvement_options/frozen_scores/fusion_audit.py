"""Predeclared, validation-only MLP/AE rank-fusion diagnostic; no retraining.

Run from any directory with the project Anaconda Python. Only this script's
directory is written. Score files are read-only memmaps; no feature files open.
"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[6]
RAW = ROOT / "model/neural/output/main/raw"
ALPHAS = (0., .25, .5, .75, 1.)
BUDGET = .01
CHUNK = 262144


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")


def threshold_at_budget(scores, labels):
    """Match training.select_threshold, including strict handling of ties."""
    benign = np.sort(np.asarray(scores[labels == 0], dtype=np.float64))
    allowed = int(np.floor(BUDGET * len(benign)))
    return float(np.nextafter(benign[-allowed - 1], np.inf))


def cdf(reference, scores):
    """Right-continuous empirical CDF; tails deliberately saturate at 0/1."""
    result = np.empty(len(scores), dtype=np.float64)
    for start in range(0, len(scores), CHUNK):
        stop = min(start + CHUNK, len(scores))
        result[start:stop] = np.searchsorted(reference, scores[start:stop],
                                            side="right") / len(reference)
    return result


def metrics(cache, predicted, names):
    labels = cache["label"]
    groups = cache["dataset"]
    attack = labels == 1
    tp = int(np.count_nonzero(attack & predicted))
    fp = int(np.count_nonzero(~attack & predicted))
    attacks = int(attack.sum())
    benign = len(labels) - attacks
    fn, tn = attacks - tp, benign - fp
    datasets = []
    for code in range(int(groups.max()) + 1):
        here = groups == code
        n_benign = int(np.count_nonzero(here & ~attack))
        n_attack = int(np.count_nonzero(here & attack))
        here_tp = int(np.count_nonzero(here & attack & predicted))
        here_fp = int(np.count_nonzero(here & ~attack & predicted))
        datasets.append(dict(dataset_id=code, dataset=names.get(code, str(code)),
                             benign_rows=n_benign, attack_rows=n_attack,
                             tp=here_tp, fp=here_fp,
                             recall=here_tp / n_attack if n_attack else None,
                             fpr=here_fp / n_benign if n_benign else None))
    recalls = [d["recall"] for d in datasets if d["recall"] is not None]
    return dict(rows=len(labels), benign_rows=benign, attack_rows=attacks,
                tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(labels),
                recall=tp / attacks, fpr=fp / benign,
                precision=tp / (tp + fp) if tp + fp else 0.,
                f1=2 * tp / (2 * tp + fp + fn),
                macro_dataset_recall=float(np.mean(recalls)), datasets=datasets)


def dataset_names(cache, split):
    # Match reporting counts only. Dataset identity is never an input to fusion.
    with (RAW / f"{split}_breakdown.csv").open(newline="", encoding="utf-8") as f:
        candidates = [r for r in csv.DictReader(f) if r["grouping"] == "dataset"]
    result = {}
    for code in range(int(cache["dataset"].max()) + 1):
        here = cache["dataset"] == code
        counts = (int(np.count_nonzero(here & (cache["label"] == 0))),
                  int(np.count_nonzero(here & (cache["label"] == 1))))
        matches = [r["value"] for r in candidates
                   if (int(r["benign_rows"]), int(r["attack_rows"])) == counts]
        if len(matches) == 1:
            result[code] = matches[0]
    return result


def tail_diagnostic(cache, rank_score, rank_error):
    result = {}
    for field, transformed in (("score", rank_score), ("error", rank_error)):
        result[field] = {
            "cdf_zero_rows": int(np.count_nonzero(transformed == 0)),
            "cdf_one_rows": int(np.count_nonzero(transformed == 1)),
            "cdf_one_attacks": int(np.count_nonzero((transformed == 1) & (cache["label"] == 1))),
            "cdf_one_benign": int(np.count_nonzero((transformed == 1) & (cache["label"] == 0))),
        }
    return result


def open_scores(split):
    cache = np.load(RAW / f"{split}_scores.npy", mmap_mode="r", allow_pickle=False)
    assert cache.dtype.names == ("label", "score", "error", "dataset")
    for start in range(0, len(cache), CHUNK):
        chunk = cache[start:start + CHUNK]
        assert np.isin(chunk["label"], [0, 1]).all()
        assert np.isfinite(chunk["score"]).all() and np.isfinite(chunk["error"]).all()
    return cache


def main():
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    # Runnable checks for CDF tail behavior and the strict threshold tie rule.
    np.testing.assert_array_equal(cdf(np.array([0., 1., 1., 2.]),
                                    np.array([-1., 0., 1., 2., 3.])),
                                  [0., .25, .75, 1., 1.])
    assert threshold_at_budget(np.ones(100), np.zeros(100)) > 1.
    protocol = dict(alphas=ALPHAS, pooled_validation_benign_fpr_budget=BUDGET,
                    selector="max validation macro dataset attack recall; ties lower alpha",
                    formula="(1-alpha)*benign_validation_ECDF(MLP_logit) + alpha*benign_validation_ECDF(AE_error)",
                    cdf="searchsorted(side=right) / benign validation count; float64",
                    threshold="strictly exceed first disallowed benign score, matching training.py",
                    dataset_id_role="report macro recall only; never a score/threshold input",
                    holdouts_opened_after_selection=True,
                    training_or_inference_performed=False,
                    production_export_changed=False,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save("protocol.json", protocol)
    calibration = json.loads((RAW / "calibration.json").read_text())
    validation = open_scores("validation")
    names = dataset_names(validation, "validation")
    labels = validation["label"]
    benign = labels == 0
    references = {field: np.sort(np.asarray(validation[field][benign], dtype=np.float64))
                  for field in ("score", "error")}
    rank_score = cdf(references["score"], validation["score"])
    rank_error = cdf(references["error"], validation["error"])
    baseline = metrics(validation, validation["score"] >= calibration["threshold"], names)
    assert threshold_at_budget(validation["score"], labels) == calibration["threshold"]
    candidates = []
    for alpha in ALPHAS:
        fused = (1 - alpha) * rank_score + alpha * rank_error
        threshold = threshold_at_budget(fused, labels)
        result = metrics(validation, fused >= threshold, names)
        assert result["fp"] <= int(np.floor(BUDGET * result["benign_rows"]))
        result.update(alpha=alpha, threshold=threshold)
        candidates.append(result)
        print(f"validation alpha={alpha:g}: macro_recall={result['macro_dataset_recall']:.9f}, "
              f"FPR={result['fpr']:.9f}", flush=True)
    winner = max(candidates, key=lambda r: (r["macro_dataset_recall"], -r["alpha"]))
    selection = dict(alpha=winner["alpha"], threshold=winner["threshold"],
                     validation_macro_recall=winner["macro_dataset_recall"],
                     validation_fpr=winner["fpr"],
                     raw_baseline_validation_macro_recall=baseline["macro_dataset_recall"],
                     delta_macro_recall=winner["macro_dataset_recall"] - baseline["macro_dataset_recall"],
                     validation_improved=winner["macro_dataset_recall"] > baseline["macro_dataset_recall"],
                     selected_before_opening_test_unseen=True)
    save("selection.json", selection)
    with (OUT / "validation_grid.csv").open("w", newline="", encoding="utf-8") as f:
        keys = [k for k in candidates[0] if k != "datasets"]
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: r[k] for k in keys} for r in candidates)
    results = dict(protocol=protocol, selection=selection,
                   validation=dict(raw_baseline=baseline, grid=candidates,
                                   tails=tail_diagnostic(validation, rank_score, rank_error)))
    del rank_score, rank_error, fused, validation, labels, benign
    # Selection is now fixed. Each held-out cache is evaluated once with this
    # one alpha and threshold; no alternative candidate sees its labels.
    for split in ("test", "unseen_test"):
        cache = open_scores(split)
        names = dataset_names(cache, split)
        rank_score = cdf(references["score"], cache["score"])
        rank_error = cdf(references["error"], cache["error"])
        fused = (1 - winner["alpha"]) * rank_score + winner["alpha"] * rank_error
        original = metrics(cache, cache["score"] >= calibration["threshold"], names)
        chosen = metrics(cache, fused >= winner["threshold"], names)
        results[split] = dict(raw_baseline=original, selected_fusion=chosen,
                              tails=tail_diagnostic(cache, rank_score, rank_error))
        print(f"{split}: selected macro_recall={chosen['macro_dataset_recall']:.9f}, "
              f"recall={chosen['recall']:.9f}, FPR={chosen['fpr']:.9f}", flush=True)
        del cache, rank_score, rank_error, fused
    results["elapsed_seconds"] = time.time() - start
    save("results.json", results)
    lines = ["# Frozen MLP/AE score fusion feasibility", "",
             "Research score diagnostic only. Existing inference, novelty flags, weights, "
             "data and exported thresholds are unchanged.", "",
             "The predeclared alpha grid was 0, 0.25, 0.5, 0.75, 1. Both empirical CDFs "
             "use benign validation rows only. Validation selects alpha and threshold at "
             "the existing pooled benign false-positive budget of at most 1%. Dataset "
             "IDs are used only to calculate/report macro recall. Selection was written "
             "before test or unseen-test scores were opened.", "",
             "| Alpha | Validation macro attack recall | Validation benign FPR |", "| --- | ---: | ---: |"]
    lines += [f"| {r['alpha']:g} | {r['macro_dataset_recall']:.4%} | {r['fpr']:.4%} |" for r in candidates]
    lines += ["", f"Selected alpha: **{winner['alpha']:g}**; threshold: `{winner['threshold']:.17g}`. "
              f"The raw baseline validation macro recall is {baseline['macro_dataset_recall']:.4%}; "
              f"selected delta is {100 * selection['delta_macro_recall']:+.4f} percentage points.", "",
              "| Split | Score | Accuracy | Attack recall | Benign FPR | Macro dataset recall |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split in ("test", "unseen_test"):
        for key in ("raw_baseline", "selected_fusion"):
            r = results[split][key]
            lines.append(f"| {split} | {key} | {r['accuracy']:.4%} | {r['recall']:.4%} | "
                         f"{r['fpr']:.4%} | {r['macro_dataset_recall']:.4%} |")
    conclusion = ("No tested positive AE weight improves validation macro recall at the "
                  "same false-positive budget. Validation chooses the MLP alone; this "
                  "grid provides no evidence to adopt the tested novelty-score fusion."
                  if not selection["validation_improved"] else
                  "The selected fusion improves validation macro recall; an independent "
                  "replication is needed before adopting it.")
    lines += ["", conclusion, "", "## Limits", "",
              "This reuses validation previously used for model checkpoint selection and "
              "threshold calibration, so any candidate gain would be exploratory. "
              "It is not an independently replicated gain or a new generalization claim.", "",
              "Empirical CDFs are step functions: values above the largest benign validation "
              "observation all become 1, and intervals between observed benign values tie. "
              "This can lose high-tail ordering and means alpha=0 can differ slightly from "
              "the raw-logit baseline. Tail counts are retained in results.json. There is "
              "no extrapolated tail model or held-out tuning in this diagnostic.", "",
              "Novelty flags are not promoted to malicious labels. Any score-fusion result "
              "would need independent validation before changing production decisions.", "",
              "Reproduce from the repository root:", "", "```powershell",
              "& 'C:\\Users\\Sufyan_Ali\\anaconda3\\python.exe' "
              "'model/neural/output/audit/improvement_options/frozen_scores/fusion_audit.py'", "```", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)
    print(f"elapsed_seconds={results['elapsed_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
