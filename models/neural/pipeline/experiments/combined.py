"""Run the isolated, full-row reliability/log-byte IDS comparison.

This command does no work on import. Invoke it explicitly after reviewing the
new preparation policy. Both candidates share one training-only preprocessor,
one benign autoencoder and the same real-data split assignments.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from ..core import training
from ..core import inference
from ..core.inference import build_autoencoder, build_classifier, load_detector, score_values
from models.xgboost_final import tree_baseline


BACKENDS = ("mlp", "xgboost")
SPLITS = ("validation", "test", "unseen_test")


def _experiment(config):
    return config.get('experiment','raw') if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4') else 'raw'


def _run_signature(config):
    paths = [Path(__file__), Path(training.__file__), Path(inference.__file__),
             Path(tree_baseline.__file__)]
    record = dict(data=config["signature"], training=training._signature(config),
                  code={path.name: training._hash(path) for path in paths})
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def choose_backend(candidates):
    """Select on validation macro F1, then recall, then lower log loss."""
    if set(candidates) != set(BACKENDS):
        raise ValueError("Both classifier candidates are required")
    if len({value.get('selection_policy','legacy') for value in candidates.values()})!=1:
        raise ValueError('Candidate selection policies differ')
    ranked = []
    for order, name in enumerate(BACKENDS):
        metrics = candidates[name]
        if metrics.get('selection_policy') == 'shared_cutoff_v4':
            budget = float(metrics.get('selection_fpr_budget', 0.01))
            for key in ('worst_capture_fpr', 'validation_fpr'):
                if key in metrics and metrics[key] > budget + 1e-12:
                    raise ValueError('Candidate exceeds the selection FPR budget')
            ranked.append(((metrics['macro_recall'],metrics['macro_f1'],-metrics['selection_log_loss'],-order),name))
            continue
        if metrics.get('selection_policy') == 'low_fpr_v3':
            budget = float(metrics.get('selection_fpr_budget', 0.01))
            if not np.isfinite([metrics['selection_score'],metrics['selection_log_loss'],budget]).all() or not (0.0 < budget < 1.0):
                raise ValueError('Nonfinite selection statistics')
            if metrics.get('eligible_sources', 1) < 1:
                raise ValueError('Candidate has zero eligible selection sources')
            fpr = metrics.get('selection_fpr', metrics.get('validation_fpr'))
            if fpr is not None:
                if not np.isfinite(fpr):
                    raise ValueError('Nonfinite selection statistics')
                if fpr > budget + 1e-12:
                    raise ValueError('Candidate exceeds the selection FPR budget')
            ranked.append(((metrics['selection_score'],-metrics['selection_log_loss'],-order),name))
            continue
        if not all(np.isfinite(metrics[key]) for key in
                   ("macro_f1", "macro_recall", "validation_log_loss", "validation_fpr", "threshold")):
            raise ValueError("Nonfinite validation candidate metric")
        if metrics["validation_fpr"] > .01 + 1e-12:
            raise ValueError("Candidate exceeds the pooled benign validation FPR budget")
        ranked.append(((metrics["macro_f1"], metrics["macro_recall"],
                        -metrics["validation_log_loss"], -order), name))
    return max(ranked)[1]


def _models(config, backend, tree_path):
    names = config["model_features"]
    novelty_path = Path(config["output_dir"]) / "novelty/best.pt"
    novelty = build_autoencoder(len(names))
    novelty.load_state_dict(torch.load(novelty_path, map_location="cpu", weights_only=True))
    novelty.eval()
    if backend == "mlp":
        classifier = build_classifier(len(names),config.get('classifier_architecture','mlp'))
        classifier.load_state_dict(torch.load(training._directory(config,_experiment(config)) / 'best.pt',
                                              map_location="cpu", weights_only=True))
        classifier.eval()
    else:
        from models.xgboost_final.tree_utils import load_tree
        classifier = load_tree(tree_path)
    return classifier, novelty


def _model_path(config, backend, tree_path):
    return training._directory(config,_experiment(config)) / 'best.pt' if backend == "mlp" else Path(tree_path)


def _score_split(config, classifier, novelty, split, destination, signature):
    """Write/reuse complete row-aligned scores; partial files are never published."""
    from ..core.data import iter_evaluation
    destination = Path(destination)
    marker = destination.with_suffix(".json")
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved["signature"] != signature or training._hash(destination) != saved["sha256"]:
            raise ValueError(f"Scored partition fingerprint mismatch: {split}")
        if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4') and saved.get('input_sha256')!=training._hash(config['evaluation_files'][split]):
            raise ValueError('Scored input/order identity changed')
        return np.load(destination, mmap_mode="r")
    rows = pq.ParquetFile(config["evaluation_files"][split]).metadata.num_rows
    temporary = destination.with_suffix(".tmp.npy")
    dtype = [("label", "u1"), ("score", "<f8"), ("error", "<f8"), ("dataset", "<u2")]
    values = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=(rows,))
    groups, offset = {}, 0
    try:
        allow_nan = bool(config.get('allow_nan', False) or config.get('true_missing_to_nan', False))
        for x, y, metadata in iter_evaluation(config, split):
            scores, errors = score_values(x, classifier, novelty, config["model_features"], numeric_clip=config.get('numeric_clip',10.), allow_nan=allow_nan)
            names = (training.capture_group_names(metadata,config,split).to_numpy()
                     if config.get('selection_policy')=='shared_cutoff_v4' else
                     metadata['source_dataset' if config.get('selection_policy')=='low_fpr_v3' else 'dataset'].astype(str).to_numpy())
            ids = np.fromiter((groups.setdefault(name, len(groups)) for name in names),
                              dtype=np.uint16, count=len(names))
            end = offset + len(y)
            if end > rows or not np.isin(y, [0, 1]).all():
                raise ValueError("Scored partition has invalid labels or row count")
            values["label"][offset:end] = y
            values["score"][offset:end] = scores
            values["error"][offset:end] = errors
            values["dataset"][offset:end] = ids
            offset = end
        if offset != rows:
            raise ValueError("Scored partition row count differs from its footer")
        values.flush()
        del values
        values = None
        temporary.replace(destination)
        training._json(marker, dict(signature=signature, sha256=training._hash(destination),
                                    rows=rows, datasets=groups, split=split,
                                    input_sha256=(training._hash(config['evaluation_files'][split]) if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4') else None)))
        return np.load(destination, mmap_mode="r")
    except BaseException:
        if values is not None:
            del values
        temporary.unlink(missing_ok=True)
        raise


def _validation(config, backend, tree_path, signature):
    classifier, novelty = _models(config, backend, tree_path)
    model_hash = training._hash(_model_path(config, backend, tree_path))
    ae_hash = training._hash(Path(config["output_dir"]) / "novelty/best.pt")
    score_signature = f"{signature}:{backend}:{model_hash}:{ae_hash}"
    output = Path(config["output_dir"]) / "candidates" / backend
    output.mkdir(parents=True, exist_ok=True)
    if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4'):
        evaluation={**config,'evaluation_files':{**config['evaluation_files'],'selection':config.get('selection_file') or config['evaluation_files']['selection']}}
        values=_score_split(evaluation,classifier,novelty,'selection',output/'selection.npy',score_signature)
        if config.get('selection_policy')=='shared_cutoff_v4':
            from ..core.data import source_group
            groups=json.loads((output/'selection.json').read_text())['datasets']
            dataset_ids=np.empty(len(values),dtype=object)
            for name,code in groups.items(): dataset_ids[values['dataset']==code]=source_group(name)
            result=training.recovery_selection_statistics(values['label'],values['score'],values['dataset'],dataset_ids,max_fpr=training._settings(config)['max_fpr'])
        else:
            result=training.selection_statistics(values['label'],values['score'],values['dataset'],training._settings(config)['max_fpr'])
        training._json(output/'selection_metrics.json',dict(signature=score_signature,**result))
        return result
    values = _score_split(config, classifier, novelty, "validation",
                          output / "validation.npy", score_signature)
    result = training.validation_statistics(values["label"], values["score"], values["dataset"],
                                            training._settings(config)["max_fpr"])
    training._json(output / "validation_metrics.json", dict(signature=score_signature, **result))
    return result


def _text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _comparison_report(output, backend, reports):
    selected = {}
    for split in ("test", "unseen_test"):
        path = Path(output) / "selected" / f"{split}_metrics.json"
        if path.exists():
            selected[split] = json.loads(path.read_text(encoding="utf-8"))
    lines = ["# Candidate holdout comparison", "",
             f"Generated by `python -m model.neural.combined --score-candidate {backend}`.",
             "",
             "This is post-selection reporting only. `selection.json`, `selected/`, and "
             "`final_model/` were not modified, and test/unseen scores did not influence "
             "model choice.", "",
             "## Pooled metrics", "",
             "| model | split | F1 | recall | FPR | precision | macro F1 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    def _fmt(val):
        return "n/a" if (val is None or pd.isna(val)) else f"{float(val):.4f}"

    for split in ("test", "unseen_test"):
        candidate = next(report for report in reports if report["split"] == split)
        lines.append(f"| {backend} (candidate) | {split} | {_fmt(candidate.get('f1'))} | "
                     f"{_fmt(candidate.get('recall'))} | {_fmt(candidate.get('false_positive_rate'))} | "
                     f"{_fmt(candidate.get('precision'))} | {_fmt(candidate.get('macro_f1'))} |")
        if split in selected:
            chosen = selected[split]
            lines.append(f"| {chosen.get('classifier_backend', 'selected')} (selected) | {split} | "
                         f"{_fmt(chosen.get('f1'))} | {_fmt(chosen.get('recall'))} | "
                         f"{_fmt(chosen.get('false_positive_rate'))} | {_fmt(chosen.get('precision'))} | "
                         f"{_fmt(chosen.get('macro_f1'))} |")
    lines.extend(["", "## Unseen per source", "",
                  "| model | source | attack rows | recall | F1 | FPR |",
                  "| --- | --- | --- | --- | --- | --- |"])
    for name, folder in ((backend, Path(output) / "candidates" / backend),
                         ("selected", Path(output) / "selected")):
        path = folder / "unseen_test_breakdown.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame = frame[frame["grouping"] == "source_dataset"]
        for row in frame.itertuples(index=False):
            lines.append(f"| {name} | {row.value} | {row.attack_rows} | {_fmt(row.recall)} | "
                         f"{_fmt(row.f1)} | {_fmt(row.false_positive_rate)} |")
    _text(Path(output) / "candidates" / backend / "COMPARISON.md", "\n".join(lines) + "\n")


def score_candidate(config, backend, tree_path=None):
    """Report test/unseen metrics for a candidate without changing selection."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown candidate: {backend}")
    if config.get("protocol") != "main" or config.get("feature_profile") != "reliable_log_bytes":
        raise ValueError("Candidate scoring requires the main reliable_log_bytes profile")
    output = Path(config["output_dir"])
    selection_path = output / "selection.json"
    if not selection_path.exists():
        raise ValueError("Candidate scoring requires an existing validation selection")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("classifier_backend") == backend:
        raise ValueError(f"{backend} is the selected backend; use selected/ metrics")
    folder = output / "candidates" / backend
    policy = config.get("selection_policy", "legacy")
    use_selection = policy in ("low_fpr_v3", "shared_cutoff_v4") or (
        not (folder / "validation.json").exists() and (folder / "selection.json").exists()
    )
    split_tag = "selection" if use_selection else "validation"
    marker_path, metrics_path = folder / f"{split_tag}.json", folder / f"{split_tag}_metrics.json"
    values_path = folder / f"{split_tag}.npy"
    if not marker_path.exists() or not metrics_path.exists():
        raise ValueError(f"Candidate {backend} has no validated scores")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    parts = marker.get("signature", "").split(":")
    if len(parts) != 4 or parts[0] != selection.get("signature") or parts[1] != backend:
        raise ValueError("Candidate validation fingerprint mismatch")
    if metrics.get("signature") != marker["signature"]:
        raise ValueError("Candidate validation metrics fingerprint mismatch")
    if training._hash(values_path) != marker["sha256"]:
        raise ValueError("Candidate validation scores changed")
    if tree_path is None and backend == "xgboost":
        tree_path = output / "tree/best.ubj"
    classifier, novelty = _models(config, backend, tree_path)
    if training._hash(_model_path(config, backend, tree_path)) != parts[2]:
        raise ValueError("Candidate classifier artifact changed")
    if training._hash(output / "novelty/best.pt") != parts[3]:
        raise ValueError("Candidate novelty artifact changed")
    values = np.load(values_path, mmap_mode="r")
    max_fpr = training._settings(config)["max_fpr"]
    if split_tag == "selection":
        if metrics.get("selection_policy") == "shared_cutoff_v4":
            from ..core.data import source_group
            dataset_ids = np.empty(len(values), dtype=object)
            for name, code in marker["datasets"].items():
                dataset_ids[values["dataset"] == code] = source_group(name)
            checked = training.recovery_selection_statistics(
                values["label"], values["score"], values["dataset"], dataset_ids, max_fpr=max_fpr
            )
            check_keys = ("macro_recall", "macro_f1", "threshold", "selection_log_loss")
        else:
            checked = training.selection_statistics(values["label"], values["score"], values["dataset"], max_fpr)
            check_keys = ("selection_score", "selection_log_loss")
    else:
        checked = training.validation_statistics(values["label"], values["score"], values["dataset"], max_fpr)
        check_keys = ("macro_f1", "macro_recall", "threshold", "validation_log_loss", "validation_fpr")
    for key in check_keys:
        if not math.isclose(checked[key], metrics[key], rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("Candidate validation scores changed")
    cal_path = output / "selected" / "calibration.json"
    if "threshold" in metrics:
        threshold = metrics["threshold"]
        novelty_threshold = (
            json.loads(cal_path.read_text(encoding="utf-8"))["novelty_threshold"]
            if cal_path.exists()
            else training.select_threshold(values["error"], values["label"], max_fpr)
        )
    elif cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        threshold = cal_data["threshold"]
        novelty_threshold = cal_data["novelty_threshold"]
    else:
        raise ValueError("Candidate scoring requires calibrated selected/calibration.json")
    del values
    reports = []
    for split in ("test", "unseen_test"):
        values = _score_split(config, classifier, novelty, split, folder / f"{split}.npy",
                              marker["signature"])
        report = training._extra_metrics(values["label"], values["score"], values["error"],
                                         threshold, novelty_threshold)
        report.update(training.dataset_statistics(values["label"], values["score"],
                                                  values["dataset"], threshold))
        report.update(signature=marker["signature"], split=split, classifier_backend=backend,
                      threshold=threshold, novelty_threshold=novelty_threshold)
        training._json(folder / f"{split}_metrics.json", report)
        breakdown_path = folder / f"{split}_breakdown.csv"
        if not breakdown_path.exists():
            training._breakdown(config, split, values, threshold,
                                novelty_threshold).to_csv(breakdown_path, index=False)
        reports.append(report)
        del values
    _comparison_report(output, backend, reports)
    return folder


def _export(config, backend, tree_path, threshold, novelty_threshold, signature, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    classifier_name = "classifier.pt" if backend == "mlp" else "classifier.ubj"
    artifacts = {classifier_name: _model_path(config, backend, tree_path),
                 "novelty.pt": Path(config["output_dir"]) / "novelty/best.pt",
                 "preprocessor.joblib": Path(config["preprocessor_path"]),
                 "preprocessor.json": Path(config["preprocessor_manifest_path"])}
    if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4'):
        artifacts.update({name:Path(config['output_dir'])/'selected'/name
                          for name in ('calibration.json','calibration.freeze.json')})
    for name, source in artifacts.items():
        if source.resolve() != (destination / name).resolve():
            shutil.copy2(source, destination / name)
    contract = dict(model_features=config["model_features"], threshold=threshold,
                    novelty_threshold=novelty_threshold, classifier_backend=backend,
                    score_type="uncalibrated_logit" if backend == "mlp" else "xgboost_raw_margin",
                    novelty_score_type="mean_squared_reconstruction_error", numeric_clip=[-10, 10],
                    architecture=dict(classifier=[128, 64, 32] if backend == "mlp" else "xgboost_depth_6",
                                      novelty=[64, 16, 64]),
                    experiment="raw", protocol="main", feature_profile="reliable_log_bytes",
                    signature=signature, seed=42, test_used_for_selection=False,
                    artifact_sha256={name: training._hash(destination / name) for name in artifacts},
                    interpretation="Flow-record monitoring; a suspicious flag alone does not authorize blocking.")
    if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4'):
        contract.update(contract_version=3,numeric_clip=config.get('numeric_clip',10.),
            alert_policy=config.get('alert_policy','classifier_only'),measurement_policy=config.get('measurement_policy','explicit_profile_v1'),
            selection_policy=config.get('selection_policy','low_fpr_v3'),context_requirements=config.get('context_requirements',{}),
            label_policy=config.get('label_policy',{}),split_provenance=config.get('split_provenance',{}),
            experiment=_experiment(config),seed=training._settings(config)['seed'],
            classifier_architecture=config.get('classifier_architecture','mlp') if backend=='mlp' else 'gbtree',
            label_policy_version=config.get('label_policy_version','legacy'),feature_set=config.get('feature_set','full'))
        if backend=='mlp' and config.get('classifier_architecture')=='residual_mlp':
            contract['architecture']['classifier']=dict(width=128,residual_blocks=2,linear_layers_per_block=2)
    training._json(destination / "contract.json", contract)
    load_detector(destination)
    return destination


def _evaluate_selected(config, tree_path, candidates, signature):
    if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4'):
        return _evaluate_selected_v3(config,tree_path,candidates,signature)
    output = Path(config["output_dir"])
    selection_path = output / "selection.json"
    winner = choose_backend(candidates)
    selection = dict(signature=signature, classifier_backend=winner, candidates=candidates,
                     criterion="validation macro dataset F1, then recall, then lower log loss at pooled benign FPR <=1%",
                     test_used_for_selection=False)
    if selection_path.exists() and json.loads(selection_path.read_text(encoding="utf-8")) != selection:
        raise ValueError("Saved validation selection changed; choose a fresh output")
    training._json(selection_path, selection)
    classifier, novelty = _models(config, winner, tree_path)
    model_hash = training._hash(_model_path(config, winner, tree_path))
    ae_hash = training._hash(output / "novelty/best.pt")
    score_signature = f"{signature}:{winner}:{model_hash}:{ae_hash}"
    reports = []
    threshold = candidates[winner]["threshold"]
    for split in SPLITS:
        training._status(config, phase="evaluation", classifier_backend=winner, split=split)
        folder = output / "selected"
        folder.mkdir(parents=True, exist_ok=True)
        values = _score_split(config, classifier, novelty, split, folder / f"{split}.npy", score_signature)
        if split == "validation":
            checked = training.validation_statistics(values["label"], values["score"],
                                                    values["dataset"], training._settings(config)["max_fpr"])
            if checked != candidates[winner]:
                raise ValueError("Selected validation score changed before holdout evaluation")
            novelty_threshold = training.select_threshold(values["error"], values["label"],
                                                          training._settings(config)["max_fpr"])
            training._json(folder / "calibration.json", dict(signature=score_signature,
                                                               threshold=threshold,
                                                               novelty_threshold=novelty_threshold))
        else:
            calibrated = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
            if calibrated["signature"] != score_signature:
                raise ValueError("Saved novelty calibration fingerprint mismatch")
            novelty_threshold = calibrated["novelty_threshold"]
        report = training._extra_metrics(values["label"], values["score"], values["error"],
                                         threshold, novelty_threshold)
        report.update(training.dataset_statistics(values["label"], values["score"],
                                                  values["dataset"], threshold))
        report.update(signature=score_signature, split=split, classifier_backend=winner,
                      threshold=threshold, novelty_threshold=novelty_threshold)
        metrics_path = folder / f"{split}_metrics.json"
        if metrics_path.exists() and json.loads(metrics_path.read_text(encoding="utf-8")) != report:
            raise ValueError("Saved selected evaluation metrics changed")
        training._json(metrics_path, report)
        breakdown_path = folder / f"{split}_breakdown.csv"
        if not breakdown_path.exists():
            training._breakdown(config, split, values, threshold, novelty_threshold).to_csv(breakdown_path, index=False)
        reports.append(report)
        del values
    pd.DataFrame(reports).to_csv(output / "comparison.csv", index=False)
    final = _export(config, winner, tree_path, threshold, novelty_threshold, signature,
                    output / "final_model")
    training._status(config, phase="completed", classifier_backend=winner,
                     final_model=str(final), exit_code=0)
    return final


def _evaluate_selected_v3(config,tree_path,candidates,signature):
    """Shared comparator policy with independent, one-time calibration."""
    output=Path(config['output_dir']); policy=config.get('selection_policy','low_fpr_v3')
    winner=choose_backend(candidates)
    training._json(output/'selection.json',dict(signature=signature,classifier_backend=winner,
        candidates=candidates,comparator_winner=winner,
        test_used_for_selection=False,selection_policy=policy))
    models=_models(config,winner,tree_path)
    paths={'classifier':_model_path(config,winner,tree_path),'novelty':output/'novelty/best.pt'}
    calibration_config={**config,'output_dir':str(output/'candidates')}
    calibrated=training.calibrate_frozen(calibration_config,winner,models=models,model_paths=paths)
    folder=output/'selected'; folder.mkdir(exist_ok=True)
    reports=[]
    score_signature=f'{signature}:{winner}:{training._hash(paths["classifier"])}:{training._hash(paths["novelty"])}'
    for split in ('selection','calibration','test','unseen_test'):
        values=_score_split(config,*models,split,folder/f'{split}.npy',score_signature)
        result=training._extra_metrics(values['label'],values['score'],values['error'],
            calibrated['threshold'],calibrated['novelty_threshold'])
        result.update(training.dataset_statistics(values['label'],values['score'],values['dataset'],calibrated['threshold']))
        result.update(split=split,classifier_backend=winner,threshold=calibrated['threshold'],
            novelty_threshold=calibrated['novelty_threshold'],selection_policy=policy,signature=score_signature)
        training._json(folder/f'{split}_metrics.json',result)
        training._breakdown(config,split,values,calibrated['threshold'],calibrated['novelty_threshold']).to_csv(folder/f'{split}_breakdown.csv',index=False)
        reports.append(result); del values
    for name in ('calibration.json','calibration.freeze.json'):
        shutil.copy2(training._directory(calibration_config,winner)/name,folder/name)
    final=_export(config,winner,tree_path,calibrated['threshold'],calibrated['novelty_threshold'],signature,output/'final_model')
    _comparison_report(output,winner,reports)
    return final


def run(config):
    """Resume matched classifier inputs; old protocols retain real-only fitting."""
    if config.get("protocol") != "main" or config.get("feature_profile") != "reliable_log_bytes":
        raise ValueError("The combined run requires the main reliable_log_bytes profile")
    from ..core.data import EXPERIMENTS
    experiment=_experiment(config)
    if experiment not in EXPERIMENTS: raise ValueError('Unknown comparator experiment')
    if set(config['training_files']) != set(EXPERIMENTS[experiment]):
        raise ValueError("The combined run requires real-only training inputs")
    output = Path(config["output_dir"])
    signature = _run_signature(config)
    try:
        from models.xgboost_final.tree_utils import train_tree
        tree_path = train_tree(config, output / "tree")
        training.train_novelty(config)
        training.train_experiment(config, experiment)
        candidates = {backend: _validation(config, backend, tree_path, signature)
                      for backend in BACKENDS}
        return _evaluate_selected(config, tree_path, candidates, signature)
    except BaseException as error:
        training._status(config, phase="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         error=f"{type(error).__name__}: {error}", exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output/generalization_combined")
    parser.add_argument("--prepare-only", action="store_true", help="Build isolated features without training")
    parser.add_argument("--score-candidate", choices=BACKENDS,
                        help="Score an already-validated losing candidate on holdouts")
    args = parser.parse_args()
    from ..core.data import prepare
    config = prepare(args.output, "main", feature_profile="reliable_log_bytes")
    if args.prepare_only:
        print(f"PREPARED: {config['output_dir']}", flush=True)
    elif args.score_candidate:
        print(f"SCORED: {score_candidate(config, args.score_candidate)}", flush=True)
    else:
        print(f"COMPLETE: {run(config)}", flush=True)


if __name__ == "__main__":
    main()
