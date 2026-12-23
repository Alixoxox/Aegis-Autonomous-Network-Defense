"""Evaluate the existing frozen logistic detector at the neural FPR budget."""
import json
from pathlib import Path

import pandas as pd

from models.base_logistic.evaluation import collect_scores, evaluate_file
from models.base_logistic.inference import load_detector
from ..core.data import FEATURES, _fingerprint, _hash, source_group


BASE_MODEL = Path(__file__).resolve().parents[4] / 'models/base_logistic/output/final_model.joblib'


def compare_logistic(config):
    from ..core.training import select_threshold
    if config['protocol'] != 'main':
        raise ValueError('The existing logistic detector is comparable only on the main partitions')
    source = BASE_MODEL
    detector = load_detector(source)
    artifact, manifest = FEATURES / 'preprocessor.joblib', FEATURES / 'preprocessor.json'
    if (_hash(artifact) != detector['preprocessor_sha256'] or
            _hash(manifest) != detector['preprocessor_manifest_sha256']):
        raise ValueError('Frozen logistic preprocessor differs from its original artifact')
    names = json.loads(manifest.read_text(encoding='utf-8'))['model_features']
    if detector['model_features'] != names:
        raise ValueError('Logistic feature order differs from its original preprocessor')
    # A candidate may use the same column names with different scaling. The
    # frozen logistic weights must always consume their original representation.
    evaluation = {split: FEATURES / f'{split}.parquet'
                  for split in ('validation', 'test', 'unseen_test')}
    destination = Path(config['output_dir']) / 'logistic_baseline'
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'completed.json'
    helpers = [Path(__file__), Path(__file__).resolve().parents[4] / 'models/base_logistic/evaluation.py',
               Path(__file__).resolve().parents[4] / 'models/base_logistic/inference.py']
    signature = dict(inputs={str(path): _fingerprint(path) for path in
                             [artifact, manifest, *evaluation.values()]},
                     detector_sha256=_hash(source), max_fpr=.01,
                     helper_sha256={path.name: _hash(path) for path in helpers})
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['signature'] != signature:
            raise ValueError('Logistic evaluation fingerprint mismatch')
        return saved['metrics']
    scores = collect_scores(detector['classifier'], evaluation['validation'], names)
    threshold = select_threshold(scores[1], scores[0], .01)
    results = {}
    for split in ('validation', 'test', 'unseen_test'):
        metrics, breakdown = evaluate_file(detector['classifier'], evaluation[split],
            names, threshold, scores=scores if split == 'validation' else None, dataset_group=source_group)
        results[split] = dict(experiment='logistic_baseline', split=split, threshold=threshold, **metrics)
        breakdown.to_csv(destination / f'{split}_breakdown.csv', index=False)
    pd.DataFrame(results.values()).to_csv(destination / 'comparison.csv', index=False)
    temporary = marker.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(dict(signature=signature, metrics=results,
                                        test_used_for_threshold=False), indent=2, allow_nan=False))
    temporary.replace(marker)
    return results
