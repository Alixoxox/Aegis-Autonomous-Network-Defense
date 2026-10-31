"""Evaluate the existing frozen logistic detector at the neural FPR budget."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from model.base.evaluation import collect_scores, evaluate_file
from model.base.inference import load_detector
from .data import source_group


def compare_logistic(config):
    from .training import select_threshold
    if config['protocol'] != 'main':
        raise ValueError('The existing logistic detector is comparable only on the main partitions')
    source = Path(__file__).resolve().parents[1] / 'base/output/final_model.joblib'
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    destination = Path(config['output_dir']) / 'logistic_baseline'
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'completed.json'
    signature = dict(inputs=config['signature'], detector_sha256=digest, max_fpr=.01,
                     helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['signature'] != signature:
            raise ValueError('Logistic evaluation fingerprint mismatch')
        return saved['metrics']
    detector = load_detector(source)
    names = config['model_features']
    if detector['model_features'] != names:
        raise ValueError('Logistic feature order differs from the main neural protocol')
    scores = collect_scores(detector['classifier'], config['evaluation_files']['validation'], names)
    threshold = select_threshold(scores[1], scores[0], .01)
    results = {}
    for split in ('validation', 'test', 'unseen_test'):
        metrics, breakdown = evaluate_file(detector['classifier'], config['evaluation_files'][split],
            names, threshold, scores=scores if split == 'validation' else None, dataset_group=source_group)
        results[split] = dict(experiment='logistic_baseline', split=split, threshold=threshold, **metrics)
        breakdown.to_csv(destination / f'{split}_breakdown.csv', index=False)
    pd.DataFrame(results.values()).to_csv(destination / 'comparison.csv', index=False)
    temporary = marker.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(dict(signature=signature, metrics=results,
                                        test_used_for_threshold=False), indent=2, allow_nan=False))
    temporary.replace(marker)
    return results
