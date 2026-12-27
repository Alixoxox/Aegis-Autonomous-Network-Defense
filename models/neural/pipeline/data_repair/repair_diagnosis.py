"""Explain frozen repair cutoffs without fitting models or changing operating points."""
import argparse
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
from pathlib import Path

import numpy as np


def _metrics(y, z, threshold):
    predicted = z >= threshold
    benign, attacks = y == 0, y == 1
    tp, fp = int((predicted & attacks).sum()), int((predicted & benign).sum())
    n0, n1 = int(benign.sum()), int(attacks.sum())
    return dict(threshold=float(threshold), benign_rows=n0, attack_rows=n1, tp=tp, fp=fp,
                recall=tp / n1 if n1 else None,
                false_positive_rate=fp / n0 if n0 else None)


def operating_points(labels, scores, captures, budget=.01):
    """Compare a pooled cutoff with the cutoff required by every benign capture."""
    from ..core.training import select_threshold
    y, z, groups = np.asarray(labels), np.asarray(scores, dtype=np.float64), np.asarray(captures)
    if y.ndim != 1 or groups.shape != y.shape:
        raise ValueError('Capture identifiers must match the label vector')
    pooled = select_threshold(z, y, budget)
    rows = []
    for capture in np.unique(groups):
        mask = groups == capture
        benign = z[mask & (y == 0)]
        threshold = select_threshold(z[mask], y[mask], budget) if len(benign) else None
        boundary = float(np.nextafter(threshold, -np.inf)) if threshold is not None else None
        rows.append(dict(capture=str(capture), local_threshold=threshold,
                         allowed_false_positives=int(np.floor(budget * len(benign))),
                         benign_tied_at_boundary=int((benign == boundary).sum()) if len(benign) else 0,
                         benign_score_quantiles=np.quantile(benign, [0, .5, .9, .99, 1]).tolist() if len(benign) else None))
    shared = max([pooled] + [row['local_threshold'] for row in rows if row['local_threshold'] is not None])
    for row, capture in zip(rows, np.unique(groups)):
        mask = groups == capture
        row['shared'] = _metrics(y[mask], z[mask], shared)
        row['pooled'] = _metrics(y[mask], z[mask], pooled)
    return dict(budget=budget, rows=len(y), pooled=_metrics(y, z, pooled), shared=_metrics(y, z, shared),
                binding_captures=[row['capture'] for row in rows if row['local_threshold'] == shared],
                captures=rows,
                interpretation='Calibration-only diagnostics; alternate cutoffs are not deployed or tuned on evaluation.')


def _hash(path):
    with Path(path).open('rb') as stream:
        return sha256_stream(stream)


def diagnose(output, destination):
    from .data_repair import _score_batches
    from ..core.training import capture_group_names
    from models.xgboost_final.tree_utils import load_tree
    output, destination = Path(output), Path(destination)
    if destination.exists():
        raise ValueError('Diagnostic destination already exists; preserve the earlier result')
    report = dict(experiment=str(output.resolve()), arms={})
    for arm in ('baseline', 'candidate'):
        folder = output / arm
        config = json.loads((folder / 'config.json').read_text())
        saved = json.loads((folder / 'tree/operating_point.json').read_text())
        identities = saved['inputs']
        for name, identity in identities.items():
            if _hash(identity['path']) != identity['sha256']:
                raise ValueError('Frozen input changed: ' + name)
        if Path(config['calibration_file']).resolve() != Path(identities['calibration']['path']).resolve():
            raise ValueError('Config calibration path differs from frozen input')
        model = load_tree(identities['model']['path'])
        labels, scores, captures, codes = [], [], [], {}
        total = 0
        for frame, values in _score_batches(config, config['calibration_file'], model):
            labels.append(frame.label.to_numpy(dtype=np.uint8))
            scores.append(values)
            names = capture_group_names(frame, config, 'calibration')
            captures.append(np.array([codes.setdefault(name, len(codes)) for name in names], dtype=np.int32))
            total += len(frame)
            if len(labels) % 32 == 0:
                print(f'{arm}: scored {total:,} calibration rows', flush=True)
        result = operating_points(np.concatenate(labels), np.concatenate(scores), np.concatenate(captures))
        names = {str(value): key for key, value in codes.items()}
        result['binding_captures'] = [names[value] for value in result['binding_captures']]
        for row in result['captures']:
            row['capture'] = names[row['capture']]
        result['frozen_threshold_matches'] = result['shared']['threshold'] == saved['threshold']
        if not result['frozen_threshold_matches']:
            raise ValueError('Frozen threshold did not reproduce')
        history = json.loads((folder / 'tree/resume.json').read_text())
        result['training'] = {key: history[key] for key in ('completed_rounds', 'best_round', 'stale')}
        result['training']['history'] = [{key: row.get(key) for key in (
            'round', 'macro_recall', 'macro_partial_auc', 'threshold', 'validation_fpr', 'selection_log_loss')}
            for row in history['history']]
        result['inputs'] = identities
        report['arms'][arm] = result
        del labels, scores, captures, model
        print(f'{arm}: binding captures {result["binding_captures"]}; '
              f'calibration recall={result["shared"]["recall"]}', flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=Path('model/neural/output/data_repair_v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.experiment, args.output)


if __name__ == '__main__':
    main()
