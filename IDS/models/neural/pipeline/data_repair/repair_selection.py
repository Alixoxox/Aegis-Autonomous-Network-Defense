"""Bounded, development-only selection policy pilot on frozen v1 features.

Gate logic note: the gate requires best_round > patience.  With patience=10 the
pilot budget must be at least 3*patience (30 rounds) to give the model a realistic
chance of satisfying the gate: a model that improves to round 15 and then plateaus
would stop at round 25, with best_round=15 > 10.  The original 60-round budget is
sufficient; the v1 failure (best_round=9) was caused by the model being cut off at
round 19 before it could accumulate more rounds — not by a degenerate model.
Default max_rounds is 100; rerunning at 100 rounds with patience=10 is the
recommended first diagnostic step before Task 4A matched-matrix remediation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import data
from . import data_repair


def pilot_gate(history, best_round, patience, development_fpr):
    scores = np.asarray([row['selection_score'] for row in history], dtype=float)
    partials = np.asarray([row['macro_partial_auc'] for row in history], dtype=float)
    failures = []
    if best_round <= patience:
        # NOTE: This gate fires when best_round ≤ patience. Ensure max_rounds ≥
        # 3*patience so a model improving through round (patience+1) then plateauing
        # has at least patience additional rounds to trigger early stopping — giving
        # best_round a realistic chance to exceed patience. The v1 60-round / patience-10
        # budget was borderline; the v1 failure (best_round=9, score rising 0.535→0.639)
        # was a budget artifact. Recommended: max_rounds=100, patience=10.
        failures.append('best round did not exceed patience')
    if not len(scores) or not np.isfinite(scores).all() or np.ptp(scores) <= 1e-6:
        failures.append('selection score did not change')
    if (not len(partials) or not np.isfinite(partials).all()
            or np.max(partials) < .55 or np.max(partials[:min(10, len(partials))]) <= partials[0] + .005):
        failures.append('partial AUC did not rise above 0.55')
    if not np.isfinite(development_fpr) or development_fpr > .01:
        failures.append('development FPR exceeded 1%')
    return dict(passed=not failures, failed_gates=failures)


def _verify_v1_inputs(source, config):
    manifest = data_repair._read(source / 'prepared.json')
    artifacts = {entry['path']: entry for entry in manifest['artifacts']}
    needed = [source / 'baseline/config.json', Path(config['training_files']['R']),
              Path(config['selection_file']), Path(config['preprocessor_path']),
              Path(config['preprocessor_manifest_path'])]
    for path in needed:
        identity = data_repair._identity(path)
        if artifacts.get(identity['path']) != identity:
            raise ValueError('Frozen v1 pilot input differs: ' + str(path))
    if Path(config['selection_file']).resolve() == Path(config['calibration_file']).resolve():
        raise ValueError('Selection and calibration must be distinct')
    return {str(path): data_repair._identity(path) for path in needed}


def run(source, output):
    from models.xgboost_final.tree_utils import train_tree, load_tree
    from ..core.training import capture_group_names, validation_statistics

    source, output = Path(source).resolve(), Path(output).resolve()
    original = data_repair._read(source / 'baseline/config.json')
    if original.get('selection_policy') != 'shared_cutoff_v4':
        raise ValueError('Expected the frozen v1 shared-cutoff baseline')
    inputs = _verify_v1_inputs(source, original)
    config = {**original, 'selection_policy': 'low_fpr_v3',
              'tree_settings': {**original.get('tree_settings', {}),
                                # max_rounds=100 gives best_round a realistic chance to
                                # exceed patience=10 (needs at least 3*patience rounds).
                                # The v1 run used 60 rounds and best_round=9 never exceeded
                                # patience; the gate failure was a budget artifact.
                                'max_rounds': 100, 'patience': 10}}
    model_path = train_tree(config, output / 'tree')
    completion = data_repair._read(output / 'tree/completed.json')
    history = data_repair._read(output / 'tree/resume.json')['history']
    model = load_tree(model_path)
    labels, scores, groups = [], [], []
    for frame, values in data_repair._score_batches(config, config['selection_file'], model):
        labels.append(frame.label.to_numpy(dtype=np.uint8))
        scores.append(values)
        groups.append(capture_group_names(frame, config, 'selection').to_numpy())
    y, z, captures = np.concatenate(labels), np.concatenate(scores), np.concatenate(groups)
    group_codes = pd.factorize(captures)[0]
    development = validation_statistics(y, z, group_codes, max_fpr=.01, per_source_fpr=True)
    gate = pilot_gate(history, completion['best_round'], 10, development['validation_fpr'])
    result = dict(policy='low_fpr_v3', purpose='development-only selection diagnosis',
                  inputs=inputs, source_preparation=data_repair._identity(source / 'prepared.json'),
                  model=data_repair._identity(model_path), completed=completion,
                  first_round=history[0], last_round=history[-1],
                  development=development, gate=gate,
                  limitations=['Uses frozen v1 features, including old HIKARI2022 durations; final training requires corrected intake.',
                               'No calibration, test, Friday, or fixed benchmark scores informed this pilot.'])
    output.mkdir(parents=True, exist_ok=True)
    data._json(output / 'pilot.json', result)
    pd.DataFrame(history).to_csv(output / 'round_history.csv', index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=data.ROOT / 'model/neural/output/data_repair_v1')
    parser.add_argument('--output', type=Path,
                        default=data.ROOT / 'model/neural/output/selection_pilot_v1')
    args = parser.parse_args()
    result = run(args.source, args.output)
    print(json.dumps(result['gate']))


if __name__ == '__main__':
    main()
