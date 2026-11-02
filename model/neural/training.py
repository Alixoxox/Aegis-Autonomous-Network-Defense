"""Streaming, resumable neural IDS experiments and real-data evaluation."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn

from .inference import build_classifier, build_autoencoder, prepare_values, score_values

EXPERIMENTS = ('raw', 'raw+scapy', 'raw+aug', 'raw+scapy+aug')
DEFAULTS = dict(seed=42, minibatch=2048, max_epochs=100, novelty_epochs=50, patience=10,
                min_delta=.0001, novelty_min_delta=.000001,
                learning_rate=.001, weight_decay=.0001, max_fpr=.01,
                threads=2)


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _settings(config):
    return {**DEFAULTS, **config.get('training_settings', {})}


def _signature(config):
    files = [Path(__file__), Path(__file__).with_name('inference.py'), Path(__file__).with_name('data.py')]
    return hashlib.sha256(json.dumps({'data': config['signature'], 'settings': _settings(config),
                                     'code': {p.name: _hash(p) for p in files if p.exists()}},
                                    sort_keys=True).encode()).hexdigest()


def _directory(config, experiment):
    return Path(config['output_dir']) / experiment.replace('+', '_')


def select_threshold(scores, labels, max_fpr=.01):
    """Lowest score >= threshold rule with empirical benign FPR <= budget.

    Strictly crossing the first disallowed benign score handles ties, including
    a constant-score classifier, without silently violating the FPR budget.
    """
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if scores.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError('Scores and labels must be matching finite vectors')
    if not np.isin(labels, [0, 1]).all() or not 0 <= max_fpr < 1:
        raise ValueError('Invalid binary labels or FPR budget')
    benign = np.sort(scores[labels == 0])
    if not len(benign):
        raise ValueError('Threshold selection requires benign validation observations')
    allowed = int(np.floor(max_fpr * len(benign)))
    threshold = float(np.nextafter(benign[-allowed - 1], np.inf))
    if not np.isfinite(threshold):
        raise ValueError('Threshold overflow')
    return threshold


def _restore_rng(state):
    torch.set_rng_state(state['torch_rng'])
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])


def _rng():
    return dict(torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate())


def _status(config, **values):
    _json(Path(config['output_dir']) / 'run_status.json',
          {'pid': os.getpid(), 'updated': time.time(), **values})


def _score(config, classifier, novelty, split, destination):
    from .data import iter_evaluation, source_group
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = pq.ParquetFile(config['evaluation_files'][split]).metadata.num_rows
    values = np.lib.format.open_memmap(destination, mode='w+',
               dtype=[('label', 'u1'), ('score', '<f8'), ('error', '<f8'), ('dataset', '<u2')], shape=(rows,))
    groups, offset = {}, 0
    for x, y, meta in iter_evaluation(config, split):
        x = prepare_values(x, config['model_features'])
        with torch.inference_mode():
            classifier.eval()
            scores = classifier(torch.from_numpy(x)).flatten().numpy().astype(np.float64)
            if novelty is not None:
                novelty.eval()
                errors = (novelty(torch.from_numpy(x)) - torch.from_numpy(x)).square().mean(1).numpy()
            else:
                errors = np.zeros(len(x))
        if not np.isfinite(scores).all() or not np.isfinite(errors).all():
            raise ValueError('Nonfinite model scores')
        if not np.isin(y, [0, 1]).all():
            raise ValueError('Evaluation labels must be binary')
        names = (meta['dataset'].astype(str) if 'dataset' in meta else
                 meta['source_dataset'].map(source_group).astype(str))
        ids = np.array([groups.setdefault(name, len(groups)) for name in names], dtype=np.uint16)
        end = offset + len(y)
        if end > rows:
            raise ValueError('Evaluation row count exceeds footer')
        values[offset:end] = np.rec.fromarrays([y, scores, errors, ids], dtype=values.dtype)
        offset = end
    if offset != rows:
        raise ValueError('Evaluation row count differs from footer')
    values.flush()
    return values, groups


def _validation(config, classifier, directory):
    values, groups = _score(config, classifier, None, 'validation', directory / 'validation_work.npy')
    result = validation_statistics(values['label'], values['score'], values['dataset'],
                                   _settings(config)['max_fpr'])
    del values
    return result


def dataset_statistics(labels, scores, datasets, threshold):
    """Equal-dataset attack F1/recall over datasets containing actual attacks."""
    labels, scores, datasets = np.asarray(labels), np.asarray(scores), np.asarray(datasets)
    if labels.ndim != 1 or labels.shape != scores.shape or labels.shape != datasets.shape:
        raise ValueError('Dataset metrics require matching vectors')
    f1s, recalls = [], []
    predicted = scores >= threshold
    for code in np.unique(datasets):
        mask = datasets == code
        actual_attack = mask & (labels == 1)
        attacks = int(actual_attack.sum())
        if not attacks:
            continue
        tp = int((actual_attack & predicted).sum())
        fp = int((mask & (labels == 0) & predicted).sum())
        f1s.append(2 * tp / (attacks + tp + fp))
        recalls.append(tp / attacks)
    if not recalls:
        raise ValueError('Dataset metrics require attacks')
    return dict(macro_f1=float(np.mean(f1s)), macro_recall=float(np.mean(recalls)))


def validation_statistics(labels, scores, datasets, max_fpr=.01):
    """Shared model-selection rule; never receives test or unseen-test data."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    threshold = select_threshold(scores, labels, max_fpr)
    result = dataset_statistics(labels, scores, datasets, threshold)
    result.update(threshold=threshold,
                  validation_log_loss=float(np.mean(np.logaddexp(0., scores) - labels * scores)),
                  validation_fpr=float(np.mean(scores[labels == 0] >= threshold)))
    return result


def _novelty_validation(config, model):
    from .data import iter_evaluation
    total, rows = 0., 0
    model.eval()
    with torch.inference_mode():
        for x, y, _ in iter_evaluation(config, 'validation'):
            x = prepare_values(x[np.asarray(y) == 0], config['model_features'])
            if not len(x):
                continue
            tensor = torch.from_numpy(x)
            total += float((model(tensor) - tensor).square().mean(1).double().sum())
            rows += len(x)
    if not rows:
        raise ValueError('Novelty validation requires benign rows')
    return total / rows


def _train(config, experiment, novelty=False):
    from .data import iter_buffers
    settings = _settings(config)
    min_delta = settings['novelty_min_delta'] if novelty else settings['min_delta']
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError('Early-stopping tolerance must be finite and nonnegative')
    torch.set_num_threads(settings['threads'])
    torch.manual_seed(settings['seed']); np.random.seed(settings['seed']); random.seed(settings['seed'])
    signature = _signature(config)
    destination = _directory(config, 'novelty' if novelty else experiment)
    destination.mkdir(parents=True, exist_ok=True)
    done = destination / 'completed.json'
    if done.exists():
        completed = json.loads(done.read_text())
        if completed['signature'] != signature:
            raise ValueError(f'Completed input/code/settings mismatch: {destination}')
        if _hash(destination / 'best.pt') != completed['best_sha256']:
            raise ValueError('Completed model fingerprint mismatch')
        return destination / 'best.pt'
    model = (build_autoencoder if novelty else build_classifier)(len(config['model_features']))
    learning_rate = settings.get('novelty_learning_rate', settings['learning_rate']) if novelty else settings['learning_rate']
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                 weight_decay=settings['weight_decay'])
    state = dict(epoch=1, next_buffer=0, epoch_rows=0, total_rows=0, best_score=-float('inf'),
                 significant_score=-float('inf'), best_loss=float('inf'), stale=0, history=[])
    latest = destination / 'last.pt'
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['signature'] != signature:
            raise ValueError(f'Resume input/code/settings mismatch: {destination}')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        state = saved['progress']; _restore_rng(saved)
    def checkpoint():
        _save(latest, dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                           progress=state, **_rng()))
    max_epochs = settings['novelty_epochs'] if novelty else settings['max_epochs']
    epochs = (() if state['stale'] >= settings['patience'] else range(state['epoch'], max_epochs + 1))
    for epoch in epochs:
        model.train()
        for index, x, y, weights in iter_buffers(config, experiment, epoch,
                 start_buffer=state['next_buffer'], benign_only=novelty):
            x = prepare_values(x, config['model_features'])
            y, weights = np.asarray(y), np.asarray(weights, dtype=np.float32)
            if not np.isin(y, [0, 1]).all() or (novelty and np.any(y != 0)):
                raise ValueError('Invalid training labels or attack row in novelty fitting')
            if len(weights) != len(y) or not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError('Invalid training weights')
            for start in range(0, len(x), settings['minibatch']):
                end = start + settings['minibatch']
                tensor = torch.from_numpy(x[start:end])
                w = torch.from_numpy(weights[start:end])
                optimizer.zero_grad(set_to_none=True)
                if novelty:
                    loss_rows = (model(tensor) - tensor).square().mean(1)
                else:
                    logits = model(tensor).flatten()
                    loss_rows = nn.functional.binary_cross_entropy_with_logits(
                        logits, torch.from_numpy(y[start:end].astype(np.float32)), reduction='none')
                # Global mean-one weights preserve the intended dataset/group objective.
                loss = (loss_rows * w).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            state.update(epoch=epoch, next_buffer=index + 1,
                         epoch_rows=state['epoch_rows'] + len(y), total_rows=state['total_rows'] + len(y))
            checkpoint()
            _status(config, phase='training', experiment='novelty' if novelty else experiment,
                    epoch=epoch, max_epochs=max_epochs, epoch_rows=state['epoch_rows'],
                    total_rows=state['total_rows'], next_buffer=index + 1)
            print(f'{"novelty" if novelty else experiment} epoch {epoch}/{max_epochs}: '
                  f'{state["epoch_rows"]:,} rows checkpointed', flush=True)
        expected = (config.get('real_benign_rows') if novelty else
                    sum(config.get('training_rows', {}).get(key, 0) for key in
                        {'raw': ['R'], 'raw+scapy': ['R', 'S'], 'raw+aug': ['R', 'A'],
                         'raw+scapy+aug': ['R', 'A', 'S']}[experiment]))
        if expected is not None and state['epoch_rows'] != expected:
            raise ValueError(f'Epoch saw {state["epoch_rows"]:,} rows; expected {expected:,}')
        if novelty:
            loss_value = _novelty_validation(config, model)
            validation = dict(validation_mse=loss_value)
            score = -loss_value
        else:
            validation = _validation(config, model, destination)
            metric = settings.get('selection_metric', 'macro_recall')
            if metric not in ('macro_f1', 'macro_recall'):
                raise ValueError('Unknown classifier selection metric')
            score, loss_value = validation[metric], validation['validation_log_loss']
        secondary = validation['macro_recall'] if not novelty and metric == 'macro_f1' else -loss_value
        previous_secondary = state.get('best_secondary', -float('inf'))
        if (score, secondary, -loss_value) > (state['best_score'], previous_secondary, -state['best_loss']):
            state.update(best_score=score, best_loss=loss_value, best_epoch=epoch,
                         best_secondary=secondary, best_validation=validation)
            _save(destination / 'best.pt', model.state_dict())
        if score > state['significant_score'] + min_delta:
            state.update(significant_score=score, stale=0)
        else:
            state['stale'] += 1
        state['history'].append(dict(epoch=epoch, training_rows=state['epoch_rows'], **validation))
        pd.DataFrame(state['history']).to_csv(destination / 'history.csv', index=False)
        print(f'{"novelty" if novelty else experiment} epoch {epoch} validated: {validation}; '
              f'best epoch {state["best_epoch"]}', flush=True)
        state.update(epoch=epoch + 1, next_buffer=0, epoch_rows=0)
        checkpoint()
        if state['stale'] >= settings['patience']:
            break
    completed = {k: v for k, v in state.items() if k != 'history'}
    completed.update(signature=signature, best_sha256=_hash(destination / 'best.pt'))
    _json(done, completed)
    return destination / 'best.pt'


def train_novelty(config):
    return _train(config, 'raw', novelty=True)


def train_experiment(config, experiment='raw'):
    if experiment not in EXPERIMENTS:
        raise ValueError(f'Unknown experiment: {experiment}')
    if config.get('feature_profile', 'legacy') == 'log_bytes' and experiment != 'raw':
        raise ValueError('The log_bytes repair supports the raw experiment only')
    return _train(config, experiment)


def _models(config, experiment):
    classifier, novelty = build_classifier(len(config['model_features'])), build_autoencoder(len(config['model_features']))
    classifier.load_state_dict(torch.load(_directory(config, experiment) / 'best.pt', weights_only=True))
    novelty.load_state_dict(torch.load(_directory(config, 'novelty') / 'best.pt', weights_only=True))
    classifier.eval(); novelty.eval()
    return classifier, novelty


def _extra_metrics(y, z, error, threshold, novelty_threshold):
    from model.base.evaluation import metrics
    y, attack, unknown = np.asarray(y), z >= threshold, error >= novelty_threshold
    benign, malicious = y == 0, y == 1
    result = metrics(y, z, threshold)
    ratio = lambda mask, within: float(np.mean(mask[within])) if within.any() else None
    result.update(benign_unknown_rate=ratio(unknown, benign),
                  attack_unknown_rate=ratio(unknown, malicious),
                  combined_benign_flag_rate=ratio(attack | unknown, benign),
                  unknown_rows=int(unknown.sum()))
    return result


def _breakdown(config, split, values, threshold, novelty_threshold):
    from .data import iter_evaluation, source_group
    totals = defaultdict(lambda: np.zeros(9, dtype=np.int64))
    offset = 0
    for _, y, meta in iter_evaluation(config, split):
        end = offset + len(y)
        v = values[offset:end]
        if not np.array_equal(v['label'], y):
            raise ValueError('Evaluation metadata/score order mismatch')
        attack, unknown = v['score'] >= threshold, v['error'] >= novelty_threshold
        columns = dict(dataset=(meta['dataset'] if 'dataset' in meta else meta.source_dataset.map(source_group)))
        columns.update({name: meta[name] for name in ('source_dataset', 'attack_family', 'attack_category') if name in meta})
        codes = 2 * np.asarray(y) + attack.astype(np.uint8)
        for grouping, series in columns.items():
            for value, pos in pd.Series(series.to_numpy()).fillna('<missing>').groupby(
                    pd.Series(series.to_numpy()).fillna('<missing>'), sort=False).indices.items():
                y_sub, a_sub, u_sub = np.asarray(y)[pos], attack[pos], unknown[pos]
                counts = np.bincount(codes[pos], minlength=4)
                totals[(grouping, str(value))] += np.r_[counts,
                    ((y_sub == 0) & u_sub).sum(), ((y_sub == 1) & u_sub).sum(),
                    ((y_sub == 0) & (a_sub | u_sub)).sum(), u_sub.sum(), len(pos)]
        offset = end
    from model.base.evaluation import _count_metrics
    records = []
    for (grouping, value), counts in sorted(totals.items()):
        result = _count_metrics(counts[:4])
        result.update(grouping=grouping, value=value,
          benign_unknown_rate=float(counts[4] / result['benign_rows']) if result['benign_rows'] else None,
          attack_unknown_rate=float(counts[5] / result['attack_rows']) if result['attack_rows'] else None,
          combined_benign_flag_rate=float(counts[6] / result['benign_rows']) if result['benign_rows'] else None,
          unknown_rows=int(counts[7]))
        records.append(result)
    return pd.DataFrame(records)


def _bundle(config, experiment, threshold, novelty_threshold, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = {'classifier.pt': _directory(config, experiment) / 'best.pt',
                 'novelty.pt': _directory(config, 'novelty') / 'best.pt',
                 'preprocessor.joblib': Path(config['preprocessor_path']),
                 'preprocessor.json': Path(config['preprocessor_manifest_path'])}
    for name, source in artifacts.items():
        if source.resolve() != (destination / name).resolve():
            shutil.copy2(source, destination / name)
    _json(destination / 'contract.json', dict(model_features=config['model_features'], threshold=threshold,
          novelty_threshold=novelty_threshold, score_type='uncalibrated_logit',
          novelty_score_type='mean_squared_reconstruction_error', numeric_clip=[-10, 10],
          architecture=dict(classifier=[128, 64, 32], novelty=[64, 16, 64]),
          experiment=experiment, protocol=config.get('protocol', 'main'),
          feature_profile=config.get('feature_profile', 'legacy'), signature=_signature(config),
          seed=_settings(config)['seed'], test_used_for_selection=False,
          artifact_sha256={name: _hash(destination / name) for name in artifacts},
          interpretation='Flow-record inference; suspicious flags alone do not justify blocking.'))


def evaluate_experiment(config, experiment='raw'):
    from .inference import load_detector
    if config.get('feature_profile', 'legacy') == 'log_bytes' and experiment != 'raw':
        raise ValueError('The log_bytes repair supports the raw experiment only')
    signature = _signature(config)
    destination = _directory(config, experiment)
    for directory in (destination, _directory(config, 'novelty')):
        done = json.loads((directory / 'completed.json').read_text())
        if done['signature'] != signature or done['best_sha256'] != _hash(directory / 'best.pt'):
            raise ValueError('Training fingerprint mismatch before evaluation')
    classifier, novelty = _models(config, experiment)
    training = json.loads((destination / 'completed.json').read_text())
    threshold = training['best_validation']['threshold']
    calibration = destination / 'calibration.json'
    if calibration.exists():
        calibrated = json.loads(calibration.read_text())
        if calibrated['signature'] != signature:
            raise ValueError('Calibration fingerprint mismatch')
        novelty_threshold = calibrated['novelty_threshold']
    else:
        values, _ = _score(config, classifier, novelty, 'validation', destination / 'validation_scores.npy')
        novelty_threshold = select_threshold(values['error'], values['label'], _settings(config)['max_fpr'])
        del values
        _json(calibration, dict(signature=signature, threshold=threshold, novelty_threshold=novelty_threshold))
    results = {}
    for split in ('validation', 'test', 'unseen_test'):
        report = destination / f'{split}_metrics.json'
        if report.exists():
            result = json.loads(report.read_text())
            if result['signature'] != signature:
                raise ValueError('Evaluation fingerprint mismatch')
        else:
            _status(config, phase='evaluation', experiment=experiment, split=split)
            values, _ = _score(config, classifier, novelty, split, destination / f'{split}_scores.npy')
            result = _extra_metrics(values['label'], values['score'], values['error'], threshold, novelty_threshold)
            result.update(signature=signature, experiment=experiment, split=split,
                          threshold=threshold, novelty_threshold=novelty_threshold)
            _breakdown(config, split, values, threshold, novelty_threshold).to_csv(
                destination / f'{split}_breakdown.csv', index=False)
            del values
            _json(report, result)
        results[split] = result
    _bundle(config, experiment, threshold, novelty_threshold, destination / 'bundle')
    load_detector(destination / 'bundle')
    return results


def finalize(config):
    experiments = (EXPERIMENTS if config.get('protocol', 'main') == 'main'
                   and config.get('feature_profile', 'legacy') == 'legacy' else ('raw',))
    candidates, reports = [], []
    for order, name in enumerate(experiments):
        destination = _directory(config, name)
        done = json.loads((destination / 'completed.json').read_text())
        if done['signature'] != _signature(config):
            raise ValueError('Selection fingerprint mismatch')
        v = done['best_validation']
        candidates.append(((v['macro_recall'], -v['validation_log_loss'], -order), name))
        reports.extend(evaluate_experiment(config, name).values())
    winner = max(candidates)[1]
    final = Path(config['output_dir']) / 'final_model'
    calibration = json.loads((_directory(config, winner) / 'calibration.json').read_text())
    _bundle(config, winner, calibration['threshold'], calibration['novelty_threshold'], final)
    _json(Path(config['output_dir']) / 'selection.json', dict(experiment=winner,
          criterion='validation macro dataset attack recall at pooled benign FPR <= 1%; ties lower log loss then experiment order',
          test_used_for_selection=False, signature=_signature(config)))
    if config.get('protocol', 'main') == 'main':
        from .baseline import compare_logistic
        baseline = compare_logistic(config)
        reports.extend(baseline.values() if isinstance(baseline, dict) else baseline)
    pd.DataFrame(reports).to_csv(Path(config['output_dir']) / 'comparison.csv', index=False)
    _status(config, phase='completed', experiment=winner, final_model=str(final), exit_code=0)
    return final


def train_all(config):
    train_novelty(config)
    experiments = (EXPERIMENTS if config.get('protocol', 'main') == 'main'
                   and config.get('feature_profile', 'legacy') == 'legacy' else ('raw',))
    for experiment in experiments:
        train_experiment(config, experiment)
        evaluate_experiment(config, experiment)
    return finalize(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('novelty', 'train', 'evaluate', 'finalize', 'all'), default='all')
    parser.add_argument('--protocol', choices=('main', 'hikari_holdout', 'credentials_holdout'), default='main')
    parser.add_argument('--experiment', choices=EXPERIMENTS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--feature-profile', choices=('legacy', 'log_bytes'), default='legacy')
    parser.add_argument('--include-holdouts', action='store_true')
    args = parser.parse_args()
    if args.include_holdouts and (args.stage != 'all' or args.protocol != 'main'):
        parser.error('--include-holdouts requires --stage all --protocol main')
    if args.feature_profile == 'log_bytes' and (args.protocol != 'main' or args.include_holdouts):
        parser.error('The log_bytes repair uses main partitions without extra holdouts')
    if args.feature_profile == 'log_bytes' and args.experiment not in (None, 'raw'):
        parser.error('The log_bytes repair supports the raw experiment only')
    from .data import prepare
    output_name = 'repair_log_bytes' if args.feature_profile == 'log_bytes' else args.protocol
    config = prepare(args.output or Path(__file__).parent / 'output' / output_name,
                     args.protocol, feature_profile=args.feature_profile)
    try:
        if args.stage == 'all':
            train_all(config)
            if args.include_holdouts:
                for protocol in ('hikari_holdout', 'credentials_holdout'):
                    holdout = prepare(Path(config['output_dir']).parent / protocol, protocol)
                    train_all(holdout)
                _status(config, phase='completed', all_protocols_completed=True,
                        protocols=['main', 'hikari_holdout', 'credentials_holdout'], exit_code=0)
        elif args.stage == 'novelty':
            train_novelty(config)
        elif args.stage == 'finalize':
            finalize(config)
        else:
            for name in ([args.experiment] if args.experiment else
                         EXPERIMENTS if args.protocol == 'main'
                         and args.feature_profile == 'legacy' else ('raw',)):
                (train_experiment if args.stage == 'train' else evaluate_experiment)(config, name)
    except BaseException as error:
        _status(config, phase='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                error=f'{type(error).__name__}: {error}', exit_code=1)
        raise


if __name__ == '__main__':
    main()
