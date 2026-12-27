"""Streaming, resumable neural IDS experiments and real-data evaluation."""
import argparse
from collections import defaultdict
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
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
        return sha256_stream(stream)


def _settings(config):
    return {**DEFAULTS, **config.get('training_settings', {})}


def _signature(config):
    files = [Path(__file__), Path(__file__).with_name('inference.py'), Path(__file__).with_name('data.py')]
    architecture = config.get('classifier_architecture', 'mlp')
    if architecture not in ('mlp', 'residual_mlp', 'conv1d', 'transformer', 'gru', 'snn', 'gnn'):
        raise ValueError('Unknown classifier architecture')
    provenance = {'data': config['signature'], 'settings': _settings(config),
                  'code': {p.name: _hash(p) for p in files if p.exists()}}
    provenance['classifier_architecture'] = architecture
    provenance['policies'] = {key: config.get(key) for key in (
        'selection_policy', 'numeric_clip', 'classifier_weight_normalizer', 'alert_policy', 'measurement_policy')}
    if config.get('per_source_fpr') or config.get('evaluation_group', 'dataset') != 'dataset':
        provenance['selection_policy'] = dict(per_source_fpr=config.get('per_source_fpr', False),
                                              evaluation_group=config.get('evaluation_group', 'dataset'))
    return hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()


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
               dtype=[('label', 'u1'), ('score', '<f8'), ('error', '<f8'), ('dataset', '<u2'), ('family', '<i4')], shape=(rows,))
    groups, families, offset = {}, {}, 0
    for x, y, meta in iter_evaluation(config, split):
        x = prepare_values(x, config['model_features'], config.get('numeric_clip', 10.))
        with torch.inference_mode():
            if isinstance(classifier, nn.Module):
                classifier.eval()
                scores = classifier(torch.from_numpy(x)).flatten().numpy().astype(np.float64)
            else:
                from models.xgboost_final.tree_utils import score_tree
                scores = score_tree(classifier, x, config['model_features'], numeric_clip=config.get('numeric_clip',10.))
            if novelty is not None:
                novelty.eval()
                errors = (novelty(torch.from_numpy(x)) - torch.from_numpy(x)).square().mean(1).numpy()
            else:
                errors = np.zeros(len(x))
        if not np.isfinite(scores).all() or not np.isfinite(errors).all():
            raise ValueError('Nonfinite model scores')
        if not np.isin(y, [0, 1]).all():
            raise ValueError('Evaluation labels must be binary')
        if config.get('evaluation_group', 'dataset') == 'source':
            names = (capture_group_names(meta, config, split) if config.get('selection_policy') == 'shared_cutoff_v4'
                     else meta['source_dataset'].astype(str))
        else:
            names = (meta['dataset'].astype(str) if 'dataset' in meta else
                     meta['source_dataset'].map(source_group).astype(str))
        ids = np.array([groups.setdefault(name, len(groups)) for name in names], dtype=np.uint16)
        end = offset + len(y)
        if end > rows:
            raise ValueError('Evaluation row count exceeds footer')
        family_ids = np.array([families.setdefault(str(name), len(families)) if pd.notna(name) else -1
                               for name in meta.get('attack_family', pd.Series(None, index=meta.index))], dtype=np.int32)
        values[offset:end] = np.rec.fromarrays([y, scores, errors, ids, family_ids], dtype=values.dtype)
        offset = end
    if offset != rows:
        raise ValueError('Evaluation row count differs from footer')
    values.flush()
    if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4'):
        from .data import _fingerprint
        _json(destination.with_suffix('.manifest.json'), dict(
            input={**_fingerprint(config['evaluation_files'][split]), 'sha256': _hash(config['evaluation_files'][split])},
            score_sha256=_hash(destination), model_features=config['model_features'], rows=rows,
            signature=_signature(config), ordering='Parquet batch order', split=split))
    return values, groups


def _validation(config, classifier, directory):
    if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4'):
        evaluation = {**config, 'evaluation_files': {**config['evaluation_files'],
            'selection': config.get('selection_file') or config['evaluation_files']['selection']},
            'evaluation_group': 'source'}
        values, groups = _score(evaluation, classifier, None, 'selection', directory / 'selection_work.npy')
        if config.get('selection_policy') == 'shared_cutoff_v4':
            from .data import source_group
            datasets = np.array([source_group(name) for name, code in sorted(groups.items(), key=lambda item:item[1])])
            result = recovery_selection_statistics(values['label'], values['score'], values['dataset'],
                datasets[values['dataset']], values['family'], _settings(config)['max_fpr'])
        else:
            result = selection_statistics(values['label'], values['score'], values['dataset'], _settings(config)['max_fpr'])
        del values
        return result
    values, groups = _score(config, classifier, None, 'validation', directory / 'validation_work.npy')
    result = validation_statistics(values['label'], values['score'], values['dataset'],
                                   _settings(config)['max_fpr'], config.get('per_source_fpr', False))
    recalls = [float(np.mean(values['score'][mask] >= result['threshold']))
               for family in np.unique(values['family'][values['label'] == 1]) if family >= 0
               for mask in [(values['family'] == family) & (values['label'] == 1)]]
    result['macro_family_recall'] = float(np.mean(recalls)) if recalls else 0.
    del values
    return result


def capture_group_names(meta, config=None, split=None):
    """Physical grouping where supported; never count export shards as ToN captures."""
    sources = meta['source_dataset'].astype(str).str.replace('\\', '/', regex=False)
    names = sources.copy()
    ton = sources.str.lower().str.startswith('processed_network_dataset/')
    if ton.any():
        if 'timestamp' in meta:
            days = pd.to_datetime(meta.loc[ton, 'timestamp'], utc=True, errors='coerce').dt.strftime('%Y-%m-%d')
        else:
            mapping = (config or {}).get('split_provenance', {}).get('ton_day_map', {})
            days_in_split = [day for day, role in mapping.items() if role == split]
            if len(days_in_split) != 1:
                raise ValueError('ToN capture grouping requires timestamp metadata or a single explicit split day')
            days = pd.Series(days_in_split[0], index=sources.loc[ton].index)
        if days.isna().any():
            raise ValueError('ToN capture grouping requires valid timestamp metadata')
        names.loc[ton] = 'processed_network_dataset/day:' + days
    cic = sources.str.lower().str.startswith('cic-2018/')
    if cic.any():
        dates = sources.loc[cic].str.extract(r'(\d{2}-\d{2}-2018)', expand=False)
        valid = dates.notna()
        names.loc[dates[valid].index] = 'cic-2018/capture:' + dates[valid]
    return names


def recovery_selection_statistics(labels, scores, capture_ids, dataset_ids, family_ids=None, max_fpr=.01):
    """Selection-only shared-cutoff recall; final operational calibration stays independent."""
    y, z, captures, datasets = map(np.asarray, (labels, scores, capture_ids, dataset_ids))
    if y.ndim != 1 or not len(y) or any(a.shape != y.shape for a in (z,captures,datasets)):
        raise ValueError('Selection requires matching nonempty vectors')
    threshold = select_threshold(z, y, max_fpr)
    for capture in np.unique(captures[y == 0]):
        mask = captures == capture
        threshold = max(threshold, select_threshold(z[mask], y[mask], max_fpr))
    result = dataset_statistics(y, z, datasets, threshold)
    capture_fpr = {str(c):float(np.mean(z[(captures==c)&(y==0)] >= threshold))
                   for c in np.unique(captures[y==0])}
    from sklearn.metrics import roc_auc_score
    partials = [float(roc_auc_score(y[datasets==d], z[datasets==d], max_fpr=max_fpr))
                for d in np.unique(datasets) if len(np.unique(y[datasets==d])) == 2]
    result.update(selection_policy='shared_cutoff_v4',selection_score=result['macro_recall'],
        threshold=float(threshold), threshold_role='selection_diagnostic_only',
        selection_log_loss=float(np.mean(np.logaddexp(0.,z)-y*z)),
        validation_fpr=float(np.mean(z[y==0]>=threshold)),
        worst_capture_fpr=max(capture_fpr.values()),capture_fpr=capture_fpr,
        macro_partial_auc=float(np.mean(partials)) if partials else None,
        selection_fpr_budget=max_fpr)
    if family_ids is not None:
        families=np.asarray(family_ids)
        if families.shape != y.shape: raise ValueError('Family vector shape mismatch')
        result['macro_family_recall']=float(np.mean([np.mean(z[(families==f)&(y==1)]>=threshold)
            for f in np.unique(families[y==1])]))
    return result


def selection_statistics(labels, scores, source_ids, max_fpr=.01):
    """Threshold-free checkpoint criterion; operational calibration is separate."""
    from sklearn.metrics import roc_auc_score
    labels, scores, sources = np.asarray(labels), np.asarray(scores, dtype=float), np.asarray(source_ids)
    if labels.ndim != 1 or labels.shape != scores.shape or labels.shape != sources.shape or not len(labels):
        raise ValueError('Selection requires matching nonempty vectors')
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all() or not 0 < max_fpr < 1:
        raise ValueError('Invalid selection values or FPR budget')
    values, omitted = [], []
    for source in np.unique(sources):
        mask = sources == source
        if len(np.unique(labels[mask])) < 2:
            omitted.append(str(source)); continue
        values.append(float(roc_auc_score(labels[mask], scores[mask], max_fpr=max_fpr)))
    if not values:
        raise ValueError('Selection needs at least one source with benign and attack rows')
    score = float(np.mean(values))
    return dict(selection_policy='low_fpr_v3', selection_score=score, macro_partial_auc=score,
                selection_log_loss=float(np.mean(np.logaddexp(0., scores) - labels * scores)),
                eligible_sources=len(values), omitted_sources=omitted, selection_fpr_budget=max_fpr)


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


def validation_statistics(labels, scores, datasets, max_fpr=.01, per_source_fpr=False):
    """Shared model-selection rule; never receives test or unseen-test data."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    threshold = select_threshold(scores, labels, max_fpr)
    if per_source_fpr:
        datasets = np.asarray(datasets)
        if datasets.shape != labels.shape:
            raise ValueError('Source budgets require matching group vectors')
        for code in np.unique(datasets[labels == 0]):
            selected = datasets == code
            threshold = max(threshold, select_threshold(scores[selected], labels[selected], max_fpr))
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
        split = 'selection' if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4') else 'validation'
        evaluation = config
        if split == 'selection':
            evaluation = {**config, 'evaluation_files': {**config['evaluation_files'],
                'selection': config.get('selection_file') or config['evaluation_files']['selection']}}
        for x, y, _ in iter_evaluation(evaluation, split):
            x = prepare_values(x[np.asarray(y) == 0], config['model_features'], config.get('numeric_clip', 10.))
            if not len(x):
                continue
            tensor = torch.from_numpy(x)
            total += float((model(tensor) - tensor).square().mean(1).double().sum())
            rows += len(x)
    if not rows:
        raise ValueError('Novelty validation requires benign rows')
    return total / rows


def _train(config, experiment, novelty=False, stop_at_epoch=None):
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
    model = (build_autoencoder(len(config['model_features'])) if novelty else
             build_classifier(len(config['model_features']), config.get('classifier_architecture', 'mlp')))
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
    epoch_limit = min(max_epochs, stop_at_epoch) if stop_at_epoch is not None else max_epochs
    epochs = (() if state['stale'] >= settings['patience'] else range(state['epoch'], epoch_limit + 1))
    for epoch in epochs:
        model.train()
        telemetry = state.setdefault('epoch_telemetry', dict(weight_sum=0., weight_square_sum=0.,
            max_weight=0., gradient_norm_sum=0., gradient_norm_max=0., steps=0, clipped_steps=0))
        for index, x, y, weights in iter_buffers(config, experiment, epoch,
                 start_buffer=state['next_buffer'], benign_only=novelty):
            x = prepare_values(x, config['model_features'], config.get('numeric_clip', 10.))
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
                norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
                telemetry['gradient_norm_sum'] += norm
                telemetry['gradient_norm_max'] = max(telemetry['gradient_norm_max'], norm)
                telemetry['steps'] += 1
                telemetry['clipped_steps'] += int(norm > 1.)
                optimizer.step()
            telemetry['weight_sum'] += float(weights.astype(float).sum())
            telemetry['weight_square_sum'] += float(np.square(weights.astype(float)).sum())
            telemetry['max_weight'] = max(telemetry['max_weight'], float(weights.max()))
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
            metric = 'selection_score' if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4') else settings.get('selection_metric', 'macro_recall')
            if metric not in ('macro_f1', 'macro_recall', 'selection_score'):
                raise ValueError('Unknown classifier selection metric')
            score, loss_value = validation[metric], validation['selection_log_loss' if metric == 'selection_score' else 'validation_log_loss']
        secondary = (validation['macro_recall'] if metric == 'macro_f1' else validation.get('macro_family_recall', -loss_value)) if not novelty else -loss_value
        if not novelty and config.get('selection_policy') == 'shared_cutoff_v4':
            secondary = validation['macro_f1']
        previous_secondary = state.get('best_secondary', -float('inf'))
        if (score, secondary, -loss_value) > (state['best_score'], previous_secondary, -state['best_loss']):
            state.update(best_score=score, best_loss=loss_value, best_epoch=epoch,
                         best_secondary=secondary, best_validation=validation)
            _save(destination / 'best.pt', model.state_dict())
        if score > state['significant_score'] + min_delta:
            state.update(significant_score=score, stale=0)
        else:
            state['stale'] += 1
        state['history'].append(dict(epoch=epoch, training_rows=state['epoch_rows'], **validation,
            mean_weight=telemetry['weight_sum']/state['epoch_rows'], max_weight=telemetry['max_weight'],
            effective_sample_size=telemetry['weight_sum']**2/telemetry['weight_square_sum'],
            mean_gradient_norm=telemetry['gradient_norm_sum']/telemetry['steps'],
            max_gradient_norm=telemetry['gradient_norm_max'],
            gradient_clip_fraction=telemetry['clipped_steps']/telemetry['steps']))
        pd.DataFrame(state['history']).to_csv(destination / 'history.csv', index=False)
        print(f'{"novelty" if novelty else experiment} epoch {epoch} validated: {validation}; '
              f'best epoch {state["best_epoch"]}', flush=True)
        state.update(epoch=epoch + 1, next_buffer=0, epoch_rows=0)
        state.pop('epoch_telemetry', None)
        checkpoint()
        if state['stale'] >= settings['patience']:
            break
    if stop_at_epoch is not None and state['epoch'] <= max_epochs and state['stale'] < settings['patience']:
        _status(config, phase='pilot_completed', experiment=experiment, epoch=state['epoch']-1)
        return destination / 'best.pt'
    completed = {k: v for k, v in state.items() if k != 'history'}
    completed.update(signature=signature, best_sha256=_hash(destination / 'best.pt'))
    _json(done, completed)
    return destination / 'best.pt'


def train_novelty(config):
    return _train(config, 'raw', novelty=True)


def train_pilot(config, experiment='raw', max_epochs=5):
    """Pause classifier fitting after a bounded pilot without marking full training complete."""
    if isinstance(max_epochs,bool) or not isinstance(max_epochs,int) or max_epochs < 1:
        raise ValueError('Pilot epochs must be positive integers')
    if experiment not in EXPERIMENTS: raise ValueError('Unknown experiment')
    return _train(config, experiment, stop_at_epoch=max_epochs)


def train_experiment(config, experiment='raw'):
    if experiment not in EXPERIMENTS:
        raise ValueError(f'Unknown experiment: {experiment}')
    if config.get('feature_profile', 'legacy') == 'log_bytes' and experiment != 'raw':
        raise ValueError('The log_bytes repair supports the raw experiment only')
    return _train(config, experiment)


def _models(config, experiment):
    classifier = build_classifier(len(config['model_features']), config.get('classifier_architecture', 'mlp'))
    novelty = build_autoencoder(len(config['model_features']))
    classifier.load_state_dict(torch.load(_directory(config, experiment) / 'best.pt', weights_only=True))
    novelty.load_state_dict(torch.load(_directory(config, 'novelty') / 'best.pt', weights_only=True))
    classifier.eval(); novelty.eval()
    return classifier, novelty


def _extra_metrics(y, z, error, threshold, novelty_threshold):
    from models.base_logistic.evaluation import metrics
    y, attack, unknown = np.asarray(y), z >= threshold, error >= novelty_threshold
    benign, malicious = y == 0, y == 1
    result = metrics(y, z, threshold)
    ratio = lambda mask, within: float(np.mean(mask[within])) if within.any() else None
    result.update(benign_unknown_rate=ratio(unknown, benign),
                  operational_false_positive_rate=ratio(attack, benign),
                  operational_alert_false_positive_rate=ratio(attack, benign),
                  classifier_false_positive_rate=ratio(attack, benign),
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
        if {'hikari_training_known_ambiguous','hikari_partition_ambiguous'}.issubset(meta):
            hikari=meta.source_dataset.astype('string').str.contains(r'hikari[-_ ]?202[12]',case=False,regex=True,na=False)
            known=meta.hikari_training_known_ambiguous.fillna(False).astype(bool)
            partition=meta.hikari_partition_ambiguous.fillna(False).astype(bool)
            subsets=pd.Series(None,index=meta.index,dtype='object')
            subsets.loc[hikari & known]='training_known_conflict'
            subsets.loc[hikari & ~known & partition]='evaluation_only_conflict'
            subsets.loc[hikari & ~known & ~partition]='not_flagged_observed_conflict'
            columns['hikari_ambiguity']=subsets
            columns['hikari_overall']=pd.Series(np.where(hikari,'all_hikari',None),index=meta.index)
        codes = 2 * np.asarray(y) + attack.astype(np.uint8)
        for grouping, series in columns.items():
            if grouping in ('hikari_ambiguity','hikari_overall'):
                positions=np.flatnonzero(series.notna().to_numpy())
                series=series.dropna()
            else:
                positions=np.arange(len(meta))
            for value, pos in pd.Series(series.to_numpy()).fillna('<missing>').groupby(
                    pd.Series(series.to_numpy()).fillna('<missing>'), sort=False).indices.items():
                pos=positions[pos]
                y_sub, a_sub, u_sub = np.asarray(y)[pos], attack[pos], unknown[pos]
                counts = np.bincount(codes[pos], minlength=4)
                totals[(grouping, str(value))] += np.r_[counts,
                    ((y_sub == 0) & u_sub).sum(), ((y_sub == 1) & u_sub).sum(),
                    ((y_sub == 0) & (a_sub | u_sub)).sum(), u_sub.sum(), len(pos)]
        offset = end
    from models.base_logistic.evaluation import _count_metrics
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
    if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4'):
        _frozen_calibration(config,experiment)
        artifacts.update({'calibration.json':_directory(config,experiment)/'calibration.json',
                          'calibration.freeze.json':_directory(config,experiment)/'calibration.freeze.json'})
    for name, source in artifacts.items():
        if source.resolve() != (destination / name).resolve():
            shutil.copy2(source, destination / name)
    _json(destination / 'contract.json', dict(model_features=config['model_features'], threshold=threshold,
          novelty_threshold=novelty_threshold, score_type='uncalibrated_logit',
          novelty_score_type='mean_squared_reconstruction_error',
          contract_version=config.get('contract_version', 1),
          numeric_clip=(config.get('numeric_clip',10.) if config.get('contract_version',1)>=3 else [-10,10]),
          alert_policy=config.get('alert_policy','classifier_only'),
          measurement_policy=config.get('measurement_policy','explicit_profile_v1'),
          selection_policy=config.get('selection_policy','legacy'),
          classifier_architecture=config.get('classifier_architecture', 'mlp'),
          architecture=dict(classifier=([128, 64, 32] if config.get('classifier_architecture', 'mlp') == 'mlp'
                                       else dict(width=128, residual_blocks=2, linear_layers_per_block=2) if config.get('classifier_architecture') == 'residual_mlp'
                                       else dict(type=config.get('classifier_architecture'))),
                            novelty=[64, 16, 64]),
          experiment=experiment, protocol=config.get('protocol', 'main'),
          feature_profile=config.get('feature_profile', 'legacy'), signature=_signature(config),
          label_policy_version=config.get('label_policy_version', 'legacy'),
          label_policy=config.get('label_policy', {}),
          context_requirements=config.get('context_requirements', {}),
          feature_set=config.get('feature_set', 'full'),
          family_policy=config.get('family_policy','sqrt'),support_floor=config.get('support_floor',100),
          augmentation_cap=config.get('augmentation_cap',5000),
          split_provenance=config.get('split_provenance', {}),
          per_source_fpr=config.get('per_source_fpr', False),
          evaluation_group=config.get('evaluation_group', 'dataset'),
          seed=_settings(config)['seed'], test_used_for_selection=False,
          artifact_sha256={name: _hash(destination / name) for name in artifacts},
          interpretation='Flow-record inference; suspicious flags alone do not justify blocking.'))


def calibrate_frozen(config, experiment='raw', *, models=None, model_paths=None):
    """Fit scalar operating cutoffs once, after checkpoint selection is complete."""
    if config.get('selection_policy') not in ('low_fpr_v3', 'shared_cutoff_v4'):
        raise ValueError('Frozen calibration requires low_fpr_v3 policy')
    path = Path(config['calibration_file']).resolve()
    forbidden = [*config['training_files'].values(), config.get('selection_file') or config['evaluation_files']['selection']]
    if path in {Path(value).resolve() for value in forbidden}:
        raise ValueError('Calibration must be separate from training and selection')
    signature = _signature(config)
    if model_paths is None:
        model_paths = {'classifier': _directory(config, experiment)/'best.pt',
                       'novelty': _directory(config, 'novelty')/'best.pt'}
        for name in (experiment, 'novelty'):
            done = json.loads((_directory(config,name)/'completed.json').read_text())
            if done['signature'] != signature or done['best_sha256'] != _hash(_directory(config,name)/'best.pt'):
                raise ValueError('Calibration requires completed matching frozen models')
    hashes = {name:_hash(value) for name,value in model_paths.items()}
    from .data import _fingerprint
    provenance = dict(signature=signature, calibration_input={**_fingerprint(path),'sha256':_hash(path)},
                      model_sha256=hashes, budgets=[.01,.001], policy=config['selection_policy'])
    destination = _directory(config,experiment)
    calibration_path = destination/'calibration.json'
    if calibration_path.exists():
        saved = json.loads(calibration_path.read_text())
        freeze_path=destination/'calibration.freeze.json'
        if (saved.get('provenance') != provenance or not freeze_path.exists()
                or json.loads(freeze_path.read_text()).get('calibration_sha256')!=_hash(calibration_path)):
            raise ValueError('Frozen calibration provenance changed')
        return saved
    classifier, novelty = models if models is not None else _models(config,experiment)
    evaluation = {**config,'evaluation_group':'source','evaluation_files':{**config['evaluation_files'],'calibration':str(path)}}
    values, groups = _score(evaluation,classifier,novelty,'calibration',destination/'calibration_scores.npy')
    def cutoff(scores,budget):
        result=select_threshold(scores,values['label'],budget)
        for code in np.unique(values['dataset'][values['label']==0]):
            mask=values['dataset']==code
            result=max(result,select_threshold(scores[mask],values['label'][mask],budget))
        return result
    thresholds={str(budget):cutoff(values['score'],budget) for budget in (.01,.001)}
    novelty_threshold=cutoff(values['error'],.01)
    saved=dict(signature=signature,threshold=thresholds['0.01'],thresholds=thresholds,
               novelty_threshold=novelty_threshold,provenance=provenance,
               calibration_groups=groups,calibration_rows=len(values),test_used_for_selection=False,
               interpretation='Empirical calibration FPR constraints; no guarantee on unseen captures')
    del values
    if {name:_hash(value) for name,value in model_paths.items()} != hashes or _hash(path)!=provenance['calibration_input']['sha256']:
        raise ValueError('Frozen inputs changed during calibration')
    _json(calibration_path,saved)
    _json(destination/'calibration.freeze.json',dict(signature=signature,calibration_sha256=_hash(calibration_path)))
    return saved


def _frozen_calibration(config,experiment):
    """Read and verify calibration without fitting, including after restart."""
    destination=_directory(config,experiment)
    path=destination/'calibration.json'
    if not path.exists(): raise ValueError('Run explicit frozen calibration before evaluation')
    saved=json.loads(path.read_text())
    freeze_path=destination/'calibration.freeze.json'
    if not freeze_path.exists() or json.loads(freeze_path.read_text()).get('calibration_sha256')!=_hash(path):
        raise ValueError('Frozen calibration artifact changed')
    if saved.get('signature') != _signature(config): raise ValueError('Calibration signature mismatch')
    provenance=saved.get('provenance',{})
    hashes={'classifier':_hash(destination/'best.pt'),'novelty':_hash(_directory(config,'novelty')/'best.pt')}
    if provenance.get('model_sha256') != hashes or provenance.get('calibration_input',{}).get('sha256') != _hash(config['calibration_file']):
        raise ValueError('Frozen calibration input/model changed')
    if not np.isfinite([saved['threshold'],saved['novelty_threshold']]).all(): raise ValueError('Nonfinite calibration')
    return saved


def verify_score_manifest(path, input_path, signature):
    path=Path(path)
    record=json.loads(path.with_suffix('.manifest.json').read_text())
    if (record.get('signature')!=signature or record.get('score_sha256')!=_hash(path)
            or record.get('input',{}).get('sha256')!=_hash(input_path)):
        raise ValueError('Saved score/input identity changed')
    return record


def evaluate_experiment(config, experiment='raw'):
    from .inference import load_detector
    if config.get('development_source_test_file'):
        config={**config,'evaluation_files':{**config['evaluation_files'],
            'development_source_test':config['development_source_test_file']}}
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
    v3 = config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4')
    threshold = _frozen_calibration(config,experiment)['threshold'] if v3 else training['best_validation']['threshold']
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
    splits=('selection','calibration','test','unseen_test') if v3 else ('validation','test','unseen_test')
    if config.get('development_source_test_file'): splits=(*splits,'development_source_test')
    for split in splits:
        report = destination / f'{split}_metrics.json'
        if report.exists():
            result = json.loads(report.read_text())
            if result['signature'] != signature:
                raise ValueError('Evaluation fingerprint mismatch')
            if v3:
                verify_score_manifest(destination/f'{split}_scores.npy',config['evaluation_files'][split],signature)
        else:
            _status(config, phase='evaluation', experiment=experiment, split=split)
            values, _ = _score(config, classifier, novelty, split, destination / f'{split}_scores.npy')
            result = _extra_metrics(values['label'], values['score'], values['error'], threshold, novelty_threshold)
            result.update(signature=signature, experiment=experiment, split=split,
                          threshold=threshold, novelty_threshold=novelty_threshold)
            if v3:
                result.update(selection_policy=config['selection_policy'],calibration_sha256=_hash(calibration),
                    model_sha256=_hash(destination/'best.pt'))
            _breakdown(config, split, values, threshold, novelty_threshold).to_csv(
                destination / f'{split}_breakdown.csv', index=False)
            del values
            _json(report, result)
        results[split] = result
    _bundle(config, experiment, threshold, novelty_threshold, destination / 'bundle')
    load_detector(destination / 'bundle')
    return results


def evaluate_external(config, experiment='raw'):
    """Score the controlled PDMFC pilot only after final selection is frozen."""
    from .data import _fingerprint
    external_name = config.get('external_test_file')
    if not external_name:
        raise ValueError('External evaluation requires a prepared PDMFC file')
    external = Path(external_name).resolve()
    if external in {Path(path).resolve() for path in config['training_files'].values()}:
        raise ValueError('External PDMFC input overlaps training data')
    output, destination = Path(config['output_dir']), _directory(config, experiment)
    signature = _signature(config)
    selection_path = output / 'selection.json'
    if not selection_path.exists():
        raise ValueError('External evaluation requires frozen final selection')
    selection = json.loads(selection_path.read_text())
    if (selection.get('signature') != signature or selection.get('experiment') != experiment
            or selection.get('test_used_for_selection') is not False):
        raise ValueError('Final selection fingerprint mismatch before external evaluation')
    models = {}
    for name in (experiment, 'novelty'):
        directory = _directory(config, name)
        if not (directory / 'completed.json').exists() or not (directory / 'best.pt').exists():
            raise ValueError('External evaluation requires completed frozen classifier and novelty models')
        done = json.loads((directory / 'completed.json').read_text())
        digest = _hash(directory / 'best.pt')
        if done.get('signature') != signature or done.get('best_sha256') != digest:
            raise ValueError('Training fingerprint mismatch before external evaluation')
        models[name] = digest
    calibration_path = destination / 'calibration.json'
    if not calibration_path.exists():
        raise ValueError('External evaluation requires frozen validation calibration')
    calibration = json.loads(calibration_path.read_text())
    if calibration.get('signature') != signature:
        raise ValueError('Calibration fingerprint mismatch before external evaluation')
    threshold, novelty_threshold = float(calibration['threshold']), float(calibration['novelty_threshold'])
    completed = json.loads((destination / 'completed.json').read_text())
    if (not np.isfinite([threshold, novelty_threshold]).all()
            or (config.get('selection_policy') not in ('low_fpr_v3', 'shared_cutoff_v4') and threshold != completed['best_validation']['threshold'])):
        raise ValueError('Frozen validation threshold mismatch before external evaluation')
    if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4'): _frozen_calibration(config,experiment)
    inputs = {**_fingerprint(external), 'sha256': _hash(external)}
    provenance = dict(signature=signature, input=inputs, model_sha256=models,
                      calibration_sha256=_hash(calibration_path), selection_sha256=_hash(selection_path),
                      threshold=threshold, novelty_threshold=novelty_threshold)
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    report = destination / 'external_test_metrics.json'
    if report.exists():
        result = json.loads(report.read_text())
        if result.get('external_fingerprint') != fingerprint:
            raise ValueError('External evaluation fingerprint changed; use another output directory')
        if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4'):
            verify_score_manifest(destination/'external_test_scores.npy',external,signature)
        return result
    rows = 0
    with pq.ParquetFile(external) as file:
        for batch in file.iter_batches(batch_size=32768, columns=['source_dataset', 'label'], use_threads=False):
            sources = batch.column('source_dataset').to_pylist()
            if any(not isinstance(source, str) or not source.replace('\\', '/').lower().startswith('pdmfc/')
                   for source in sources):
                raise ValueError('External evaluation requires only PDMFC sources')
            if not np.isin(batch.column('label').to_numpy(), [0, 1]).all():
                raise ValueError('External PDMFC labels must be binary')
            rows += batch.num_rows
    if not rows:
        raise ValueError('External PDMFC input is empty')
    classifier, novelty = _models(config, experiment)
    if any(_hash(_directory(config, name) / 'best.pt') != digest for name, digest in models.items()):
        raise ValueError('Frozen model fingerprint changed while loading')
    evaluation = {**config, 'evaluation_files': {**config.get('evaluation_files', {}), 'external_test': str(external)}}
    values, _ = _score(evaluation, classifier, novelty, 'external_test', destination / 'external_test_scores.npy')
    try:
        result = _extra_metrics(values['label'], values['score'], values['error'], threshold, novelty_threshold)
        _breakdown(evaluation, 'external_test', values, threshold, novelty_threshold).to_csv(
            destination / 'external_test_breakdown.csv', index=False)
    finally:
        del values
    if _fingerprint(external) != {key: value for key, value in inputs.items() if key != 'sha256'}:
        raise ValueError('External input fingerprint changed during evaluation')
    result.update(signature=signature, experiment=experiment, split='external_test', threshold=threshold,
                  novelty_threshold=novelty_threshold, external_fingerprint=fingerprint,
                  provenance=provenance, test_used_for_selection=False,
                  interpretation='Controlled PDMFC external pilot; no model selection or threshold calibration.')
    _json(report, result)
    return result


def finalize(config):
    v3=config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4')
    experiments = ((config.get('experiment','raw'),) if v3 else EXPERIMENTS if config.get('protocol', 'main') == 'main'
                   and config.get('feature_profile', 'legacy') == 'legacy' else ('raw',))
    candidates, reports = [], []
    for order, name in enumerate(experiments):
        destination = _directory(config, name)
        done = json.loads((destination / 'completed.json').read_text())
        if done['signature'] != _signature(config):
            raise ValueError('Selection fingerprint mismatch')
        v = done['best_validation']
        key=(v['selection_score'],v.get('macro_f1',0.),-v['selection_log_loss'],-order) if v3 else (v['macro_recall'],v.get('macro_family_recall',0.),-v['validation_log_loss'],-order)
        candidates.append((key,name))
        reports.extend(evaluate_experiment(config, name).values())
    winner = max(candidates)[1]
    final = Path(config['output_dir']) / 'final_model'
    calibration = json.loads((_directory(config, winner) / 'calibration.json').read_text())
    _bundle(config, winner, calibration['threshold'], calibration['novelty_threshold'], final)
    _json(Path(config['output_dir']) / 'selection.json', dict(experiment=winner,
          criterion=('dataset macro recall at shared selection cutoff constrained by pooled/capture FPR; ties macro F1 then log loss' if config.get('selection_policy')=='shared_cutoff_v4' else 'macro source partial AUROC over 0-1% FPR; ties lower selection log loss' if v3 else 'validation macro dataset attack recall at pooled benign FPR <= 1%; ties lower log loss then experiment order'),
          test_used_for_selection=False, signature=_signature(config)))
    if config.get('protocol', 'main') == 'main' and not v3:
        try:
            from models.neural.pipeline.experiments.baseline import compare_logistic
            baseline = compare_logistic(config)
            reports.extend(baseline.values() if isinstance(baseline, dict) else baseline)
        except Exception:
            pass
    pd.DataFrame(reports).to_csv(Path(config['output_dir']) / 'comparison.csv', index=False)
    _status(config, phase='completed', experiment=winner, final_model=str(final), exit_code=0)
    return final


def train_all(config):
    train_novelty(config)
    v3=config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4')
    experiments = ((config.get('experiment','raw'),) if v3 else EXPERIMENTS if config.get('protocol', 'main') == 'main'
                   and config.get('feature_profile', 'legacy') == 'legacy' else ('raw',))
    for experiment in experiments:
        train_experiment(config, experiment)
        if v3: calibrate_frozen(config,experiment)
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
