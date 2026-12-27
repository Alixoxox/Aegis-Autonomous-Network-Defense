"""Full-row CPU XGBoost comparator with external-memory caches and round recovery."""

import gc
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import psutil
import pyarrow.parquet as pq
import xgboost as xgb

from models.neural.pipeline.core import data
from models.neural.pipeline.core.training import _json


DEFAULTS = dict(max_rounds=300, patience=20, min_delta=.0001, threads=4,
                start_available_gib=3.5, start_disk_gib=20.,
                min_available_gib=1.5, min_disk_gib=5.)
PARAMS = dict(objective='binary:logistic', booster='gbtree', tree_method='hist',
              device='cpu', grow_policy='depthwise', max_depth=6, max_bin=128,
              eta=.05, min_child_weight=1, reg_lambda=1., reg_alpha=0., gamma=0.,
              subsample=1., colsample_bytree=1., base_score=.5,
              seed=42, disable_default_eval_metric=True)


def resolved_parameters(config, settings):
    profile=config.get('tree_profile', 'regularized' if config.get('contract_version',1)>=3 else 'legacy')
    if profile not in ('legacy','regularized'): raise ValueError('Unknown tree profile')
    params={**PARAMS,'nthread':settings['threads'],
            'seed':config.get('training_settings',{}).get('seed',config.get('seed',42))}
    if profile=='regularized': params.update(subsample=.8,colsample_bytree=.8,min_child_weight=5)
    params.update(config.get('tree_params', {}))
    return params


def _selection_config(config):
    if config.get('selection_policy') in ('low_fpr_v3', 'shared_cutoff_v4'):
        path=config.get('selection_file') or config['evaluation_files'].get('selection')
        if not path: raise ValueError('Tree selection requires independent selection data')
        return {**config,'evaluation_files':{**config['evaluation_files'],'validation':path}}
    return config


def _hash(path):
    with Path(path).open('rb') as stream:
        return sha256_stream(stream)


def summarize_validation(scores, labels, dataset_ids):
    """Unweighted source-macro selection, with a pooled benign 1% FPR ceiling."""
    from models.neural.pipeline.core.training import validation_statistics
    return validation_statistics(np.asarray(labels), np.asarray(scores, dtype=np.float64), dataset_ids)


def load_tree(path):
    return xgb.Booster(model_file=Path(path))


def score_tree(booster, x, names, numeric_clip=10., *, allow_nan=False):
    """Return float64 margins, preserving strict nextafter cutoff comparisons."""
    from models.xgboost_final.inference import prepare_values
    if booster.feature_names is not None and list(booster.feature_names) != list(names):
        raise ValueError('Tree feature order differs from the input contract')
    values = prepare_values(x, names, numeric_clip, allow_nan=allow_nan)
    if len(values) == 0:
        return np.empty(0, dtype=np.float64)
    scores = np.asarray(booster.inplace_predict(values, predict_type='margin'), dtype=np.float64)
    if scores.shape != (len(values),) or not np.isfinite(scores).all():
        raise ValueError('Tree returned invalid decision margins')
    return scores


class _Resources:
    def __init__(self, output, settings):
        self.output, self.settings = Path(output), settings
        self.peak_rss, self.minimum_available = 0, psutil.virtual_memory().available
        self.started = time.monotonic()

    def check(self, start=False):
        available = psutil.virtual_memory().available
        disk = shutil.disk_usage(self.output).free
        memory = psutil.Process().memory_info()
        self.peak_rss = max(self.peak_rss, getattr(memory, 'peak_wset', memory.rss))
        self.minimum_available = min(self.minimum_available, available)
        mem_limit = self.settings['start_available_gib' if start else 'min_available_gib'] * 2**30
        disk_limit = self.settings['start_disk_gib' if start else 'min_disk_gib'] * 2**30
        if available < mem_limit or disk < disk_limit:
            raise MemoryError('Tree resource gate failed; full rows are required and will not be downsampled')

    def report(self):
        return dict(peak_rss_bytes=self.peak_rss, minimum_available_bytes=self.minimum_available,
                    elapsed_seconds=time.monotonic() - self.started)


class _Iterator(xgb.DataIter):
    """Every reset starts the same full-row, aligned feature/label/weight stream."""
    def __init__(self, factory, names, expected_rows, cache_prefix, resources, numeric_clip=10.):
        self.factory, self.names, self.expected_rows = factory, names, expected_rows
        self.resources, self.stream, self.rows, self.batch = resources, None, 0, None
        self.numeric_clip = numeric_clip
        super().__init__(cache_prefix=str(cache_prefix), release_data=True)

    def reset(self):
        if self.stream is not None:
            self.stream.close()
        self.stream, self.rows, self.batch = iter(self.factory()), 0, None

    def next(self, input_data):
        self.resources.check()
        try:
            x, labels, weights = next(self.stream)
        except StopIteration:
            if self.rows != self.expected_rows:
                raise ValueError(f'Tree iterator read {self.rows:,} rows; expected {self.expected_rows:,}')
            return False
        from models.xgboost_final.inference import prepare_values
        x = prepare_values(x, self.names, self.numeric_clip)
        labels = np.asarray(labels, dtype=np.float32)
        if labels.shape != (len(x),) or not np.isin(labels, [0, 1]).all():
            raise ValueError('Tree labels must be aligned binary values')
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float32)
            if weights.shape != labels.shape or not np.isfinite(weights).all() or not (weights > 0).all():
                raise ValueError('Tree sample weights must be positive and aligned')
        self.rows += len(labels)
        if self.rows > self.expected_rows:
            raise ValueError('Tree iterator exceeds the declared full row count')
        self.batch = x, labels, weights
        input_data(data=x, label=labels, weight=weights, feature_names=self.names)
        return True


def _training_batches(config):
    experiment=config.get('experiment','raw') if config.get('selection_policy')=='low_fpr_v3' else 'raw'
    for _, x, labels, weights in data.iter_buffers(config, experiment, epoch=0):
        yield x, labels, weights


def _validation_batches(config):
    for x, labels, _ in data.iter_evaluation(config, 'validation'):
        yield x, labels, None


def _validation_metadata(config):
    if config.get('selection_policy') == 'shared_cutoff_v4':
        from models.neural.pipeline.core.training import capture_group_names
        labels, captures, datasets = [], [], []
        capture_codes, dataset_codes = {}, {}
        for _, y, metadata in data.iter_evaluation(config, 'validation'):
            labels.append(y)
            names = capture_group_names(metadata, config, 'selection')
            captures.append(np.array([capture_codes.setdefault(name, len(capture_codes)) for name in names], dtype=np.uint32))
            datasets.append(np.array([dataset_codes.setdefault(name, len(dataset_codes))
                                      for name in metadata.source_dataset.map(data.source_group)], dtype=np.uint16))
        if not labels:
            raise ValueError('Empty tree validation partition')
        return np.concatenate(labels), np.concatenate(captures), np.concatenate(datasets)
    labels, groups = [], []
    for _, y, metadata in data.iter_evaluation(config, 'validation'):
        labels.append(y)
        column='source_dataset' if config.get('selection_policy')=='low_fpr_v3' else 'dataset'
        groups.append(metadata[column].astype('category').to_numpy())
    if not labels:
        raise ValueError('Empty tree validation partition')
    # Compact dataset IDs avoid retaining an object string for every row.
    names = sorted(set(value for group in groups for value in np.unique(group)))
    codes = {name: i for i, name in enumerate(names)}
    return np.concatenate(labels), np.concatenate([
        np.fromiter((codes[value] for value in group), dtype=np.uint16, count=len(group)) for group in groups])


def _signature(config, settings, params):
    experiment=config.get('experiment','raw') if config.get('selection_policy')=='low_fpr_v3' else 'raw'
    keys=data.EXPERIMENTS[experiment]
    paths = [*[Path(config['training_files'][key]) for key in keys], Path(config['evaluation_files']['validation']),
             Path(config['preprocessor_path']), Path(config['preprocessor_manifest_path'])]
    from models.neural.pipeline.core import training, inference
    helpers = [Path(__file__), Path(data.__file__), Path(training.__file__),
               Path(inference.__file__)]
    record = dict(config=config['signature'], experiment=experiment, version=xgb.__version__, settings=settings, params=params,
                  objective_normalizer=config.get('classifier_weight_normalizer',1.), numeric_clip=config.get('numeric_clip',10.),
                  inputs=[data._fingerprint(path) for path in paths],
                  code={path.name: _hash(path) for path in helpers})
    if config.get('selection_policy') == 'shared_cutoff_v4':
        # Global run signatures can include holdouts; checkpoint identity is selection-only.
        record['config'] = {key: config.get(key) for key in (
            'selection_policy', 'model_features', 'real_group_weights', 'real_capture_factors', 'seed',
            'classifier_weight_normalizer', 'label_policy_version', 'numeric_clip')}
        record['config']['training_rows'] = {key: config['training_rows'][key] for key in keys}
        record['config']['selection_ton_days'] = sorted(day for day, role in
            config.get('split_provenance', {}).get('ton_day_map', {}).items() if role == 'selection')
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _commit_round(output, model, state):
    name = f'round-{state["completed_rounds"]:06d}.ubj'
    temporary = output / (name + '.tmp.ubj')
    model.save_model(temporary)
    temporary.replace(output / name)
    state['checkpoint'], state['checkpoint_sha256'] = name, _hash(output / name)
    if state.pop('new_best', False):
        state['best_checkpoint'], state['best_sha256'] = name, state['checkpoint_sha256']
    _json(output / 'resume.json', state)
    # Keep committed recovery points and the immutable best tree checkpoint.
    keep = {name, state['best_checkpoint'], f'round-{state["completed_rounds"] - 1:06d}.ubj'}
    for path in output.glob('round-*.ubj'):
        if path.name not in keep and '.tmp.' not in path.name:
            path.unlink()


class _Selection(xgb.callback.TrainingCallback):
    def __init__(self, output, validation, labels, groups, state, settings, resources, dataset_ids=None):
        self.output, self.validation, self.labels, self.groups = output, validation, labels, groups
        self.state, self.settings, self.resources = state, settings, resources
        self.dataset_ids = dataset_ids

    def after_iteration(self, model, epoch, evals_log):
        self.resources.check()
        scores = np.asarray(model.predict(self.validation, output_margin=True), dtype=np.float64)
        v3 = self.settings.get('selection_policy')=='low_fpr_v3'
        v4 = self.settings.get('selection_policy')=='shared_cutoff_v4'
        if v4:
            from models.neural.pipeline.core.training import recovery_selection_statistics
            result = recovery_selection_statistics(self.labels, scores, self.groups, self.dataset_ids,
                                                   max_fpr=self.settings.get('max_fpr', .01))
        elif v3:
            from models.neural.pipeline.core.training import selection_statistics
            result=selection_statistics(self.labels,scores,self.groups,self.settings.get('max_fpr',.01))
        else:
            result = summarize_validation(scores, self.labels, self.groups)
        self.state['completed_rounds'] = model.num_boosted_rounds()
        if v4:
            key = lambda value: (value['macro_recall'], value['macro_f1'], -value['selection_log_loss'])
        elif v3:
            key = lambda value: (value['selection_score'], -value['selection_log_loss'])
        else:
            key = lambda value: (value['macro_f1'], value['macro_recall'], -value['validation_log_loss'])
        if self.state['best_validation'] is None or key(result) > key(self.state['best_validation']):
            self.state.update(best_validation=result, best_round=self.state['completed_rounds'], new_best=True)
        score=result['selection_score'] if v3 or v4 else result['macro_f1']
        if score > self.state['significant_score'] + self.settings['min_delta']:
            self.state['significant_score'], self.state['stale'] = score, 0
        else:
            self.state['stale'] += 1
        self.state['history'].append(dict(round=self.state['completed_rounds'], **result))
        _commit_round(self.output, model, self.state)
        print(f'Tree round {self.state["completed_rounds"]}/{self.settings["max_rounds"]}: '
              f'selection score={score:.6f}; best round={self.state["best_round"]}', flush=True)
        return self.state['stale'] >= self.settings['patience']


class _Pilot(xgb.callback.TrainingCallback):
    def __init__(self, validation, resources):
        self.validation, self.resources = validation, resources

    def after_iteration(self, model, epoch, evals_log):
        model.predict(self.validation, output_margin=True)
        self.resources.check()
        return False


def train_tree(config, output_dir):
    """Resource-pilot and train the full raw comparator; never read test/unseen."""
    config = _selection_config(config)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {**DEFAULTS, **config.get('tree_settings', {})}
    settings.update(selection_policy=config.get('selection_policy','legacy'),max_fpr=config.get('training_settings',{}).get('max_fpr',.01))
    if (not isinstance(settings['max_rounds'], int) or settings['max_rounds'] < 1 or
            not isinstance(settings['patience'], int) or settings['patience'] < 1 or
            settings['min_delta'] < 0 or settings['threads'] < 1):
        raise ValueError('Invalid tree training settings')
    params = resolved_parameters(config, settings)
    signature = _signature(config, settings, params)
    done = output / 'completed.json'
    if done.exists():
        saved = json.loads(done.read_text())
        if saved['signature'] != signature or saved['best_sha256'] != _hash(output / 'best.ubj'):
            raise ValueError('Completed tree fingerprint mismatch; choose a fresh output')
        return output / 'best.ubj'
    state = dict(signature=signature, completed_rounds=0, best_round=0, best_validation=None,
                 significant_score=-1., stale=0, history=[])
    marker = output / 'resume.json'
    if marker.exists():
        state = json.loads(marker.read_text())
        if state['signature'] != signature:
            raise ValueError('Tree resume fingerprint mismatch; choose a fresh output')
        for name, digest in (('checkpoint', 'checkpoint_sha256'), ('best_checkpoint', 'best_sha256')):
            if _hash(output / state[name]) != state[digest]:
                raise ValueError('Tree checkpoint hash mismatch')
    resources = _Resources(output, settings)
    resources.check(start=True)
    experiment=config.get('experiment','raw') if config.get('selection_policy')=='low_fpr_v3' else 'raw'
    expected_train = sum(int(config['training_rows'][key]) for key in data.EXPERIMENTS[experiment])
    expected_validation = pq.ParquetFile(config['evaluation_files']['validation']).metadata.num_rows
    metadata = _validation_metadata(config)
    labels, groups = metadata[:2]
    dataset_ids = metadata[2] if len(metadata) == 3 else None
    if len(labels) != expected_validation:
        raise ValueError('Tree validation metadata row count mismatch')
    cache_root = output / 'cache'
    cache_root.mkdir(exist_ok=True)
    dtrain = dvalid = learner = selection = pilot = failure = None
    with tempfile.TemporaryDirectory(prefix='xgb-', dir=cache_root) as cache:
        train_it = _Iterator(lambda: _training_batches(config), config['model_features'], expected_train,
                             Path(cache) / 'train', resources, config.get('numeric_clip',10.))
        valid_it = _Iterator(lambda: _validation_batches(config), config['model_features'], expected_validation,
                             Path(cache) / 'validation', resources, config.get('numeric_clip',10.))
        try:
            dtrain = xgb.ExtMemQuantileDMatrix(train_it, max_bin=128, nthread=settings['threads'], enable_categorical=False)
            dvalid = xgb.ExtMemQuantileDMatrix(valid_it, max_bin=128, ref=dtrain,
                                              nthread=settings['threads'], enable_categorical=False)
            if dtrain.num_row() != expected_train or dvalid.num_row() != expected_validation:
                raise ValueError('External-memory matrix is not the full declared partition')
            pilot_file = output / 'pilot.json'
            if not pilot_file.exists():
                print(f'Tree resource pilot: {expected_train:,} train and {expected_validation:,} validation rows.', flush=True)
                pilot = xgb.train(params, dtrain, num_boost_round=2, callbacks=[_Pilot(dvalid, resources)])
                _json(pilot_file, dict(signature=signature, rounds=2, training_rows=expected_train,
                                        validation_rows=expected_validation, **resources.report()))
                del pilot
                pilot = None
            elif json.loads(pilot_file.read_text())['signature'] != signature:
                raise ValueError('Tree resource pilot fingerprint mismatch')
            remaining = settings['max_rounds'] - state['completed_rounds']
            if remaining > 0 and state['stale'] < settings['patience']:
                selection = _Selection(output, dvalid, labels, groups, state, settings, resources, dataset_ids)
                learner = xgb.train(params, dtrain, num_boost_round=remaining, callbacks=[selection],
                                    xgb_model=output / state['checkpoint'] if state['completed_rounds'] else None)
            source = output / state['best_checkpoint']
            temporary = output / 'best.tmp.ubj'
            shutil.copyfile(source, temporary)
            temporary.replace(output / 'best.ubj')
            _json(done, dict(signature=signature, best_round=state['best_round'],
                             completed_rounds=state['completed_rounds'], best_validation=state['best_validation'],
                             best_sha256=_hash(output / 'best.ubj'), test_used_for_selection=False,
                             calibration_used_for_selection=False,
                             training_rows=expected_train, validation_rows=expected_validation,
                             experiment=experiment, tree_profile=config.get('tree_profile','regularized' if config.get('contract_version',1)>=3 else 'legacy'),
                             parameters=params, resources=resources.report()))
        except BaseException as error:
            # Tracebacks from native training retain matrix/model references.
            # Release them before Windows attempts to remove mapped cache pages.
            failure = error.with_traceback(None)
        finally:
            selection = learner = pilot = dvalid = dtrain = None
            train_it.reset()
            valid_it.reset()
            gc.collect()
    if failure is not None:
        raise failure
    return output / 'best.ubj'
