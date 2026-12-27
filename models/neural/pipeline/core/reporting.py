"""Summarize completed v2 neural runs without fitting or selecting models.

Run: python -m model.neural.reporting --root model/neural/output/generalization_v2
Optional --output writes JSON and Markdown; without it, JSON is printed only.
"""
import argparse
import csv
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _wilson(success, total):
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z * z / total
    midpoint = (p + z * z / (2 * total)) / denominator
    width = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0., midpoint - width), min(1., midpoint + width)]


def _load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _breakdowns(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for row in rows:
        if row.get('grouping') not in ('source_dataset', 'dataset', 'attack_family', 'attack_category','hikari_ambiguity','hikari_overall'):
            continue
        counts = {name: int(float(row[name])) for name in ('tp', 'fn', 'fp', 'tn')}
        attack, benign = counts['tp'] + counts['fn'], counts['fp'] + counts['tn']
        output.append(dict(grouping=row['grouping'], value=row['value'], **counts,
                           attack_rows=attack, benign_rows=benign,
                           recall=counts['tp'] / attack if attack else None,
                           precision=counts['tp'] / (counts['tp'] + counts['fp']) if counts['tp'] + counts['fp'] else None,
                           f1=2 * counts['tp'] / (2 * counts['tp'] + counts['fp'] + counts['fn']) if 2 * counts['tp'] + counts['fp'] + counts['fn'] else None,
                           false_positive_rate=counts['fp'] / benign if benign else None,
                           false_alerts_per_million=1_000_000 * counts['fp'] / benign if benign else None,
                           recall_wilson_95=_wilson(counts['tp'], attack),
                           fpr_wilson_95=_wilson(counts['fp'], benign)))
    return output


def tree_gain_summary(model_path):
    """Descriptive split gain, not evidence that a feature caused transfer failure."""
    from models.xgboost_final.tree_utils import load_tree
    model_path=Path(model_path)
    booster=load_tree(model_path)
    names=booster.feature_names
    if not names: raise ValueError('Tree must retain ordered feature names')
    gain=booster.get_score(importance_type='total_gain')
    groups={'ports':0.,'missingness':0.,'other':0.}
    records=[]
    for name in names:
        raw=name.removeprefix('numeric__').removeprefix('missing__missingindicator_')
        group='missingness' if name.startswith('missing__') else 'ports' if raw in ('src_port','dst_port') else 'other'
        value=float(gain.get(name,0.)); groups[group]+=value
        records.append(dict(feature=name,group=group,total_gain=value))
    total=sum(groups.values())
    with model_path.open('rb') as stream: digest=sha256_stream(stream)
    return dict(model=str(model_path.resolve()),sha256=digest,importance_type='total_gain',
                groups=[dict(group=name,total_gain=value,share=value/total if total else None) for name,value in groups.items()],
                features=sorted(records,key=lambda row:-row['total_gain']),
                interpretation='Training split gain is descriptive; correlated features and source shortcuts require controlled ablations.')


def score_diagnostics(directory,config,metrics,max_ranking_rows=2_000_000):
    """Exact source rankings from hash-verified arrays; no model fitting.

    Ranking sorts require source-local RAM. Oversize sources are reported as
    unavailable, never silently sampled. Metadata and grouping IDs stream to disk.
    """
    from sklearn.metrics import roc_auc_score,average_precision_score
    from .training import verify_score_manifest
    if max_ranking_rows<1: raise ValueError('max_ranking_rows must be positive')
    result={}
    for split,saved in metrics.items():
        try:
            path=Path(directory)/f'{split}_scores.npy'
            input_path=config.get('external_test_file') if split=='external_test' else config['evaluation_files'][split]
            verify_score_manifest(path,input_path,saved['signature'])
            values=np.load(path,mmap_mode='r',allow_pickle=False)
            if len(values)!=saved['rows'] or not np.isfinite(values['score']).all(): raise ValueError('Invalid saved scores')
            with tempfile.TemporaryDirectory(prefix='aegis-rank-') as tmp:
                ids=np.memmap(Path(tmp)/'source.bin',dtype='i4',mode='w+',shape=(len(values),))
                subsets=np.memmap(Path(tmp)/'subset.bin',dtype='u1',mode='w+',shape=(len(values),))
                groups={}; offset=0
                with pq.ParquetFile(input_path) as file:
                    flags=[name for name in ('hikari_training_known_ambiguous','hikari_partition_ambiguous') if name in file.schema_arrow.names]
                    for batch in file.iter_batches(batch_size=32768,columns=['label','source_dataset']+flags):
                        frame=batch.to_pandas(); end=offset+len(frame)
                        if not np.array_equal(frame.label.to_numpy(),values['label'][offset:end]): raise ValueError('Score/metadata label order mismatch')
                        ids[offset:end]=[groups.setdefault(str(name),len(groups)) for name in frame.source_dataset]
                        codes=np.zeros(len(frame),dtype=np.uint8)
                        if len(flags)==2:
                            hikari=frame.source_dataset.astype('string').str.contains(r'hikari[-_ ]?202[12]',case=False,regex=True,na=False).to_numpy()
                            known=frame[flags[0]].fillna(False).to_numpy(dtype=bool)
                            own=frame[flags[1]].fillna(False).to_numpy(dtype=bool)
                            codes[hikari & ~known & ~own]=1; codes[hikari & known]=2; codes[hikari & ~known & own]=3
                        subsets[offset:end]=codes; offset=end
                if offset!=len(values): raise ValueError('Score/metadata row count mismatch')
                specs=[('source_dataset',name,code) for name,code in groups.items()]
                # Keep the source-local memory guard for each independent diagnostic.
                if np.any(subsets):
                    specs.extend([('hikari_overall','all_hikari',0),
                                  ('hikari_ambiguity','training_known_conflict',2),
                                  ('hikari_ambiguity','evaluation_only_conflict',3),
                                  ('hikari_ambiguity','not_flagged_observed_conflict',1)])
                records=[]
                for grouping,name,code in specs:
                    mask=(ids==code) if grouping=='source_dataset' else (subsets>0) if grouping=='hikari_overall' else (subsets==code)
                    rows=int(mask.sum())
                    if not rows: continue
                    row=dict(grouping=grouping,value=name,rows=rows)
                    if rows>max_ranking_rows:
                        row.update(status='unavailable: exact ranking exceeds configured row memory guard',auroc=None,average_precision=None)
                    else:
                        y=values['label'][mask]; scores=values['score'][mask]
                        if not np.isin(y,[0,1]).all(): raise ValueError('Invalid binary score labels')
                        row.update(attack_rows=int(np.sum(y==1)),benign_rows=int(np.sum(y==0)))
                        if len(np.unique(y))<2:
                            row.update(status='one_class',auroc=None,average_precision=None,matched_fpr_diagnostic=None)
                        else:
                            cutoff=_threshold(scores,y,.01)
                            row.update(status='available',auroc=float(roc_auc_score(y,scores)),average_precision=float(average_precision_score(y,scores)),
                                matched_fpr_diagnostic=dict(threshold=cutoff,recall=float(np.mean(scores[y==1]>=cutoff)),
                                    false_positive_rate=float(np.mean(scores[y==0]>=cutoff)),budget=.01,
                                    operational=False,label='Within-evaluation-source 1% FPR threshold; diagnostic only, never deployment calibration'))
                    records.append(row)
                del specs,ids,subsets
            result[split]=dict(status='available',groups=records,max_ranking_rows=max_ranking_rows,
                              provenance='Saved score and ordered input hashes verified; no test-derived threshold used operationally')
        except (OSError,ValueError,KeyError,TypeError) as error:
            result[split]=dict(status='unavailable: '+str(error))
    return result


def _threshold(scores, labels, budget):
    benign = np.asarray(scores[labels == 0], dtype=float)
    if not len(benign) or not np.isfinite(benign).all():
        raise ValueError('Validation requires finite benign scores')
    allowed = int(budget * len(benign))
    index = len(benign) - allowed - 1
    return float(np.nextafter(np.partition(benign, index)[index], np.inf))


def _alternate_point(directory, config, metrics, budget=.001):
    """Derive an operating point from validation only, then read frozen scores.

    Score arrays lack separate digests. Check saved counts and metadata ordering;
    this detects ordinary misalignment but is not a cryptographic verification.
    """
    v3=config.get('selection_policy')=='low_fpr_v3'
    if not v3 and 'validation' not in metrics:
        return {'status': 'unavailable: validated validation metrics missing'}
    try:
        if v3:
            from .training import _hash
            frozen=_load(directory/'calibration.json')
            if _load(directory/'calibration.freeze.json').get('calibration_sha256')!=_hash(directory/'calibration.json'):
                raise ValueError('Frozen calibration artifact changed')
            if frozen.get('provenance',{}).get('calibration_input',{}).get('sha256')!=_hash(config['calibration_file']):
                raise ValueError('Frozen calibration input changed')
            threshold=float(frozen['thresholds'][str(budget)])
        else:
            validation = np.load(directory / 'validation_scores.npy', mmap_mode='r', allow_pickle=False)
            threshold = _threshold(validation['score'], validation['label'], budget)
            if config.get('per_source_fpr', False):
                for source in np.unique(validation['dataset']):
                    source_rows = validation['dataset'] == source
                    if np.any(source_rows & (validation['label'] == 0)):
                        threshold = max(threshold, _threshold(validation['score'][source_rows],
                                                              validation['label'][source_rows], budget))
        if not math.isfinite(threshold): raise ValueError('Nonfinite threshold')
        result = {'status': 'available', 'validation_fpr_budget': budget,
                  'threshold': threshold, 'splits': {},
                  'provenance': ('Independent frozen calibration cutoff; score and ordered-input hashes verified.' if v3 else 'Legacy saved score arrays are not independently hashed; confusion counts and label ordering are checked.')}
        for split, saved in metrics.items():
            path = directory / f'{split}_scores.npy'
            if not path.exists():
                result['splits'][split] = {'status': 'score array missing'}
                continue
            values = np.load(path, mmap_mode='r', allow_pickle=False)
            if v3:
                from .training import verify_score_manifest
                input_path=(config.get('external_test_file') if split=='external_test' else config['evaluation_files'][split])
                verify_score_manifest(path,input_path,saved['signature'])
            if len(values) != saved['rows'] or not np.isfinite(values['score']).all():
                raise ValueError(f'{split} score shape or values invalid')
            y, score = values['label'], values['score']
            if not np.isin(y, (0, 1)).all(): raise ValueError(f'{split} labels invalid')
            old = score >= saved['threshold']
            checks = {'tp': int(np.sum((y == 1) & old)), 'fn': int(np.sum((y == 1) & ~old)),
                      'fp': int(np.sum((y == 0) & old)), 'tn': int(np.sum((y == 0) & ~old))}
            if any(checks[k] != int(saved[k]) for k in checks):
                raise ValueError(f'{split} saved scores do not reproduce frozen confusion counts')
            prediction = score >= threshold
            tp = int(np.sum((y == 1) & prediction)); fn = int(np.sum((y == 1) & ~prediction))
            fp = int(np.sum((y == 0) & prediction)); tn = int(np.sum((y == 0) & ~prediction))
            entry = {'status':'available', 'tp':tp, 'fn':fn, 'fp':fp, 'tn':tn,
                     'recall':tp/(tp+fn) if tp+fn else None,
                     'false_positive_rate':fp/(fp+tn) if fp+tn else None,
                     'precision':tp/(tp+fp) if tp+fp else None,
                     'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                     'breakdowns': []}
            feature_path = (config.get('external_test_file') if split == 'external_test'
                            else config.get('evaluation_files', {}).get(split))
            if feature_path and Path(feature_path).exists():
                totals = defaultdict(lambda: [0, 0, 0, 0]); offset = 0
                with pq.ParquetFile(feature_path) as file:
                    for batch in file.iter_batches(batch_size=32768, columns=['label','source_dataset','attack_family']):
                        frame = batch.to_pandas(); end = offset + len(frame)
                        if not np.array_equal(frame.label.to_numpy(), y[offset:end]):
                            raise ValueError(f'{split} score/metadata order mismatch')
                        frame['predicted'] = prediction[offset:end]
                        for field in ('source_dataset','attack_family'):
                            for value, group in frame.groupby(field, dropna=False, sort=False):
                                actual = group.label.to_numpy(); pred = group.predicted.to_numpy()
                                counts = totals[field,str(value)]
                                counts[0] += int(np.sum((actual == 1) & pred))
                                counts[1] += int(np.sum((actual == 1) & ~pred))
                                counts[2] += int(np.sum((actual == 0) & pred))
                                counts[3] += int(np.sum((actual == 0) & ~pred))
                        offset = end
                if offset != len(values): raise ValueError(f'{split} score/metadata count mismatch')
                for (grouping, value), (tp,fn,fp,tn) in sorted(totals.items()):
                    entry['breakdowns'].append(dict(grouping=grouping,value=value,tp=tp,fn=fn,fp=fp,tn=tn,
                        attack_rows=tp+fn,benign_rows=fp+tn,recall=tp/(tp+fn) if tp+fn else None,
                        precision=tp/(tp+fp) if tp+fp else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                        false_alerts_per_million=1_000_000*fp/(fp+tn) if fp+tn else None,
                        false_positive_rate=fp/(fp+tn) if fp+tn else None,
                        recall_wilson_95=_wilson(tp,tp+fn),fpr_wilson_95=_wilson(fp,fp+tn)))
                recalls=[r['recall'] for r in entry['breakdowns'] if r['grouping']=='attack_family' and r['recall'] is not None]
                entry['macro_family_recall']=mean(recalls) if recalls else None
            else:
                entry['breakdown_status']='metadata unavailable'
            result['splits'][split] = entry
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {'status': 'unavailable: ' + str(error)}


def collect(root, expected_seeds=(42, 43, 44), expected_experiment='raw+scapy+aug', alternate_fpr=False,ranking_diagnostics=False,max_ranking_rows=2_000_000):
    """Collect matching completed artifacts. Never read score arrays or fit models."""
    root = Path(root)
    runs, incomplete = [], set()
    for path in sorted(root.glob('**/runs/*/config.json')):
        config = _load(path)
        seed = int(config.get('training_settings', {}).get('seed', config.get('seed', 42)))
        run = path.parent
        selection_path = run / 'selection.json'
        if not selection_path.exists():
            if run.name.endswith('_' + expected_experiment.replace('+', '_')):
                incomplete.add(seed)
            continue
        selection = _load(selection_path)
        experiment = selection.get('experiment')
        if experiment != expected_experiment:
            continue
        directory = run / experiment.replace('+', '_')
        complete = directory / 'completed.json'
        if not complete.exists() or selection.get('test_used_for_selection') is not False:
            incomplete.add(seed)
            continue
        signature = selection.get('signature')
        completed = _load(complete)
        if not signature or completed.get('signature') != signature:
            incomplete.add(seed)
            continue
        if completed.get('best_sha256'):
            checkpoint = directory / 'best.pt'
            if not checkpoint.exists():
                incomplete.add(seed)
                continue
            with checkpoint.open('rb') as stream:
                digest = sha256_stream(stream)
            if digest != completed['best_sha256']:
                incomplete.add(seed)
                continue
        prep = Path(config['preprocessor_path']).parent if config.get('preprocessor_path') else None
        audit_paths = {} if prep is None else {name: str(prep / name) for name in
            ('split_counts.csv', 'training_weights.csv', 'supplementary_loss_audit.json',
             'preparation.json', 'label_policy.json', 'context_availability.json','capture_weights.csv','category_coverage.csv',
             'scapy/adaptive_manifest.json') if (prep / name).exists()}
        item = dict(path=str(run.resolve()), seed=seed, protocol=config.get('protocol', 'main'),
                    architecture=config.get('classifier_architecture', 'mlp'), experiment=experiment,
                    data_signature=config.get('signature'), metrics={}, breakdowns={},
                    audit_paths=audit_paths, issues=[])
        splits=('selection','calibration','test','unseen_test','external_test') if config.get('selection_policy')=='low_fpr_v3' else ('validation','test','unseen_test','external_test')
        if config.get('development_source_test_file'):
            splits=(*splits,'development_source_test')
            config={**config,'evaluation_files':{**config['evaluation_files'],'development_source_test':config['development_source_test_file']}}
        for split in splits:
            metric = directory / f'{split}_metrics.json'
            if not metric.exists():
                item['issues'].append(f'{split}: metrics missing')
                continue
            data = _load(metric)
            if data.get('signature') != signature:
                item['issues'].append(f'{split}: metrics signature mismatch')
                continue
            if config.get('selection_policy')=='low_fpr_v3':
                from .training import verify_score_manifest
                try:
                    input_path=config.get('external_test_file') if split=='external_test' else config['evaluation_files'][split]
                    verify_score_manifest(directory/f'{split}_scores.npy',input_path,signature)
                except (OSError,ValueError,KeyError) as error:
                    item['issues'].append(f'{split}: score integrity failed: {error}')
                    continue
            item['metrics'][split] = data
            breakdown = directory / f'{split}_breakdown.csv'
            if breakdown.exists():
                item['breakdowns'][split] = _breakdowns(breakdown)
            else:
                item['issues'].append(f'{split}: breakdown missing')
            families = [row['recall'] for row in item['breakdowns'].get(split, [])
                        if row['grouping']=='attack_family' and row['recall'] is not None]
            if families: item['metrics'][split]['macro_family_recall'] = mean(families)
        if alternate_fpr:
            item['alternate_fpr'] = _alternate_point(directory, config, item['metrics'])
        if ranking_diagnostics:
            item['score_diagnostics']=score_diagnostics(directory,config,item['metrics'],max_ranking_rows)
        runs.append(item)
    groups = defaultdict(list)
    for run in runs:
        for split, rows in run['breakdowns'].items():
            for row in rows:
                key = (run['data_signature'], run['protocol'], run['architecture'],
                       run['experiment'], split, row['grouping'], row['value'])
                groups[key].append((run['seed'], row))
            families = [row['recall'] for row in rows if row['grouping']=='attack_family' and row['recall'] is not None]
            if families:
                key = (run['data_signature'], run['protocol'], run['architecture'],
                       run['experiment'], split, 'macro_family', 'all attack families')
                groups[key].append((run['seed'], {'recall':mean(families), 'false_positive_rate':None}))
    summary = []
    for key, entries in sorted(groups.items(), key=lambda x: tuple(str(a) for a in x[0])):
        entry = dict(zip(('data_signature','protocol','architecture','experiment','split','grouping','value'), key))
        entry['seeds'] = sorted(seed for seed, _ in entries)
        for name in ('recall', 'false_positive_rate'):
            values = [row[name] for _, row in entries if row[name] is not None]
            entry[name] = dict(mean=mean(values), minimum=min(values), maximum=max(values),
                               stddev=stdev(values) if len(values) > 1 else None) if values else None
        summary.append(entry)
    found = {r['seed'] for r in runs} | incomplete
    return dict(root=str(root.resolve()), expected_experiment=expected_experiment,
                expected_seeds=list(expected_seeds), missing_seeds=sorted(set(expected_seeds)-found),
                incomplete_seeds=sorted(incomplete), runs=runs, seed_summary=summary,
                interpretation='Wilson intervals are descriptive per-flow binomial intervals; correlated flows can make them optimistic. Seeds share evaluation data and are not pooled. Previously exposed unseen captures are diagnostics. Optional score diagnostics supply exact source AUROC/AP only within the configured memory guard; one-class ranking is unavailable.')


def markdown(report):
    """Render the same results for a human; no missing score is filled in."""
    lines = ['# Neural generalization results', '', report['interpretation'], '',
             f"Requested experiment: `{report['expected_experiment']}`",
             f"Missing seeds: {report['missing_seeds']}; incomplete seeds: {report['incomplete_seeds']}", '']
    for run in report['runs']:
        lines.extend([f"## {run['architecture']} seed {run['seed']} — {run['protocol']}", '',
                      f"Run: `{run['path']}`", '', '| Split | TP | FN | FP | TN | Recall | Classifier FPR | Operational alert FPR | F1 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for split, metric in run['metrics'].items():
            fmt = lambda name: f"{metric[name]:.4f}" if metric.get(name) is not None else '—'
            lines.append(f"| {split} | {metric.get('tp', '—')} | {metric.get('fn', '—')} | "
                         f"{metric.get('fp', '—')} | {metric.get('tn', '—')} | {fmt('recall')} | "
                         f"{fmt('false_positive_rate')} | {fmt('operational_alert_false_positive_rate')} | {fmt('f1')} |")
        for split, rows in run['breakdowns'].items():
            lines.extend(['', f'### {split}: source and family details', '',
                          '| Group | Value | TP | FN | FP | TN | Precision | F1 | Recall (95% Wilson) | FPR (95% Wilson) | False alerts/million |',
                          '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
            for row in rows:
                def interval(name, bounds):
                    if row[name] is None: return '—'
                    return f"{row[name]:.4f} [{row[bounds][0]:.4f}, {row[bounds][1]:.4f}]"
                def number(name): return f"{row[name]:.4f}" if row[name] is not None else '—'
                lines.append(f"| {row['grouping']} | {row['value']} | {row['tp']} | {row['fn']} | "
                             f"{row['fp']} | {row['tn']} | {number('precision')} | {number('f1')} | {interval('recall','recall_wilson_95')} | "
                             f"{interval('false_positive_rate','fpr_wilson_95')} | {number('false_alerts_per_million')} |")
        if 'alternate_fpr' in run:
            alternate = run['alternate_fpr']
            lines.extend(['', '### Validation-selected 0.1% FPR operating point', '',
                          f"Status: {alternate['status']}"])
            if alternate['status'] == 'available':
                lines.extend([f"Threshold: {alternate['threshold']}", alternate['provenance'], '',
                              '| Split | TP | FN | FP | TN | Recall | FPR | Macro family recall |',
                              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
                for split, point in alternate['splits'].items():
                    if point['status'] != 'available':
                        lines.append(f"| {split} | — | — | — | — | — | — | — |")
                        continue
                    def fmt2(k): return f"{point[k]:.4f}" if point.get(k) is not None else '—'
                    lines.append(f"| {split} | {point['tp']} | {point['fn']} | {point['fp']} | {point['tn']} | "
                                 f"{fmt2('recall')} | {fmt2('false_positive_rate')} | {fmt2('macro_family_recall')} |")
        if 'score_diagnostics' in run:
            lines.extend(['','### Source ranking and matched-FPR diagnostics','',
                          'Matched-FPR thresholds below use evaluation labels and are diagnostic only; they never replace frozen operational thresholds.','',
                          '| Split | Group | Value | Rows | AUROC | AP | Recall at diagnostic 1% FPR | Status |',
                          '| --- | --- | --- | ---: | ---: | ---: | ---: | --- |'])
            for split,diagnostic in run['score_diagnostics'].items():
                if diagnostic['status']!='available':
                    lines.append(f"| {split} | | | | | | | {diagnostic['status']} |")
                for row in diagnostic.get('groups',[]):
                    point=row.get('matched_fpr_diagnostic') or {}
                    fmt=lambda v:f'{v:.4f}' if v is not None else 'unavailable'
                    lines.append(f"| {split} | {row['grouping']} | {row['value']} | {row['rows']} | {fmt(row.get('auroc'))} | {fmt(row.get('average_precision'))} | {fmt(point.get('recall'))} | {row['status']} |")
        lines.extend(['', 'Audit artifacts:'] + [f'- {name}: `{path}`' for name, path in run['audit_paths'].items()])
        lines.extend(['', 'Missing or invalid results:'] + [f'- {issue}' for issue in run['issues']])
        lines.append('')
    if not report['runs']:
        lines.extend(['No completed matching runs were found.', ''])
    lines.extend(['## Across-seed variation', '',
                  '| Protocol | Architecture | Data signature | Split | Group | Value | Seeds | Recall mean [min, max]; SD | FPR mean [min, max]; SD |',
                  '| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |'])
    for row in report['seed_summary']:
        def spread(name):
            v = row[name]
            return f"{v['mean']:.4f} [{v['minimum']:.4f}, {v['maximum']:.4f}]; {v['stddev']:.4f}" if v and v['stddev'] is not None else (f"{v['mean']:.4f}; SD unavailable" if v else '—')
        lines.append(f"| {row['protocol']} | {row['architecture']} | {row['data_signature']} | {row['split']} | {row['grouping']} | {row['value']} | {row['seeds']} | "
                     f"{spread('recall')} | {spread('false_positive_rate')} |")
    if 'tree_gain' in report:
        gain=report['tree_gain']
        lines.extend(['','## XGBoost feature gain','',gain['interpretation'],'',
                      '| Group | Total gain | Share |','| --- | ---: | ---: |'])
        for row in gain['groups']:
            share=f"{row['share']:.4f}" if row['share'] is not None else 'unavailable'
            lines.append(f"| {row['group']} | {row['total_gain']:.4f} | {share} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('model/neural/output/generalization_v2'))
    parser.add_argument('--experiment', default='raw+scapy+aug')
    parser.add_argument('--seeds', default='42,43,44')
    parser.add_argument('--output', type=Path, help='Optional JSON output path')
    parser.add_argument('--markdown', type=Path, help='Optional readable Markdown output path')
    parser.add_argument('--alternate-fpr', action='store_true', help='Calculate 0.1%% validation-selected operating point using saved scores')
    parser.add_argument('--score-diagnostics',action='store_true',help='Read hash-verified scores for source AUROC/AP and explicitly diagnostic matched-FPR cutoffs')
    parser.add_argument('--max-ranking-rows',type=int,default=2_000_000,help='Maximum rows for an exact source ranking; larger groups report unavailable, never sample')
    parser.add_argument('--tree-model',type=Path,help='Optional saved XGBoost model for descriptive feature gain')
    args = parser.parse_args()
    report = collect(args.root, tuple(int(s) for s in args.seeds.split(',')), args.experiment, args.alternate_fpr,args.score_diagnostics,args.max_ranking_rows)
    if args.tree_model: report['tree_gain']=tree_gain_summary(args.tree_model)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    else:
        print(text)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown(report), encoding='utf-8')


if __name__ == '__main__':
    main()
