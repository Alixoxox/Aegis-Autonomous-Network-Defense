"""Read-only audit of frozen scores; writes diagnostics only beside this script.

Run from any directory with the project interpreter. No model inference/training.
All diagnostic thresholds are fitted on validation labels/scores only.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from model.neural.data import source_group

DEST = Path(__file__).resolve().parent
RUN = ROOT / 'model/neural/output/main'
CONFIG = json.loads((RUN / 'config.json').read_text())
CALIBRATION = json.loads((RUN / 'raw/calibration.json').read_text())
THRESHOLD = CALIBRATION['threshold']
NOVELTY_THRESHOLD = CALIBRATION['novelty_threshold']
SPLITS = ['validation', 'test', 'unseen_test']


def threshold_at_fpr(y, z, budget):
    benign = np.sort(np.asarray(z[y == 0], dtype=np.float64))
    if not len(benign):
        return None
    allowed = int(np.floor(budget * len(benign)))
    return float(np.nextafter(benign[-allowed - 1], np.inf))


def counts(y, z, threshold):
    predicted = z >= threshold
    n = len(y)
    attack = y == 1
    benign = y == 0
    tp = int(np.count_nonzero(predicted & attack))
    fp = int(np.count_nonzero(predicted & benign))
    fn = int(attack.sum()) - tp
    tn = int(benign.sum()) - fp
    return dict(rows=n, benign_rows=tn + fp, attack_rows=tp + fn, tn=tn, fp=fp,
                fn=fn, tp=tp, accuracy=(tn + tp) / n,
                recall=tp / (tp + fn) if tp + fn else None,
                fpr=fp / (fp + tn) if fp + tn else None,
                precision=tp / (tp + fp) if tp + fp else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                balanced_accuracy=((tp / (tp + fn) + tn / (tn + fp)) / 2)
                if tp + fn and tn + fp else None)


def rank_metrics(y, z):
    result = {}
    if len(np.unique(y)) == 2:
        result.update(roc_auc=float(roc_auc_score(y, z)),
                      average_precision=float(average_precision_score(y, z)))
    else:
        result.update(roc_auc=None, average_precision=None)
    for label, name in [(0, 'benign'), (1, 'attack')]:
        values = z[y == label]
        if len(values):
            for q, value in zip([0, 1, 5, 25, 50, 75, 95, 99, 100],
                                np.percentile(values, [0, 1, 5, 25, 50, 75, 95, 99, 100])):
                result[f'{name}_score_p{q}'] = float(value)
    return result


def source_segments(frame, offset, ranges):
    # Keep segment positions, never features or all metadata rows.
    for source, positions in frame.groupby('source_dataset', sort=False).indices.items():
        positions = np.asarray(positions)
        bounds = np.r_[0, np.flatnonzero(np.diff(positions) != 1) + 1, len(positions)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            ranges[str(source)].append((offset + int(positions[a]), offset + int(positions[b - 1]) + 1))


def metadata_audit(split, file, cached=None):
    groups = {}
    ranges = defaultdict(list)
    totals = Counter()
    family_counts = Counter()
    violations = Counter()
    offset = 0
    with pq.ParquetFile(file) as parquet:
        footer_rows = parquet.metadata.num_rows
        for batch in parquet.iter_batches(batch_size=65536, use_threads=False,
                columns=['label', 'source_dataset', 'attack_family', 'attack_category']):
            frame = batch.to_pandas()
            y = frame.label.to_numpy()
            mapped = frame.source_dataset.map(source_group)
            for name in mapped:
                groups.setdefault(name, len(groups))
            for (name, label), size in frame.assign(dataset=mapped).groupby(
                    ['dataset', 'label'], dropna=False, sort=False).size().items():
                totals[str(name), str(label)] += int(size)
            for (family, label), size in frame.groupby(
                    ['attack_family', 'label'], dropna=False, sort=False).size().items():
                family_counts[str(family), str(label)] += int(size)
            violations['invalid_binary_label'] += int((~frame.label.isin([0, 1])).sum())
            violations['benign_family_not_benign'] += int(((frame.label == 0) & (frame.attack_family != 'benign')).sum())
            violations['attack_family_benign_or_unknown'] += int(((frame.label == 1) & frame.attack_family.isin(['benign', 'unknown'])).sum())
            violations['missing_source'] += int(frame.source_dataset.isna().sum())
            if cached is not None:
                end = offset + len(frame)
                ids = mapped.map(groups).to_numpy(dtype=np.uint16)
                violations['score_label_mismatch'] += int(np.count_nonzero(cached['label'][offset:end] != y))
                violations['score_dataset_id_mismatch'] += int(np.count_nonzero(cached['dataset'][offset:end] != ids))
                source_segments(frame, offset, ranges)
            offset += len(frame)
    if offset != footer_rows or (cached is not None and offset != len(cached)):
        raise ValueError(f'Row count mismatch for {split}')
    print(f'metadata verified {split}: {offset:,} rows; violations={dict(violations)}', flush=True)
    return dict(split=split, rows=offset, first_seen_dataset_ids=groups,
                violations=dict(violations),
                dataset_counts=[dict(dataset=d, label=label, rows=n)
                                for (d, label), n in sorted(totals.items())],
                family_counts=[dict(family=f, label=label, rows=n)
                               for (f, label), n in sorted(family_counts.items())]), ranges


def best_validation_thresholds(y, z):
    order = np.argsort(z)[::-1]
    ordered = z[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(y) - 1]
    positives = int(y.sum())
    negatives = len(y) - positives
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    tn = negatives - fp
    f1 = 2 * tp / (positives + ends + 1)
    accuracy = (tn + tp) / len(y)
    balanced = .5 * (tp / positives + tn / negatives)
    return {name: float(ordered[ends[np.argmax(metric)]])
            for name, metric in [('validation_max_f1', f1),
                                 ('validation_max_accuracy', accuracy),
                                 ('validation_max_balanced_accuracy', balanced)]}


def verify_saved_reports():
    validation = np.load(RUN / 'raw/validation_scores.npy', mmap_mode='r')
    recalculated = threshold_at_fpr(validation['label'], validation['score'], .01)
    if recalculated != THRESHOLD:
        raise AssertionError('Saved classifier threshold differs from validation 1% rule')
    result = {'recomputed_validation_1pct_threshold': recalculated,
              'matches_saved_threshold_exactly': True, 'splits': {}}
    for split in SPLITS:
        array = np.load(RUN / f'raw/{split}_scores.npy', mmap_mode='r')
        actual = counts(array['label'], array['score'], THRESHOLD)
        saved = json.loads((RUN / f'raw/{split}_metrics.json').read_text())
        aliases = {'fpr': 'false_positive_rate'}
        differences = {name: actual[name] - saved[aliases.get(name, name)]
                       for name in actual}
        if any(abs(value) > 1e-14 for value in differences.values()):
            raise AssertionError(f'Recomputed metrics differ for {split}: {differences}')
        result['splits'][split] = {'rows': len(array), 'max_abs_metric_difference':
                                   max(abs(value) for value in differences.values())}
    metadata = json.loads((DEST / 'metadata_alignment.json').read_text())
    pd.DataFrame([dict(split=row['split'], rows=row['rows'], **row['violations'])
                  for row in metadata]).to_csv(DEST / 'metadata_alignment_summary.csv', index=False)
    (DEST / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main():
    metadata_reports = []
    caches = {}
    mappings = {}
    all_ranges = {}
    for split in SPLITS:
        cache = np.load(RUN / f'raw/{split}_scores.npy', mmap_mode='r')
        caches[split] = cache
        report, ranges = metadata_audit(split, CONFIG['evaluation_files'][split], cache)
        metadata_reports.append(report)
        mappings[split] = report['first_seen_dataset_ids']
        all_ranges[split] = ranges
    train_report, _ = metadata_audit('train', CONFIG['training_files']['R'])
    metadata_reports.append(train_report)
    (DEST / 'metadata_alignment.json').write_text(json.dumps(metadata_reports, indent=2))

    dataset_rows = []
    source_rows = []
    contributions = []
    for split, cache in caches.items():
        y, z, error = cache['label'], cache['score'], cache['error']
        for name, code in mappings[split].items():
            mask = cache['dataset'] == code
            ys, zs, es = y[mask], z[mask], error[mask]
            row = dict(split=split, dataset=name, threshold=THRESHOLD,
                       **counts(ys, zs, THRESHOLD), **rank_metrics(ys, zs))
            attack, benign = ys == 1, ys == 0
            a, u = zs >= THRESHOLD, es >= NOVELTY_THRESHOLD
            row.update(unknown_attack=int(np.count_nonzero(u & attack)),
                       attack_and_unknown=int(np.count_nonzero(u & a & attack)),
                       unknown_only_attack=int(np.count_nonzero(u & ~a & attack)),
                       attack_or_unknown=int(np.count_nonzero((u | a) & attack)),
                       unknown_benign=int(np.count_nonzero(u & benign)),
                       unknown_only_benign=int(np.count_nonzero(u & ~a & benign)),
                       combined_benign=int(np.count_nonzero((u | a) & benign)))
            dataset_rows.append(row)
        for source, segments in all_ranges[split].items():
            ys = np.concatenate([y[a:b] for a, b in segments])
            zs = np.concatenate([z[a:b] for a, b in segments])
            source_rows.append(dict(split=split, source_dataset=source, dataset=source_group(source),
                                    **counts(ys, zs, THRESHOLD), **rank_metrics(ys, zs)))
        attack, benign = y == 1, y == 0
        a, u = z >= THRESHOLD, error >= NOVELTY_THRESHOLD
        contributions.append(dict(split=split,
            unknown_attack=int(np.count_nonzero(u & attack)),
            attack_and_unknown=int(np.count_nonzero(u & a & attack)),
            unknown_only_attack=int(np.count_nonzero(u & ~a & attack)),
            attack_or_unknown=int(np.count_nonzero((u | a) & attack)),
            unknown_benign=int(np.count_nonzero(u & benign)),
            unknown_only_benign=int(np.count_nonzero(u & ~a & benign)),
            combined_benign=int(np.count_nonzero((u | a) & benign))))
        print(f'rank/novelty diagnostics completed: {split}', flush=True)
    pd.DataFrame(dataset_rows).to_csv(DEST / 'dataset_score_separation.csv', index=False)
    pd.DataFrame(source_rows).to_csv(DEST / 'source_score_separation.csv', index=False)
    pd.DataFrame(contributions).to_csv(DEST / 'novelty_overlap.csv', index=False)

    validation = caches['validation']
    yv, zv = validation['label'], validation['score']
    thresholds = {'current_pooled_validation_fpr_1pct': THRESHOLD}
    for budget in [.001, .005, .02, .05, .10]:
        thresholds[f'pooled_validation_fpr_{budget:g}'] = threshold_at_fpr(yv, zv, budget)
    thresholds.update(best_validation_thresholds(yv, zv))
    operating_rows = []
    macro_rows = []
    for name, threshold in thresholds.items():
        for split, cache in caches.items():
            row = dict(operation=name, split=split, threshold=threshold,
                       **counts(cache['label'], cache['score'], threshold))
            recalls = []
            for code in mappings[split].values():
                mask = (cache['dataset'] == code) & (cache['label'] == 1)
                if mask.any():
                    recalls.append(float(np.mean(cache['score'][mask] >= threshold)))
            row['macro_dataset_attack_recall'] = float(np.mean(recalls))
            operating_rows.append(row)
    pd.DataFrame(operating_rows).to_csv(DEST / 'validation_only_operating_points.csv', index=False)

    # Diagnostic only: dataset is metadata; cannot be inferred reliably on live flows.
    diagnostic_rows = []
    for name, code in mappings['validation'].items():
        mask = validation['dataset'] == code
        threshold = threshold_at_fpr(yv[mask], zv[mask], .01)
        if threshold is None:
            continue
        for split, cache in caches.items():
            if name not in mappings[split]:
                continue
            selected = cache['dataset'] == mappings[split][name]
            diagnostic_rows.append(dict(dataset=name, split=split,
                diagnostic='1pct FPR on this dataset validation benign; no test fitting',
                threshold=threshold,
                **counts(cache['label'][selected], cache['score'][selected], threshold)))
    pd.DataFrame(diagnostic_rows).to_csv(DEST / 'validation_dataset_1pct_diagnostic.csv', index=False)
    (DEST / 'provenance.json').write_text(json.dumps(dict(
        input_config=str(RUN / 'config.json'), score_run_signature=CALIBRATION['signature'],
        model_threshold=THRESHOLD, novelty_threshold=NOVELTY_THRESHOLD,
        threshold_fit_split='validation only', no_new_training=True, no_new_inference=True,
        dataset_thresholds='diagnostic metadata-dependent, not a deployable decision rule'), indent=2))
    verify_saved_reports()
    print('Finished frozen-score audit.', flush=True)


if __name__ == '__main__':
    main()
