"""Memory-safe streaming training, calibration, evaluation, and export for universal NaN-aware XGBoost."""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import xgboost as xgb

from model.base.evaluation import _count_metrics
from .inference import build_autoencoder, load_detector
from .tree_baseline import load_tree, score_tree
from .universal_features import (
    DEFAULT_SUPPORT_FLOOR,
    TRUE_MISSING_INDICATOR_PAIRS,
    UNIVERSAL_NO_BYTES_FEATURES,
    apply_true_missingness,
    batch_weights_from_lookup,
    canonical_family,
    compute_family_weight_lookup,
    evaluation_family,
    infer_zero_byte_threshold,
    select_operating_points,
    ton_nonzero_mask,
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _needed_indicator_columns(feature_names):
    feature_set = set(feature_names)
    return [miss for col, miss in TRUE_MISSING_INDICATOR_PAIRS if col in feature_set]


class StreamingUniversalIterator(xgb.DataIter):
    """Streaming PyArrow-backed DataIter applying NZ-ToN filter and TrueMiss->NaN per batch."""

    def __init__(
        self,
        parquet_path,
        feature_names,
        weight_lookup,
        *,
        zero_byte_threshold,
        filter_ton_zero_bytes=True,
        numeric_clip=None,
        batch_size=250_000,
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path)
        self.feature_names = list(feature_names)
        self.miss_cols = _needed_indicator_columns(self.feature_names)
        extra = ['source_dataset', 'label']
        if filter_ton_zero_bytes:
            if 'numeric__total_bytes' not in self.feature_names:
                extra.append('numeric__total_bytes')
            if 'missing__missingindicator_total_bytes' not in self.miss_cols:
                self.miss_cols.append('missing__missingindicator_total_bytes')
        self.read_columns = list(dict.fromkeys(extra + self.feature_names + self.miss_cols))
        self.weight_lookup = weight_lookup
        self.zero_byte_threshold = zero_byte_threshold
        self.filter_ton_zero_bytes = filter_ton_zero_bytes
        self.numeric_clip = numeric_clip
        self.batch_size = batch_size
        self._pf = None
        self._batches = None

    def reset(self):
        self._pf = pq.ParquetFile(self.parquet_path, memory_map=False)
        self._batches = self._pf.iter_batches(batch_size=self.batch_size, columns=self.read_columns)

    def next(self, input_data):
        for batch in self._batches:
            table = pa.Table.from_batches([batch])
            if self.filter_ton_zero_bytes:
                keep = ton_nonzero_mask(table, self.zero_byte_threshold)
                if not keep.any():
                    continue
                if not keep.all():
                    table = table.filter(pa.array(keep))
            labels = table.column('label').to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            sources = table.column('source_dataset').to_pylist()
            weights = batch_weights_from_lookup(sources, labels.astype(np.int8), self.weight_lookup)
            x = apply_true_missingness(
                table,
                self.feature_names,
                numeric_clip=self.numeric_clip,
                true_missing_to_nan=True,
            )
            input_data(data=x, label=labels, weight=weights, feature_names=self.feature_names)
            return 1
        return 0


def _encode_sources_batch(column, src_to_id, id_to_src):
    """Map an Arrow string column into compact int32 source IDs without retaining Python strings."""
    raw = column.to_numpy(zero_copy_only=False).astype(str)
    codes = np.empty(len(raw), dtype=np.int32)
    for src in pd.unique(raw):
        key = str(src)
        idx = src_to_id.get(key)
        if idx is None:
            idx = len(id_to_src)
            src_to_id[key] = idx
            id_to_src.append(key)
        codes[raw == key] = idx
    return codes


def score_parquet_split(
    parquet_path,
    booster,
    feature_names,
    *,
    numeric_clip=None,
    batch_size=500_000,
):
    """Stream-score a parquet split and return aligned margins, labels, and source IDs + palette."""
    parquet_path = Path(parquet_path)
    miss_cols = _needed_indicator_columns(feature_names)
    cols = list(dict.fromkeys(['source_dataset', 'label'] + list(feature_names) + miss_cols))
    pf = pq.ParquetFile(parquet_path, memory_map=False)
    n_rows = pf.metadata.num_rows
    scores = np.empty(n_rows, dtype=np.float64)
    labels = np.empty(n_rows, dtype=np.int8)
    source_ids = np.empty(n_rows, dtype=np.int32)
    src_to_id, id_to_src = {}, []
    offset = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        table = pa.Table.from_batches([batch])
        x = apply_true_missingness(
            table,
            feature_names,
            numeric_clip=numeric_clip,
            true_missing_to_nan=True,
        )
        end = offset + len(x)
        scores[offset:end] = score_tree(booster, x, feature_names, numeric_clip=numeric_clip, allow_nan=True)
        labels[offset:end] = table.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        source_ids[offset:end] = _encode_sources_batch(table.column('source_dataset'), src_to_id, id_to_src)
        offset = end
    if offset != n_rows:
        raise ValueError(f'Split {parquet_path} yielded {offset} rows; expected {n_rows}')
    return scores, labels, source_ids, id_to_src


def _selection_objective(scores, labels, source_ids, id_to_src):
    """Compute leak-free selection objective balancing macro family F1 and AUROC under low FPR."""
    id_to_fam = {i: evaluation_family(s) for i, s in enumerate(id_to_src)}
    fams = sorted(set(id_to_fam.values()))
    pred = scores >= 0.0
    f1s, aucs, fprs = [], [], []
    for fam in fams:
        valid_ids = np.array([i for i, f in id_to_fam.items() if f == fam], dtype=np.int32)
        m = np.isin(source_ids, valid_ids)
        if not m.any():
            continue
        ym, pm, sm = labels[m], pred[m], scores[m]
        pos, neg = (ym == 1), (ym == 0)
        if pos.any() and neg.any():
            aucs.append(float(roc_auc_score(ym, sm)))
        if neg.any():
            fprs.append(float((pm & neg).sum() / neg.sum()))
        if pos.any():
            tp = int((pm & pos).sum())
            fp = int((pm & neg).sum())
            fn = int((~pm & pos).sum())
            f1s.append((2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    med_fpr = float(np.median(fprs)) if fprs else 1.0
    return {
        'selection_score': mean_auc + 0.5 * mean_f1 - 0.5 * med_fpr,
        'macro_family_auc': mean_auc,
        'macro_family_f1_p05': mean_f1,
        'median_family_fpr_p05': med_fpr,
    }


def _evaluate_split_metrics(scores, labels, source_ids, id_to_src, threshold, include_clean_unseen=False):
    """Compute overall, clean_unseen, and grouped dataset/capture/family metrics."""
    def _counts_for_mask(mask):
        ym = labels[mask]
        pred = (scores[mask] >= threshold).astype(np.uint8)
        counts = np.bincount(2 * ym.astype(np.uint8) + pred, minlength=4)
        res = _count_metrics(counts[:4])
        pos, neg = (ym == 1), (ym == 0)
        res['auroc'] = float(roc_auc_score(ym, scores[mask])) if (pos.any() and neg.any()) else None
        res['threshold'] = float(threshold)
        return res

    overall = _counts_for_mask(np.ones(len(labels), dtype=bool))
    clean_unseen = None
    if include_clean_unseen:
        corrupt_ids = np.array([i for i, s in enumerate(id_to_src) if 'cic-2018' in s.lower()], dtype=np.int32)
        clean_mask = ~np.isin(source_ids, corrupt_ids) if len(corrupt_ids) else np.ones(len(labels), dtype=bool)
        if clean_mask.any():
            clean_unseen = _counts_for_mask(clean_mask)

    groups = []
    for grouping_name, mapper in (('capture', str), ('family', evaluation_family), ('dataset', canonical_family)):
        val_to_ids = defaultdict(list)
        for i, s in enumerate(id_to_src):
            val_to_ids[mapper(s)].append(i)
        for val in sorted(val_to_ids):
            rec = _counts_for_mask(np.isin(source_ids, np.asarray(val_to_ids[val], dtype=np.int32)))
            rec['grouping'] = grouping_name
            rec['value'] = str(val)
            groups.append(rec)
    return {'overall': overall, 'clean_unseen': clean_unseen, 'groups': groups}


def _fit_novelty_autoencoder(train_path, cal_path, feature_names, out_pt, *, numeric_clip=None, seed=42):
    """Fit a compact novelty autoencoder on standardized benign flows and calibrate p99 MSE."""
    torch.manual_seed(seed)
    miss_cols = _needed_indicator_columns(feature_names)
    cols = list(dict.fromkeys(['label'] + list(feature_names) + miss_cols))
    pf = pq.ParquetFile(train_path, memory_map=False)
    samples = []
    target_total = 240_000
    per_batch_cap = max(2_000, target_total // max(pf.num_row_groups, 1))
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        table = pa.Table.from_batches([batch])
        benign = table.column('label').to_numpy(zero_copy_only=False) == 0
        if not benign.any():
            continue
        sub = table.filter(pa.array(benign))
        if len(sub) > per_batch_cap:
            idx = np.linspace(0, len(sub) - 1, per_batch_cap, dtype=np.int64)
            sub = sub.take(pa.array(idx))
        x = apply_true_missingness(sub, feature_names, numeric_clip=numeric_clip, true_missing_to_nan=True)
        samples.append(np.nan_to_num(x, nan=0.0))
        if sum(len(s) for s in samples) >= target_total:
            break
    x_ben = np.vstack(samples)[:target_total].astype(np.float32, copy=False)
    ae = build_autoencoder(len(feature_names))
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    ae.train()
    rng = np.random.default_rng(seed)
    for _epoch in range(5):
        perm = rng.permutation(len(x_ben))
        for start in range(0, len(perm), 4096):
            xb = torch.from_numpy(x_ben[perm[start:start + 4096]])
            opt.zero_grad(set_to_none=True)
            loss = (ae(xb) - xb).square().mean()
            loss.backward()
            opt.step()
    ae.eval()
    torch.save(ae.state_dict(), out_pt)

    # Calibrate 99th percentile MSE on benign calibration flows cleanly.
    pf_cal = pq.ParquetFile(cal_path, memory_map=False)
    errs = []
    with torch.inference_mode():
        for batch in pf_cal.iter_batches(batch_size=500_000, columns=cols):
            table = pa.Table.from_batches([batch])
            benign = table.column('label').to_numpy(zero_copy_only=False) == 0
            if not benign.any():
                continue
            x = apply_true_missingness(table.filter(pa.array(benign)), feature_names, numeric_clip=numeric_clip, true_missing_to_nan=True)
            t = torch.from_numpy(np.nan_to_num(x, nan=0.0))
            errs.append((ae(t) - t).square().mean(1).numpy())
    all_err = np.concatenate(errs)
    return float(np.quantile(all_err, 0.99))


def train_and_evaluate(
    experiment_dir,
    output_dir=None,
    *,
    num_rounds=400,
    max_depth=7,
    colsample_bytree=0.80,
    subsample=0.85,
    min_child_weight=100.0,
    reg_lambda=5.0,
    eta=0.05,
    numeric_clip=None,
    support_floor=DEFAULT_SUPPORT_FLOOR,
    nthread=6,
    seed=42,
):
    """Run full streaming training, selection-only round picking, calibration-only thresholding, and multi-split eval."""
    t_start = time.time()
    exp_dir = Path(experiment_dir)
    out_dir = Path(output_dir) if output_dir else (exp_dir / 'tree_repaired')
    out_dir.mkdir(parents=True, exist_ok=True)
    features_dir = exp_dir / 'features'
    feature_names = list(UNIVERSAL_NO_BYTES_FEATURES)

    train_path = features_dir / 'train.parquet'
    sel_path = features_dir / 'selection.parquet'
    cal_path = features_dir / 'calibration.parquet'

    print(f'[1/5] Streaming training weights & NZ-ToN threshold from {train_path}...', flush=True)
    zb_thr = infer_zero_byte_threshold(train_path)
    weight_lookup, kept_rows = compute_family_weight_lookup(
        train_path,
        filter_ton_zero_bytes=True,
        zero_byte_threshold=zb_thr,
        support_floor=support_floor,
    )
    print(f'      zb_thr={zb_thr:.6f}, kept_train_rows={kept_rows:,}', flush=True)

    train_iter = StreamingUniversalIterator(
        train_path,
        feature_names,
        weight_lookup,
        zero_byte_threshold=zb_thr,
        filter_ton_zero_bytes=True,
        numeric_clip=numeric_clip,
        batch_size=250_000,
    )
    dtrain = xgb.ExtMemQuantileDMatrix(train_iter, missing=np.nan, max_bin=256, nthread=nthread)
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'tree_method': 'hist',
        'max_depth': max_depth,
        'eta': eta,
        'subsample': subsample,
        'colsample_bytree': colsample_bytree,
        'min_child_weight': min_child_weight,
        'reg_lambda': reg_lambda,
        'nthread': nthread,
        'seed': seed,
    }
    print(f'[2/5] Training full streaming XGBoost ({num_rounds} rounds, depth={max_depth}, nclip={numeric_clip})...', flush=True)
    booster = xgb.train(params, dtrain, num_boost_round=num_rounds)
    del dtrain, train_iter
    gc.collect()
    booster.save_model(out_dir / f'model_{num_rounds}.ubj')

    print(f'[3/5] Selecting best round purely on {sel_path}...', flush=True)
    candidates = sorted({r for r in (150, 200, 250, 300, 350, num_rounds) if r <= num_rounds} | {num_rounds})
    miss_cols = _needed_indicator_columns(feature_names)
    sel_cols = list(dict.fromkeys(['source_dataset', 'label'] + feature_names + miss_cols))
    pf_sel = pq.ParquetFile(sel_path, memory_map=False)
    n_sel = pf_sel.metadata.num_rows
    cand_scores = {r: np.empty(n_sel, dtype=np.float64) for r in candidates}
    cand_boosters = {r: booster[:r] for r in candidates}
    y_sel = np.empty(n_sel, dtype=np.int8)
    sel_ids = np.empty(n_sel, dtype=np.int32)
    sel_src_to_id, sel_id_to_src = {}, []
    offset = 0
    for batch in pf_sel.iter_batches(batch_size=500_000, columns=sel_cols):
        table = pa.Table.from_batches([batch])
        x = apply_true_missingness(table, feature_names, numeric_clip=numeric_clip, true_missing_to_nan=True)
        end = offset + len(x)
        for r, sub_bst in cand_boosters.items():
            cand_scores[r][offset:end] = score_tree(sub_bst, x, feature_names, numeric_clip=numeric_clip, allow_nan=True)
        y_sel[offset:end] = table.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        sel_ids[offset:end] = _encode_sources_batch(table.column('source_dataset'), sel_src_to_id, sel_id_to_src)
        offset = end
    sel_history = []
    best_round, best_score_val = candidates[-1], -float('inf')
    for r in candidates:
        stats = _selection_objective(cand_scores[r], y_sel, sel_ids, sel_id_to_src)
        stats['round'] = int(r)
        sel_history.append(stats)
        print(f"      round={r:3d} sel_score={stats['selection_score']:.4f} auc={stats['macro_family_auc']:.4f} f1={stats['macro_family_f1_p05']:.4f} med_fpr={stats['median_family_fpr_p05']:.4f}", flush=True)
        if stats['selection_score'] > best_score_val:
            best_score_val = stats['selection_score']
            best_round = int(r)
    best_booster = cand_boosters[best_round]
    s_sel_best = cand_scores[best_round]
    best_path = out_dir / 'best.ubj'
    best_booster.save_model(best_path)
    del booster, cand_boosters
    for r in candidates:
        if r != best_round:
            del cand_scores[r]
    del cand_scores
    gc.collect()

    print(f'[4/5] Calibrating operating thresholds purely on {cal_path} (best_round={best_round})...', flush=True)
    s_cal, y_cal, cal_ids, cal_id_to_src = score_parquet_split(cal_path, best_booster, feature_names, numeric_clip=numeric_clip)
    cal_sources_str = np.asarray(cal_id_to_src, dtype=object)[cal_ids]
    operating_points = select_operating_points(s_cal, y_cal, cal_sources_str)
    del cal_sources_str
    print(f'      operating_points={operating_points}', flush=True)

    # Export complete load_detector-compatible bundle.
    bundle_dir = out_dir / 'final_model'
    bundle_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, bundle_dir / 'classifier.ubj')
    shutil.copy2(exp_dir / 'preprocessor.joblib', bundle_dir / 'preprocessor.joblib')
    shutil.copy2(exp_dir / 'preprocessor.json', bundle_dir / 'preprocessor.json')
    novelty_thr = _fit_novelty_autoencoder(train_path, cal_path, feature_names, bundle_dir / 'novelty.pt', numeric_clip=numeric_clip, seed=seed)
    hashes = {
        name: _sha256(bundle_dir / name)
        for name in ('classifier.ubj', 'novelty.pt', 'preprocessor.joblib', 'preprocessor.json')
    }
    contract = {
        'contract_version': 3,
        'alert_policy': 'classifier_only',
        'measurement_policy': 'explicit_profile_v1',
        'feature_profile': 'reliable_log_bytes',
        'classifier_backend': 'xgboost',
        'classifier_architecture': 'mlp',
        'model_features': feature_names,
        'numeric_clip': numeric_clip,
        'allow_nan': True,
        'true_missing_to_nan': True,
        'allow_unreliable_byte_flows': True,
        'zero_byte_threshold': zb_thr,
        'threshold': float(operating_points['optimal_balanced']),
        'operating_points': operating_points,
        'novelty_threshold': float(novelty_thr),
        'artifact_sha256': hashes,
    }
    (bundle_dir / 'contract.json').write_text(json.dumps(contract, indent=2), encoding='utf-8')
    load_detector(bundle_dir)

    print('[5/5] Evaluating frozen best model across calibration, test, unseen_diagnostic, external_test...', flush=True)
    evaluations = defaultdict(dict)
    precomputed = [
        ('calibration', (s_cal, y_cal, cal_ids, cal_id_to_src), False),
        ('selection', (s_sel_best, y_sel, sel_ids, sel_id_to_src), False),
    ]
    for split_name, (scores_sp, y_sp, ids_sp, palette_sp), inc_clean in precomputed:
        for op_name, thr in operating_points.items():
            evaluations[op_name][split_name] = _evaluate_split_metrics(
                scores_sp, y_sp, ids_sp, palette_sp, thr, include_clean_unseen=inc_clean
            )
    del precomputed, s_cal, y_cal, cal_ids, s_sel_best, y_sel, sel_ids
    gc.collect()
    for split_name, filename, inc_clean in (
        ('test', 'test.parquet', False),
        ('unseen_diagnostic', 'diagnostic.parquet', True),
        ('external_test', 'external_test.parquet', False),
    ):
        scores_sp, y_sp, ids_sp, palette_sp = score_parquet_split(
            features_dir / filename, best_booster, feature_names, numeric_clip=numeric_clip
        )
        for op_name, thr in operating_points.items():
            evaluations[op_name][split_name] = _evaluate_split_metrics(
                scores_sp, y_sp, ids_sp, palette_sp, thr, include_clean_unseen=inc_clean
            )
        del scores_sp, y_sp, ids_sp, palette_sp
        gc.collect()

    summary = {
        'model_path': str(best_path),
        'bundle_dir': str(bundle_dir),
        'best_rounds': best_round,
        'max_rounds': num_rounds,
        'params': params,
        'numeric_clip': numeric_clip,
        'kept_train_rows': kept_rows,
        'zero_byte_threshold': zb_thr,
        'support_floor': support_floor,
        'feature_names': feature_names,
        'selection_history': sel_history,
        'operating_points': operating_points,
        'evaluations': dict(evaluations),
        'elapsed_seconds': round(time.time() - t_start, 2),
    }
    eval_path = out_dir / 'evaluation_results.json'
    eval_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Completed in {summary["elapsed_seconds"]}s -> {eval_path}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', default='model/neural/output/data_repair_v2')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--num-rounds', type=int, default=400)
    parser.add_argument('--max-depth', type=int, default=7)
    parser.add_argument('--nthread', type=int, default=6)
    args = parser.parse_args()
    train_and_evaluate(
        args.experiment_dir,
        args.output_dir,
        num_rounds=args.num_rounds,
        max_depth=args.max_depth,
        nthread=args.nthread,
    )


if __name__ == '__main__':
    main()
