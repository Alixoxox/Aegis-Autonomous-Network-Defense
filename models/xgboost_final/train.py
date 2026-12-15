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

from models.base_logistic.evaluation import _count_metrics
from models.xgboost_final.tree_utils import load_tree, score_tree
from models.neural.pipeline.core.universal_features import (
    CORRUPT_CAPTURE_PATTERNS,
    DEFAULT_MAX_WEIGHT_RATIO,
    DEFAULT_SUPPORT_FLOOR,
    TRUE_MISSING_INDICATOR_PAIRS,
    UNIVERSAL_PROTO_BUCKET_COLUMNS,
    apply_true_missingness,
    batch_weights_from_lookup,
    canonical_family,
    compute_family_weight_lookup,
    evaluation_family,
    extract_protocol_labels,
    infer_zero_byte_threshold,
    is_corrupt_source,
    resolve_universal_features,
    select_operating_points,
    ton_nonzero_mask,
    weighted_fpr_threshold,
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cleanup_dmatrix_cache(target_dir=None):
    """Safely remove orphaned XGBoost external-memory gradient index page files."""
    base = Path(target_dir or ".")
    for pattern in ("DMatrix-*.gradient_index.page", "*.page"):
        for path in base.glob(pattern):
            try:
                if path.is_file():
                    path.unlink(missing_ok=True)
            except OSError:
                pass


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
        weight_by_protocol=False,
        numeric_clip=None,
        batch_size=250_000,
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path)
        self.feature_names = list(feature_names)
        self.weight_by_protocol = bool(weight_by_protocol)
        self.miss_cols = _needed_indicator_columns(self.feature_names)
        extra = ['source_dataset', 'label']
        if self.weight_by_protocol:
            extra.extend(col for _lbl, col in UNIVERSAL_PROTO_BUCKET_COLUMNS)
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
            protos = extract_protocol_labels(table) if self.weight_by_protocol else None
            weights = batch_weights_from_lookup(sources, labels.astype(np.int8), self.weight_lookup, protos=protos)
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


def _eval_read_columns(feature_names, include_ton_filter):
    miss_cols = _needed_indicator_columns(feature_names)
    extra = ['source_dataset', 'label']
    if include_ton_filter:
        if 'numeric__total_bytes' not in feature_names:
            extra.append('numeric__total_bytes')
        if 'missing__missingindicator_total_bytes' not in miss_cols:
            miss_cols.append('missing__missingindicator_total_bytes')
    return list(dict.fromkeys(extra + list(feature_names) + miss_cols))


def _filter_eval_table(table, *, zero_byte_threshold=None, filter_ton_zero_bytes=False, exclude_corrupt=False):
    """Apply optional ToN zero-byte and known-corrupt capture masks without dropping original files."""
    keep = np.ones(len(table), dtype=bool)
    if filter_ton_zero_bytes and zero_byte_threshold is not None:
        keep &= ton_nonzero_mask(table, zero_byte_threshold)
    if exclude_corrupt:
        sources = table.column('source_dataset').to_pylist()
        keep &= ~is_corrupt_source(sources, patterns=CORRUPT_CAPTURE_PATTERNS)
    if keep.all():
        return table
    if not keep.any():
        return None
    return table.filter(pa.array(keep))


def score_parquet_split(
    parquet_path,
    booster,
    feature_names,
    *,
    numeric_clip=None,
    batch_size=500_000,
    filter_ton_zero_bytes=False,
    zero_byte_threshold=None,
    exclude_corrupt=False,
):
    """Stream-score a parquet split and return aligned margins, labels, and source IDs + palette."""
    parquet_path = Path(parquet_path)
    use_ton = bool(filter_ton_zero_bytes and zero_byte_threshold is not None)
    cols = _eval_read_columns(feature_names, use_ton)
    pf = pq.ParquetFile(parquet_path, memory_map=False)
    n_rows = pf.metadata.num_rows
    filtered_mode = use_ton or exclude_corrupt
    src_to_id, id_to_src = {}, []

    if not filtered_mode:
        scores = np.empty(n_rows, dtype=np.float64)
        labels = np.empty(n_rows, dtype=np.int8)
        source_ids = np.empty(n_rows, dtype=np.int32)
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

    score_chunks, label_chunks, id_chunks = [], [], []
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        table = _filter_eval_table(
            pa.Table.from_batches([batch]),
            zero_byte_threshold=zero_byte_threshold,
            filter_ton_zero_bytes=use_ton,
            exclude_corrupt=exclude_corrupt,
        )
        if table is None:
            continue
        x = apply_true_missingness(
            table,
            feature_names,
            numeric_clip=numeric_clip,
            true_missing_to_nan=True,
        )
        score_chunks.append(score_tree(booster, x, feature_names, numeric_clip=numeric_clip, allow_nan=True))
        label_chunks.append(table.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False))
        id_chunks.append(_encode_sources_batch(table.column('source_dataset'), src_to_id, id_to_src))
    if not score_chunks:
        raise ValueError(f'Split {parquet_path} left zero rows after filtering')
    return (
        np.concatenate(score_chunks),
        np.concatenate(label_chunks),
        np.concatenate(id_chunks),
        id_to_src,
    )


def _selection_objective(scores, labels, source_ids, id_to_src):
    """Compute leak-free selection objective using macro AUROC and source-balanced low-FPR F1."""
    id_to_fam = {i: evaluation_family(s) for i, s in enumerate(id_to_src)}
    fams = sorted(set(id_to_fam.values()))
    src_fams = np.array([id_to_fam[int(i)] for i in source_ids], dtype=object)
    sel_thr = float(weighted_fpr_threshold(scores, labels, src_fams, max_fpr=0.02)) if (labels == 0).any() else 0.0
    pred_low = scores >= sel_thr
    pred_p05 = scores >= 0.0

    def _rates(ym, pm):
        pos, neg = (ym == 1), (ym == 0)
        fpr = float((pm & neg).sum() / neg.sum()) if neg.any() else None
        if pos.any():
            tp = int((pm & pos).sum())
            fp = int((pm & neg).sum())
            fn = int((~pm & pos).sum())
            f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        else:
            f1 = None
        return f1, fpr

    aucs, f1s_low, fprs_low, f1s_p05, fprs_p05 = [], [], [], [], []
    for fam in fams:
        valid_ids = np.array([i for i, f in id_to_fam.items() if f == fam], dtype=np.int32)
        m = np.isin(source_ids, valid_ids)
        if not m.any():
            continue
        ym, sm = labels[m], scores[m]
        if (ym == 1).any() and (ym == 0).any():
            aucs.append(float(roc_auc_score(ym, sm)))
        f1_l, fpr_l = _rates(ym, pred_low[m])
        f1_0, fpr_0 = _rates(ym, pred_p05[m])
        if f1_l is not None:
            f1s_low.append(f1_l)
        if fpr_l is not None:
            fprs_low.append(fpr_l)
        if f1_0 is not None:
            f1s_p05.append(f1_0)
        if fpr_0 is not None:
            fprs_p05.append(fpr_0)

    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    mean_f1_low = float(np.mean(f1s_low)) if f1s_low else 0.0
    bal_fpr_low = float(np.mean(fprs_low)) if fprs_low else 1.0
    med_fpr_low = float(np.median(fprs_low)) if fprs_low else 1.0
    mean_f1_p05 = float(np.mean(f1s_p05)) if f1s_p05 else 0.0
    med_fpr_p05 = float(np.median(fprs_p05)) if fprs_p05 else 1.0
    return {
        'selection_score': mean_auc + 0.5 * mean_f1_low - 0.5 * bal_fpr_low,
        'macro_family_auc': mean_auc,
        'macro_family_f1_low_fpr': mean_f1_low,
        'macro_balanced_fpr_low_fpr': bal_fpr_low,
        'median_family_fpr_low_fpr': med_fpr_low,
        'selection_threshold': sel_thr,
        'macro_family_f1_p05': mean_f1_p05,
        'median_family_fpr_p05': med_fpr_p05,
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
    curated_clean_unseen = None
    if include_clean_unseen:
        corrupt_ids = np.array([i for i, s in enumerate(id_to_src) if 'cic-2018' in s.lower()], dtype=np.int32)
        clean_mask = ~np.isin(source_ids, corrupt_ids) if len(corrupt_ids) else np.ones(len(labels), dtype=bool)
        if clean_mask.any():
            clean_unseen = _counts_for_mask(clean_mask)
        curated_bad = is_corrupt_source(id_to_src)
        curated_ids = np.array([i for i, bad in enumerate(curated_bad) if bad], dtype=np.int32)
        curated_mask = ~np.isin(source_ids, curated_ids) if len(curated_ids) else np.ones(len(labels), dtype=bool)
        if curated_mask.any():
            curated_clean_unseen = _counts_for_mask(curated_mask)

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
    return {
        'overall': overall,
        'clean_unseen': clean_unseen,
        'curated_clean_unseen': curated_clean_unseen,
        'groups': groups,
    }


def _fit_novelty_autoencoder(
    train_path,
    cal_path,
    feature_names,
    out_pt,
    *,
    numeric_clip=None,
    novelty_clip=10.0,
    seed=42,
    zero_byte_threshold=None,
    filter_cal_ton_zero_bytes=False,
    exclude_corrupt_cal=False,
):
    """Fit a compact novelty autoencoder on standardized benign flows and calibrate p99 MSE."""
    torch.manual_seed(seed)
    ae_clip = novelty_clip if novelty_clip is not None else numeric_clip
    use_ton = bool(filter_cal_ton_zero_bytes and zero_byte_threshold is not None)
    cols = _eval_read_columns(feature_names, use_ton)
    pf = pq.ParquetFile(train_path, memory_map=False)
    samples = []
    target_total = 240_000
    per_batch_cap = max(2_000, target_total // max(pf.num_row_groups, 1))
    for batch in pf.iter_batches(batch_size=250_000, columns=cols):
        table = _filter_eval_table(
            pa.Table.from_batches([batch]),
            zero_byte_threshold=zero_byte_threshold,
            filter_ton_zero_bytes=use_ton,
            exclude_corrupt=False,
        )
        if table is None:
            continue
        benign = table.column('label').to_numpy(zero_copy_only=False) == 0
        if not benign.any():
            continue
        sub = table.filter(pa.array(benign))
        if len(sub) > per_batch_cap:
            idx = np.linspace(0, len(sub) - 1, per_batch_cap, dtype=np.int64)
            sub = sub.take(pa.array(idx))
        x = apply_true_missingness(sub, feature_names, numeric_clip=ae_clip, true_missing_to_nan=True)
        samples.append(np.nan_to_num(x, nan=0.0))
        if sum(len(s) for s in samples) >= target_total:
            break
    if not samples:
        raise ValueError(f'Novelty autoencoder found zero benign rows in {train_path}')
    x_ben = np.vstack(samples)[:target_total].astype(np.float32, copy=False)
    from models.neural.pipeline.core.inference import build_autoencoder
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
            table = _filter_eval_table(
                pa.Table.from_batches([batch]),
                zero_byte_threshold=zero_byte_threshold,
                filter_ton_zero_bytes=bool(filter_cal_ton_zero_bytes and zero_byte_threshold is not None),
                exclude_corrupt=exclude_corrupt_cal,
            )
            if table is None:
                continue
            benign = table.column('label').to_numpy(zero_copy_only=False) == 0
            if not benign.any():
                continue
            x = apply_true_missingness(table.filter(pa.array(benign)), feature_names, numeric_clip=ae_clip, true_missing_to_nan=True)
            t = torch.from_numpy(np.nan_to_num(x, nan=0.0))
            errs.append((ae(t) - t).square().mean(1).numpy())
    all_err = np.concatenate(errs)
    return float(np.quantile(all_err, 0.99)), ae


def _evaluate_novelty_split(
    parquet_path,
    ae,
    novelty_threshold,
    feature_names,
    *,
    numeric_clip=None,
    novelty_clip=10.0,
    batch_size=500_000,
    filter_ton_zero_bytes=False,
    zero_byte_threshold=None,
    exclude_corrupt=False,
):
    """Stream-evaluate novelty autoencoder benign FPR and unknown trigger rates."""
    ae_clip = novelty_clip if novelty_clip is not None else numeric_clip
    use_ton = bool(filter_ton_zero_bytes and zero_byte_threshold is not None)
    cols = _eval_read_columns(feature_names, use_ton)
    pf = pq.ParquetFile(parquet_path, memory_map=False)
    ben_tot = ben_unk = atk_tot = atk_unk = 0
    ae.eval()
    with torch.inference_mode():
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            table = _filter_eval_table(
                pa.Table.from_batches([batch]),
                zero_byte_threshold=zero_byte_threshold,
                filter_ton_zero_bytes=use_ton,
                exclude_corrupt=exclude_corrupt,
            )
            if table is None:
                continue
            x = apply_true_missingness(table, feature_names, numeric_clip=ae_clip, true_missing_to_nan=True)
            t = torch.from_numpy(np.nan_to_num(x, nan=0.0))
            unk = ((ae(t) - t).square().mean(1).numpy() >= novelty_threshold)
            y = table.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
            neg = y == 0
            pos = y == 1
            ben_tot += int(neg.sum())
            ben_unk += int((unk & neg).sum())
            atk_tot += int(pos.sum())
            atk_unk += int((unk & pos).sum())
    tot = ben_tot + atk_tot
    return {
        'rows': tot,
        'benign_rows': ben_tot,
        'attack_rows': atk_tot,
        'benign_unknown_rate': float(ben_unk / ben_tot) if ben_tot else None,
        'attack_unknown_rate': float(atk_unk / atk_tot) if atk_tot else None,
        'overall_unknown_rate': float((ben_unk + atk_unk) / tot) if tot else None,
        'threshold': float(novelty_threshold),
    }


def _print_selection_stats(stats):
    """Print one standardized selection checkpoint summary line."""
    print(
        f"      round={stats['round']:3d} sel_score={stats['selection_score']:.4f} auc={stats['macro_family_auc']:.4f} f1_low={stats['macro_family_f1_low_fpr']:.4f} bal_fpr={stats['macro_balanced_fpr_low_fpr']:.4f}",
        flush=True,
    )


def _score_selection_checkpoint(
    sel_path,
    booster,
    round_num,
    feature_names,
    *,
    numeric_clip=None,
    filter_ton_zero_bytes=False,
    zero_byte_threshold=None,
    exclude_corrupt=False,
):
    """Score one booster checkpoint on selection.parquet and compute its leak-free objective."""
    s_sel, y_sel, sel_ids, sel_id_to_src = score_parquet_split(
        sel_path,
        booster,
        feature_names,
        numeric_clip=numeric_clip,
        filter_ton_zero_bytes=filter_ton_zero_bytes,
        zero_byte_threshold=zero_byte_threshold,
        exclude_corrupt=exclude_corrupt,
    )
    stats = _selection_objective(s_sel, y_sel, sel_ids, sel_id_to_src)
    stats['round'] = int(round_num)
    _print_selection_stats(stats)
    return stats, s_sel, y_sel, sel_ids, sel_id_to_src


def _select_best_round(
    sel_path,
    booster,
    candidates,
    feature_names,
    *,
    numeric_clip=None,
    filter_ton_zero_bytes=False,
    zero_byte_threshold=None,
    exclude_corrupt=False,
):
    """Score candidate boosting prefixes on selection.parquet and return best round + history."""
    use_ton = bool(filter_ton_zero_bytes and zero_byte_threshold is not None)
    cols = _eval_read_columns(feature_names, use_ton)
    pf_sel = pq.ParquetFile(sel_path, memory_map=False)
    cand_boosters = {r: booster[:r] for r in candidates}
    score_chunks = {r: [] for r in candidates}
    y_chunks, id_chunks = [], []
    sel_src_to_id, sel_id_to_src = {}, []
    for batch in pf_sel.iter_batches(batch_size=500_000, columns=cols):
        table = _filter_eval_table(
            pa.Table.from_batches([batch]),
            zero_byte_threshold=zero_byte_threshold,
            filter_ton_zero_bytes=use_ton,
            exclude_corrupt=exclude_corrupt,
        )
        if table is None:
            continue
        x = apply_true_missingness(table, feature_names, numeric_clip=numeric_clip, true_missing_to_nan=True)
        for r, sub_bst in cand_boosters.items():
            score_chunks[r].append(score_tree(sub_bst, x, feature_names, numeric_clip=numeric_clip, allow_nan=True))
        y_chunks.append(table.column('label').to_numpy(zero_copy_only=False).astype(np.int8, copy=False))
        id_chunks.append(_encode_sources_batch(table.column('source_dataset'), sel_src_to_id, sel_id_to_src))
    if not y_chunks:
        raise ValueError(f'Selection split {sel_path} left zero rows after filtering')
    y_sel = np.concatenate(y_chunks)
    sel_ids = np.concatenate(id_chunks)
    cand_scores = {r: np.concatenate(score_chunks[r]) for r in candidates}
    sel_history = []
    best_round, best_score_val = candidates[-1], -float('inf')
    for r in candidates:
        stats = _selection_objective(cand_scores[r], y_sel, sel_ids, sel_id_to_src)
        stats['round'] = int(r)
        sel_history.append(stats)
        _print_selection_stats(stats)
        if stats['selection_score'] > best_score_val:
            best_score_val = stats['selection_score']
            best_round = int(r)
    return best_round, cand_boosters[best_round], cand_scores[best_round], y_sel, sel_ids, sel_id_to_src, sel_history


def _train_chunked_early_stopping(
    dtrain,
    params,
    initial_booster,
    *,
    num_rounds,
    checkpoint_step,
    patience,
    min_delta,
    out_dir,
    sel_path,
    feature_names,
    numeric_clip,
    filter_eval_ton_zero_bytes,
    zb_thr,
    exclude_corrupt_eval,
):
    """Continue or train XGBoost in checkpoints, saving and stopping on selection_score."""
    best_path = out_dir / 'best.ubj'
    booster = initial_booster
    start_round = int(booster.num_boosted_rounds()) if booster is not None else 0
    if num_rounds <= start_round:
        raise ValueError(f'num_rounds ({num_rounds}) must exceed start_round ({start_round}) when continuing')

    sel_history = []
    best_round = start_round
    best_score_val = -float('inf')
    last_eval = None
    if booster is not None:
        stats, s_sel, y_sel, sel_ids, sel_id_to_src = _score_selection_checkpoint(
            sel_path,
            booster,
            start_round,
            feature_names,
            numeric_clip=numeric_clip,
            filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
            zero_byte_threshold=zb_thr,
            exclude_corrupt=exclude_corrupt_eval,
        )
        sel_history.append(stats)
        best_score_val = float(stats['selection_score'])
        last_eval = (start_round, s_sel, y_sel, sel_ids, sel_id_to_src)
        booster.save_model(best_path)

    current_round = start_round
    stale_steps = 0
    stopped_early = False
    step = int(checkpoint_step) if int(checkpoint_step) > 0 else (num_rounds - start_round)
    while current_round < num_rounds:
        chunk = min(step, num_rounds - current_round)
        booster = xgb.train(params, dtrain, num_boost_round=chunk, xgb_model=booster)
        current_round = int(booster.num_boosted_rounds())
        booster.save_model(out_dir / f'model_{current_round}.ubj')
        stats, s_sel, y_sel, sel_ids, sel_id_to_src = _score_selection_checkpoint(
            sel_path,
            booster,
            current_round,
            feature_names,
            numeric_clip=numeric_clip,
            filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
            zero_byte_threshold=zb_thr,
            exclude_corrupt=exclude_corrupt_eval,
        )
        sel_history.append(stats)
        last_eval = (current_round, s_sel, y_sel, sel_ids, sel_id_to_src)
        if stats['selection_score'] > best_score_val + float(min_delta):
            best_score_val = float(stats['selection_score'])
            best_round = current_round
            booster.save_model(best_path)
            stale_steps = 0
        else:
            stale_steps += 1
            if int(patience) > 0 and stale_steps >= int(patience):
                stopped_early = True
                print(
                    f'      Early stopping at round={current_round}: best_round={best_round} '
                    f'(sel_score={best_score_val:.4f}) after {stale_steps} stale checkpoints',
                    flush=True,
                )
                break

    del booster
    gc.collect()
    best_booster = load_tree(best_path)
    if last_eval is not None and last_eval[0] == best_round:
        _, s_sel_best, y_sel, sel_ids, sel_id_to_src = last_eval
    else:
        _, s_sel_best, y_sel, sel_ids, sel_id_to_src = _score_selection_checkpoint(
            sel_path,
            best_booster,
            best_round,
            feature_names,
            numeric_clip=numeric_clip,
            filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
            zero_byte_threshold=zb_thr,
            exclude_corrupt=exclude_corrupt_eval,
        )
    return best_round, best_booster, s_sel_best, y_sel, sel_ids, sel_id_to_src, sel_history, stopped_early


def train_and_evaluate(
    experiment_dir,
    output_dir=None,
    *,
    feature_set='behavioral_21',
    drop_src_port=False,
    num_rounds=400,
    max_depth=7,
    colsample_bytree=0.80,
    subsample=0.85,
    min_child_weight=100.0,
    reg_lambda=5.0,
    eta=0.05,
    numeric_clip=None,
    novelty_clip=10.0,
    support_floor=DEFAULT_SUPPORT_FLOOR,
    max_weight_ratio=DEFAULT_MAX_WEIGHT_RATIO,
    balance_protocol=True,
    balance_class_mass=True,
    attack_mass_share=0.70,
    cap_anchor='median',
    nthread=6,
    seed=42,
    filter_eval_ton_zero_bytes=True,
    exclude_corrupt_eval=True,
    reuse_booster_path=None,
    continue_from_path=None,
    checkpoint_step=50,
    patience=0,
    min_delta=1e-4,
    threshold_policy='optimal_flow_balanced',
    enable_behavioral_guardrail=True,
):
    """Run full streaming training, clean selection-only round picking, calibration-only thresholding, and multi-split eval."""
    if reuse_booster_path is not None and continue_from_path is not None:
        raise ValueError('Cannot specify both reuse_booster_path and continue_from_path')
    t_start = time.time()
    exp_dir = Path(experiment_dir)
    out_dir = Path(output_dir) if output_dir else (exp_dir / 'tree_repaired')
    out_dir.mkdir(parents=True, exist_ok=True)
    features_dir = exp_dir / 'features'
    feature_names = list(resolve_universal_features(feature_set, drop_src_port=drop_src_port))

    train_path = features_dir / 'train.parquet'
    sel_path = features_dir / 'selection.parquet'
    cal_path = features_dir / 'calibration.parquet'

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

    print(f'[1/5] Inferring NZ-ToN threshold from {train_path}...', flush=True)
    zb_thr = infer_zero_byte_threshold(train_path)
    best_path = out_dir / 'best.ubj'
    stopped_early = False
    if reuse_booster_path is not None:
        booster = load_tree(reuse_booster_path)
        num_rounds = int(booster.num_boosted_rounds())
        existing_eval = out_dir / 'evaluation_results.json'
        kept_rows = json.loads(existing_eval.read_text(encoding='utf-8')).get('kept_train_rows') if existing_eval.exists() else None
        print(f'[2/5] Reusing existing booster {reuse_booster_path} ({num_rounds} rounds), zb_thr={zb_thr:.6f}...', flush=True)
        print(
            f'[3/5] Selecting best round purely on {sel_path} '
            f'(filter_ton={filter_eval_ton_zero_bytes}, exclude_corrupt={exclude_corrupt_eval})...',
            flush=True,
        )
        candidates = sorted({r for r in (150, 200, 250, 300, 350, num_rounds) if r <= num_rounds} | {num_rounds})
        best_round, best_booster, s_sel_best, y_sel, sel_ids, sel_id_to_src, sel_history = _select_best_round(
            sel_path,
            booster,
            candidates,
            feature_names,
            numeric_clip=numeric_clip,
            filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
            zero_byte_threshold=zb_thr,
            exclude_corrupt=exclude_corrupt_eval,
        )
        best_booster.save_model(best_path)
        del booster
        gc.collect()
    else:
        weight_lookup, kept_rows = compute_family_weight_lookup(
            train_path,
            filter_ton_zero_bytes=True,
            zero_byte_threshold=zb_thr,
            support_floor=support_floor,
            max_weight_ratio=max_weight_ratio,
            weight_by_protocol=balance_protocol,
            balance_class_mass=balance_class_mass,
            attack_mass_share=attack_mass_share,
            cap_anchor=cap_anchor,
        )
        print(
            f'      zb_thr={zb_thr:.6f}, kept_train_rows={kept_rows:,}, '
            f'features={len(feature_names)} ({feature_set}), balance_protocol={balance_protocol}, '
            f'balance_class_mass={balance_class_mass}, attack_mass_share={attack_mass_share:.2f}, '
            f'novelty_clip={novelty_clip}, cap_anchor={cap_anchor}',
            flush=True,
        )
        train_iter = StreamingUniversalIterator(
            train_path,
            feature_names,
            weight_lookup,
            zero_byte_threshold=zb_thr,
            filter_ton_zero_bytes=True,
            weight_by_protocol=balance_protocol,
            numeric_clip=numeric_clip,
            batch_size=250_000,
        )
        dtrain = None
        try:
            dtrain = xgb.ExtMemQuantileDMatrix(train_iter, missing=np.nan, max_bin=256, nthread=nthread)
            initial_booster = load_tree(continue_from_path) if continue_from_path is not None else None
            if initial_booster is not None or int(patience) > 0:
                start_r = int(initial_booster.num_boosted_rounds()) if initial_booster is not None else 0
                print(
                    f'[2/5 & 3/5] Chunked streaming XGBoost ({start_r} -> <= {num_rounds} rounds, '
                    f'step={checkpoint_step}, patience={patience}, depth={max_depth}, nclip={numeric_clip})...',
                    flush=True,
                )
                best_round, best_booster, s_sel_best, y_sel, sel_ids, sel_id_to_src, sel_history, stopped_early = _train_chunked_early_stopping(
                    dtrain,
                    params,
                    initial_booster,
                    num_rounds=num_rounds,
                    checkpoint_step=checkpoint_step,
                    patience=patience,
                    min_delta=min_delta,
                    out_dir=out_dir,
                    sel_path=sel_path,
                    feature_names=feature_names,
                    numeric_clip=numeric_clip,
                    filter_eval_ton_zero_bytes=filter_eval_ton_zero_bytes,
                    zb_thr=zb_thr,
                    exclude_corrupt_eval=exclude_corrupt_eval,
                )
            else:
                print(f'[2/5] Training full streaming XGBoost ({num_rounds} rounds, depth={max_depth}, nclip={numeric_clip})...', flush=True)
                booster = xgb.train(params, dtrain, num_boost_round=num_rounds)
                booster.save_model(out_dir / f'model_{num_rounds}.ubj')
                print(
                    f'[3/5] Selecting best round purely on {sel_path} '
                    f'(filter_ton={filter_eval_ton_zero_bytes}, exclude_corrupt={exclude_corrupt_eval})...',
                    flush=True,
                )
                candidates = sorted({r for r in (150, 200, 250, 300, 350, num_rounds) if r <= num_rounds} | {num_rounds})
                best_round, best_booster, s_sel_best, y_sel, sel_ids, sel_id_to_src, sel_history = _select_best_round(
                    sel_path,
                    booster,
                    candidates,
                    feature_names,
                    numeric_clip=numeric_clip,
                    filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
                    zero_byte_threshold=zb_thr,
                    exclude_corrupt=exclude_corrupt_eval,
                )
                best_booster.save_model(best_path)
                del booster
        finally:
            if dtrain is not None:
                del dtrain
            del train_iter
            gc.collect()
            _cleanup_dmatrix_cache()

    print(
        f'[4/5] Calibrating operating thresholds purely on {cal_path} '
        f'(best_round={best_round}, filter_ton={filter_eval_ton_zero_bytes}, exclude_corrupt={exclude_corrupt_eval})...',
        flush=True,
    )
    s_cal, y_cal, cal_ids, cal_id_to_src = score_parquet_split(
        cal_path,
        best_booster,
        feature_names,
        numeric_clip=numeric_clip,
        filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
        zero_byte_threshold=zb_thr,
        exclude_corrupt=exclude_corrupt_eval,
    )
    cal_sources_str = np.asarray(cal_id_to_src, dtype=object)[cal_ids]
    operating_points = select_operating_points(s_cal, y_cal, cal_sources_str)
    del cal_sources_str
    print(f'      operating_points={operating_points}', flush=True)

    # Export complete load_detector-compatible bundle with honest universal_true_missing / gbtree metadata.
    bundle_dir = out_dir / 'final_model'
    bundle_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, bundle_dir / 'classifier.ubj')
    shutil.copy2(exp_dir / 'preprocessor.joblib', bundle_dir / 'preprocessor.joblib')
    shutil.copy2(exp_dir / 'preprocessor.json', bundle_dir / 'preprocessor.json')
    novelty_thr, ae_model = _fit_novelty_autoencoder(
        train_path,
        cal_path,
        feature_names,
        bundle_dir / 'novelty.pt',
        numeric_clip=numeric_clip,
        novelty_clip=novelty_clip,
        seed=seed,
        zero_byte_threshold=zb_thr,
        filter_cal_ton_zero_bytes=filter_eval_ton_zero_bytes,
        exclude_corrupt_cal=exclude_corrupt_eval,
    )
    hashes = {
        name: _sha256(bundle_dir / name)
        for name in ('classifier.ubj', 'novelty.pt', 'preprocessor.joblib', 'preprocessor.json')
    }
    selected_thr = float(
        operating_points.get(
            threshold_policy,
            operating_points.get('macro_median_5pct_fpr', operating_points['optimal_flow_balanced'])
        )
    )
    guardrail_spec = {
        'enabled': True,
        'low_threshold': -2.0,
        'protocol_feature': 'protocol__protocol_tcp',
        'fwd_packet_fraction_max': -0.7,
        'raw_fwd_packet_fraction_max': 0.25,
        'duration_max': 0.0,
        'exclude_dst_ports': [445],
        'exclude_src_ports': [80, 443],
    } if enable_behavioral_guardrail else {'enabled': False}
    contract = {
        'contract_version': 3,
        'alert_policy': 'classifier_only',
        'measurement_policy': 'explicit_profile_v1',
        'feature_profile': 'universal_true_missing',
        'classifier_backend': 'xgboost',
        'classifier_architecture': 'gbtree',
        'model_features': feature_names,
        'numeric_clip': numeric_clip,
        'novelty_numeric_clip': novelty_clip,
        'allow_nan': True,
        'true_missing_to_nan': True,
        'allow_unreliable_byte_flows': True,
        'zero_byte_threshold': zb_thr,
        'mask_zero_bytes': True,
        'threshold': selected_thr,
        'behavioral_guardrail': guardrail_spec,
        'operating_points': operating_points,
        'novelty_threshold': float(novelty_thr),
        'artifact_sha256': hashes,
    }
    (bundle_dir / 'contract.json').write_text(json.dumps(contract, indent=2), encoding='utf-8')
    from models.xgboost_final.inference import load_detector
    load_detector(bundle_dir)

    print('[5/5] Evaluating frozen best model & novelty AE across all splits...', flush=True)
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
        if split_name in ('test', 'unseen_diagnostic') and filter_eval_ton_zero_bytes:
            flt_scores, flt_y, flt_ids, flt_palette = score_parquet_split(
                features_dir / filename,
                best_booster,
                feature_names,
                numeric_clip=numeric_clip,
                filter_ton_zero_bytes=True,
                zero_byte_threshold=zb_thr,
                exclude_corrupt=(exclude_corrupt_eval if split_name == 'unseen_diagnostic' else False),
            )
            for op_name, thr in operating_points.items():
                flt_eval = _evaluate_split_metrics(
                    flt_scores, flt_y, flt_ids, flt_palette, thr, include_clean_unseen=False
                )
                if split_name == 'test':
                    evaluations[op_name]['test']['ton_filtered'] = flt_eval['overall']
                    evaluations[op_name]['test']['ton_filtered_groups'] = flt_eval['groups']
                else:
                    evaluations[op_name]['unseen_diagnostic']['ton_filtered'] = flt_eval['overall']
                    evaluations[op_name]['unseen_diagnostic']['ton_filtered_groups'] = flt_eval['groups']
            del flt_scores, flt_y, flt_ids, flt_palette
            gc.collect()

    novelty_metrics = {
        'calibration': _evaluate_novelty_split(
            cal_path,
            ae_model,
            novelty_thr,
            feature_names,
            numeric_clip=numeric_clip,
            novelty_clip=novelty_clip,
            filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
            zero_byte_threshold=zb_thr,
            exclude_corrupt=exclude_corrupt_eval,
        ),
        'selection': _evaluate_novelty_split(
            sel_path,
            ae_model,
            novelty_thr,
            feature_names,
            numeric_clip=numeric_clip,
            novelty_clip=novelty_clip,
            filter_ton_zero_bytes=filter_eval_ton_zero_bytes,
            zero_byte_threshold=zb_thr,
            exclude_corrupt=exclude_corrupt_eval,
        ),
        'test': _evaluate_novelty_split(features_dir / 'test.parquet', ae_model, novelty_thr, feature_names, numeric_clip=numeric_clip, novelty_clip=novelty_clip),
        'unseen_diagnostic': _evaluate_novelty_split(features_dir / 'diagnostic.parquet', ae_model, novelty_thr, feature_names, numeric_clip=numeric_clip, novelty_clip=novelty_clip),
        'external_test': _evaluate_novelty_split(features_dir / 'external_test.parquet', ae_model, novelty_thr, feature_names, numeric_clip=numeric_clip, novelty_clip=novelty_clip),
    }
    if filter_eval_ton_zero_bytes:
        novelty_metrics['test_ton_filtered'] = _evaluate_novelty_split(
            features_dir / 'test.parquet',
            ae_model,
            novelty_thr,
            feature_names,
            numeric_clip=numeric_clip,
            novelty_clip=novelty_clip,
            filter_ton_zero_bytes=True,
            zero_byte_threshold=zb_thr,
        )
    if exclude_corrupt_eval:
        novelty_metrics['unseen_diagnostic_curated'] = _evaluate_novelty_split(
            features_dir / 'diagnostic.parquet',
            ae_model,
            novelty_thr,
            feature_names,
            numeric_clip=numeric_clip,
            novelty_clip=novelty_clip,
            exclude_corrupt=True,
        )

    primary_op = threshold_policy if threshold_policy in operating_points else 'optimal_flow_balanced'
    opt_eval = evaluations[primary_op]
    unseen_opt = opt_eval['unseen_diagnostic']
    gain_scores = {
        k: float(v)
        for k, v in sorted(
            best_booster.get_score(importance_type='gain').items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }
    summary_view = {
        'operating_point': primary_op,
        'threshold': float(operating_points[primary_op]),
        'val_selection': opt_eval['selection']['overall'],
        'val_calibration': opt_eval['calibration']['overall'],
        'test': opt_eval['test'].get('ton_filtered', opt_eval['test']['overall']),
        'unseen_test': (
            unseen_opt.get('ton_filtered')
            or unseen_opt.get('curated_clean_unseen')
            or unseen_opt['overall']
        ),
        'external_test': opt_eval['external_test']['overall'],
    }
    summary = {
        'model_path': str(best_path),
        'bundle_dir': str(bundle_dir),
        'best_rounds': best_round,
        'max_rounds': num_rounds,
        'params': params,
        'threshold_policy': threshold_policy,
        'behavioral_guardrail': guardrail_spec,
        'numeric_clip': numeric_clip,
        'novelty_clip': novelty_clip,
        'kept_train_rows': kept_rows,
        'zero_byte_threshold': zb_thr,
        'support_floor': support_floor,
        'max_weight_ratio': max_weight_ratio,
        'feature_set': feature_set,
        'drop_src_port': bool(drop_src_port),
        'balance_protocol': bool(balance_protocol),
        'balance_class_mass': bool(balance_class_mass),
        'attack_mass_share': float(attack_mass_share),
        'cap_anchor': cap_anchor,
        'filter_eval_ton_zero_bytes': bool(filter_eval_ton_zero_bytes),
        'exclude_corrupt_eval': bool(exclude_corrupt_eval),
        'reused_booster_path': str(reuse_booster_path) if reuse_booster_path is not None else None,
        'continued_from_path': str(continue_from_path) if continue_from_path is not None else None,
        'checkpoint_step': int(checkpoint_step),
        'patience': int(patience),
        'stopped_early': bool(stopped_early),
        'feature_names': feature_names,
        'feature_gain_importance': gain_scores,
        'selection_history': sel_history,
        'operating_points': operating_points,
        'novelty_threshold': float(novelty_thr),
        'novelty_metrics': novelty_metrics,
        'summary_view': summary_view,
        'evaluations': dict(evaluations),
        'elapsed_seconds': round(time.time() - t_start, 2),
    }
    eval_path = out_dir / 'evaluation_results.json'
    eval_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for label_k in ('val_selection', 'val_calibration', 'test', 'unseen_test', 'external_test'):
        m = summary_view[label_k]
        print(
            f"  [summary_view] {label_k:15s}: rows={m['rows']:,} P={m['precision']*100:.2f}% "
            f"R={m['recall']*100:.2f}% F1={m['f1']*100:.2f}% FPR={m['false_positive_rate']*100:.2f}% "
            f"AUC={m['auroc'] if m.get('auroc') is not None else 'n/a'}",
            flush=True,
        )
    print(f'Completed in {summary["elapsed_seconds"]}s -> {eval_path}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', default='model/neural/output/data_repair_v2')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--feature-set', choices=('no_bytes_13', 'behavioral_21'), default='behavioral_21')
    parser.add_argument('--drop-src-port', action='store_true')
    parser.add_argument('--num-rounds', type=int, default=400)
    parser.add_argument('--max-depth', type=int, default=7)
    parser.add_argument('--nthread', type=int, default=6)
    parser.add_argument('--no-balance-protocol', action='store_true')
    parser.add_argument('--no-balance-class-mass', action='store_true')
    parser.add_argument('--attack-mass-share', type=float, default=0.70)
    parser.add_argument('--novelty-clip', type=float, default=10.0)
    parser.add_argument('--cap-anchor', choices=('min', 'median'), default='median')
    parser.add_argument('--reuse-booster', default=None)
    parser.add_argument('--continue-from', default=None)
    parser.add_argument('--checkpoint-step', type=int, default=50)
    parser.add_argument('--patience', type=int, default=0)
    parser.add_argument('--min-delta', type=float, default=1e-4)
    parser.add_argument('--no-filter-eval-ton', action='store_true')
    parser.add_argument('--keep-corrupt-eval', action='store_true')
    parser.add_argument(
        '--threshold-policy',
        default='macro_median_5pct_fpr',
        help='Operating point name to use as default decision threshold (default: macro_median_5pct_fpr)',
    )
    parser.add_argument(
        '--no-behavioral-guardrail',
        action='store_true',
        help='Disable multi-environment TCP guardrail in exported contract',
    )
    args = parser.parse_args()
    train_and_evaluate(
        args.experiment_dir,
        args.output_dir,
        feature_set=args.feature_set,
        drop_src_port=args.drop_src_port,
        num_rounds=args.num_rounds,
        max_depth=args.max_depth,
        nthread=args.nthread,
        balance_protocol=not args.no_balance_protocol,
        balance_class_mass=not args.no_balance_class_mass,
        attack_mass_share=args.attack_mass_share,
        novelty_clip=args.novelty_clip,
        cap_anchor=args.cap_anchor,
        filter_eval_ton_zero_bytes=not args.no_filter_eval_ton,
        exclude_corrupt_eval=not args.keep_corrupt_eval,
        reuse_booster_path=args.reuse_booster,
        continue_from_path=args.continue_from,
        checkpoint_step=args.checkpoint_step,
        patience=args.patience,
        min_delta=args.min_delta,
        threshold_policy=args.threshold_policy,
        enable_behavioral_guardrail=not args.no_behavioral_guardrail,
    )


if __name__ == '__main__':
    main()
