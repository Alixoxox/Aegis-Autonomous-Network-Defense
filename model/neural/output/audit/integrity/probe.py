"""Bounded frozen-model/export/cache consistency audit; no model fitting."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'config.py').exists())
sys.path.insert(0, str(ROOT))
from model.neural.inference import load_detector, predict_features
from model.neural.data import source_group
from model.neural.training import _signature


def main():
    torch.set_num_threads(2)
    output = ROOT / 'model/neural/output/main'
    config = json.loads((output / 'config.json').read_text())
    detector = load_detector(output / 'final_model')
    signature = _signature(config)
    contract = detector['contract']
    assert signature == contract['signature']
    components = {}
    for key, trained, exported in [('classifier', 'raw', 'classifier.pt'), ('novelty', 'novelty', 'novelty.pt')]:
        completed = json.loads((output / trained / 'completed.json').read_text())
        digest = hashlib.sha256((output / 'final_model' / exported).read_bytes()).hexdigest()
        assert digest == completed['best_sha256']
        assert signature == completed['signature']
        components[key] = {'parameters': sum(p.numel() for p in detector[key].parameters()),
                           'best_checkpoint_matches_export': True, 'sha256': digest}
    results = {'scope': 'bounded feature-row probe, not whole-file prediction replay',
               'signature_matches': True, 'components': components, 'splits': {}}
    for split, path in config['evaluation_files'].items():
        file = pq.ParquetFile(path)
        cache = np.load(output / 'raw' / f'{split}_scores.npy', mmap_mode='r')
        report = json.loads((output / 'raw' / f'{split}_metrics.json').read_text())
        assert len(cache) == report['rows'] == file.metadata.num_rows
        source_col = file.schema_arrow.get_field_index('source_dataset')
        chosen, seen, offsets, total = set(), set(), [], 0
        for i in range(file.num_row_groups):
            rg = file.metadata.row_group(i)
            offsets.append(total)
            total += rg.num_rows
            stats = rg.column(source_col).statistics
            if stats and stats.has_min_max:
                for name in (stats.min, stats.max):
                    dataset = source_group(name)
                    if dataset not in seen:
                        chosen.add(i)
                        seen.add(dataset)
        chosen.update((0, file.num_row_groups // 2, file.num_row_groups - 1))
        counts, max_score_difference, max_error_difference = {}, 0., 0.
        label_disagreements = cache_label_mismatches = 0
        for group in sorted(chosen):
            offset = offsets[group]
            for batch in file.iter_batches(batch_size=32768, row_groups=[group],
                                          columns=config['model_features'] + ['label', 'source_dataset']):
                frame = batch.to_pandas()
                mapped = frame.source_dataset.map({s: source_group(s) for s in frame.source_dataset.unique()})
                for dataset in mapped.unique():
                    if counts.get(dataset, 0) >= 256:
                        continue
                    positions = np.flatnonzero(mapped.to_numpy() == dataset)[:256 - counts.get(dataset, 0)]
                    sample = frame.iloc[positions]
                    expected = cache[offset + positions]
                    predictions = predict_features(sample, detector)
                    changed = sample.assign(label=1 - sample.label, source_dataset='tampered-metadata',
                                            attack_family='tampered-family', attack_category='tampered-category')
                    alternative = predict_features(changed, detector)
                    np.testing.assert_array_equal(predictions.attack_score, alternative.attack_score)
                    np.testing.assert_array_equal(predictions.novelty_score, alternative.novelty_score)
                    max_score_difference = max(max_score_difference,
                        float(np.max(np.abs(predictions.attack_score.to_numpy() - expected['score']))))
                    max_error_difference = max(max_error_difference,
                        float(np.max(np.abs(predictions.novelty_score.to_numpy() - expected['error']))))
                    label_disagreements += int(np.sum(predictions.label.to_numpy() != (expected['score'] >= contract['threshold'])))
                    cache_label_mismatches += int(np.sum(sample.label.to_numpy() != expected['label']))
                    counts[dataset] = counts.get(dataset, 0) + len(positions)
                offset += len(frame)
        results['splits'][split] = {'sample_rows_by_dataset': counts, 'sample_rows': sum(counts.values()),
            'full_footer_and_report_rows': len(cache), 'max_logit_difference': max_score_difference,
            'max_novelty_difference': max_error_difference,
            'sample_prediction_disagreements': label_disagreements,
            'sample_label_alignment_errors': cache_label_mismatches,
            'metadata_changes_leave_predictions_identical': True}
        del cache
    destination = Path(__file__).with_name('results.json')
    destination.write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
