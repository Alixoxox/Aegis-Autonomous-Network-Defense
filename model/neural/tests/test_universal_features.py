"""Tests for universal true-missingness transforms, family weights, calibration, and NaN inference."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import xgboost as xgb

from .. import data
from ..inference import (
    build_autoencoder,
    load_detector,
    predict_features,
    predict_flows,
    prepare_values,
    score_values,
)
from ..tree_baseline import score_tree
from ..universal_features import (
    UNIVERSAL_NO_BYTES_FEATURES,
    apply_true_missingness,
    batch_weights_from_lookup,
    compute_family_weight_lookup,
    infer_zero_byte_threshold,
    normalize_family_weight_lookup,
    select_operating_points,
    ton_nonzero_mask,
)


class UniversalFeatureTests(unittest.TestCase):
    def test_prepare_values_and_data_values_opt_in_allow_nan_only(self):
        names = ['numeric__a', 'protocol__tcp']
        with_nan = np.array([[np.nan, 1.0], [15.0, 0.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'finite'):
            prepare_values(with_nan, names)
        prepared = prepare_values(with_nan, names, numeric_clip=10.0, allow_nan=True)
        self.assertTrue(np.isnan(prepared[0, 0]))
        self.assertEqual(prepared[1, 0], 10.0)
        unclipped = prepare_values(with_nan, names, numeric_clip=None, allow_nan=True)
        self.assertEqual(unclipped[1, 0], 15.0)
        with self.assertRaisesRegex(ValueError, 'finite'):
            prepare_values([[np.inf, 0.0]], names, allow_nan=True)

        batch = pa.RecordBatch.from_arrays(
            [pa.array([np.nan, 15.0], type=pa.float32()), pa.array([1.0, 0.0], type=pa.float32())],
            names=names,
        )
        with self.assertRaises(ValueError):
            data._values(batch, names)
        batch_nan = data._values(batch, names, numeric_clip=10.0, allow_nan=True)
        self.assertTrue(np.isnan(batch_nan[0, 0]))
        self.assertEqual(batch_nan[1, 0], 10.0)

    def test_apply_true_missingness_preserves_measured_zeros_and_masks_indicators(self):
        frame = pd.DataFrame({
            'numeric__src_port': [0.0, -0.5, 12.0],
            'numeric__dst_port': [0.2, 0.3, 0.4],
            'numeric__duration': [0.0, 1.0, 2.0],
            'numeric__fwd_packets': [1.0, 2.0, 3.0],
            'numeric__bwd_packets': [0.0, 1.0, 2.0],
            'numeric__flow_packets_per_sec': [0.1, 0.0, 0.3],
            'numeric__total_packets': [1.0, 3.0, 5.0],
            'numeric__fwd_packet_fraction': [1.0, 0.5, 0.6],
            'protocol__protocol_hopopt': [0.0, 0.0, 0.0],
            'protocol__protocol_icmp': [0.0, 0.0, 0.0],
            'protocol__protocol_missing': [0.0, 0.0, 0.0],
            'protocol__protocol_tcp': [1.0, 1.0, 0.0],
            'protocol__protocol_udp': [0.0, 0.0, 1.0],
            'missing__missingindicator_src_port': [1.0, 0.0, 0.0],
            'missing__missingindicator_flow_packets_per_sec': [0.0, 1.0, 0.0],
        })
        arr = apply_true_missingness(frame, UNIVERSAL_NO_BYTES_FEATURES, numeric_clip=None)
        self.assertEqual(arr.shape, (3, len(UNIVERSAL_NO_BYTES_FEATURES)))
        self.assertTrue(np.isnan(arr[0, 0]))
        self.assertEqual(arr[1, 0], -0.5)
        self.assertEqual(arr[2, 0], 12.0)
        self.assertTrue(np.isnan(arr[1, UNIVERSAL_NO_BYTES_FEATURES.index('numeric__flow_packets_per_sec')]))
        self.assertEqual(arr[0, UNIVERSAL_NO_BYTES_FEATURES.index('numeric__flow_packets_per_sec')], 0.1)

    def test_ton_nonzero_mask_and_family_weight_floor(self):
        frame = pd.DataFrame({
            'source_dataset': [
                r'Processed_Network_dataset\Network_dataset_1.csv',
                r'Processed_Network_dataset\Network_dataset_1.csv',
                r'Processed_Network_dataset\Network_dataset_1.csv',
                'cic-2018/clean.csv',
            ],
            'numeric__total_bytes': [-0.96, 1.5, 0.0, -0.96],
            'missing__missingindicator_total_bytes': [0.0, 0.0, 1.0, 0.0],
            'label': [1, 1, 0, 0],
        })
        keep = ton_nonzero_mask(frame, zero_byte_threshold=-0.95)
        np.testing.assert_array_equal(keep, [False, True, True, True])

        lookup, total_rows = normalize_family_weight_lookup({
            ('Processed_Network_dataset\\Network_dataset_1.csv', 1): 100000,
            ('Processed_Network_dataset\\Network_dataset_2.csv', 1): 50000,
            ('dapt2020/tiny.csv', 1): 4,
            ('cic-2018/clean.csv', 0): 10000,
        }, support_floor=2000)
        self.assertEqual(total_rows, 160004)
        mean_w = sum(cnt * lookup[k] for k, cnt in {
            ('Processed_Network_dataset\\Network_dataset_1.csv', 1): 100000,
            ('Processed_Network_dataset\\Network_dataset_2.csv', 1): 50000,
            ('dapt2020/tiny.csv', 1): 4,
            ('cic-2018/clean.csv', 0): 10000,
        }.items()) / total_rows
        self.assertAlmostEqual(mean_w, 1.0, places=6)
        # Support floor prevents dapt2020 (n=4) from receiving a 25000x spike vs n=100000.
        self.assertLess(lookup[('dapt2020/tiny.csv', 1)] / lookup[('cic-2018/clean.csv', 0)], 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            parquet = Path(tmp) / 'train.parquet'
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), parquet)
            thr = infer_zero_byte_threshold(parquet)
            self.assertAlmostEqual(thr, -0.96 + 1e-4, places=4)
            file_lookup, kept_rows = compute_family_weight_lookup(parquet, zero_byte_threshold=thr, support_floor=2000)
            self.assertEqual(kept_rows, 3)
            weights = batch_weights_from_lookup(frame['source_dataset'].iloc[keep], frame['label'].iloc[keep], file_lookup)
            self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)

    def test_select_operating_points_and_nan_detector_roundtrip(self):
        rng = np.random.default_rng(7)
        scores = np.concatenate([rng.normal(-2.0, 0.5, 400), rng.normal(2.5, 0.5, 200)])
        labels = np.array([0] * 400 + [1] * 200, dtype=np.int8)
        sources = np.array(['cic-2018/a.csv'] * 200 + ['uwf-zeek/b.csv'] * 200 + ['cic-2018/a.csv'] * 100 + ['uwf-zeek/b.csv'] * 100)
        ops = select_operating_points(scores, labels, sources)
        self.assertGreater(ops['calibrated_1pct_fpr'], ops['calibrated_5pct_fpr'])
        self.assertLessEqual(float(np.mean(scores[labels == 0] >= ops['calibrated_1pct_fpr'])), 0.015)

        from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC, StreamingPreprocessor
        row = {name: 1.0 for name in BASE_NUMERIC}
        row.update(protocol='tcp', fwd_bytes=100.0, bwd_bytes=50.0, flow_bytes_per_sec=150.0, source_dataset='cic-2018/a.csv')
        rows = pd.DataFrame([
            row,
            {**row, 'protocol': 'udp', 'duration': np.nan, 'src_port': np.nan},
            {**row, 'protocol': 'icmp', 'dst_port': 443.0, 'fwd_packets': 20.0},
            {**row, 'protocol': 'hopopt', 'dst_port': 80.0},
            {**row, 'protocol': None, 'dst_port': 22.0},
        ])
        pipeline = StreamingPreprocessor(log_byte_features=True, counter_reliability=True).fit(rows)
        all_names = list(pipeline.get_feature_names_out())
        model_names = list(UNIVERSAL_NO_BYTES_FEATURES)

        X_tr = apply_true_missingness(pd.DataFrame(pipeline.transform(rows), columns=all_names), model_names, numeric_clip=None)
        y_tr = np.array([0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
        booster = xgb.train(
            {'objective': 'binary:logistic', 'tree_method': 'hist', 'nthread': 1, 'seed': 42},
            xgb.DMatrix(X_tr, label=y_tr, feature_names=model_names),
            num_boost_round=3,
        )
        direct_scores = score_tree(booster, X_tr, model_names, numeric_clip=None, allow_nan=True)
        self.assertTrue(np.isfinite(direct_scores).all())

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            booster.save_model(folder / 'classifier.ubj')
            torch.save(build_autoencoder(len(model_names)).state_dict(), folder / 'novelty.pt')
            joblib.dump(pipeline, folder / 'preprocessor.joblib')
            (folder / 'preprocessor.json').write_text(
                json.dumps({'feature_profile': 'reliable_log_bytes', 'model_features': all_names}),
                encoding='utf-8',
            )
            hashes = {
                name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                for name in ('classifier.ubj', 'novelty.pt', 'preprocessor.joblib', 'preprocessor.json')
            }
            contract = {
                'contract_version': 3,
                'alert_policy': 'classifier_only',
                'measurement_policy': 'explicit_profile_v1',
                'feature_profile': 'reliable_log_bytes',
                'classifier_backend': 'xgboost',
                'classifier_architecture': 'mlp',
                'model_features': model_names,
                'numeric_clip': None,
                'allow_nan': True,
                'true_missing_to_nan': True,
                'allow_unreliable_byte_flows': True,
                'threshold': 0.0,
                'novelty_threshold': 1.0,
                'artifact_sha256': hashes,
            }
            (folder / 'contract.json').write_text(json.dumps(contract), encoding='utf-8')
            detector = load_detector(folder)
            pred_feat = predict_features(pd.DataFrame(pipeline.transform(rows), columns=all_names), detector)
            np.testing.assert_allclose(pred_feat['attack_score'].to_numpy(), direct_scores, rtol=1e-6, atol=1e-6)
            self.assertTrue(np.isfinite(pred_feat['novelty_score']).all())
            pred_flows = predict_flows(rows, detector, measurement_profile='sequence_payload_v1')
            np.testing.assert_allclose(pred_flows['attack_score'].to_numpy(), direct_scores, rtol=1e-6, atol=1e-6)

    def test_repaired_tree_end_to_end_streaming_pipeline(self):
        from ..repaired_tree import train_and_evaluate
        from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC, StreamingPreprocessor

        rng = np.random.default_rng(123)
        protos = ['tcp', 'udp', 'icmp', 'hopopt', None]
        raw_rows = []
        for i in range(60):
            y = int(i % 2)
            base = {name: float(rng.normal(2.0 if y else -2.0, 0.4)) for name in BASE_NUMERIC}
            base.update(
                src_port=float(1024 + i),
                dst_port=443.0 if y else 80.0,
                duration=np.nan if (i % 5 == 0) else float(1.0 + y * 5.0),
                fwd_packets=float(10 + 20 * y),
                bwd_packets=float(5 + y),
                flow_packets_per_sec=np.nan if (i % 7 == 0) else float(5.0 + 10.0 * y),
                fwd_bytes=0.0 if (i % 4 == 0) else float(200.0 + 500.0 * y),
                bwd_bytes=0.0 if (i % 4 == 0) else float(100.0),
                flow_bytes_per_sec=10.0,
                protocol=protos[i % len(protos)],
                source_dataset='cic-2017/benign.csv' if i % 3 else r'Processed_Network_dataset\Network_dataset_1.csv',
                label=y,
            )
            raw_rows.append(base)
        raw_df = pd.DataFrame(raw_rows)
        pipeline = StreamingPreprocessor(log_byte_features=True, counter_reliability=True).fit(raw_df)
        all_names = list(pipeline.get_feature_names_out())
        feat_df = pd.DataFrame(pipeline.transform(raw_df), columns=all_names)
        feat_df['label'] = raw_df['label'].to_numpy(dtype=np.uint8)
        feat_df['source_dataset'] = raw_df['source_dataset'].to_numpy()

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / 'exp'
            fdir = exp_dir / 'features'
            fdir.mkdir(parents=True)
            joblib.dump(pipeline, exp_dir / 'preprocessor.joblib')
            (exp_dir / 'preprocessor.json').write_text(
                json.dumps({'feature_profile': 'reliable_log_bytes', 'model_features': all_names}),
                encoding='utf-8',
            )
            for sp in ('train', 'selection', 'calibration', 'test', 'diagnostic', 'external_test'):
                sp_df = feat_df.copy()
                if sp == 'diagnostic':
                    sp_df.loc[sp_df.index[:6], 'source_dataset'] = 'cic-2018/Wednesday-28-02-2018.csv'
                elif sp == 'external_test':
                    sp_df['source_dataset'] = 'PDMFC/labeled_cicflow_genelen.csv'
                pq.write_table(pa.Table.from_pandas(sp_df, preserve_index=False), fdir / f'{sp}.parquet')

            summary = train_and_evaluate(
                exp_dir,
                exp_dir / 'tree_repaired',
                num_rounds=6,
                max_depth=3,
                min_child_weight=1.0,
                support_floor=10,
                nthread=1,
            )
            self.assertEqual(summary['best_rounds'], 6)
            self.assertIn('optimal_balanced', summary['operating_points'])
            self.assertIsNotNone(summary['evaluations']['optimal_balanced']['unseen_diagnostic']['clean_unseen'])
            detector = load_detector(summary['bundle_dir'])
            scored = predict_flows(raw_df.iloc[:10], detector, measurement_profile='sequence_payload_v1')
            self.assertEqual(len(scored), 10)
            self.assertTrue(np.isfinite(scored['attack_score']).all())
            self.assertTrue(np.isfinite(scored['novelty_score']).all())


if __name__ == '__main__':
    unittest.main()
