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

from models.neural import data
from models.neural.inference import (
    build_autoencoder,
    load_detector,
    predict_features,
    predict_flows,
    prepare_values,
    score_values,
)
from models.xgboost_final.tree_utils import score_tree
from models.neural.universal_features import (
    UNIVERSAL_BEHAVIORAL_FEATURES,
    UNIVERSAL_NO_BYTES_FEATURES,
    UNIVERSAL_REQUIRED_RAW_COLS,
    apply_true_missingness,
    batch_weights_from_lookup,
    calibrate_target_threshold,
    compute_family_weight_lookup,
    extract_protocol_labels,
    infer_zero_byte_threshold,
    normalize_family_weight_lookup,
    resolve_universal_features,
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
            'numeric__fwd_packet_fraction': [1.0, 0.5, 0.0],
            'protocol__protocol_hopopt': [0.0, 0.0, 0.0],
            'protocol__protocol_icmp': [0.0, 0.0, 0.0],
            'protocol__protocol_missing': [0.0, 0.0, 0.0],
            'protocol__protocol_tcp': [1.0, 1.0, 0.0],
            'protocol__protocol_udp': [0.0, 0.0, 1.0],
            'missing__missingindicator_src_port': [1.0, 0.0, 0.0],
            'missing__missingindicator_flow_packets_per_sec': [0.0, 1.0, 0.0],
            'missing__missingindicator_fwd_packet_fraction': [0.0, 0.0, 1.0],
        })
        arr = apply_true_missingness(frame, UNIVERSAL_NO_BYTES_FEATURES, numeric_clip=None)
        self.assertEqual(arr.shape, (3, len(UNIVERSAL_NO_BYTES_FEATURES)))
        self.assertTrue(np.isnan(arr[0, 0]))
        self.assertEqual(arr[1, 0], -0.5)
        self.assertEqual(arr[2, 0], 12.0)
        self.assertTrue(np.isnan(arr[1, UNIVERSAL_NO_BYTES_FEATURES.index('numeric__flow_packets_per_sec')]))
        self.assertEqual(arr[0, UNIVERSAL_NO_BYTES_FEATURES.index('numeric__flow_packets_per_sec')], 0.1)
        self.assertTrue(np.isnan(arr[2, UNIVERSAL_NO_BYTES_FEATURES.index('numeric__fwd_packet_fraction')]))
        self.assertEqual(arr[0, UNIVERSAL_NO_BYTES_FEATURES.index('numeric__fwd_packet_fraction')], 1.0)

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
        # Support floor + max_weight_ratio prevent extreme weight dominance across families.
        self.assertLess(lookup[('dapt2020/tiny.csv', 1)] / lookup[('cic-2018/clean.csv', 0)], 10.0)
        capped_lookup, _ = normalize_family_weight_lookup({
            ('hikari2021/tiny.csv', 1): 2348,
            ('cic-2018/clean.csv', 0): 7372555,
        }, support_floor=2000)
        self.assertLessEqual(
            capped_lookup[('hikari2021/tiny.csv', 1)] / capped_lookup[('cic-2018/clean.csv', 0)],
            2500.0 + 1e-6,
        )
        # Moderate multi-family imbalance (~500x) must remain intact under default weight cap.
        balanced_lookup, _ = normalize_family_weight_lookup({
            ('hikari2021/tiny.csv', 1): 2348,
            ('cic-2018/clean.csv', 0): 1200000,
        }, support_floor=2000)
        self.assertGreater(
            balanced_lookup[('hikari2021/tiny.csv', 1)] / balanced_lookup[('cic-2018/clean.csv', 0)],
            400.0,
        )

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
            no_ind_df = pd.DataFrame(pipeline.transform(rows), columns=all_names)[model_names]
            with self.assertWarns(UserWarning):
                predict_features(no_ind_df, detector)
            # Pre-NaN'd frames with stripped indicators should not emit a missing-indicator warning.
            with np.errstate(all='ignore'):
                nan_df = pd.DataFrame(X_tr, columns=model_names)
            import warnings as _warnings
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter('always')
                predict_features(nan_df, detector)
            self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

            with self.assertRaisesRegex(ValueError, 'Unscorable flows'):
                predict_flows(rows, detector, measurement_profile='sequence_payload_v1')
            pred_flows = predict_flows(rows, detector, measurement_profile='captured_payload_v1')
            np.testing.assert_allclose(pred_flows['attack_score'].to_numpy(), direct_scores, rtol=1e-6, atol=1e-6)
            pred_seq = predict_flows(
                rows.assign(fwd_ip_bytes=120, bwd_ip_bytes=60),
                detector,
                measurement_profile='sequence_payload_v1',
            )
            np.testing.assert_allclose(pred_seq['attack_score'].to_numpy(), direct_scores, rtol=1e-6, atol=1e-6)

    def test_repaired_tree_end_to_end_streaming_pipeline(self):
        from models.xgboost_final.train import train_and_evaluate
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
                if sp == 'selection':
                    sp_df.loc[sp_df.index[:4], 'source_dataset'] = 'cic-2018/Wednesday-21-02-2018.csv'
                elif sp == 'calibration':
                    sp_df.loc[sp_df.index[:4], 'source_dataset'] = 'cic-2018/Friday-16-02-2018.csv'
                elif sp == 'diagnostic':
                    sp_df.loc[sp_df.index[:6], 'source_dataset'] = 'cic-2018/Wednesday-28-02-2018.csv'
                    sp_df.loc[sp_df.index[6:12], 'source_dataset'] = 'UWF-ZeekData/UWF-HostData25'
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
            self.assertIn('optimal_balanced', summary['evaluations'])
            self.assertIn('ton_filtered', summary['evaluations']['optimal_balanced']['test'])
            diag_eval = summary['evaluations']['optimal_balanced']['unseen_diagnostic']
            self.assertIn('ton_filtered', diag_eval)
            self.assertEqual(set(summary['summary_view']), {
                'operating_point',
                'threshold',
                'val_selection',
                'val_calibration',
                'test',
                'unseen_test',
                'external_test',
            })
            self.assertIsNotNone(diag_eval['clean_unseen'])
            self.assertIsNotNone(diag_eval['curated_clean_unseen'])
            self.assertLess(diag_eval['curated_clean_unseen']['rows'], diag_eval['clean_unseen']['rows'])
            self.assertEqual(
                set(summary['novelty_metrics']),
                {
                    'calibration',
                    'selection',
                    'test',
                    'test_ton_filtered',
                    'unseen_diagnostic',
                    'unseen_diagnostic_curated',
                    'external_test',
                },
            )
            self.assertTrue(summary['filter_eval_ton_zero_bytes'])
            self.assertTrue(summary['exclude_corrupt_eval'])

            detector = load_detector(summary['bundle_dir'])
            self.assertEqual(detector['contract']['feature_profile'], 'universal_true_missing')
            self.assertEqual(detector['contract']['classifier_architecture'], 'gbtree')

            with self.assertRaisesRegex(ValueError, 'Unscorable flows'):
                predict_flows(raw_df.iloc[:10], detector, measurement_profile='sequence_payload_v1')
            with self.assertRaisesRegex(ValueError, 'Unscorable flows'):
                predict_flows(
                    raw_df.iloc[:10].assign(fwd_ip_bytes=-1, bwd_ip_bytes=0),
                    detector,
                    measurement_profile='sequence_payload_v1',
                )
            scored = predict_flows(raw_df.iloc[:10], detector)
            self.assertEqual(len(scored), 10)
            self.assertTrue(np.isfinite(scored['attack_score']).all())
            self.assertTrue(np.isfinite(scored['novelty_score']).all())
            scored_seq = predict_flows(
                raw_df.iloc[:10].assign(fwd_ip_bytes=200, bwd_ip_bytes=100),
                detector,
                measurement_profile='sequence_payload_v1',
            )
            np.testing.assert_allclose(scored_seq['attack_score'].to_numpy(), scored['attack_score'].to_numpy(), rtol=1e-6, atol=1e-6)

            # Minimal raw input with no_bytes_13 must match full raw input exactly, while behavioral_21 remains scorable.
            summary_13 = train_and_evaluate(
                exp_dir,
                exp_dir / 'tree_repaired_13',
                feature_set='no_bytes_13',
                num_rounds=6,
                max_depth=3,
                min_child_weight=1.0,
                support_floor=10,
                nthread=1,
            )
            det_13 = load_detector(summary_13['bundle_dir'])
            minimal_cols = list(UNIVERSAL_REQUIRED_RAW_COLS)
            scored_13_full = predict_flows(raw_df.iloc[:10], det_13)
            scored_13_min = predict_flows(raw_df.iloc[:10][minimal_cols], det_13)
            np.testing.assert_allclose(
                scored_13_min['attack_score'].to_numpy(),
                scored_13_full['attack_score'].to_numpy(),
                rtol=1e-6,
                atol=1e-6,
            )
            self.assertEqual(len(summary['feature_names']), 21)
            self.assertIn('optimal_flow_balanced', summary['evaluations'])
            self.assertEqual(summary['summary_view']['operating_point'], 'optimal_flow_balanced')
            self.assertTrue(summary['feature_gain_importance'])
            scored_min = predict_flows(raw_df.iloc[:10][minimal_cols], detector)
            self.assertEqual(len(scored_min), 10)
            self.assertTrue(np.isfinite(scored_min['attack_score']).all())
            with self.assertRaisesRegex(ValueError, 'Missing canonical inputs'):
                predict_flows(raw_df.iloc[:10][['src_port', 'duration', 'protocol']], detector)

            # Reuse booster skips XGBoost training while preserving kept_train_rows and re-exporting cleanly.
            reused = train_and_evaluate(
                exp_dir,
                exp_dir / 'tree_repaired',
                num_rounds=6,
                max_depth=3,
                min_child_weight=1.0,
                support_floor=10,
                nthread=1,
                reuse_booster_path=exp_dir / 'tree_repaired' / 'model_6.ubj',
            )
            self.assertEqual(reused['kept_train_rows'], summary['kept_train_rows'])
            self.assertIsNotNone(reused['reused_booster_path'])
            self.assertEqual(
                reused['summary_view']['val_calibration']['rows'],
                reused['summary_view']['val_selection']['rows'],
            )
            self.assertEqual(reused['summary_view']['val_calibration']['rows'], 52)

            # Continuing from model_6.ubj with chunked patience advances or early-stops without failing.
            with self.assertRaisesRegex(ValueError, 'Cannot specify both'):
                train_and_evaluate(
                    exp_dir,
                    exp_dir / 'tree_repaired',
                    num_rounds=10,
                    nthread=1,
                    reuse_booster_path=exp_dir / 'tree_repaired' / 'model_6.ubj',
                    continue_from_path=exp_dir / 'tree_repaired' / 'model_6.ubj',
                )
            with self.assertRaisesRegex(ValueError, 'must exceed start_round'):
                train_and_evaluate(
                    exp_dir,
                    exp_dir / 'tree_repaired',
                    num_rounds=6,
                    nthread=1,
                    support_floor=10,
                    continue_from_path=exp_dir / 'tree_repaired' / 'model_6.ubj',
                )
            cont = train_and_evaluate(
                exp_dir,
                exp_dir / 'tree_repaired',
                num_rounds=12,
                max_depth=3,
                min_child_weight=1.0,
                support_floor=10,
                nthread=1,
                continue_from_path=exp_dir / 'tree_repaired' / 'model_6.ubj',
                checkpoint_step=2,
                patience=2,
            )
            self.assertGreaterEqual(cont['best_rounds'], 6)
            self.assertLessEqual(cont['best_rounds'], 12)
            self.assertIsNotNone(cont['continued_from_path'])
            self.assertEqual(cont['selection_history'][0]['round'], 6)

    def test_calibrate_target_threshold_and_tightened_optimal_balanced(self):
        rng = np.random.default_rng(7)
        # Build calibration arrays where 5% FPR is noisy on one source so optimal_balanced must tighten.
        scores = np.concatenate([
            rng.normal(-2.0, 0.5, 200),
            rng.normal(2.0, 0.5, 200),
            rng.normal(-0.2, 0.6, 200),
            rng.normal(1.5, 0.6, 200),
        ])
        labels = np.array([0] * 200 + [1] * 200 + [0] * 200 + [1] * 200, dtype=np.int8)
        sources = ['cic-2017/a'] * 400 + ['PDMFC/b'] * 400
        ops = select_operating_points(scores, labels, sources)
        self.assertIn('macro_median_2pct_fpr', ops)
        self.assertIn('macro_weighted_1pct_fpr', ops)
        self.assertGreaterEqual(ops['calibrated_1pct_fpr'], ops['calibrated_5pct_fpr'])

        # Imbalanced calibration with large exact margin tie on dominant source must still guard minority source.
        dom_scores = np.concatenate([
            np.full(500, 0.35),
            rng.normal(-1.5, 0.2, 1500),
            rng.normal(2.0, 0.2, 200),
            rng.normal(0.5, 0.3, 200),
            rng.normal(2.5, 0.2, 200),
        ])
        dom_labels = np.array([0] * 2000 + [1] * 200 + [0] * 200 + [1] * 200, dtype=np.int8)
        dom_sources = ['cic-2018/Friday-16-02-2018.csv'] * 2200 + ['uwf-zeek/Fall24-2.csv'] * 400
        dom_ops = select_operating_points(dom_scores, dom_labels, dom_sources)
        minority_ben = (np.array(dom_sources) == 'uwf-zeek/Fall24-2.csv') & (dom_labels == 0)
        self.assertLessEqual(float(np.mean(dom_scores[minority_ben] >= dom_ops['macro_weighted_1pct_fpr'])), 0.025)
        self.assertLessEqual(float(np.mean(dom_scores[minority_ben] >= dom_ops['optimal_balanced'])), 0.05)

        thr_1pct = calibrate_target_threshold(scores[labels == 0], max_fpr=0.01)
        self.assertGreater(thr_1pct, -1.0)
        with self.assertRaisesRegex(ValueError, 'Target calibration'):
            calibrate_target_threshold(np.array([], dtype=np.float64))

        # Four clean families + one noisy outlier family: winsorizing keeps optimal_balanced near clean recall.
        clean_neg = np.full(500, -1.5)
        clean_pos = np.full(500, 0.5)
        out_scores = np.concatenate([
            clean_neg, clean_pos,
            clean_neg, clean_pos,
            clean_neg, clean_pos,
            clean_neg, clean_pos,
            np.concatenate([np.full(150, -1.5), np.full(50, 0.65)]),
            np.full(200, 1.5),
        ])
        out_labels = np.array(([0] * 500 + [1] * 500) * 4 + [0] * 200 + [1] * 200, dtype=np.int8)
        out_sources = (
            ['cic-2018/a.csv'] * 1000
            + ['hikari2021/b.csv'] * 1000
            + ['hikari2022/c.csv'] * 1000
            + ['Network_dataset_1/d.csv'] * 1000
            + ['uwf-zeek/Fall24-2.csv'] * 400
        )
        out_ops = select_operating_points(out_scores, out_labels, out_sources)
        self.assertLessEqual(out_ops['optimal_balanced'], 0.5)
        unclipped_ops = select_operating_points(out_scores, out_labels, out_sources, winsorize_fpr_cap=None)
        self.assertGreater(unclipped_ops['optimal_balanced'], 0.65)
        with self.assertRaisesRegex(ValueError, 'winsorize_fpr_cap'):
            select_operating_points(out_scores, out_labels, out_sources, winsorize_fpr_cap=0.0)

    def test_data_iterators_forward_allow_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'nan_split.parquet'
            pd.DataFrame({
                'numeric__x': [np.nan, 1.5],
                'label': [0, 1],
                'source_dataset': ['cic-2017/a.csv', 'cic-2017/a.csv'],
                'attack_family': ['benign', 'scan'],
                'attack_category': ['benign', 'cic:scan'],
            }).to_parquet(path, index=False)
            weights, benign, _ = data.training_weights({('CIC-IDS2017', 0, 'benign'): 1, ('CIC-IDS2017', 1, 'scan'): 1})
            base_cfg = dict(
                model_features=['numeric__x'],
                training_files={'R': str(path)},
                evaluation_files={'validation': str(path)},
                real_group_weights=weights,
                benign_source_weights=benign,
                numeric_clip=None,
            )
            with self.assertRaises(ValueError):
                list(data.iter_buffers(base_cfg, 'raw', 0))
            nan_cfg = {**base_cfg, 'allow_nan': True}
            bufs = list(data.iter_buffers(nan_cfg, 'raw', 0))
            self.assertEqual(len(bufs), 1)
            self.assertTrue(np.isnan(bufs[0][1]).any())
            evals = list(data.iter_evaluation(nan_cfg, 'validation'))
            self.assertEqual(len(evals), 1)
            self.assertTrue(np.isnan(evals[0][0]).any())

    def test_behavioral_21_true_missing_and_protocol_class_balancing(self):
        self.assertEqual(len(resolve_universal_features('behavioral_21')), 21)
        self.assertEqual(len(resolve_universal_features('behavioral_21', drop_src_port=True)), 20)

        frame = pd.DataFrame({col: [0.25, -0.5] for col in UNIVERSAL_BEHAVIORAL_FEATURES})
        frame['protocol__protocol_tcp'] = [1.0, 0.0]
        frame['protocol__protocol_udp'] = [0.0, 1.0]
        frame['protocol__protocol_icmp'] = [0.0, 0.0]
        frame['protocol__protocol_hopopt'] = [0.0, 0.0]
        frame['protocol__protocol_missing'] = [0.0, 0.0]
        frame['missing__missingindicator_flow_iat_mean'] = [1.0, 0.0]
        frame['missing__missingindicator_syn_flag'] = [0.0, 1.0]

        np.testing.assert_array_equal(extract_protocol_labels(frame), ['tcp', 'udp'])
        mat = apply_true_missingness(frame, UNIVERSAL_BEHAVIORAL_FEATURES, numeric_clip=None)
        self.assertTrue(np.isnan(mat[0, UNIVERSAL_BEHAVIORAL_FEATURES.index('numeric__flow_iat_mean')]))
        self.assertEqual(mat[1, UNIVERSAL_BEHAVIORAL_FEATURES.index('numeric__flow_iat_mean')], -0.5)
        self.assertTrue(np.isnan(mat[1, UNIVERSAL_BEHAVIORAL_FEATURES.index('numeric__syn_flag')]))
        self.assertEqual(mat[0, UNIVERSAL_BEHAVIORAL_FEATURES.index('numeric__syn_flag')], 0.25)

        counts = {
            ('uwf-zeek/22.parquet', 0, 'udp'): 984000,
            ('uwf-zeek/22.parquet', 0, 'tcp'): 16000,
            ('uwf-zeek/fall22.parquet', 1, 'tcp'): 87600,
            ('uwf-zeek/fall22.parquet', 1, 'udp'): 12400,
            ('hikari2021/tiny.parquet', 1, 'tcp'): 2348,
            ('cic-2018/Thuesday.parquet', 0, 'tcp'): 7372555,
        }
        lookup, total = normalize_family_weight_lookup(
            counts,
            support_floor=2000,
            balance_class_mass=True,
            cap_anchor='median',
        )
        self.assertEqual(total, sum(counts.values()))
        ben_mass = sum(n * lookup[k] for k, n in counts.items() if k[1] == 0)
        atk_mass = sum(n * lookup[k] for k, n in counts.items() if k[1] == 1)
        self.assertAlmostEqual(ben_mass, atk_mass, delta=1e-3 * total)

        lookup_70, _ = normalize_family_weight_lookup(
            counts,
            support_floor=2000,
            balance_class_mass=True,
            attack_mass_share=0.70,
            cap_anchor='median',
        )
        ben_70 = sum(n * lookup_70[k] for k, n in counts.items() if k[1] == 0)
        atk_70 = sum(n * lookup_70[k] for k, n in counts.items() if k[1] == 1)
        self.assertAlmostEqual(atk_70 / (ben_70 + atk_70), 0.70, places=4)

        uwf_udp_ben = 984000 * lookup[('uwf-zeek/22.parquet', 0, 'udp')]
        uwf_tcp_ben = 16000 * lookup[('uwf-zeek/22.parquet', 0, 'tcp')]
        self.assertAlmostEqual(uwf_udp_ben, uwf_tcp_ben, places=2)
        self.assertGreater(
            lookup[('hikari2021/tiny.parquet', 1, 'tcp')] / lookup[('cic-2018/Thuesday.parquet', 0, 'tcp')],
            3000.0,
        )

        lookup_70, _ = normalize_family_weight_lookup(
            counts,
            support_floor=2000,
            balance_class_mass=True,
            attack_mass_share=0.70,
            cap_anchor='median',
        )
        ben_70 = sum(n * lookup_70[k] for k, n in counts.items() if k[1] == 0)
        atk_70 = sum(n * lookup_70[k] for k, n in counts.items() if k[1] == 1)
        self.assertAlmostEqual(atk_70 / (ben_70 + atk_70), 0.70, places=4)

        weights = batch_weights_from_lookup(
            ['uwf-zeek/22.parquet', 'uwf-zeek/fall22.parquet'],
            [0, 1],
            lookup,
            protos=['udp', 'tcp'],
        )
        self.assertEqual(len(weights), 2)
        self.assertTrue(np.isfinite(weights).all())

    def test_optimal_flow_balanced_ignores_degenerate_calib_capture(self):
        rng = np.random.default_rng(11)
        clean_neg = np.full(500, -1.5)
        clean_pos = np.full(500, 0.5)
        # Healthy 2-source majority plus a 0.50-AUROC decoy that fails FPR caps below 1.2.
        decoy_neg = rng.normal(0.0, 1.0, 200)
        decoy_pos = rng.normal(0.0, 1.0, 200)
        scores = np.concatenate([clean_neg, clean_pos, decoy_neg, decoy_pos])
        labels = np.array([0] * 500 + [1] * 500 + [0] * 200 + [1] * 200, dtype=np.int8)
        sources = ['cic-2017/a.csv'] * 1000 + ['uwf-zeek/Fall24-2.csv'] * 400
        ops = select_operating_points(scores, labels, sources, winsorize_fpr_cap=None)
        self.assertGreater(ops['optimal_balanced'], 0.65)
        self.assertLessEqual(ops['optimal_flow_balanced'], 0.5)


if __name__ == '__main__':
    unittest.main()
