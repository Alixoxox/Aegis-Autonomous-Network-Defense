"""Saved common-feature selection and streaming causal flow history."""
import unittest
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import torch

from models.neural.inference import (build_classifier, build_autoencoder, load_detector,
                                     predict_features, predict_flows)
from models.neural import training
from data.preProcessing.feature_engineering.pipeline import (BASE_NUMERIC, StreamingPreprocessor,
    SelectedPreprocessor, select_feature_names, select_features)
from data.scapy.utils.context import StreamingFlowContext
from data.scapy.utils import context as context_module


def flow(start, duration=1, **kwargs):
    return dict(timestamp=pd.Timestamp('2026-01-01', tz='UTC') + pd.Timedelta(seconds=start),
                duration=duration, source_dataset='capture-a', src_ip='192.0.2.1',
                dst_ip='192.0.2.2', dst_port=80, fwd_bytes=10, bwd_packets=0,
                protocol='tcp', **kwargs)


class FeatureSelectionTests(unittest.TestCase):
    def test_independent_port_missingness_and_robust_profiles(self):
        frame=pd.DataFrame([{**dict.fromkeys(BASE_NUMERIC,0.),'protocol':'tcp','duration':v} for v in (1.,2.,3.,1000000.)])
        frame.loc[0,'fwd_bytes']=np.nan
        robust=StreamingPreprocessor(scaling='robust').fit(frame)
        names=list(robust.get_feature_names_out())
        duration=names.index('numeric__duration')
        self.assertAlmostEqual(robust.mean_[duration],2.5)
        self.assertEqual(robust.quantile_sample_rows_,4)
        selected=SelectedPreprocessor(robust,'full',drop_ports=True,missing_indicators=False)
        self.assertFalse(any('src_port' in n or 'dst_port' in n or n.startswith('missing__') for n in selected.get_feature_names_out()))
        self.assertTrue(np.isfinite(selected.transform(frame)).all())
        split=StreamingPreprocessor(scaling='robust').fit_batches([frame.iloc[:2],frame.iloc[2:]])
        np.testing.assert_array_equal(robust.transform(frame),split.transform(frame))

    def test_selected_preprocessor_roundtrip_and_exported_flow_predictions(self):
        frame = pd.DataFrame([{**dict.fromkeys(BASE_NUMERIC, 0.), 'protocol': 'tcp',
                               'duration': 2., 'fwd_packets': 4., 'bwd_packets': 2.,
                               'fwd_bytes': 40., 'bwd_bytes': 20., 'dst_port': 80.,
                               'source_dataset': 'cic-2017/tiny.csv'},
                              {**dict.fromkeys(BASE_NUMERIC, 0.), 'protocol': 'udp',
                               'duration': 3., 'fwd_packets': 2., 'bwd_packets': None,
                               'fwd_bytes': 8., 'bwd_bytes': None, 'dst_port': 53.,
                               'source_dataset': 'cic-2017/tiny.csv'}])
        base = StreamingPreprocessor(log_byte_features=True, counter_reliability=True).fit(frame)
        selected = SelectedPreprocessor(base, 'common')
        names = list(selected.get_feature_names_out())
        self.assertEqual(selected.training_rows_, 2)
        self.assertTrue(selected.counter_reliability)
        self.assertTrue(selected.log_byte_features)
        self.assertFalse(selected.include_context)
        self.assertEqual(selected.get_numeric_mask().sum(), 14)
        expected = base.transform(frame)[:, selected.indices_]
        np.testing.assert_array_equal(selected.transform(frame), expected)
        self.assertNotIn('numeric__src_port', names)
        self.assertIn('missing__missingindicator_bwd_bytes', names)
        self.assertLess(len(names), len(base.get_feature_names_out()))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'raw').mkdir()
            (root / 'novelty').mkdir()
            artifact = root / 'preprocessor.joblib'
            joblib.dump(selected, artifact)
            restored = joblib.load(artifact)
            np.testing.assert_array_equal(restored.transform(frame), expected)
            self.assertEqual(list(restored.get_feature_names_out()), names)
            self.assertEqual(restored.training_rows_, 2)
            model = build_classifier(len(names)).eval()
            torch.save(model.state_dict(), root / 'raw/best.pt')
            torch.save(build_autoencoder(len(names)).state_dict(), root / 'novelty/best.pt')
            manifest = root / 'preprocessor.json'
            manifest.write_text(json.dumps(dict(model_features=names, feature_profile='reliable_log_bytes')))
            config = dict(output_dir=str(root), model_features=names, signature='tiny-common',
                          feature_profile='reliable_log_bytes', preprocessor_path=str(artifact),
                          preprocessor_manifest_path=str(manifest))
            training._bundle(config, 'raw', 0., 1., root / 'export')
            detector = load_detector(root / 'export')
            result = predict_flows(frame.assign(label=999, src_ip='changed metadata'), detector)
            direct = predict_features(pd.DataFrame(expected, columns=names), detector)
            pd.testing.assert_frame_equal(result, direct)


    def test_common_selection_preserves_order_and_matching_missingness(self):
        names = ['numeric__src_port', 'numeric__duration', 'numeric__fwd_packets',
                 'numeric__bytes_per_packet', 'missing__missingindicator_src_port',
                 'missing__missingindicator_duration', 'protocol__protocol_tcp']
        values = np.arange(14).reshape(2, 7)
        selected, chosen = select_features(values, names, 'common')
        self.assertEqual(chosen, [names[i] for i in (1, 2, 3, 5, 6)])
        np.testing.assert_array_equal(selected, values[:, [1, 2, 3, 5, 6]])
        np.testing.assert_array_equal(select_features(values, names)[0], values)
        with self.assertRaises(ValueError):
            select_feature_names(['numeric__src_ip'], 'common')



class ContextTests(unittest.TestCase):
    def test_disk_context_sorts_completion_without_leaking_unknown_sources(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        dapt='dapt2020-main-csv/csv/enp0s3-tuesday.pcap_Flow.csv'
        rows=[dict(flow(3),source_dataset=dapt), dict(flow(0),source_dataset=dapt),
              dict(flow(0),source_dataset=dapt), dict(flow(4),source_dataset='UWF-ZeekData/UWF-ZeekData22'),
              dict(flow(5),source_dataset='HIKARI2022/a',timestamp=None),
              dict(flow(6),source_dataset=dapt,src_ip=None)]
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'train.parquet'; index=Path(tmp)/'context.sqlite'
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False),file)
            context_module.build_context_index(file,index,batch_size=1)
            result=context_module.read_context_batch(index,0,len(rows))
            self.assertEqual(result.ctx_recent_connections.iloc[:3].tolist(),[2.,0.,0.])
            self.assertTrue(result.iloc[3:].isna().all().all())
            self.assertTrue(result[['ctx_recent_arp_conflicts','ctx_recent_fragment_packets']].isna().all().all())
            context_module.build_context_index(file,index,batch_size=1)
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows[:-1]), preserve_index=False),file)
            with self.assertRaisesRegex(ValueError,'changed|fingerprint'):
                context_module.build_context_index(file,index,batch_size=1)

    def test_context_requires_verified_capture_identity(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        rows=[dict(flow(0),source_dataset='PDMFC/labeled_cicflow_genelen.csv'),
              dict(flow(2),source_dataset='PDMFC/labeled_cicflow_genelen.csv'),
              dict(flow(0),source_dataset='scapy/host_discovery/cap1',capture_id='cap1',scenario='host_discovery'),
              dict(flow(2),source_dataset='scapy/host_discovery/cap1',capture_id='other',scenario='host_discovery')]
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'external.parquet'; index=Path(tmp)/'external.sqlite'
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False),file)
            context_module.build_context_index(file,index,batch_size=2)
            result=context_module.read_context_batch(index,0,len(rows))
            self.assertEqual(result.ctx_recent_connections.iloc[:3].tolist(),[0.,1.,0.])
            self.assertTrue(result.iloc[3].isna().all())

    def test_ties_cross_batches_and_future_rows_do_not_leak(self):
        stream = StreamingFlowContext()
        first = stream.transform(pd.DataFrame([flow(0), flow(0)]))
        tied = stream.transform(pd.DataFrame([flow(0)]))
        later = stream.transform(pd.DataFrame([flow(3)]))
        self.assertEqual(first.ctx_recent_connections.tolist(), [0., 0.])
        self.assertEqual(tied.ctx_recent_connections.tolist(), [0.])
        self.assertEqual(later.iloc[0].tolist(), [3., 1., 1., 0., 0., 30., 1.])

    def test_history_uses_completion_window_and_start_gaps(self):
        stream = StreamingFlowContext()
        rows = [flow(0, 5), flow(2, 5), flow(10, 1), flow(66, 1), flow(68, 1)]
        result = stream.transform(pd.DataFrame(rows))
        self.assertEqual(result.ctx_recent_connections.tolist(), [0., 1., 2., 2., 2.])
        self.assertEqual(result.iloc[2].ctx_recent_connection_gap_mean, 2.)
        self.assertEqual(result.iloc[3].ctx_recent_connection_gap_mean, 8.)
        self.assertLessEqual(stream.retained_rows, 3)

    def test_source_capture_reset_and_missing_timestamps(self):
        stream = StreamingFlowContext(group_columns=('source_dataset', 'capture_id'))
        rows = [dict(flow(0), capture_id='a'), dict(flow(2), capture_id='a'),
                dict(flow(0), capture_id='b'), dict(flow(2), capture_id='b', timestamp=pd.NaT)]
        result = stream.transform(pd.DataFrame(rows))
        self.assertEqual(result.ctx_recent_connections.iloc[:3].tolist(), [0., 1., 0.])
        self.assertTrue(result.iloc[3].isna().all())
        stream.reset()
        self.assertEqual(stream.retained_rows, 0)

    def test_out_of_order_completion_is_rejected(self):
        stream = StreamingFlowContext()
        stream.transform(pd.DataFrame([flow(0, 10)]))
        with self.assertRaisesRegex(ValueError, 'completion'):
            stream.transform(pd.DataFrame([flow(2, 1)]))

    def test_unknown_history_values_remain_null_and_other_sources_expire(self):
        stream = StreamingFlowContext()
        frame = pd.DataFrame([dict(flow(0), fwd_bytes=None, bwd_packets=None),
                              flow(2), dict(flow(100), src_ip='192.0.2.99')])
        result = stream.transform(frame)
        self.assertTrue(pd.isna(result.iloc[1].ctx_recent_outbound_bytes))
        self.assertTrue(pd.isna(result.iloc[1].ctx_recent_unanswered_fraction))
        self.assertEqual(result.iloc[2].ctx_recent_connections, 0.)
        self.assertEqual(stream.retained_rows, 1)




if __name__ == '__main__':
    unittest.main()
