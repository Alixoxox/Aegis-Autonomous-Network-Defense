"""Raw recovery must reproduce the entire cohort, including ambiguous projections."""
import csv
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
from pyarrow import parquet as pq

from data.preProcessing.utils.cleaning import _read_source, _clean_source, _consolidate, _stream_schema
from data.preProcessing.utils.extended_cic import EXTENDED_COLUMNS, recover_extended


class ExtendedCicTests(unittest.TestCase):
    def fixture(self, root, source='cic-2018/day.csv', init_column='Init Fwd Win Byts'):
        path = root / source
        path.parent.mkdir()
        header = ['Dst Port', 'Protocol', 'Flow Duration', 'Tot Fwd Pkts', 'Label',
                  'Fwd Pkt Len Min', 'Fwd Pkt Len Max', 'Fwd Pkt Len Std',
                  'Fwd IAT Mean', init_column, 'Idle Min', 'Idle Max']
        one = ['80', '6', '2000000', '2', 'BENIGN', '1', '10', '2', '1000000', '8192', '-1', 'Infinity']
        # The canonical projection is identical; extra measurements establish distinct raw records.
        two = [*one]
        two[5] = '3'
        attack = [*one]
        attack[4] = 'Infilteration'
        attack[8] = 'bad'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerows([header, one, header, one, two, attack])
        raw, mapping, _ = _read_source(path)
        clean, _ = _clean_source(raw, mapping, source, True, 'cic')
        clean, _, _, _ = _consolidate(clean, 'cic')
        table = pa.Table.from_pandas(clean, preserve_index=False).cast(_stream_schema())
        input_path = root / 'clean.parquet'
        pq.write_table(table, input_path)
        return input_path, table

    def test_replay_preserves_distinct_raw_records_and_labels_across_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, expected = self.fixture(root)
            out = root / 'extended.parquet'
            report = recover_extended(path, root, out, batch_size=1)
            actual = pq.read_table(out)
            self.assertEqual(len(EXTENDED_COLUMNS), 24)
            self.assertTrue(actual.select(expected.column_names).equals(expected))
            self.assertEqual(actual['cic_fwd_packet_len_min'].to_pylist(), [1., 3., 1.])
            self.assertEqual(actual['cic_fwd_iat_mean'].to_pylist(), [1., 1., None])
            self.assertEqual(actual['cic_init_fwd_win_bytes'].to_pylist(), [8192.] * 3)
            self.assertEqual(actual['cic_idle_min'].null_count, 3)
            self.assertEqual(report['rows'], 3)
            self.assertEqual(report['labels_modified'], 0)
            self.assertTrue(Path(str(out) + '.manifest.json').is_file())
            with self.assertRaises(FileExistsError):
                recover_extended(path, root, out)

    def test_partial_cohort_or_changed_label_is_rejected_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, table = self.fixture(root)
            for name, altered in [('subset', table.slice(0, 1)), ('reorder', table.take(pa.array([2, 0, 1])))]:
                pq.write_table(altered, path)
                out = root / (name + '.parquet')
                with self.assertRaisesRegex(ValueError, 'Canonical replay mismatch|shorter than raw replay'):
                    recover_extended(path, root, out, batch_size=2)
                self.assertFalse(out.exists())

    def test_cic17_original_window_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = self.fixture(root, 'cic-2017/day.csv', 'Init_Win_bytes_forward')
            out = root / 'extended.parquet'
            recover_extended(path, root, out, batch_size=2)
            self.assertEqual(pq.read_table(out)['cic_init_fwd_win_bytes'].to_pylist(), [8192.] * 3)

    def test_global_dictionary_order_does_not_change_logical_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, table = self.fixture(root)
            for name in ('protocol', 'source_dataset', 'attack_category'):
                values = table[name].to_pylist()
                dictionary = ['unused-global-value', *dict.fromkeys(values)]
                indices = pa.array([dictionary.index(value) for value in values], pa.int32())
                encoded = pa.DictionaryArray.from_arrays(indices, pa.array(dictionary, pa.string()))
                table = table.set_column(table.column_names.index(name), name, encoded)
            pq.write_table(table, path)
            out = root / 'extended.parquet'
            recover_extended(path, root, out, batch_size=1)
            actual = pq.read_table(out).select(table.column_names).cast(_stream_schema())
            self.assertTrue(actual.equals(table.cast(_stream_schema())))

    def test_other_sources_null_and_input_extra_columns_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, table = self.fixture(root)
            other = table.slice(0, 1).set_column(table.column_names.index('source_dataset'), 'source_dataset', pa.array(['HIKARI2022/a.csv']))
            table = pa.concat_tables([table, other]).append_column('attack_family', pa.array(['x'] * 4))
            pq.write_table(table, path)
            out = root / 'extended.parquet'
            recover_extended(path, root, out, batch_size=2)
            actual = pq.read_table(out)
            self.assertTrue(actual.select(table.column_names).equals(table))
            self.assertTrue(all(actual[name][-1].as_py() is None for name in EXTENDED_COLUMNS))


if __name__ == '__main__':
    unittest.main()

