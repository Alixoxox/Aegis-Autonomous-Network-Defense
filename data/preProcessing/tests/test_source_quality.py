import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data.preProcessing.utils.source_quality import _cic_loic, _uwf


class SourceQualityTests(unittest.TestCase):
    def test_cic_loic_zero_payload_predicate_matches_canonical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'loic.csv'
            columns = ['Label', 'TotLen Fwd Pkts', 'TotLen Bwd Pkts', 'Flow Byts/s']
            with raw.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerows([
                    ['Benign', '10', '10', '1'],
                    ['Benign', '0', '0', '0'],
                    ['DDoS attacks-LOIC-HTTP', '0', '0', '0'],
                    ['DDoS attacks-LOIC-HTTP', '5', '0', '2'],
                ])
            canonical = root / 'canonical.parquet'
            pd.DataFrame({
                'source_dataset': ['cic-2018\\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv'] * 4,
                'label': [0, 0, 1, 1], 'attack_category': ['benign', 'benign', 'cic:x', 'cic:x'],
                'fwd_bytes': [10, 0, 0, 5], 'bwd_bytes': [10, 0, 0, 0],
                'flow_bytes_per_sec': [1, 0, 0, 2],
            }).to_parquet(canonical, index=False)
            found = _cic_loic(raw, canonical)
            self.assertEqual((found['raw']['rows'], found['raw']['attacks'],
                              found['raw']['zero_bytes'], found['raw']['benign']), (4, 2, 1, 2))
            self.assertEqual((found['canonical']['rows'], found['canonical']['zero_bytes']), (4, 1))

    def test_uwf_nonbinary_and_conflicting_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'UWF'
            capture = root / 'Capture'
            capture.mkdir(parents=True)
            path = capture / 'flows.csv'
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['uid', 'label_binary', 'label_tactic', 'mitre_attack_tactics'])
                writer.writerows([
                    ['a', 'True', 'Credential Access', 'none'],
                    ['a', 'False', 'Benign', 'none'],
                    ['b', 'maybe', 'Unknown', 'none'],
                ])
            found = _uwf(root)
            record = found['files'][0]
            self.assertEqual(record['rows'], 3)
            self.assertEqual(record['nonbinary'], 1)
            self.assertEqual(record['conflicting_annotations'], 1)


if __name__ == '__main__':
    unittest.main()
