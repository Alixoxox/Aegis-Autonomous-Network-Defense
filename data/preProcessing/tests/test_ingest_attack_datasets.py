"""Tests for Stage B canonical ingestion, unit scaling, and NTLFlowLyzer bug masking."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.adapters.ingest_attack_datasets import (
    ingest_aci_iot_2023,
    ingest_cloud_ddos_2024,
    ingest_insdn,
    ingest_usb_ids_1,
)
from data.preProcessing.utils.cleaning import CANONICAL_COLUMNS

_TEST_SCHEMA = pa.schema([
    ('timestamp', pa.string()), ('src_ip', pa.string()), ('src_port', pa.uint16()),
    ('dst_ip', pa.string()), ('dst_port', pa.uint16()), ('protocol', pa.string()),
    ('duration', pa.float64()), ('fwd_packets', pa.uint64()), ('bwd_packets', pa.uint64()),
    ('fwd_bytes', pa.uint64()), ('bwd_bytes', pa.uint64()), ('flow_bytes_per_sec', pa.float64()),
    ('flow_packets_per_sec', pa.float64()), ('fwd_packet_len_mean', pa.float64()),
    ('bwd_packet_len_mean', pa.float64()), ('packet_len_min', pa.float64()),
    ('packet_len_max', pa.float64()), ('packet_len_mean', pa.float64()),
    ('packet_len_std', pa.float64()), ('flow_iat_mean', pa.float64()),
    ('flow_iat_std', pa.float64()), ('flow_iat_max', pa.float64()), ('flow_iat_min', pa.float64()),
    ('syn_flag', pa.uint64()), ('ack_flag', pa.uint64()), ('rst_flag', pa.uint64()),
    ('fin_flag', pa.uint64()), ('psh_flag', pa.uint64()), ('label', pa.uint8()),
    ('attack_category', pa.string()), ('attack_technique', pa.string()),
    ('source_dataset', pa.string()), ('fwd_ip_bytes', pa.float64()),
    ('bwd_ip_bytes', pa.float64()), ('attack_family', pa.string()),
    ('family_benign_reserved', pa.bool_()),
])


class StageBIngestionTests(unittest.TestCase):
    def test_aci_iot_micros_conversion_and_inf_cleanup(self):
        self.assertEqual(
            _TEST_SCHEMA.names,
            [*CANONICAL_COLUMNS, 'fwd_ip_bytes', 'bwd_ip_bytes', 'attack_family', 'family_benign_reserved'],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / 'aci.csv'
            out_path = root / 'aci.parquet'
            pd.DataFrame([
                {
                    'Timestamp': '2023-01-11 09:00:00', 'Src IP': '10.0.0.1', 'Src Port': 44444,
                    'Dst IP': '10.0.0.2', 'Dst Port': 80, 'Protocol': 6,
                    'Flow Duration': 500_000, 'Total Fwd Packet': 4, 'Total Bwd packets': 2,
                    'Total Length of Fwd Packet': 240, 'Total Length of Bwd Packet': 120,
                    'Flow Bytes/s': 720.0, 'Flow Packets/s': 12.0,
                    'Fwd Packet Length Mean': 60.0, 'Bwd Packet Length Mean': 60.0,
                    'Packet Length Min': 60.0, 'Packet Length Max': 60.0,
                    'Packet Length Mean': 60.0, 'Packet Length Std': 0.0,
                    'Flow IAT Mean': 100_000.0, 'Flow IAT Std': 10_000.0,
                    'Flow IAT Max': 150_000.0, 'Flow IAT Min': -5.0,
                    'SYN Flag Count': 1, 'ACK Flag Count': 1, 'RST Flag Count': 0,
                    'FIN Flag Count': 0, 'PSH Flag Count': 0, 'Label': 'Port Scan',
                },
                {
                    'Timestamp': '2023-01-11 09:00:01', 'Src IP': '10.0.0.3', 'Src Port': 50000,
                    'Dst IP': '10.0.0.4', 'Dst Port': 443, 'Protocol': 17,
                    'Flow Duration': 2_000_000, 'Total Fwd Packet': 2, 'Total Bwd packets': 2,
                    'Total Length of Fwd Packet': 100, 'Total Length of Bwd Packet': 200,
                    'Flow Bytes/s': float('inf'), 'Flow Packets/s': 2.0,
                    'Fwd Packet Length Mean': 50.0, 'Bwd Packet Length Mean': 100.0,
                    'Packet Length Min': 50.0, 'Packet Length Max': 100.0,
                    'Packet Length Mean': 75.0, 'Packet Length Std': 25.0,
                    'Flow IAT Mean': 500_000.0, 'Flow IAT Std': 0.0,
                    'Flow IAT Max': 500_000.0, 'Flow IAT Min': 500_000.0,
                    'SYN Flag Count': 0, 'ACK Flag Count': 0, 'RST Flag Count': 0,
                    'FIN Flag Count': 0, 'PSH Flag Count': 0, 'Label': 'Benign',
                },
            ]).to_csv(csv_path, index=False)

            audit = ingest_aci_iot_2023(csv_path, out_path, _TEST_SCHEMA)
            self.assertEqual(audit['rows'], 2)
            self.assertEqual(audit['attack_rows'], 1)
            self.assertEqual(audit['benign_rows'], 1)
            self.assertEqual(audit['neg_cleaned']['flow_iat_min'], 1)
            self.assertEqual(audit['inf_cleaned']['flow_bytes_per_sec'], 1)
            df = pq.read_table(out_path).to_pandas()
            self.assertAlmostEqual(float(df.loc[0, 'duration']), 0.5)
            self.assertAlmostEqual(float(df.loc[0, 'flow_iat_mean']), 0.1)
            self.assertTrue(pd.isna(df.loc[0, 'flow_iat_min']))
            self.assertEqual(df['protocol'].tolist(), ['tcp', 'udp'])

    def test_cloud_ddos_drops_suspicious_headers_and_masks_1pkt_epoch_iat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / 'cloud.csv'
            out_path = root / 'cloud.parquet'
            pd.DataFrame([
                {
                    'timestamp': '2023-12-18 10:00:00', 'src_ip': '1.1.1.1', 'src_port': '1234',
                    'dst_ip': '2.2.2.2', 'dst_port': '80', 'protocol': 'TCP',
                    'duration': '0.0', 'fwd_packets_count': '1', 'bwd_packets_count': '0',
                    'fwd_total_payload_bytes': '0', 'bwd_total_payload_bytes': '0',
                    'bytes_rate': '0.0', 'packets_rate': '0.0',
                    'fwd_payload_bytes_mean': '0.0', 'bwd_payload_bytes_mean': '0.0',
                    'payload_bytes_min': '0.0', 'payload_bytes_max': '0.0',
                    'payload_bytes_mean': '0.0', 'payload_bytes_std': '0.0',
                    'packets_IAT_mean': '1702910997.5', 'packet_IAT_std': '0.0',
                    'packet_IAT_max': '1702910997.5', 'packet_IAT_min': '1702910997.5',
                    'syn_flag_counts': '1', 'ack_flag_counts': '0', 'rst_flag_counts': '0',
                    'fin_flag_counts': '0', 'psh_flag_counts': '0',
                    'label': 'Attack', 'activity': 'Attack-TCP-SYN',
                },
                {
                    'timestamp': 'timestamp', 'src_ip': 'src_ip', 'src_port': 'src_port',
                    'dst_ip': 'dst_ip', 'dst_port': 'dst_port', 'protocol': 'protocol',
                    'duration': 'duration', 'fwd_packets_count': 'fwd_packets_count', 'bwd_packets_count': 'bwd_packets_count',
                    'fwd_total_payload_bytes': 'fwd_total_payload_bytes', 'bwd_total_payload_bytes': 'bwd_total_payload_bytes',
                    'bytes_rate': 'bytes_rate', 'packets_rate': 'packets_rate',
                    'fwd_payload_bytes_mean': 'fwd_payload_bytes_mean', 'bwd_payload_bytes_mean': 'bwd_payload_bytes_mean',
                    'payload_bytes_min': 'payload_bytes_min', 'payload_bytes_max': 'payload_bytes_max',
                    'payload_bytes_mean': 'payload_bytes_mean', 'payload_bytes_std': 'payload_bytes_std',
                    'packets_IAT_mean': 'packets_IAT_mean', 'packet_IAT_std': 'packet_IAT_std',
                    'packet_IAT_max': 'packet_IAT_max', 'packet_IAT_min': 'packet_IAT_min',
                    'syn_flag_counts': 'syn_flag_counts', 'ack_flag_counts': 'ack_flag_counts',
                    'rst_flag_counts': 'rst_flag_counts', 'fin_flag_counts': 'fin_flag_counts',
                    'psh_flag_counts': 'psh_flag_counts', 'label': 'label', 'activity': 'activity',
                },
                {
                    'timestamp': '2023-12-18 10:00:02', 'src_ip': '1.1.1.1', 'src_port': '1235',
                    'dst_ip': '2.2.2.2', 'dst_port': '443', 'protocol': 'TCP',
                    'duration': '0.5', 'fwd_packets_count': '5', 'bwd_packets_count': '5',
                    'fwd_total_payload_bytes': '200', 'bwd_total_payload_bytes': '300',
                    'bytes_rate': '1000.0', 'packets_rate': '20.0',
                    'fwd_payload_bytes_mean': '40.0', 'bwd_payload_bytes_mean': '60.0',
                    'payload_bytes_min': '40.0', 'payload_bytes_max': '60.0',
                    'payload_bytes_mean': '50.0', 'payload_bytes_std': '10.0',
                    'packets_IAT_mean': '0.05', 'packet_IAT_std': '0.01',
                    'packet_IAT_max': '0.1', 'packet_IAT_min': '0.01',
                    'syn_flag_counts': '1', 'ack_flag_counts': '8', 'rst_flag_counts': '0',
                    'fin_flag_counts': '1', 'psh_flag_counts': '1',
                    'label': 'Suspicious', 'activity': 'Suspicious',
                },
                {
                    'timestamp': '2023-12-18 10:00:03', 'src_ip': '1.1.1.1', 'src_port': '1236',
                    'dst_ip': '2.2.2.2', 'dst_port': '443', 'protocol': 'TCP',
                    'duration': '0.4', 'fwd_packets_count': '2', 'bwd_packets_count': '2',
                    'fwd_total_payload_bytes': '100', 'bwd_total_payload_bytes': '100',
                    'bytes_rate': '500.0', 'packets_rate': '10.0',
                    'fwd_payload_bytes_mean': '50.0', 'bwd_payload_bytes_mean': '50.0',
                    'payload_bytes_min': '50.0', 'payload_bytes_max': '50.0',
                    'payload_bytes_mean': '50.0', 'payload_bytes_std': '0.0',
                    'packets_IAT_mean': '0.12', 'packet_IAT_std': '0.01',
                    'packet_IAT_max': '0.15', 'packet_IAT_min': '0.10',
                    'syn_flag_counts': '1', 'ack_flag_counts': '2', 'rst_flag_counts': '0',
                    'fin_flag_counts': '0', 'psh_flag_counts': '0',
                    'label': 'Benign', 'activity': 'Benign',
                },
            ]).to_csv(csv_path, index=False)

            audit = ingest_cloud_ddos_2024(csv_path, out_path, _TEST_SCHEMA)
            self.assertEqual(audit['rows'], 2)
            self.assertEqual(audit['iat_bug_masked'], 1)
            df = pq.read_table(out_path).to_pandas()
            self.assertTrue(pd.isna(df.loc[0, 'flow_iat_mean']))
            self.assertTrue(pd.isna(df.loc[0, 'flow_iat_max']))
            self.assertAlmostEqual(float(df.loc[1, 'flow_iat_mean']), 0.12)

    def test_usb_ids_1_caps_flood_while_keeping_benign_and_slow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fname, n_hulk in (
                ('USB-IDS-1-TRAIN.parquet', 100),
                ('USB-IDS-1-VALIDATION.parquet', 20),
                ('USB-IDS-1-TEST.parquet', 20),
            ):
                rows = []
                for lbl, cnt in (
                    ('Benign', 5), ('Slowloris-NoDefense', 3),
                    ('Hulk-NoDefense', n_hulk), ('Unrecognised-New-Label', 1),
                ):
                    for _ in range(cnt):
                        rows.append({
                            'Protocol': 6, 'Flow Duration': 1_500_000, 'Total Fwd Packet': 5,
                            'Total Bwd packets': 4, 'Total Length of Fwd Packet': 200,
                            'Total Length of Bwd Packet': 300, 'Flow Bytes/s': 333.0,
                            'Flow Packets/s': 6.0, 'Fwd Packet Length Mean': 40.0,
                            'Bwd Packet Length Mean': 75.0, 'Packet Length Min': 40.0,
                            'Packet Length Max': 100.0, 'Packet Length Mean': 55.0,
                            'Packet Length Std': 15.0, 'Flow IAT Mean': 200_000.0,
                            'Flow IAT Std': 50_000.0, 'Flow IAT Max': 300_000.0,
                            'Flow IAT Min': 10_000.0, 'SYN Flag Count': 1,
                            'ACK Flag Count': 5, 'RST Flag Count': 0, 'FIN Flag Count': 1,
                            'PSH Flag Count': 1, 'Label': lbl,
                        })
                pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), root / fname)

            out_path = root / 'usb.parquet'
            audit = ingest_usb_ids_1(root, out_path, _TEST_SCHEMA, max_flood_per_variant=20, seed=7)
            self.assertEqual(audit['benign_rows'], 15)
            # 3*3=9 Slowloris kept + round(20*0.70)=14 TRAIN + round(20*0.15)=3 VAL + 3 TEST = 29 attacks
            self.assertEqual(audit['attack_rows'], 9 + 14 + 3 + 3)
            tbl = pq.read_table(out_path)
            self.assertEqual(tbl.schema, _TEST_SCHEMA)
            self.assertTrue(tbl.column('src_port').to_pandas().isna().all())
            self.assertEqual(tbl.column('label').to_pylist().count(None), 3)
            self.assertEqual(tbl.column('attack_category').to_pylist().count(None), 3)
            self.assertEqual(tbl.column('attack_family').to_pylist().count(None), 3)

    def test_insdn_ingestion_and_probe_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / 'sample.csv'
            out_path = root / 'insdn.parquet'
            pd.DataFrame([
                {
                    'Timestamp': '2020-02-19 09:00:00', 'Src IP': '10.0.0.1', 'Src Port': 50000,
                    'Dst IP': '10.0.0.2', 'Dst Port': 80, 'Protocol': 6,
                    'Flow Duration': 1_000_000, 'Tot Fwd Pkts': 5, 'Tot Bwd Pkts': 5,
                    'TotLen Fwd Pkts': 300, 'TotLen Bwd Pkts': 400,
                    'Flow Byts/s': 700.0, 'Flow Pkts/s': 10.0,
                    'Fwd Pkt Len Mean': 60.0, 'Bwd Pkt Len Mean': 80.0,
                    'Pkt Len Min': 40.0, 'Pkt Len Max': 100.0,
                    'Pkt Len Mean': 70.0, 'Pkt Len Std': 10.0,
                    'Flow IAT Mean': 100_000.0, 'Flow IAT Std': 10_000.0,
                    'Flow IAT Max': 200_000.0, 'Flow IAT Min': -10.0,
                    'SYN Flag Cnt': 1, 'ACK Flag Cnt': 1, 'RST Flag Cnt': 0, 'FIN Flag Cnt': 0,
                    'PSH Flag Cnt': 1, 'Label': 'Normal',
                },
                {
                    'Timestamp': '2020-02-19 09:01:00', 'Src IP': '192.168.1.100', 'Src Port': 50001,
                    'Dst IP': '10.0.0.2', 'Dst Port': 22, 'Protocol': 6,
                    'Flow Duration': 50_000, 'Tot Fwd Pkts': 1, 'Tot Bwd Pkts': 0,
                    'TotLen Fwd Pkts': 60, 'TotLen Bwd Pkts': 0,
                    'Flow Byts/s': 1200.0, 'Flow Pkts/s': 20.0,
                    'Fwd Pkt Len Mean': 60.0, 'Bwd Pkt Len Mean': 0.0,
                    'Pkt Len Min': 60.0, 'Pkt Len Max': 60.0,
                    'Pkt Len Mean': 60.0, 'Pkt Len Std': 0.0,
                    'Flow IAT Mean': 0.0, 'Flow IAT Std': 0.0,
                    'Flow IAT Max': 0.0, 'Flow IAT Min': 0.0,
                    'SYN Flag Cnt': 1, 'ACK Flag Cnt': 0, 'RST Flag Cnt': 0, 'FIN Flag Cnt': 0,
                    'PSH Flag Cnt': 0, 'Label': 'Probe',
                },
            ]).to_csv(csv_path, index=False)

            audit = ingest_insdn(root, out_path, _TEST_SCHEMA)
            self.assertEqual(audit['benign_rows'], 1)
            self.assertEqual(audit['attack_rows'], 1)
            self.assertEqual(audit['categories']['insdn:probe'], 1)
            self.assertEqual(audit['neg_cleaned']['flow_iat_min'], 1)

            tbl = pq.read_table(out_path)
            self.assertEqual(tbl.schema, _TEST_SCHEMA)
            self.assertAlmostEqual(tbl.column('duration').to_pylist()[0], 1.0)
            self.assertEqual(tbl.column('protocol').to_pylist(), ['tcp', 'tcp'])
            self.assertEqual(tbl.column('label').to_pylist(), [0, 1])
            self.assertEqual(tbl.column('attack_family').to_pylist(), ['benign', 'probe'])


    def test_insdn_all_attack_labels_and_unknown_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_path = root / 'insdn_labels.parquet'
            base = {
                'Timestamp': '2020-02-19 09:00:00',
                'Src IP': '10.0.0.1', 'Src Port': 50000,
                'Dst IP': '10.0.0.2', 'Dst Port': 80, 'Protocol': 6,
                'Flow Duration': 1_000_000, 'Tot Fwd Pkts': 5, 'Tot Bwd Pkts': 5,
                'TotLen Fwd Pkts': 300, 'TotLen Bwd Pkts': 400,
                'Flow Byts/s': 700.0, 'Flow Pkts/s': 10.0,
                'Fwd Pkt Len Mean': 60.0, 'Bwd Pkt Len Mean': 80.0,
                'Pkt Len Min': 40.0, 'Pkt Len Max': 100.0,
                'Pkt Len Mean': 70.0, 'Pkt Len Std': 10.0,
                'Flow IAT Mean': 100_000.0, 'Flow IAT Std': 10_000.0,
                'Flow IAT Max': 200_000.0, 'Flow IAT Min': 0.0,
                'SYN Flag Cnt': 1, 'ACK Flag Cnt': 1, 'RST Flag Cnt': 0,
                'FIN Flag Cnt': 0, 'PSH Flag Cnt': 1,
            }
            labels = [
                'Normal', 'DDoS', 'DDoS ', 'DoS', 'Probe',
                'BFA', 'Web-Attack', 'BOTNET', 'U2R', 'UNKNOWN',
            ]
            pd.DataFrame([{**base, 'Label': label} for label in labels]).to_csv(
                root / 'labels.csv', index=False
            )

            audit = ingest_insdn(root, out_path, _TEST_SCHEMA)
            self.assertEqual(audit['benign_rows'], 1)
            self.assertEqual(audit['attack_rows'], 8)

            tbl = pq.read_table(out_path)
            self.assertEqual(tbl.schema, _TEST_SCHEMA)
            self.assertEqual(
                tbl.column('label').to_pylist(),
                [0, 1, 1, 1, 1, 1, 1, 1, 1, None],
            )
            self.assertEqual(
                tbl.column('attack_category').to_pylist(),
                [
                    'benign', 'insdn:ddos', 'insdn:ddos', 'insdn:dos',
                    'insdn:probe', 'insdn:bfa', 'insdn:web_attack',
                    'insdn:botnet', 'insdn:u2r', None,
                ],
            )
            self.assertEqual(
                tbl.column('attack_family').to_pylist(),
                [
                    'benign', 'ddos', 'ddos', 'dos', 'probe',
                    'bfa', 'web_attack', 'botnet', 'u2r', None,
                ],
            )


if __name__ == '__main__':
    unittest.main()

