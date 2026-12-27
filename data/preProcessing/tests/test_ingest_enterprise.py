"""Unit tests for enterprise dataset ingestion, TCP flag bitmask unpacking, and ratio enforcement."""

import unittest
import csv
import gzip
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from data.preProcessing.adapters.ingest_enterprise_datasets import (
    EnterpriseDataIngester,
    enforce_minimum_attack_ratio,
    is_east_west_flow,
    is_rfc1918,
    map_zeek_conn_state_flags,
    unpack_tcp_flags_bitmask,
)
from data.preProcessing.utils.cleaning import CANONICAL_COLUMNS
from data.preProcessing.adapters.ingest_company_telemetry import parse_fortigate_traffic


class TestIngestEnterprise(unittest.TestCase):

    def test_fortigate_label_rules_with_temporary_gzip_fixture(self):
        raw_events = [
            "srcip=192.168.1.10 dstip=10.0.0.5 srcport=1234 dstport=445 proto=6 action=deny",
            "srcip=192.168.1.20 dstip=10.0.0.8 srcport=1235 dstport=443 proto=6 action=accept",
            "srcip=8.8.8.8 dstip=10.0.0.9 srcport=50000 dstport=22 proto=6 action=accept",
            "srcip=192.168.1.30 dstip=10.0.0.10 proto=1 action=deny service=PING",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fortigate_fixture.csv.gz"
            with gzip.open(fixture, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["_raw"])
                for event in raw_events:
                    writer.writerow([event])

            df = parse_fortigate_traffic(fixture, max_rows=10)

        self.assertEqual(len(df), 4)

        self.assertEqual(df.loc[0, "label"], 1)
        self.assertEqual(df.loc[0, "attack_category"], "firewall_blocked_probe")
        self.assertEqual(df.loc[0, "attack_family"], "fgt_perimeter_probe")

        self.assertEqual(df.loc[1, "label"], 0)
        self.assertEqual(df.loc[1, "attack_category"], "benign")

        self.assertEqual(df.loc[2, "label"], 1)
        self.assertEqual(df.loc[2, "attack_category"], "external_recon_exploit")
        self.assertEqual(df.loc[2, "attack_family"], "fgt_external_recon")

        self.assertEqual(df.loc[3, "protocol"], "icmp")
        self.assertEqual(int(df.loc[3, "dst_port"]), 0)
        self.assertEqual(df.loc[3, "label"], 1)


    def test_tcp_flag_bitmask_unpacking(self):
        # 0x02: SYN
        # 0x10: ACK
        # 0x12: SYN-ACK (18)
        # 0x04: RST
        # 0x01: FIN
        # 0x18: PSH-ACK (24)
        flags = pd.Series([2, 16, 18, 4, 1, '0x12', 0, np.nan])
        unpacked = unpack_tcp_flags_bitmask(flags)

        self.assertIn('syn_flag', unpacked)
        self.assertIn('ack_flag', unpacked)
        self.assertIn('rst_flag', unpacked)
        self.assertIn('fin_flag', unpacked)
        self.assertIn('psh_flag', unpacked)

        syn = unpacked['syn_flag'].tolist()
        ack = unpacked['ack_flag'].tolist()
        rst = unpacked['rst_flag'].tolist()
        fin = unpacked['fin_flag'].tolist()

        # Row 0: 2 (SYN)
        self.assertEqual(syn[0], 1)
        self.assertEqual(ack[0], 0)

        # Row 1: 16 (ACK)
        self.assertEqual(syn[1], 0)
        self.assertEqual(ack[1], 1)

        # Row 2: 18 (SYN-ACK)
        self.assertEqual(syn[2], 1)
        self.assertEqual(ack[2], 1)

        # Row 3: 4 (RST)
        self.assertEqual(rst[3], 1)
        self.assertEqual(syn[3], 0)

        # Row 4: 1 (FIN)
        self.assertEqual(fin[4], 1)

        # Row 5: '0x12' (SYN-ACK hex string)
        self.assertEqual(syn[5], 1)
        self.assertEqual(ack[5], 1)

        # Row 6: 0 (No flags)
        self.assertEqual(syn[6], 0)
        self.assertEqual(ack[6], 0)

        # Row 7: NaN
        self.assertTrue(pd.isna(syn[7]))

    def test_zeek_conn_state_mapping(self):
        states = pd.Series(['S0', 'SF', 'REJ', 'RSTO', 'OTH'])
        unpacked = map_zeek_conn_state_flags(states)

        syn = unpacked['syn_flag'].tolist()
        ack = unpacked['ack_flag'].tolist()
        rst = unpacked['rst_flag'].tolist()
        fin = unpacked['fin_flag'].tolist()

        # S0: Connection attempt, no reply
        self.assertEqual((syn[0], ack[0], rst[0]), (1, 0, 0))

        # SF: Normal SYN -> Established -> FIN
        self.assertEqual((syn[1], ack[1], fin[1]), (1, 1, 1))

        # REJ: Reset rejection
        self.assertEqual((syn[2], ack[2], rst[2]), (1, 0, 1))

        # RSTO: Established reset
        self.assertEqual((syn[3], ack[3], rst[3]), (1, 1, 1))

        # OTH: Other / mid-stream traffic
        self.assertEqual((syn[4], ack[4], rst[4]), (0, 0, 0))

    def test_rfc1918_and_east_west_classification(self):
        srcs = pd.Series(['10.0.1.10', '172.16.5.2', '192.168.1.100', '8.8.8.8', 'invalid_ip'])
        dsts = pd.Series(['10.0.1.20', '8.8.4.4', '192.168.1.1', '1.1.1.1', '10.0.0.1'])

        src_priv = is_rfc1918(srcs).tolist()
        self.assertEqual(src_priv, [True, True, True, False, False])

        east_west = is_east_west_flow(srcs, dsts).tolist()
        # Row 0: 10.0.1.10 -> 10.0.1.20 (Private to Private = East-West)
        self.assertTrue(east_west[0])
        # Row 1: 172.16.5.2 -> 8.8.4.4 (Private to Public = North-South egress)
        self.assertFalse(east_west[1])
        # Row 2: 192.168.1.100 -> 192.168.1.1 (Private to Private = East-West)
        self.assertTrue(east_west[2])
        # Row 3: 8.8.8.8 -> 1.1.1.1 (Public to Public = External)
        self.assertFalse(east_west[3])

    def test_enforce_minimum_attack_ratio_downsampling(self):
        # Heavy benign enterprise imbalance: 20 attacks, 980 benign (2% attack)
        n_attacks = 20
        n_benign = 980
        df = pd.DataFrame({
            'flow_id': range(n_attacks + n_benign),
            'label': [1] * n_attacks + [0] * n_benign,
            'duration': [0.1] * (n_attacks + n_benign),
        })

        balanced = enforce_minimum_attack_ratio(df, min_attack_share=0.50, random_state=42)

        # 1. 100% of attack flows must be preserved
        self.assertEqual((balanced['label'] == 1).sum(), n_attacks)

        # 2. Attack share must be at least 50%
        attack_share = (balanced['label'] == 1).mean()
        self.assertGreaterEqual(attack_share, 0.50)

        # 3. For 20 attacks, target benign at 50% is 20 rows -> total 40
        self.assertEqual(len(balanced), 40)

        # Test when attack share is already >= target
        df_dense = pd.DataFrame({'label': [1, 1, 1, 0]}) # 75% attack
        unchanged = enforce_minimum_attack_ratio(df_dense, min_attack_share=0.50)
        self.assertEqual(len(unchanged), 4)

    def test_ingest_netflow_and_clamping(self):
        raw = pd.DataFrame([{
            'IPV4_SRC_ADDR': '192.168.10.5',
            'IPV4_DST_ADDR': '10.0.0.1',
            'L4_SRC_PORT': 44300,
            'L4_DST_PORT': 445,
            'PROTOCOL': 6,
            'IN_PKTS': 10,
            'OUT_PKTS': 5,
            'IN_BYTES': 1500,
            'OUT_BYTES': 750,
            'TCP_FLAGS': 18, # SYN-ACK
            'FIRST_SWITCHED': 1000,
            'LAST_SWITCHED': 1000.005, # 5 microseconds -> duration = 0.000005
            'label': 1,
        }])

        ingester = EnterpriseDataIngester()
        df = ingester.ingest_netflow(raw, min_attack_share=0.50)

        # Verify rate clamping occurred (duration >= 0.001s)
        self.assertAlmostEqual(df.loc[0, 'duration'], 0.001, delta=1e-5)
        # flow_packets_per_sec should not explode (<= 20,000)
        self.assertLessEqual(df.loc[0, 'flow_packets_per_sec'], 20000.0)

        # Check canonical columns and TCP flag extraction
        self.assertEqual(df.loc[0, 'syn_flag'], 1)
        self.assertEqual(df.loc[0, 'ack_flag'], 1)
        self.assertEqual(df.loc[0, 'rst_flag'], 0)
        self.assertEqual(df.loc[0, 'protocol'], 'tcp')
        self.assertEqual(df.loc[0, 'label'], 1)

    def test_ingest_zeek_schema(self):
        raw = pd.DataFrame([{
            'ts': '2026-11-13 10:00:00',
            'id.orig_h': '10.0.0.5',
            'id.resp_h': '10.0.0.2',
            'id.orig_p': 55555,
            'id.resp_p': 80,
            'proto': 'tcp',
            'orig_pkts': 4,
            'resp_pkts': 3,
            'orig_bytes': 300,
            'resp_bytes': 600,
            'duration': 0.125,
            'conn_state': 'SF',
            'label': 0,
        }])

        ingester = EnterpriseDataIngester()
        df = ingester.ingest_zeek_conn(raw, min_attack_share=0.50)

        self.assertEqual(df.loc[0, 'protocol'], 'tcp')
        self.assertEqual(df.loc[0, 'syn_flag'], 1)
        self.assertEqual(df.loc[0, 'ack_flag'], 1)
        self.assertEqual(df.loc[0, 'fin_flag'], 1)
        self.assertEqual(df.loc[0, 'rst_flag'], 0)
        self.assertEqual(df.loc[0, 'label'], 0)

    def test_ingested_splunk_botsv1_parquet_integrity(self):
        import pyarrow.parquet as pq
        from pathlib import Path
        parquet_path = Path(r"C:\Materials\FYDP - Datasets\canonical_extra\splunk_botsv1.parquet")
        if not parquet_path.exists():
            self.skipTest("splunk_botsv1.parquet not yet generated")

        table = pq.read_table(parquet_path)
        self.assertEqual(len(table.schema), 36)
        df = table.to_pandas()
        self.assertGreaterEqual(len(df), 50000)
        attack_share = (df['label'] == 1).mean()
        self.assertAlmostEqual(attack_share, 0.50, delta=0.01)
        self.assertIn('insider_lateral_movement', set(df['attack_category']))
        self.assertIn('external_recon_exploit', set(df['attack_category']))
        self.assertGreaterEqual(float(df['duration'].min()), 0.001)
        self.assertLessEqual(float(df['flow_packets_per_sec'].max()), 20000.0)

    def test_ingested_splunk_ad_firewall_parquet_integrity(self):
        import pyarrow.parquet as pq
        from pathlib import Path
        parquet_path = Path(r"C:\Materials\FYDP - Datasets\canonical_extra\splunk_enterprise_ad_firewall.parquet")
        if not parquet_path.exists():
            self.skipTest("splunk_enterprise_ad_firewall.parquet not yet generated")

        table = pq.read_table(parquet_path)
        self.assertEqual(len(table.schema), 36)
        df = table.to_pandas()
        self.assertGreaterEqual(len(df), 50000)
        attack_share = (df['label'] == 1).mean()
        self.assertAlmostEqual(attack_share, 0.50, delta=0.01)
        self.assertIn('fortinet_fortigate', set(df['source_dataset']))
        self.assertIn('splunk_ldap', set(df['source_dataset']))
        self.assertIn('splunk_smb', set(df['source_dataset']))
        self.assertGreaterEqual(float(df['duration'].min()), 0.001)
        self.assertLessEqual(float(df['flow_packets_per_sec'].max()), 20000.0)

    def test_ingested_enterprise_malware_ransomware_parquet_integrity(self):
        import pyarrow.parquet as pq
        from pathlib import Path
        parquet_path = Path(r"C:\Materials\FYDP - Datasets\canonical_extra\enterprise_malware_ransomware.parquet")
        if not parquet_path.exists():
            self.skipTest("enterprise_malware_ransomware.parquet not yet generated")

        table = pq.read_table(parquet_path)
        self.assertEqual(len(table.schema), 36)
        df = table.to_pandas()
        self.assertGreaterEqual(len(df), 80000)
        attack_share = (df['label'] == 1).mean()
        self.assertGreaterEqual(attack_share, 0.50)
        self.assertIn('wannacry_ransomware', set(df['attack_family']))
        self.assertIn('trickbot_lateral', set(df['attack_family']))
        self.assertGreaterEqual(float(df['duration'].min()), 0.001)
        self.assertLessEqual(float(df['flow_packets_per_sec'].max()), 20000.0)


if __name__ == '__main__':
    unittest.main()

