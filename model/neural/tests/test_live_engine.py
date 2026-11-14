import unittest
import numpy as np
import pandas as pd
from model.neural.live_engine import LiveStreamingEngine

class TestLiveStreamingEngine(unittest.TestCase):
    def setUp(self):
        self.engine = LiveStreamingEngine(
            model_dir='model/neural/output/data_repair_v4/tree_behavioral_21/final_model',
            threshold=0.0,
            idle_timeout=15.0,
            active_timeout=60.0,
            rollup_window=60.0
        )

    def test_flow_scoring_and_fields(self):
        # Normal web flow
        flow = {
            'src_ip': '192.168.1.100',
            'dst_ip': '142.250.190.46',
            'src_port': 54321,
            'dst_port': 443,
            'protocol': 6,
            'duration': 0.5,
            'total_packets': 10,
            'fwd_packets': 5,
            'bwd_packets': 5,
            'fwd_bytes': 500,
            'bwd_bytes': 1500,
            'flow_packets_per_sec': 20.0,
            'flow_bytes_per_sec': 4000.0,
            'syn_flag': 1,
            'ack_flag': 1,
            'rst_flag': 0,
            'fin_flag': 1,
            'psh_flag': 0,
            'flow_iat_mean': 0.05,
            'flow_iat_std': 0.01,
            'flow_iat_max': 0.1,
            'flow_iat_min': 0.01,
            'fwd_iat_mean': 0.1,
            'fwd_iat_std': 0.02,
            'fwd_iat_max': 0.2,
            'fwd_iat_min': 0.02,
            'bwd_iat_mean': 0.1,
            'bwd_iat_std': 0.02,
            'bwd_iat_max': 0.2,
            'bwd_iat_min': 0.02,
            'active_mean': 0.0,
            'idle_mean': 0.0,
            'timestamp': 1000.0
        }
        res = self.engine.process_flow(flow)
        self.assertIn(res['alert_category'], ['BENIGN', 'KNOWN_THREAT', 'NOVEL_ANOMALY', 'CRITICAL_HYBRID'])
        self.assertIn('attack_score', res)
        self.assertIn('novelty_score', res)
        self.assertIn('scan_risk_boost', res)
        self.assertIn('alert_count', res)

    def test_asymmetric_routing_fallback(self):
        # Asymmetric route where bwd packets are missing (bwd_packets = 0)
        asym_flow = {
            'src_ip': '10.1.1.20',
            'dst_ip': '10.1.1.50',
            'src_port': 49152,
            'dst_port': 80,
            'protocol': 6,
            'duration': 0.1,
            'total_packets': 4,
            'fwd_packets': 4,
            'bwd_packets': 0,
            'fwd_bytes': 240,
            'bwd_bytes': 0,
            'syn_flag': 1,
            'ack_flag': 0,
            'rst_flag': 0,
            'fin_flag': 0,
            'psh_flag': 0,
            'timestamp': 1001.0
        }
        res = self.engine.process_flow(asym_flow)
        self.assertIn(res['alert_category'], ['BENIGN', 'KNOWN_THREAT', 'NOVEL_ANOMALY', 'CRITICAL_HYBRID'])

    def test_stateful_scan_boost_and_rollup(self):
        # Attacker probing 25 ports sequentially
        alerts = []
        for p in range(1, 26):
            probe = {
                'src_ip': '10.0.0.99',
                'dst_ip': '10.0.0.1',
                'src_port': 40000 + p,
                'dst_port': p,
                'protocol': 6,
                'duration': 0.002,
                'total_packets': 1,
                'fwd_packets': 1,
                'bwd_packets': 0,
                'fwd_bytes': 40,
                'bwd_bytes': 0,
                'syn_flag': 1,
                'ack_flag': 0,
                'rst_flag': 0,
                'fin_flag': 0,
                'psh_flag': 0,
                'flow_iat_mean': 0.0,
                'flow_iat_std': 0.0,
                'flow_iat_max': 0.0,
                'flow_iat_min': 0.0,
                'fwd_iat_mean': 0.0,
                'fwd_iat_std': 0.0,
                'fwd_iat_max': 0.0,
                'fwd_iat_min': 0.0,
                'bwd_iat_mean': 0.0,
                'bwd_iat_std': 0.0,
                'bwd_iat_max': 0.0,
                'bwd_iat_min': 0.0,
                'active_mean': 0.0,
                'idle_mean': 0.0,
                'timestamp': 1000.0 + p * 0.1
            }
            alerts.append(self.engine.process_flow(probe))
        last = alerts[-1]
        self.assertGreater(last['scan_risk_boost'], 0.5)
        self.assertEqual(last['alert_category'], 'KNOWN_THREAT')
        self.assertGreaterEqual(last['alert_count'], 1)

if __name__ == '__main__':
    unittest.main()
