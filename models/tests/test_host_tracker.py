"""Unit tests for streaming HostWindowTracker scan disambiguation and fanout tracking."""

import unittest
import numpy as np
import pandas as pd

from models.neural.host_tracker import HostWindowTracker


class TestHostWindowTracker(unittest.TestCase):
    def test_single_flow_has_zero_boost(self):
        tracker = HostWindowTracker(window_seconds=10.0)
        ports, boost = tracker.observe("192.168.1.50", 443, timestamp=100.0)
        self.assertEqual(ports, 1)
        self.assertEqual(boost, 0.0)

    def test_multiple_flows_to_same_port_have_zero_boost(self):
        tracker = HostWindowTracker(window_seconds=10.0)
        for i in range(10):
            ports, boost = tracker.observe("192.168.1.50", 443, timestamp=100.0 + i * 0.1)
        self.assertEqual(ports, 1)
        self.assertEqual(boost, 0.0)

    def test_multi_port_scan_receives_elevated_boost(self):
        tracker = HostWindowTracker(window_seconds=10.0)
        # Scan 20 distinct ports within 5 seconds
        for p in range(1, 21):
            ports, boost = tracker.observe("10.0.0.99", p, timestamp=200.0 + p * 0.1, is_syn_only=True)
        self.assertEqual(ports, 20)
        self.assertGreater(boost, 0.7)
        self.assertLessEqual(boost, 1.75)

    def test_dormant_events_expire_after_window(self):
        tracker = HostWindowTracker(window_seconds=10.0)
        # Observe port 80 at t=100
        tracker.observe("10.0.0.5", 80, timestamp=100.0)
        # Observe port 81 at t=101
        ports, _ = tracker.observe("10.0.0.5", 81, timestamp=101.0)
        self.assertEqual(ports, 2)
        # Jump past window to t=120
        ports, boost = tracker.observe("10.0.0.5", 443, timestamp=120.0)
        self.assertEqual(ports, 1)
        self.assertEqual(boost, 0.0)

    def test_null_or_invalid_ip_handled_gracefully(self):
        tracker = HostWindowTracker(window_seconds=10.0)
        ports, boost = tracker.observe(None, 80)
        self.assertEqual(ports, 1)
        self.assertEqual(boost, 0.0)
        ports, boost = tracker.observe("", 80)
        self.assertEqual(ports, 1)
        self.assertEqual(boost, 0.0)


if __name__ == "__main__":
    unittest.main()

