"""Tests for AEGIS backend API, stateful flow aggregator, simulation safety, PCAP, and datasets."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from scapy.all import IP, TCP, UDP, Raw, wrpcap

from data.scapy.utils.flows import flow_row, read_flows
from demo.backend.app import app, simulation_manager
from demo.backend.capture.interfaces import list_network_interfaces
from demo.backend.flows.aggregator import StatefulFlowAggregator
from demo.backend.inference.engine import ModelEngine
from demo.backend.simulation.engine import validate_safe_target


def _build_sample_packets():
    p1 = IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=50001, dport=80, flags="S", seq=100)
    p1.time = 1000.0
    p2 = IP(src="10.0.0.2", dst="10.0.0.1") / TCP(sport=80, dport=50001, flags="SA", seq=200, ack=101)
    p2.time = 1000.01
    p3 = IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=50001, dport=80, flags="PA", seq=101, ack=201) / Raw(b"GET / HTTP/1.1\r\n\r\n")
    p3.time = 1000.02
    p4 = IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=50001, dport=80, flags="R", seq=119)
    p4.time = 1000.05
    p5 = IP(src="10.0.0.5", dst="10.0.0.6") / UDP(sport=5353, dport=53) / Raw(b"dnsquery")
    p5.time = 1001.0
    return [p1, p2, p3, p4, p5]


def synthetic_flows() -> pd.DataFrame:
    rows = []
    for index in range(240):
        label = index % 2
        kind = ("scan", "application", "critical")[(index // 2) % 3] if label else "normal"
        duration = (0.025 if label else 0.4) + (index % 13) / 100
        forward = 1 + index % 3
        backward = 4 if label else forward
        rows.append({
            "src_ip": f"192.0.2.{index + 1}", "dst_ip": "198.51.100.20",
            "src_port": 50000 + index, "dst_port": (8080 if label else 443),
            "protocol": "tcp", "duration": duration,
            "fwd_packets": forward, "bwd_packets": backward,
            "flow_packets_per_sec": (forward + backward) / duration,
            "flow_iat_mean": duration / (forward + backward), "flow_iat_std": 0.01,
            "flow_iat_max": duration / 2, "flow_iat_min": 0.002,
            "syn_flag": 1, "ack_flag": 1, "rst_flag": label, "fin_flag": 1 - label,
            "label": label, "attack_category": "malware" if kind == "critical" else kind,
            "source_dataset": "synthetic_reorg_fixture",
        })
    return pd.DataFrame(rows)


class BackendPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp_dir.cleanup)
        tmpdir = temp_dir.name
        canonical = Path(tmpdir)
        flows = synthetic_flows()
        flows.to_parquet(canonical / "test.parquet", index=False)
        diagnostic = canonical / "diagnostic.parquet"
        flows.to_parquet(diagnostic, index=False)
        contexts = (
            patch("demo.backend.app.CANONICAL_DIR", canonical),
            patch("demo.backend.app._REPLAY_CACHE", None),
            patch("demo.backend.evaluation.datasets.CANDIDATE_DATASETS", [{
                "id": "diagnostic", "name": "Synthetic diagnostic", "path": diagnostic,
                "description": "Generated for the offline pipeline tests",
            }]),
            patch("demo.backend.evaluation.datasets.SPLIT_COUNTS_PATH", canonical / "split_counts.csv"),
        )
        for context in contexts:
            context.start()
            cls.addClassCleanup(context.stop)
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)

    def _hybrid_available(self):
        models = self.client.get("/api/models").json()
        return models["novelty_available"]

    def test_root_does_not_serve_directory_listing(self):
        resp = self.client.get("/")
        self.assertIn(resp.status_code, (200, 503))
        self.assertNotIn("Directory listing for", resp.text)

    def test_origin_validation_blocks_external_origin(self):
        resp = self.client.get("/api/status", headers={"Origin": "https://evil.example.com"})
        self.assertEqual(resp.status_code, 403)

        resp_ok = self.client.get("/api/status", headers={"Origin": "http://127.0.0.1:5173"})
        self.assertEqual(resp_ok.status_code, 200)

    def test_interfaces_and_models_endpoints(self):
        ifaces = list_network_interfaces()
        self.assertGreater(len(ifaces), 0)

        r_if = self.client.get("/api/interfaces")
        self.assertEqual(r_if.status_code, 200)
        self.assertGreater(len(r_if.json()["interfaces"]), 0)

        r_mod = self.client.get("/api/models")
        self.assertEqual(r_mod.status_code, 200)
        self.assertTrue(r_mod.json()["loaded"])

        # Selecting hybrid must not stay stuck in classifier_only
        r_sel = self.client.post("/api/models/select", json={"model": "hybrid", "policy": "classifier_only"})
        if r_mod.json()["novelty_available"]:
            self.assertEqual(r_sel.status_code, 200)
            self.assertIn(r_sel.json()["active_policy"], ("hybrid_conservative", "hybrid_full"))
        else:
            self.assertEqual(r_sel.status_code, 400)
            self.assertIn("Hybrid model is unavailable", r_sel.json()["detail"])

        r_xgb = self.client.post("/api/models/select", json={"model": "xgboost"})
        self.assertEqual(r_xgb.status_code, 200)
        self.assertEqual(r_xgb.json()["active_model"], "xgboost")
        self.assertEqual(r_xgb.json()["active_policy"], "classifier_only")

    def test_replay_endpoint_exposes_novelty_score_in_hybrid(self):
        has_hybrid = self._hybrid_available()
        resp = self.client.get("/api/replay?model=hybrid&policy=hybrid_full&limit=10")
        if not has_hybrid:
            self.assertEqual(resp.status_code, 400)
            self.assertIn("Hybrid model is unavailable", resp.json()["detail"])
            resp = self.client.get("/api/replay?model=xgboost&limit=10")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["flows"]), 10)
        self.assertEqual(data["flows"][0]["novelty_score"] is not None, has_hybrid)
        self.assertFalse(data["meta"]["live_capture"])

    def test_stateful_aggregator_matches_offline_read_flows(self):
        pkts = _build_sample_packets()
        offline_flows = read_flows(pkts, strict=True)
        offline_rows = [flow_row(f, {"source_dataset": "test"}) for f in offline_flows]

        agg = StatefulFlowAggregator()
        live_flows = []
        for pkt in pkts:
            live_flows.extend(agg.ingest_packet(pkt))
        live_flows.extend(agg.flush_all())
        live_rows = agg.to_canonical_rows(live_flows, source_dataset="test")

        self.assertEqual(len(live_rows), len(offline_rows))
        for off, live in zip(offline_rows, live_rows):
            for col in ("protocol", "src_ip", "dst_ip", "src_port", "dst_port", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "syn_flag", "rst_flag"):
                self.assertEqual(off[col], live[col], f"Mismatch in column {col}")

    def test_simulation_target_safety_restriction(self):
        self.assertEqual(validate_safe_target("127.0.0.1"), "127.0.0.1")
        self.assertEqual(validate_safe_target("localhost"), "127.0.0.1")
        with self.assertRaises(ValueError):
            validate_safe_target("8.8.8.8")
        with self.assertRaises(ValueError):
            validate_safe_target("192.168.1.1")

    def test_offline_pcap_evaluation(self):
        pkts = _build_sample_packets()
        has_hybrid = self._hybrid_available()
        model = "hybrid" if has_hybrid else "xgboost"
        policy = "hybrid_full" if has_hybrid else "classifier_only"
        with tempfile.TemporaryDirectory() as tmpdir:
            pcap_file = Path(tmpdir) / "sample.pcap"
            wrpcap(str(pcap_file), pkts)
            res = simulation_manager.evaluate_offline_pcap(pcap_file, model=model, policy=policy)
            self.assertEqual(res["origin"], "offline_pcap_replay")
            self.assertFalse(res["live_capture"])
            self.assertEqual(len(res["flows"]), 2)
            self.assertEqual(res["flows"][0]["novelty_score"] is not None, has_hybrid)

    def test_datasets_endpoint_and_external_evaluation(self):
        r_ds = self.client.get("/api/datasets")
        self.assertEqual(r_ds.status_code, 200)
        ds_list = r_ds.json()["datasets"]
        ds_ids = {d["id"]: d for d in ds_list}
        self.assertNotIn("external_test", ds_ids)
        target_id = "insdn" if ds_ids.get("insdn", {}).get("available") else "diagnostic"
        self.assertTrue(ds_ids[target_id]["available"])

        has_hybrid = self._hybrid_available()
        r_eval = self.client.post(
            "/api/evaluation/start",
            json={"dataset_id": target_id, "model": "hybrid" if has_hybrid else "xgboost", "limit": 200},
        )
        self.assertEqual(r_eval.status_code, 200)
        ev = r_eval.json()
        self.assertTrue(ev["split_isolation"]["isolated_from_train_val"])
        self.assertEqual(ev["evaluated_rows"], 200)
        self.assertIn("precision", ev["metrics"])
        self.assertIn("auroc", ev["metrics"])

    def test_model_engine_falls_back_to_champion_when_hybrid_missing(self):
        pkts = _build_sample_packets()
        offline_flows = read_flows(pkts, strict=True)
        raw_df = pd.DataFrame([flow_row(f, {"source_dataset": "test"}) for f in offline_flows])

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = ModelEngine(hybrid_dir=Path(tmpdir) / "missing_hybrid")
            engine.ensure_loaded()

            status = engine.get_status()
            self.assertTrue(status["loaded"])
            self.assertFalse(status["novelty_available"])
            self.assertEqual(status["active_model"], "xgboost")
            self.assertEqual(status["active_policy"], "classifier_only")
            self.assertIsNotNone(status["hybrid_load_error"])
            self.assertIsNone(status["novelty_threshold"])

            scored = engine.score_flows(raw_df)
            self.assertEqual(scored["model"], "xgboost")
            self.assertEqual(scored["policy"], "classifier_only")
            self.assertIsNone(scored["novelty_threshold"])
            preds = scored["predictions"]
            self.assertEqual(len(preds), len(raw_df))
            self.assertTrue(all(math.isfinite(float(v)) for v in preds["attack_score"]))
            self.assertTrue(all(pd.isna(v) for v in preds["novelty_score"]))

            with self.assertRaises(ValueError):
                engine.select_model("hybrid")
            with self.assertRaises(ValueError):
                engine.score_flows(raw_df, model="hybrid")


if __name__ == "__main__":
    unittest.main()
