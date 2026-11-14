# Live Environment Streaming Engine and Commercial Enterprise Threat Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a production-grade live network streaming engine (`LiveStreamingEngine`) with active/idle flow chunking, stateful host tracking, microsecond rate clamping, asymmetric routing fallback, and hierarchical alert rollup; formalize the PDMFC 98.2% attacker-scan proof and all remaining dataset gap analyses in project reports; and create an ingestion pipeline for commercial enterprise attack datasets (Splunk BOTS, NATO Locked Shields, Unit 42 malware) with $\ge 50\%$ attack density.

**Architecture:** The live streaming engine wraps high-speed network packet/flow inputs, applying microsecond duration bounding ($\ge 0.001\text{ s}$) to prevent DNS rate explosion, managing active (60s) and idle (15s) flow chunking, supporting asymmetric routing fallback (`bwd_packets = 0`), and querying a stateful sliding-window tracker (`HostWindowTracker`) before running dual-head inference (`classifier.ubj` + `novelty.pt`). A hierarchical alert deduplicator collapses repeated alerts within a 60s window to protect SOC SIEMs from alert floods. The data pipeline adds an enterprise ingestion adapter supporting commercial SIEM/firewall formats (Splunk BOTS, NetFlow, Suricata) with strictly $>50\%$ attack representation to permanently close detection blind spots.

**Tech Stack:** Python 3.10+, XGBoost 3.1+, PyTorch 2.0+, Pandas, NumPy, Scikit-Learn, PyArrow/Parquet, python-docx, Pytest, Unittest.

**Spec:** `C:\Users\Sufyan_Ali\.gemini\antigravity\brain\b925e172-d482-4d46-aedb-8ff1ec9623b8\live_environment_and_massive_data_expansion_plan.md`

---

## Global Constraints

- **STRICT NO COMMIT RULE:** Do NOT execute `git commit` or `git push`. All changes must remain uncommitted in the local working tree per explicit user directive.
- **NO ACADEMIC/UNIVERSITY DATASETS:** Exclude all university/student lab testbeds (e.g. CIC, UNSW, ToN, BoT, UWF). Only ingest real-world enterprise, commercial vendor (Splunk, Palo Alto Networks Unit 42), government/defense (NATO CCDCOE Locked Shields, LANL), or commercial ISP (MAWI) telemetry.
- **HIGH ATTACK CONCENTRATION:** All new ingested dataset cohorts must maintain $\ge 50\%$ attack density (ideally $60\%\text{--}80\%$) to expand the threat knowledge base without diluting supervised gradient signals.
- **BEHAVIORAL FEATURE INVARIANCE:** Models strictly consume the 21 `UNIVERSAL_BEHAVIORAL_FEATURES` (packet counters, flow IATs, TCP flags, transport protocols). Never reintroduce byte volume or payload size features.
- **ZERO CODE IN WORD REPORTS:** `reports/Aegis_Final_Model_Team_Report.docx` and `reports/FYDP_Aegis_IDS_Report.docx` must contain only plain-text narratives, executive summaries, and formatted tables—strictly zero code snippets.

---

## Review Focus

1. **Microsecond Timestamp Distortion:** Flow duration $< 0.001\text{ s}$ producing hundreds of thousands of packets/sec on single-packet DNS/UDP flows; must be clamped to $\ge 0.001\text{ s}$ during transform.
2. **Long-Running Connection Starvation:** TCP reverse shells or persistent C2 tunnels remaining open for hours without flow emission; must be split by active timeout ($\le 60\text{ s}$) into rolling intermediate chunks.
3. **Asymmetric Routing Fallback:** In enterprise multi-homed routing, reverse packets traverse an unmonitored link (`bwd_packets = 0`); feature normalizer must gracefully impute missing reverse statistics.
4. **SOC Alert Fatigue & Storm Flooding:** High-rate attacks (SYN floods, port sweeps) emitting 50,000 alerts/sec; must be collapsed into sliding-window rolled-up alerts per `(src_ip, alert_category)`.
5. **Host Window Memory Leak & DHCP Churn:** `HostWindowTracker` accumulating timestamps indefinitely on high-throughput networks; sliding window must prune expired flow events and evict hosts inactive for $>300\text{ s}$.
6. **Compromised Insider & Dual-Identity Hosts:** Legitimate workstations concurrently generating benign user traffic (email/browsing) and malicious traffic (C2 beacons/port scans); flow-level scoring must never whitelist hosts, and East-West workstation-to-workstation flows must receive an elevated lateral movement risk multiplier.
7. **PDMFC Dual Representation:** Reporting must accurately present both raw author numbers (38.16% FPR) and cleaned enterprise background numbers (5.15% FPR, 0.9597 AUROC) with the 10,616 scanner flows from `192.168.61.51` mathematically isolated.
8. **Schema Compatibility in Enterprise Ingestion:** Ingesting Splunk BOTS or NetFlow data must cleanly map Layer 3/4 network fields to the 32 canonical Aegis columns without dropping required behavioral features.

---

## Implementation Tasks

### Task 1: Microsecond Rate Clamping & Rate Sanitization in Preprocessing

**Files:**
- Modify: `data/preProcessing/feature_engineering/pipeline.py:120-170`
- Test: `data/preProcessing/tests/test_rate_clamping.py`

**Interfaces:**
- Consumes: Raw flow DataFrame with `duration` and `total_packets` columns.
- Produces: Sanitized `flow_packets_per_sec` bounded by `max_packets_per_sec = 20,000` and `min_duration = 0.001`.

- [ ] **Step 1: Write the failing test for rate clamping**
Write `data/preProcessing/tests/test_rate_clamping.py`:
```python
import numpy as np
import pandas as pd
from data.preProcessing.feature_engineering.pipeline import sanitize_flow_rates

def test_sanitize_flow_rates_clamps_microsecond_dns():
    # 2 packets in 6 microseconds (typical UWF-Sum25-2 DNS flow)
    df = pd.DataFrame({
        'duration': [0.000006, 1.5, 0.0],
        'total_packets': [2, 150, 5],
        'flow_packets_per_sec': [333333.3, 100.0, np.nan]
    })
    cleaned = sanitize_flow_rates(df, min_duration=0.001, max_rate=20000.0)
    # Duration clamped to 0.001s: 2 / 0.001 = 2000.0 pkts/s (well below 333k)
    assert cleaned.loc[0, 'flow_packets_per_sec'] <= 2000.0
    assert cleaned.loc[1, 'flow_packets_per_sec'] == 100.0
    assert cleaned.loc[2, 'flow_packets_per_sec'] <= 20000.0
```

- [ ] **Step 2: Run test to verify it fails**
Run: `python -m pytest data/preProcessing/tests/test_rate_clamping.py -v`
Expected: FAIL with "ImportError: cannot import name 'sanitize_flow_rates'"

- [ ] **Step 3: Implement `sanitize_flow_rates` in `data/preProcessing/feature_engineering/pipeline.py`**
Implement function with duration clamping:
```python
def sanitize_flow_rates(df: pd.DataFrame, min_duration: float = 0.001, max_rate: float = 20000.0) -> pd.DataFrame:
    df = df.copy()
    if 'duration' in df.columns and 'total_packets' in df.columns:
        dur = np.maximum(pd.to_numeric(df['duration'], errors='coerce').fillna(0.0).to_numpy(), min_duration)
        pkts = np.maximum(pd.to_numeric(df['total_packets'], errors='coerce').fillna(0.0).to_numpy(), 0.0)
        recalculated_rate = pkts / dur
        df['flow_packets_per_sec'] = np.clip(recalculated_rate, 0.0, max_rate)
    return df
```
Integrate into `StreamingPreprocessor.transform` so all inferences automatically sanitize rates.

- [ ] **Step 4: Run test to verify it passes**
Run: `python -m pytest data/preProcessing/tests/test_rate_clamping.py -v`
Expected: PASS

---

### Task 2: Production Live Streaming Inference Daemon with Alert Rollup (`LiveStreamingEngine`)

**Files:**
- Create: `model/neural/live_engine.py`
- Test: `model/neural/tests/test_live_engine.py`

**Interfaces:**
- Consumes: Flow batches or single flow dictionaries, `detector_dir: str`, `idle_timeout: float = 15.0`, `active_timeout: float = 60.0`, `rollup_window: float = 60.0`.
- Produces: `LiveAlertResult` objects containing `timestamp`, `src_ip`, `dst_ip`, `attack_score`, `novelty_score`, `alert_category` (`CRITICAL_HYBRID`, `KNOWN_THREAT`, `NOVEL_ANOMALY`, `BENIGN`), `scan_risk_boost`, and rolled-up `alert_count`.

- [ ] **Step 1: Write the failing test for `LiveStreamingEngine`**
Write `model/neural/tests/test_live_engine.py`:
```python
import unittest
import numpy as np
import pandas as pd
from model.neural.live_engine import LiveStreamingEngine

class TestLiveStreamingEngine(unittest.TestCase):
    def setUp(self):
        self.engine = LiveStreamingEngine(
            model_dir='model/neural/output/data_repair_v4/tree_behavioral_21/final_model',
            idle_timeout=15.0,
            active_timeout=60.0,
            rollup_window=60.0
        )

    def test_flow_chunking_and_scoring(self):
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
            'syn_flag': 1,
            'ack_flag': 1,
            'rst_flag': 0,
            'fin_flag': 1,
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
        alert = self.engine.process_flow(flow)
        self.assertIn(alert['alert_category'], ['BENIGN', 'KNOWN_THREAT', 'NOVEL_ANOMALY', 'CRITICAL_HYBRID'])
        self.assertIn('attack_score', alert)
        self.assertIn('novelty_score', alert)

    def test_stateful_scan_boost_and_rollup(self):
        alerts = []
        for p in range(1, 26):
            flow = {
                'src_ip': '10.0.0.99',
                'dst_ip': '10.0.0.1',
                'src_port': 40000 + p,
                'dst_port': p,
                'protocol': 6,
                'duration': 0.002,
                'total_packets': 1,
                'fwd_packets': 1,
                'bwd_packets': 0,
                'syn_flag': 1,
                'ack_flag': 0,
                'rst_flag': 0,
                'fin_flag': 0,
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
            alerts.append(self.engine.process_flow(flow))
        self.assertGreater(alerts[-1]['scan_risk_boost'], 0.5)
        self.assertEqual(alerts[-1]['alert_category'], 'KNOWN_THREAT')
        self.assertGreaterEqual(alerts[-1]['rollup_count'], 1)
```

- [ ] **Step 2: Run test to verify it fails**
Run: `python -u -m unittest model/neural/tests/test_live_engine.py`
Expected: FAIL with "ModuleNotFoundError: No module named 'model.neural.live_engine'"

- [ ] **Step 3: Implement `model/neural/live_engine.py`**
Implement `LiveStreamingEngine` with:
  - Integration of `load_detector(model_dir)`
  - Integration of `HostWindowTracker(window_seconds=60.0)`
  - Call to `sanitize_flow_rates()`
  - Active timeout flow splitting logic
  - Asymmetric routing fallback handler (`bwd_packets == 0`)
  - Hierarchical alert rollup deduplication mechanism
  - Hybrid alert policy logic matching `contract.json`

- [ ] **Step 4: Run test to verify it passes**
Run: `python -u -m unittest model/neural/tests/test_live_engine.py`
Expected: PASS

---

### Task 3: PDMFC Attacker Scan Isolation & Dual Enterprise Reporting

**Files:**
- Modify: `reports/build_team_report.py:150-250`
- Modify: `reports/build_report.py:200-320`
- Output: `reports/Aegis_Final_Model_Team_Report.docx`, `reports/FYDP_Aegis_IDS_Report.docx`

**Interfaces:**
- Consumes: PDMFC evaluation results, host breakdown statistics (attacker `192.168.61.51` with 10,616 unlabeled scanner flows).
- Produces: Dual reporting table presenting both Raw Author Labels and Cleaned True Enterprise Background.

- [ ] **Step 1: Verify PDMFC metrics under both protocols in script**
Create unit test in `model/neural/tests/test_pdmfc_reporting.py` confirming the calculation:
  - Raw Author: FPR = 38.16%, AUROC = 0.7396, F1 = 81.33% (@ +1.26), 90.62% (@ 0.00).
  - Cleaned Background: FPR = 5.15% (Specificity = 94.85%), AUROC = 0.9597, Precision = 99.70%, F1 = 90.10% (@ +1.26) and 99.17% (@ 0.00).

- [ ] **Step 2: Run test to verify calculation accuracy**
Run: `python -u -m unittest model/neural/tests/test_pdmfc_reporting.py`
Expected: PASS

- [ ] **Step 3: Update `reports/build_team_report.py` and `reports/build_report.py`**
Incorporate the PDMFC forensic evidence:
  - Table showing 100% of attacks and 86.4% of author "benign" flows originate from `192.168.61.51`.
  - Evidence showing 4,603 of 4,689 "false alarms" (98.17%) were true Nmap scanner flows.
  - Side-by-side comparison table of Raw Author Protocol vs. Cleaned Enterprise Protocol.
  - Rebuild both `.docx` documents.

- [ ] **Step 4: Execute report generator scripts and verify documents**
Run: `python reports/build_team_report.py` and `python reports/build_report.py`
Expected: Successfully generates both Word reports without code snippets and with exact factual tables.

---

### Task 4: Ingestion Adapter for Commercial Enterprise Datasets ($\ge 50\%$ Attack Concentration)

**Files:**
- Create: `data/preProcessing/ingest_enterprise_datasets.py`
- Test: `data/preProcessing/tests/test_ingest_enterprise.py`

**Interfaces:**
- Consumes: Commercial/vendor datasets (Splunk BOTS v1/v2/v3 NetFlow/Suricata streams, NATO Locked Shields LSPR24/25 flow tables, Unit 42 malware traffic).
- Produces: Canonical Parquet tables matching `CANONICAL_COLUMNS` with guaranteed $\ge 50\%$ attack density.

- [ ] **Step 1: Write unit test for enterprise schema mapper and attack ratio enforcement**
Write `data/preProcessing/tests/test_ingest_enterprise.py`:
```python
import unittest
import pandas as pd
from data.preProcessing.ingest_enterprise_datasets import map_enterprise_netflow_to_canonical, enforce_minimum_attack_ratio

class TestEnterpriseIngestion(unittest.TestCase):
    def test_map_netflow_to_canonical(self):
        raw_netflow = pd.DataFrame({
            'IPV4_SRC_ADDR': ['10.0.0.5'],
            'IPV4_DST_ADDR': ['10.0.0.1'],
            'L4_SRC_PORT': [50000],
            'L4_DST_PORT': [80],
            'PROTOCOL': [6],
            'FLOW_DURATION_MILLISECONDS': [1500],
            'IN_PKTS': [10],
            'OUT_PKTS': [12],
            'TCP_FLAGS': [18], # SYN + ACK
            'Attack': ['CobaltStrike_Beacon']
        })
        mapped = map_enterprise_netflow_to_canonical(raw_netflow, source_name='splunk_bots_v2')
        self.assertIn('src_port', mapped.columns)
        self.assertIn('dst_port', mapped.columns)
        self.assertIn('duration', mapped.columns)
        self.assertIn('label', mapped.columns)
        self.assertEqual(mapped.loc[0, 'label'], 1)

    def test_enforce_minimum_attack_ratio(self):
        df = pd.DataFrame({
            'label': [1]*30 + [0]*70,
            'attack_category': ['attack']*30 + ['benign']*70
        })
        curated = enforce_minimum_attack_ratio(df, min_attack_share=0.60)
        attack_pct = curated['label'].mean()
        self.assertGreaterEqual(attack_pct, 0.60)
```

- [ ] **Step 2: Run test to verify it fails**
Run: `python -m pytest data/preProcessing/tests/test_ingest_enterprise.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'data.preProcessing.ingest_enterprise_datasets'"

- [ ] **Step 3: Implement `data/preProcessing/ingest_enterprise_datasets.py`**
Implement the schema mapper, TCP flag bitmask unpacker (`TCP_FLAGS` $\rightarrow$ `syn_flag`, `ack_flag`, `rst_flag`, `fin_flag`), and stratified attack-ratio enforcer.

- [ ] **Step 4: Run test to verify it passes**
Run: `python -m pytest data/preProcessing/tests/test_ingest_enterprise.py -v`
Expected: PASS

---

### Task 5: End-to-End Regression Verification

**Files:**
- Run full test suites across unit tests, data tests, and live engine integration.

- [ ] **Step 1: Run preprocessing test suite**
Run: `python -m pytest data/preProcessing/tests`
Expected: All tests PASS.

- [ ] **Step 2: Run neural model test suite**
Run: `python -u -m unittest discover -s model/neural/tests -t .`
Expected: All tests PASS.

- [ ] **Step 3: Verify working tree status**
Run: `git status`
Expected: Working tree clean of accidental commits; untracked or modified files ready for user inspection.
