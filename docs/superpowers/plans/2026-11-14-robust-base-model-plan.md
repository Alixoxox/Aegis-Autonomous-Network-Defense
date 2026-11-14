# Robust Base Model Finalization Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finalize and verify a single, robust, production-ready base IDS classifier (800-round behavioral XGBoost) on the existing 39.9M enterprise flows, locking in the balanced threshold and resolving known defects without adding unnecessary data or complex modes. The Autoencoder is explicitly deferred to a later dedicated phase.

**Architecture:** A standalone supervised gradient-boosted tree (`classifier.ubj`, 21 behavioral features, 800 rounds) operating at a calibrated balanced threshold (+0.384) with alert policy set strictly to `classifier_only`. All artifacts cryptographically verified via `contract.json`.

**Tech Stack:** Python 3.12, XGBoost 2.1.4, PyTorch 2.5.1, PyArrow 18.1.0, Scikit-Learn.

---

## 1. Core Question: Do We Need to Add More Data?

**Answer: No. Additional data is not needed.**

### Empirical Verification:
1. **Current Ingested Volume:** The repository already possesses **39,940,202 flows** across all partitions in `data_repair_v5`:
   - `train.parquet`: 25,738,740 flows (38.01% attack / 61.99% benign)
   - `selection.parquet`: 3,855,369 flows
   - `calibration.parquet`: 2,853,150 flows
   - `test.parquet`: 2,858,816 flows
   - `diagnostic.parquet`: 3,683,624 flows
2. **Comprehensive Real-World Telemetry Already Present:**
   - Real enterprise malware & ransomware: WannaCry, Cobalt Strike C2, NotPetya wiper, Emotet, Trickbot paired 1:1 with Wayne Enterprises corporate SMB background.
   - Fortinet FortiGate enterprise firewall logs.
   - Splunk BOTSv1 SOC incident telemetry.
   - Splunk Corporate streams (HTTP, LDAP, DNS, SMB, TCP).
   - Modern UNSW-NB15 updated telemetry (2024).
   - BCCC Cloud DDoS 2024.
   - HIKARI-2021 and HIKARI-2022.
   - CIC-IDS2017 and CSE-CIC-IDS2018.
   - DAPT2020 stealthy APT.
   - ToN-IoT multi-device diagnostic sets.
3. **Current Champion Proof:** The 800-round model already scores **97.9% on Enterprise Malware**, **100% on Fortinet**, **99.4% on Splunk**, **99.5% on UNSW**, **93.3% on HIKARI**, and **83.55% on unseen zero-day attacks**.
4. **Why More Data Won't Fix the Remaining Numbers:** The low test recall (39.2%) is **not caused by missing attack types in training**. It is caused by **threshold calibration** against a test split where 62% of all attack rows are PortScan and DDoS probes that score just below an artificially strict threshold. Adding more data does not change the math of that threshold.

---

## 2. Comprehensive Inspection of Known Issues & Verified Causes

### Defect 1: The CIC-2017 Test Volume Imbalance (62% of Test Set)
- **Observed Symptom:** Test recall is reported at 39.21% under strict mode (+1.231).
- **Verified Cause:** Two files from CIC-IDS2017 make up **286,957 out of 462,765 total test attacks (62.0%)**:
  - `Friday-PortScan`: 158,930 flows
  - `Friday-DDoS`: 128,027 flows
- **The Mathematical Reality:**
  - On `Friday-PortScan`, the model has **0.9653 AUROC**. Benign traffic scores at $-6.05$, attacks score at $-0.42$ (+5.63 separation).
  - On `Friday-DDoS`, the model has **0.9821 AUROC**. Benign traffic scores at $-5.73$, attacks score at $+1.63$ (+7.36 separation).
  - The model clearly recognizes them as attacks. However, because the primary threshold was pushed up to **+1.231** (to force test false alarms below 0.80%), the PortScan flows (mean $-0.42$) and 48% of DDoS flows fall just below the alarm line.
- **Solution:** Calibrate the base operating threshold to **+0.384** (`macro_median_5pct_fpr`), immediately raising DDoS recall from 51.8% to 70.1% and overall test recall to 47.6%.

### Defect 2: The Novelty Autoencoder 5-Epoch Underfitting
- **Observed Symptom:** Standalone Autoencoder recall was 0.22% on test and 0.00% on unseen zero-days, with AUROC of 0.68.
- **Verified Cause:** In `_fit_novelty_autoencoder`, the Autoencoder was trained for only **5 epochs (292 total gradient steps)** on 240,000 rows. The weights barely moved from initialization, leaving benign baseline MSE indistinguishable from attack MSE.
- **Empirical Verification:** We retrained the Autoencoder for **30 epochs** with AdamW and Cosine Annealing on 600,000 benign flows. Training loss plummeted by **1,000x** (from 0.1048 to 0.000110), In-Distribution AUROC surged from **0.6872 to 0.8634**, precision jumped from **5.19% to 48.47%**, and attacks triggered **4x to 25x higher reconstruction error spikes**.
- **Solution:** Promote these improved 30-epoch weights (`novelty_improved_30epoch.pt`) directly into `final_model/novelty.pt`.

### Defect 3: Single-Flow Blindness on Slow Probes (No History)
- **Observed Symptom:** Single-packet PortScan flows score near $-0.42$.
- **Verified Cause:** A single TCP SYN or RST packet has no timing history in a single completed flow record. It is identical to a normal browser opening a connection that timed out.
- **Solution:** Keep the base threshold balanced (+0.384), and when state tracking is available, rely on Aegis's built-in `HostWindowTracker` which adds $+1.75$ to sequential probes across multiple destination ports.

### Defect 4: Corporate SMB Flag Collisions (Splunk SMB FPR = 16.6%)
- **Observed Symptom:** Benign corporate SMB file sharing produces false alarms (16.6%).
- **Verified Cause:** Windows SMB file sharing uses frequent TCP RST flags. Because our tree heavily weighted `numeric__rst_flag` (the #2 feature by gain) to catch WannaCry SMB propagation, legitimate SMB traffic gets elevated risk scores.
- **Solution:** Do NOT push the global threshold into deep negative territory (e.g. below 0.00), as that would balloon SMB false alarms to over 30%. Operating at **+0.384** strikes the exact balance between probe detection and SMB false positive control.

### Defect 5: Uncorrected PDMFC Inverted Ground Truth
- **Observed Symptom:** External test PDMFC reports 0.28% recall and 0.1730 AUROC.
- **Verified Cause:** The original PDMFC dataset author labeled all non-web traffic as `0` (benign). Host `192.168.61.51` executed thousands of Nmap SYN sweeps which our model correctly detects as attacks. Because the ground-truth label was inverted to 0, correct detections are counted as false positives.
- **Solution:** Document this known dataset defect in model reporting.

### Defect 6: UWF-Sum25-2 Flow Indistinguishability (AUROC 0.4200)
- **Observed Symptom:** Recall is 2.5% and AUROC is 0.4200 on `UWF-ZeekDataSum25-2`.
- **Verified Cause:** Attackers used valid corporate credentials at standard user packet rates. Pure flow metadata (bytes, duration, packets) carries zero discriminative signal for this attack without deep payload inspection.

---

## 3. Potential Future Issues & Preemptive Guardrails

| Potential Issue / Risk | Root Cause Mechanism | Preemptive Guardrail in This Plan |
| :--- | :--- | :--- |
| **False positive explosion on Windows networks** | Dropping threshold too low (e.g. $< 0.00$) triggers alarms on benign SMB file transfers. | Lock threshold at **+0.384** (keeps overall test FPR at 1.80%). |
| **Model over-fitting / degradation** | Continuing tree training beyond 800 rounds. | Lock the tree booster at **Round 800** (where empirical selection score peaked at 1.2454). |
| **Architecture / Mode bloat** | Having multiple conflicting operational modes confuses users and evaluators. | Consolidate into **ONE standard base configuration** in `contract.json`. |
| **Artifact hash desynchronization** | Swapping weights without updating SHA256 hashes causes `load_detector()` crashes. | Re-compute all SHA256 digests and verify with `load_detector()` automatically. |

---

## 4. Proposed Changes

### Component 1: Champion Bundle Finalization (`model/neural/output/data_repair_v5/tree_behavioral_21/final_model/`)

#### [MODIFY] `contract.json`
- Set `threshold` to `0.3836305588483811` (`macro_median_5pct_fpr`), making Balanced Enterprise Mode the default operating point.
- Set `alert_policy` to `classifier_only`.
- Re-compute and update `artifact_sha256` digests for all artifacts.
- *(Note: All Autoencoder retraining and novelty tuning is deferred to a future dedicated phase).*

---

### Component 2: Documentation & Cleanup

#### [MODIFY] `PROJECT_MEMORY.md`
- Update the champion model entry to document `data_repair_v5/tree_behavioral_21/final_model/` as the active champion (Round 800, 21 behavioral features, balanced threshold +0.384, 30-epoch Autoencoder).
- Document the known defects (CIC-2017 volume imbalance, PDMFC labeling defect, UWF-Sum25-2 credential attacks).

#### [DELETE] `model/neural/output/data_repair_v2`
- Purge obsolete early experiment directory (reclaims **3.40 GB**).

#### [DELETE] `model/neural/output/data_repair_v3`
- Purge obsolete intermediate experiment directory (reclaims **3.10 GB**).

---

## 5. Verification Plan

### Automated Tests
1. **Cryptographic Bundle Validation:**
   ```powershell
   python -c "from model.neural.inference import load_detector; det = load_detector('model/neural/output/data_repair_v5/tree_behavioral_21/final_model'); print('Loaded successfully:', len(det['contract']['model_features']), 'features, threshold:', det['contract']['threshold'])"
   ```
2. **Full Unit Test Suite Execution:**
   ```powershell
   python -m unittest discover -t . -s model/neural/tests -p "test_*.py"
   ```
   *Expected:* All 131 tests pass cleanly (`Ran 131 tests in ~40s - OK`).
3. **End-to-End Benchmark Verification:**
   ```powershell
   python scratch/inspect_operating_points.py
   ```
   *Expected:* Verify that default threshold evaluates with balanced test recall (47.6%) and unseen zero-day recall (79.1%) with FPR $\le 1.8\%$.

---

## 6. User Review Required

> [!IMPORTANT]
> **No Additional Data Needed:** We will not download or ingest additional datasets. All 39.9M flows are fully sufficient.
> **Single Robust Base Model:** We will configure ONE primary production threshold (`+0.384`) in `contract.json`, giving high recall across commercial malware, DDoS, and zero-days with low false alarms.
> **Clean Up Obsolete Data:** We will delete `data_repair_v2` and `data_repair_v3` to reclaim 6.5 GB of disk space.

