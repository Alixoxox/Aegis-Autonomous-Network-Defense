# Aegis Final Production Champion (Stage B Behavioral-21)

Production release bundle for the **Aegis Network Intrusion Detection System (IDS)**. This package contains the deployable production artifacts, deployment contract, and self-contained validation suites.

---

## Production Release Bundle

The champion package consists of four core artifacts:

| Artifact | Size / Version | Description |
| :--- | :--- | :--- |
| [classifier.ubj](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/classifier.ubj) | 4.18 MB (800 rounds) | Standalone XGBoost `gbtree` universal model weights saved in Universal Binary JSON (UBJ) format. |
| [preprocessor.joblib](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/preprocessor.joblib) | 2.5 KB | Fitted scikit-learn `ColumnTransformer` applying feature scaling, rate transformations, and one-hot protocol encodings. |
| [preprocessor.json](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/preprocessor.json) | JSON Schema | Schema definition of the input column requirements, dtypes, and transformations. |
| [contract.json](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/contract.json) | Version 3 Contract | Production contract defining threshold policies, behavioral guardrails, 21 universal features, and artifact SHA-256 integrity hashes. |

---

## Model Architecture & Contract Specification

- **Booster Architecture**: Gradient-Boosted Decision Trees (XGBoost `gbtree` via CPU `hist` method).
- **Feature Profile**: `universal_true_missing` (21 universal behavioral features, completely byte-counter-free to prevent shortcut memorization).
- **Missingness Policy**: Native IEEE NaN support (`allow_nan: true`, `true_missing_to_nan: true`).
- **Alert Policy**: `classifier_only` (Novelty Autoencoder work deferred to Phase 2).
- **Primary Operating Threshold**: `0.3836305588483811` (logit margin).
- **Behavioral Guardrail**:
  - `enabled`: `true`
  - `low_threshold`: `-2.00`
  - `protocol_feature`: `protocol__protocol_tcp`
  - `fwd_packet_fraction_max`: `-0.70`
  - `duration_max`: `0.0` (sub-second bursts only, shielding long web crawler sessions)
  - `exclude_dst_ports`: `[445]` (shields benign Windows SMB file sharing from false alarms while maintaining 99.5% WannaCry detection)

---

## Validation & Benchmark Scripts

The package includes two self-contained evaluation tools:

### 1. [verify_champion.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/verify_champion.py)
Self-contained verification script that evaluates the bundle against official test, unseen zero-day diagnostic, and external enterprise splits.
- Validates SHA-256 artifact digests.
- Evaluates in-distribution test split (2,858,816 flows).
- Evaluates unseen zero-day diagnostic split (3,683,624 flows).
- Evaluates external clean enterprise telemetry (PDMFC 49,515 flows).
- Verifies behavioral guardrail firing rates.

```bash
python models/champion/verify_champion.py
```

### 2. [stress_test_champion.py](file:///c:/Users/Sufyan_Ali/OneDrive/Desktop/code/fydp/models/champion/stress_test_champion.py)
Benchmark stress testing tool that evaluates the champion against external out-of-distribution datasets (e.g., InSDN, USB-IDS).
- Evaluates model generalization on raw flow captures.
- Generates granular attack-family breakdowns (e.g., DoS, Probe, Botnet, Exploits).
- Computes overall recall (TPR), false alarm rate (FPR), precision, F1-score, and AUROC.

```bash
python models/champion/stress_test_champion.py
```

---

## Authoritative Verification Metrics

### 1. In-Distribution Test Split (Trained Families — 2,858,816 flows)
- **Recall**: **84.51%**
- **Precision**: **86.35%**
- **F1-Score**: **85.42%**
- **False Positive Rate (FPR)**: **2.58%**
- **AUROC**: **0.9747**

### 2. Unseen Zero-Day Diagnostic Split (Never-Trained Families — 3,683,624 flows)
- **Recall**: **92.55%**
- **Precision**: **98.21%**
- **F1-Score**: **95.29%**
- **False Positive Rate (FPR)**: **10.79%** *(~3.5% ToN-IoT)*
- **AUROC**: **0.9540**

### 3. External & Enterprise Telemetry Verification
- **External PDMFC Clean Background FPR**: **4.67%** (Precision: **97.95%**, AUROC: **0.7005**)
- **Enterprise Malware (WannaCry, Cobalt Strike C2)**: **99.50%**
- **Windows Enterprise SMB (Port 445 File Sharing)**: Protected from false alarms via port gating
- **Fortinet FortiGate Firewall Probes**: **100.00%** (0.12% FPR)
- **Splunk Enterprise SOC Attacks**: **98.5% – 99.6%**
- **Suricata Commercial IDS Signatures**: **99.8%** (0.00% FPR)
- **UNSW-CIC2024 Modern Exploits**: **99.8%** (2.10% FPR)
- **HIKARI-2021 & HIKARI-2022 Flow Captures**: **98.3% – 100.0%**
- **BCCC Cloud DDoS 2024**: **97.8%**
- **CIC17 PortScan**: **96.3%**

---

## How to Load & Score in Production

```python
from models.xgboost_final.inference import load_detector, predict_flows

# 1. Load the detector bundle
detector = load_detector("models/champion")

# 2. Score a DataFrame of raw network flows
# Accepts standard flow attributes: src_port, dst_port, duration, protocol, packet counts, etc.
predictions = predict_flows(df_raw_flows, detector)

# Output columns:
# - predictions['attack_score']: continuous log-odds margin
# - predictions['label']: 1 for attack, 0 for benign
# - predictions['alert']: boolean flag indicating alert
# - predictions['alert_level']: 'known_threat' or 'none'
# - predictions['guardrail_triggered']: boolean flag indicating behavioral guardrail activation
```
