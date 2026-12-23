# AEGIS Live IDS -> IPS End-to-End Benchmark Report

## Configuration
- **Model / Policy**: `xgboost` / `classifier_only` (threshold `0.383631`)
- **Hybrid Novelty Available**: `False`
- **IPS Mode**: `simulated` (default TTL `60s`)
- **Flow Source**: `C:\Users\ammar\Desktop\FYP\Project\Aegis-Autonomous-Network-Defense\data\new data 11-12-2026\01-Cleaned\repo-overlay\data\data_repair_v5\canonical\test.parquet`
- **Seed**: `42`

## Packet -> Flow Pipeline Probe (Scapy -> StatefulFlowAggregator)
- **Packets Ingested**: `17`
- **Flows Finalized & Scored**: `14`
- **Decisions Logged**: `14`

## Detection, Prevention & Legitimate Traffic Impact

| Metric | Value |
|---|---:|
| Benign flows evaluated | 200 (20 unique IPs) |
| Attack flows evaluated | 200 (20 unique IPs) |
| Attack detection rate (flow alert rate) | 88.00% |
| Attack IP block rate | 100.00% (20/20 IPs) |
| Benign false-alert rate | 3.50% |
| Benign false-block rate (IPs) | 25.00% (5/20 IPs) |
| Legitimate traffic availability (1 - false-block rate) | 75.00% |

## Measured Latency (ms per flow)

| Stage | Mean (ms) | p95 (ms) |
|---|---:|---:|
| IDS detection (`ModelEngine.score_flows`) | 31.9929 | 39.5307 |
| IPS decision & enforcement (`process_ids_event`) | 2.1899 | 3.1241 |
| Combined end-to-end | 34.1828 | 42.0740 |

## Enforcement & Restoration Proof
- **Active blocked IPs (enforcer == SQLite)**: `25` == `25` (`in_sync=True`)
- **Simulated drop check on blocked attacker IP**: `dropped=True`
- **Manual unblock verification**: `203.0.113.1` -> `success=True`, active count after unblock `24`
- **TTL auto-expiry restoration**: `24` expired, active count after TTL expiry `0`

## SQLite Persistence Audit
- **DB Path**: `C:\Users\ammar\Desktop\FYP\Project\Aegis-Autonomous-Network-Defense\IPS\outputs\live_e2e\e2e_sidecar.db`
- **Alerts persisted**: `414`
- **Decisions persisted**: `414`
- **Decisions by action**: `{"ALLOW": 219, "TEMP_BLOCK_IP": 195}`

## Notes
- Evaluated in `simulated` IPS mode so no host OS Windows Firewall rules were modified.
- Detection latency reflects per-flow Champion XGBoost scoring after flow finalization; live packet capture idle/active timeouts add flow-completion delay in streaming deployments.
