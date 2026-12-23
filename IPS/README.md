# AEGIS Autonomous IPS (Wave 1 — CAGE Challenge 2 + Causal IDS Bridge)

The routed Linux nftables deployment, operator acceptance tests, and current evidence are in [OVERNIGHT_REPORT.md](OVERNIGHT_REPORT.md). The Windows adapter provides endpoint enforcement. Active Windows mode on a native deployment requires `AEGIS_IPS_ENABLE_WINDOWS=1`, a loopback IDS WebSocket, and explicit selection of `active_windows_firewall`. The sidecar starts in dry-run.

Experimental evaluation benchmark and research prototype for the **AEGIS Autonomous Intrusion Prevention System (IPS)**, integrating CAGE Challenge 2 Scenario 2 defensive MDPs, heuristic baselines, disruption-aware reward shaping, resumable Stable-Baselines3 PPO policies, and a causal 4-tier IDS-to-IPS observation bridge.

---

## 1. Architecture Overview

All IPS code is isolated under `IPS/` and has zero runtime coupling to `xgboost`, `scapy`, `fastapi`, or `FYDP_DATA_ROOT`.

```text
IPS/
├── __init__.py
├── requirements-ips.txt       # Standalone IPS dependencies
├── README.md
├── contracts/
│   └── schemas.py             # Pydantic v2 schemas: IDSAlertEvent, IPSActionDecision, EpisodeStepLog, EpisodeSummary
├── cage/
│   ├── env_adapter.py         # CAGE2_HOSTS (13 hosts), Discrete(54), Box(52,), MockCAGEEnv, CybORGCAGE2Adapter
│   ├── rewards.py             # Standard CAGE reward + DisruptionAwareRewardWrapper
│   ├── baselines.py           # NoDefenseAgent, RandomValidAgent, RuleBasedBlueAgent (anti-redundant-restore guard)
│   ├── ids_bridge.py          # IDSBridgeWrapper: causal 52 -> 117 observation adapter from 4-tier IDS alerts
│   ├── run_episode.py         # Single-episode CLI runner (JSONL step logs + CSV summary)
│   ├── train_ppo.py           # Resumable SB3 PPO trainer with checkpoints + manifest.json
│   └── evaluate.py            # Multi-seed comparative evaluator (JSON + CSV + Markdown report)
└── tests/                     # Pytest suite (schemas, env/rewards, baselines, IDS bridge, PPO/eval)
```

---

## 2. Causal 4-Tier IDS-to-IPS Bridge (`IPS/cage/ids_bridge.py`)

The AEGIS hybrid IDS (`models/hybrid/engine.py`) classifies network flows into four operational tiers:

| Tier | Condition | Severity Weight |
|---|---|---|
| `none` | Normal corporate traffic | `0.00` |
| `novel_anomaly` | Zero-day / OOD Autoencoder reconstruction anomaly | `0.45` |
| `known_threat` | Supervised attack profile match | `0.75` |
| `critical_hybrid` | Known threat + structural novelty | `1.00` |

`IDSBridgeWrapper` appends **5 causal features per host** (`13 × 5 = 65` features) to the base 52-dimensional CAGE observation vector (`BRIDGE_OBS_DIM = 117`, `Box(0.0, 1.0, (117,), float32)`):

1. `ema_attack_prob`: Exponential moving average (`alpha = 0.5`, idle decay `0.7`) of `sigmoid(clip(attack_score, -10, 10))`.
2. `ema_novelty_norm`: EMA of `clip(novelty_score / 0.216065, 0, 1)` (`2 × novelty_threshold` from `models/champion/contract.json`).
3. `tier_severity`: Decayed max tier severity over step alerts targeting the host.
4. `alert_rate_norm`: `min(non_benign_alerts_on_host / 5.0, 1.0)` for the current step.
5. `alert_active_flag`: `1.0` if any alert on that host has `alert == True` in the current step, else `0.0`.

**Strict Causality Guarantee**: Features are computed exclusively from observable `IDSAlertEvent` records in `info["ids_alerts"]` (or, when running CybORG without external alerts, synthesized strictly from the 52-dim observable Blue vector). Ground-truth attributes (`compromised_hosts`, `_true_state`, `compromise_count`) are never accessed.

---

## 3. Windows Setup & Smoke Verification (`--env mock`)

`MockCAGEEnv` mirrors CAGE Challenge 2 Scenario 2 (`Discrete(54)`, `Box(52,)`, `b_line` / `meander` / `sleep` red agents) so tests and smoke benchmarks run deterministically on Windows without requiring CybORG.

### Install Dependencies
```powershell
python -m pip install -r IPS/requirements-ips.txt
```

### Run Unit & Integration Tests
```powershell
python -m pytest IPS/tests -v
```

### Run a Single Episode (`RuleBasedBlueAgent`)
```powershell
python -m IPS.cage.run_episode --env mock --red b_line --agent rule_based --reward-mode disruption_aware --seed 42
```
Outputs are written to `IPS/outputs/episodes/<episode_id>_steps.jsonl` and `<episode_id>_summary.csv`.

### Smoke-Train & Resume PPO (Base vs. IDS-Bridge)
Train a fresh PPO+IDS-Bridge policy with periodic checkpoints:
```powershell
python -m IPS.cage.train_ppo --env mock --red b_line --reward-mode disruption_aware --use-ids-bridge --seed 42 --total-timesteps 2048 --checkpoint-freq 1024
```

Resume training from the saved checkpoint directory (adds `--total-timesteps` additional steps while preserving `completed_timesteps` in `manifest.json`):
```powershell
python -m IPS.cage.train_ppo --env mock --red b_line --reward-mode disruption_aware --use-ids-bridge --seed 42 --total-timesteps 2048 --checkpoint-freq 1024 --resume-from IPS/outputs/checkpoints/ppo_bridge_mock_b_line_disruption_aware_seed42
```

### Multi-Seed Comparative Evaluation (Smoke Benchmark)
```powershell
python -m IPS.cage.evaluate --env mock --red b_line --reward-mode disruption_aware --seeds 42 43 44 --max-steps 50 --smoke-timesteps 2048 --output-dir IPS/outputs/smoke_eval
```
Or evaluate pre-trained checkpoints:
```powershell
python -m IPS.cage.evaluate --env mock --red b_line --reward-mode disruption_aware --seeds 42 43 44 --ppo-model IPS/outputs/checkpoints/<ppo_run>/final_model.zip --ppo-bridge-model IPS/outputs/checkpoints/<bridge_run>/final_model.zip --output-dir IPS/outputs/eval
```

Evaluation generates:
- `eval_results.json` — experiment config, per-agent aggregated statistics, and per-seed `EpisodeSummary` records
- `eval_summary.csv` — tabular comparison across agents
- `eval_report.md` — formatted Markdown report

---

## 4. WSL Ubuntu Setup & Full CybORG Training (`--env cyborg`)

For full CAGE Challenge 2 Scenario 2 simulation using `CybORG`:

1. **Inside WSL2 Ubuntu**, activate your Python environment containing `CybORG` (e.g., `/home/ammar/projects/cage-challenge-2/CybORG`):
   ```bash
   cd /mnt/c/Users/ammar/Desktop/FYP/Project/Aegis-Autonomous-Network-Defense
   source ~/venvs/cage/bin/activate
   pip install -r IPS/requirements-ips.txt
   pip install -e /home/ammar/projects/cage-challenge-2/CybORG
   ```

2. **Export the Real AEGIS Champion Score Bank (on Windows where `models/champion/` & `test.parquet` are available)**:
   ```powershell
   python -m IPS.cage.detector_stream export --output IPS/outputs/aegis_champion_score_bank.json
   ```
   This portable JSON contains real Champion XGBoost scores (true detections, missed attacks, and authentic benign false positives) with zero runtime dependency on `xgboost`, `sklearn`, or `pyarrow`.

3. **Train Base PPO & PPO+Real-AEGIS-IDS-Bridge against `b_line`, `meander`, and `sleep`**:
   ```bash
   # Base PPO (52-dim obs)
   python -m IPS.cage.train_ppo --env cyborg --red b_line --reward-mode disruption_aware --seed 42 --total-timesteps 100000 --checkpoint-freq 10000

   # PPO + Causal Real AEGIS Champion IDS Bridge (117-dim obs)
   python -m IPS.cage.train_ppo --env cyborg --red b_line --reward-mode disruption_aware --use-ids-bridge --ids-score-bank IPS/outputs/aegis_champion_score_bank.json --seed 42 --total-timesteps 100000 --checkpoint-freq 10000
   ```

4. **Run Multi-Seed Evaluation on CybORG**:
   ```bash
   python -m IPS.cage.evaluate --env cyborg --red b_line --reward-mode disruption_aware --seeds 42 43 44 45 46 --ids-score-bank IPS/outputs/aegis_champion_score_bank.json --ppo-model IPS/outputs/checkpoints/ppo_cyborg_b_line_disruption_aware_seed42/final_model.zip --ppo-bridge-model IPS/outputs/checkpoints/ppo_bridge_cyborg_b_line_disruption_aware_seed42/final_model.zip --output-dir IPS/outputs/eval_cyborg_bline
   ```

---

## 5. Wave 2 — Live Host IPS Sidecar & Standalone Dashboard

Wave 2 adds an autonomous, guardrail-protected host IPS sidecar (`IPS/sidecar/`) and a standalone Operate-mode dashboard (`IPS/dashboard/index.html`) that subscribes to the AEGIS IDS event stream without modifying any IDS code.

```text
IPS/
├── sidecar/
│   ├── __init__.py          # Package exports (PolicyEngine, GuardrailsManager, create_app)
│   ├── policy.py            # Risk-tiered mitigation policy (ALLOW / ALERT_ONLY / TEMP_BLOCK_IP)
│   ├── guardrails.py        # Mode lifecycle, host NIC/gateway/port allowlists, TTL expiry, rollback
│   ├── enforcer.py          # DryRunEnforcer, SimulatedEnforcer, WindowsFirewallEnforcer (AEGIS_IPS_BLOCK_*)
│   ├── schema.sql           # Portable SQLite + PostgreSQL DDL
│   ├── store.py             # Thread-safe SQLite persistence (alerts, decisions, blocks, cage_runs)
│   └── app.py               # FastAPI + WebSocket sidecar on 127.0.0.1:8001
└── dashboard/
    └── index.html           # Standalone dark-slate Operate-mode UI served at http://127.0.0.1:8001/
```

### Startup (IDS Backend + IPS Sidecar)

1. **Install dependencies** (includes `fastapi`, `uvicorn`, `websockets`, `httpx`, `psutil`):
   ```powershell
   python -m pip install -r IPS/requirements-ips.txt
   ```

2. **Terminal 1 — Start the AEGIS IDS Backend** (`127.0.0.1:8000`):
   ```powershell
   uvicorn demo.backend.app:app --host 127.0.0.1 --port 8000
   ```

3. **Terminal 2 — Start the AEGIS Host IPS Sidecar** (`127.0.0.1:8001`):
   ```powershell
   uvicorn IPS.sidecar.app:app --host 127.0.0.1 --port 8001
   ```

4. **Open the Standalone IPS Dashboard**:
   Navigate to `http://127.0.0.1:8001/` in your browser. The sidecar automatically connects (and reconnects with exponential backoff) to `ws://127.0.0.1:8000/ws/events` and streams processed decisions, blocks, and link status over `/ws/ips`.

### Enforcement Modes & Safety Guardrails

- **`dry_run` (default)**: Evaluates policy and guardrails, persists decisions/blocks, and records planned `AEGIS_IPS_BLOCK_<ip>_IN/OUT` rules in memory without touching the host OS firewall.
- **`monitor_only`**: Evaluates and logs decisions (`monitor_only_suppressed`), never calling any enforcer.
- **`simulated`**: In-memory enforcement that explicitly permits blocking loopback (`127.0.0.1` / `::1`) for safe local testing.
- **`active_windows_firewall`**: Executes `netsh advfirewall firewall add/delete rule` (`shell=False`) with strict IP validation and `AEGIS_IPS_BLOCK_<normalized_ip>_IN/OUT` rule naming. Switching away from an active mode or shutting down the sidecar triggers `rollback_all()` to remove all managed rules.
- **Novelty Policy Invariant**: Flows classified as `novel_anomaly` always resolve to `ALERT_ONLY` and never trigger automated IP blocking on unsupervised Autoencoder novelty alone.
- **Protected Allowlist & Ports**: Host NIC IPs, detected gateways/DNS/DHCP, link-local/multicast ranges, manual allowlist entries, loopback (outside `simulated`), and protected management ports (`22, 3389, 5985, 5986, 8000, 8001`) are shielded from automated blocking (`blocked_by_guard`). Auto-detected entries (`source="auto"`) cannot be deleted via the manual allowlist API.

### Sidecar REST & WebSocket Endpoints (`127.0.0.1:8001`)

| Endpoint | Purpose |
|---|---|
| `GET /` | Standalone dark-slate IPS dashboard (`IPS/dashboard/index.html`) |
| `GET /api/ips/status` | Service status, active mode, upstream IDS link health, policy config, and counts |
| `POST /api/ips/mode` | Switch mode (`monitor_only`, `dry_run`, `simulated`, `active_windows_firewall`) with automatic prior-rule rollback |
| `GET /api/ips/blocks` | List active and historical TTL-bounded IP blocks with live `remaining_sec` |
| `POST /api/ips/unblock` | Manually unblock an IP and mark it `unblocked` |
| `GET /api/ips/decisions` | Query persisted risk-tiered policy decisions |
| `GET / POST / DELETE /api/ips/allowlist` | Inspect auto-protected host entries and manage manual IP/CIDR allowlist entries |
| `GET /api/ips/cage-runs` | Comparative CAGE 2 DRL benchmark summaries and episode records from `IPS/outputs/` |
| `WS /ws/ips` | Real-time snapshot and live event stream (`ips_snapshot`, `ids_link_status`, `mode_changed`, `alert_ingested`, `ips_decision`, `block_*`) |

### Verification and saved-flow benchmark

```powershell
# Run full unit & regression test suite
python -m pytest IPS/tests -v

# Run offline IDS scoring and simulated enforcement in a fresh output directory
$aegisBenchmarkDir = Join-Path $env:TEMP ('aegis-ips-benchmark-' + [guid]::NewGuid())
python -m IPS.sidecar.e2e_benchmark --output-dir $aegisBenchmarkDir
```
