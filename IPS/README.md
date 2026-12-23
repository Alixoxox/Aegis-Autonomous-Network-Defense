# AEGIS Autonomous IPS (Wave 1 — CAGE Challenge 2 + Causal IDS Bridge)

The routed Linux nftables deployment, operator acceptance tests, and current evidence are in [OVERNIGHT_REPORT.md](OVERNIGHT_REPORT.md). The Windows adapter provides endpoint enforcement. Active Windows mode on a native deployment requires `AEGIS_IPS_ENABLE_WINDOWS=1`, a loopback IDS WebSocket, and explicit selection of `active_windows_firewall`. The sidecar starts in dry-run.

Experimental evaluation benchmark and research prototype for the **AEGIS Autonomous Intrusion Prevention System (IPS)**, integrating CAGE Challenge 2 Scenario 2 defensive MDPs, heuristic baselines, disruption-aware reward shaping, resumable Stable-Baselines3 PPO policies, and a causal 4-tier IDS-to-IPS observation bridge.

---

## 1. Architecture Overview

The in-memory CAGE environment and its IDS bridge run independently of the IDS backend. The offline Champion exporter and saved-flow benchmarks use the installed IDS package.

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

## 3. Local setup and safe verification

Run these commands from the repository root in PowerShell. The editable IDS package supplies the IDS imports for the mixed IPS tools and tests.

```powershell
python -m venv .venv
. ./.venv/Scripts/Activate.ps1
python -m pip install -e "./IDS[backend,dev]"
python -m pip install -r IPS/requirements-ips.txt
python -m pytest IPS/tests -q -k "not test_train_ppo_smoke_and_resume_with_obs_mismatch_guard and not test_evaluate_smoke_generates_json_csv_and_markdown"
```

The selected suite uses fake enforcers, in-process synthetic events and temporary SQLite. The WebSocket reconnect test uses a scoped listener on `127.0.0.1`. The three excluded cases train a policy.

## 4. Defensive PPO in Google-managed Colab

Open [colab_defensive_ppo.ipynb](colab_defensive_ppo.ipynb) with a Google-managed CPU runtime and select **Run all**. The default smoke run uses 256 training transitions per PPO policy and two 25-step evaluation episodes per agent. Set `PROFILE = "full"` for 102,400 training transitions per PPO policy and ten 100-step evaluation episodes per agent. Each comparison uses matched held-out seeds for the rule-based baseline, base PPO, and simulator-derived IDS-bridge PPO.

The notebook embeds only the approved mock environment and defensive policy code. It generates its observations in memory. Each run saves settings, checkpoints, and JSON, CSV, and Markdown evaluation outputs to a fresh directory. For checkpoint recovery across runtime restarts, enable `USE_DRIVE` before the run and supply matched `RESUME_FROM` checkpoint paths in the next run.

The existing [simulator-derived](outputs/smoke_eval/eval_report.md) and [Champion-score](outputs/smoke_eval_real_aegis/eval_report.md) comparisons are historical 512-transition mock smoke runs. The full Colab comparison and actual CybORG evaluation are pending.

---

## 5. Wave 2 — Live Host IPS Sidecar & Standalone Dashboard

Wave 2 adds an autonomous, guardrail-protected host IPS sidecar (`IPS/sidecar/`) and a standalone Operate-mode dashboard (`IPS/dashboard/index.html`) that subscribes to scored IDS events and journals decisions and block cleanup.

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

### Startup

Use the environment installed in the local setup section. Windows firewall enforcement and live routed gateway acceptance are pending supervised validation. Leave capture and traffic generation stopped for this startup check.

In terminal 1, start the IDS backend from `IDS/`.

```powershell
Set-Location IDS
python -m uvicorn demo.backend.app:app --host 127.0.0.1 --port 8000
```

In terminal 2, start the IPS sidecar from the repository root and open `http://127.0.0.1:8001/`.

```powershell
python -m uvicorn IPS.sidecar.app:app --host 127.0.0.1 --port 8001
```

The sidecar starts in `dry_run` and connects to `ws://127.0.0.1:8000/ws/events`. The dashboard gets decisions, block events and link status through `/ws/ips`.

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

### Offline Champion export and saved-flow benchmarks

From the repository root, set `$flows` to a synthetic or approved sanitized canonical Parquet with binary `label` and an `attack_category` column. The gateway comparison calculates eligibility. The end-to-end benchmark scores saved rows and uses a simulated sidecar and a run-local SQLite database.

```powershell
$flows = Resolve-Path 'path/to/sanitized-flows.parquet'
$run = Join-Path 'IPS/outputs/verification' ([guid]::NewGuid().ToString())
python -m IPS.cage.detector_stream export --parquet $flows --output (Join-Path $run 'score-bank.json')
python -m IPS.sidecar.evaluate_gateway $flows --output (Join-Path $run 'gateway-policy.json')
python -m IPS.sidecar.e2e_benchmark --parquet $flows --output-dir (Join-Path $run 'simulated-e2e')
```

Use `--champion-dir` for the exporter or `--champion` for the gateway comparison to select a different bundle. The end-to-end runner honors `AEGIS_CHAMPION_DIR` and `AEGIS_MODEL_BUNDLE`. When `--parquet` is omitted, the exporter and end-to-end runner use `test.parquet` in the IDS canonical data directory. Set `AEGIS_CANONICAL_DIR` to select a different directory.
