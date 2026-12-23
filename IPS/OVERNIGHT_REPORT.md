# AEGIS enterprise IPS implementation and verification

The commands and measurements below record the earlier layout. For the current safe startup and offline checks, see [IPS startup and verification](README.md#startup).

## Outcome

The audit established enough evidence to implement the dedicated Linux nftables gateway. The working tree now connects the live capture worker to a scoped gateway lease via structured IDS events, a private Unix WebSocket, guarded policy, and a SQLite lease journal. Windows endpoint enforcement remains available. CAGE/CybORG and PPO remain on the research track.

The Windows verification session exercised an injected gateway and an injected nft command runner. It did not apply a kernel rule or observe a drop between real segments. The lab procedure below is the acceptance check for those outcomes.

## Audit scope matrix

| Requirement | Evidence and implementation status | Acceptance check |
|---|---|---|
| Enterprise and inter-segment scope | The [FYP task plan](<../../../New folder/AEGIS FYP Task Plan.xlsx>) and [midyear report](<../../../Reports/v3/FYP_Mid_Year_Report/ID 11 - Report.pdf>) specify detection, policy evaluation, traceable outcomes, and integration. They leave gateway selection open. | Confirm the enrolled traffic takes a symmetric routed path through both designated gateway interfaces. |
| Live detection and attribution | Scapy observes IPv4 flows on the selected client-side interface. The shared tracker makes canonical bidirectional rows, and Champion XGBoost or optional Hybrid scores completed flows. The event retains model, policy, raw margin, capture session, event ID and timing. | Observe a live event with an original TCP handshake and matching segment and interface evidence. |
| Prevention | The sidecar requires a qualified Champion classifier alert, fresh capture evidence, explicit endpoints and TCP service enrollment, and an explicitly armed gateway. The nftables forward rule matches the client source IP, server destination IP and destination port on the configured path. | Verify the intended service probe fails, a second client and an unrelated service still pass, and the gateway counter increments. |
| Persistence and failure recovery | SQLite records alert, decision, committed lease intent and reported enforcement outcome. A duplicate event ID or target cannot extend the lease. Leases carry a per-element owner and kernel timeout. Startup, expiry, disarm, manual rollback and shutdown reconcile the journal. | Verify duplicates, timeout, delete failure retries, startup in dry-run, and no residual elements after cleanup. |
| False blocks and latency | [Detector benchmark v2](../IDS/reports/benchmark_v2/BENCHMARK_REPORT.md) reports 84.51% recall, 2.58% flow FPR and 85.42% pooled F1. The [historical IPS benchmark](outputs/live_e2e/e2e_report.md) was simulated. The saved-flow comparison below measures policy eligibility. | Use a new labeled capture and record defender outcome, benign availability and per-stage timing. |
| CAGE/CybORG, PPO and platform | The [saved Champion-score bridge comparison](outputs/smoke_eval_real_aegis/eval_report.md) used the mock environment. The gateway backend uses FastAPI and SQLite. | Confirm the separate actual CybORG Scenario 2 evaluation and the final application stack with the supervisor. |

Implementation priorities were structured capture provenance and score semantics first, then policy and native-rule ownership, lifecycle and recovery, offline evaluation, and supervised acceptance. Linux nftables is the reference because the gateway is on the routed traffic path. Windows Firewall applies to traffic delivered to or originated by its enrolled endpoint. Capture on a SPAN port, host adapter or bypass path can observe traffic without having authority to stop it.

The passive detector usually produces a decision after a TCP close or an idle or active cutoff. Live defaults are 15 seconds idle and 60 seconds active. A gateway rule can stop later packets or new connections matching the service tuple. An inline inspection design that waits for the existing final-flow score would need to hold or proxy traffic through close or timeout. First-packet prevention would require an early or inline decision path and its own evaluation.

## Changed files

| File | Change |
|---|---|
| [demo/backend/app.py](../IDS/demo/backend/app.py), [capture manager](../IDS/demo/backend/capture/manager.py), [state store](../IDS/demo/backend/state.py), [flow tracker](../IDS/data/scapy/utils/flows.py) | Integrated the working-tree interface pin and disabled simulation in gateway sensor mode. Preserved structured evidence, confirmed original TCP handshake and added a scoring timestamp. Suppressed capture windows interrupted by pause, shutdown, capacity eviction or a local packet queue drop. |
| [gateway.py](sidecar/gateway.py) | Applied the configured sigmoid-scale cutoff to raw margins, scoped candidates, validated the dedicated ruleset, confirmed element identity and reconciled uncertain writes. |
| [app.py](sidecar/app.py), [store.py](sidecar/store.py), [schema.sql](sidecar/schema.sql) | Built on the working-tree gateway transport and lease journal. Serialized lease mutations, kept nft and SQLite work off the subscriber event loop, and made event deduplication atomic. |
| [datasets.py](../IDS/demo/backend/evaluation/datasets.py), [backend pipeline tests](../IDS/demo/backend/tests/test_backend_pipeline.py) | Used the configured canonical directory for the diagnostic endpoint. Exercised Champion fallback when optional Hybrid artifacts are absent. |
| [test_gateway.py](tests/test_gateway.py), [evaluate_gateway.py](sidecar/evaluate_gateway.py) | Added packet-to-event and lifecycle coverage with injected enforcement, and a reproducible saved-flow policy comparison. |
| [README.md](README.md), this report | Documented operating modes, evidence and the supervised lab. |

The working tree already included changes to Champion fallback, capture, and untracked IPS research and sidecar code. The implementation builds on that work. Graphify was unavailable on PATH and in the existing Python environment, so exploration used the local source and the graph could not be refreshed.

## Unattended verification

Ran from the repository root in PowerShell using the existing AEGIS Python 3.12 environment. The Store Python alias was inaccessible. The test command loads PyTorch before exposing the existing Store package directory for Gymnasium and Stable-Baselines3. PyTorch then selects its Python fallback for the optional `optree` extension. An initial run exposed the incompatible Python 3.11 extension metadata before importing PyTorch and failed three PPO tests.

```powershell
$aegisPython = 'C:/Users/ammar/AppData/Local/AEGIS/demo-venv/Scripts/python.exe'
$aegisExtra = 'C:/Users/ammar/AppData/Local/Packages/PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0/LocalCache/local-packages/Python311/site-packages'
$env:FYDP_DATA_ROOT = (Resolve-Path '../FYDP-DataSets').Path
$env:AEGIS_CANONICAL_DIR = (Resolve-Path 'data/new data 11-12-2026/01-Cleaned/repo-overlay/data/data_repair_v5/canonical').Path
& $aegisPython -B -c "import sys, torch; sys.path.append(sys.argv.pop(1)); import pytest; raise SystemExit(pytest.main())" $aegisExtra -p no:cacheprovider -q IPS/tests demo/backend/tests data/scapy/tests --tb=short
```

- All 161 IPS, backend and Scapy tests passed, including the saved-flow and mock PPO research tests. The capture integration exercised Scapy packet objects, the normal flow extractor and capture worker, `StateStore`, serialized WebSocket frames and the production subscriber with an injected scorer, transport and backend. Independent reviewers checked capture provenance, command and lease ownership, and the test gaps. Follow-up tests cover TCP control rejection, journal-write failure after application, and Windows replay isolation across mode transitions.
- The default backend used the Champion bundle. The loader emitted a scikit-learn training/runtime version mismatch warning. TestClient emitted the Starlette `httpx` deprecation warning.

I also checked the optional Hybrid track against an existing extracted bundle. The saved classifier and preprocessors matched the frozen Champion hashes. All nine backend tests passed with that bundle. The model parity suite passed five of six tests. The existing Hybrid classifier path returned `[1, 1]` where the behavioral guardrail test expected `[0, 1]` for inbound HTTPS and a one-sided flow. The routed enforcement policy uses the verified Champion classifier-only path. The optional Hybrid model remains available for detection.

```powershell
$env:AEGIS_MODEL_BUNDLE = Join-Path $env:TEMP 'aegis-hybrid-b60813ccfe2c491595356052ef1a31db/data/new data 11-12-2026/01-Cleaned/repo-overlay/data/data_repair_v5/tree_behavioral_21/final_model'
& $aegisPython -B -c "import sys, torch; sys.path.append(sys.argv.pop(1)); import pytest; raise SystemExit(pytest.main())" $aegisExtra -p no:cacheprovider -q demo/backend/tests --tb=short
& $aegisPython -B -c "import os, unittest; from pathlib import Path; from models.tests import test_champion_hybrid_parity as suite; suite.FINAL_MODEL_DIR = Path(os.environ['AEGIS_MODEL_BUNDLE']); unittest.main(module=suite, verbosity=2)"
```

## Saved-flow policy comparison

```powershell
$aegisCanonical = $env:AEGIS_CANONICAL_DIR
& $aegisPython -B -m IPS.sidecar.evaluate_gateway (Join-Path $aegisCanonical 'diagnostic.parquet') (Join-Path $aegisCanonical 'external_test.parquet') --per-class 200 --seed 42
```

The comparison retains saved features and recorded labels for scoring. It presents the policy with a fixed example route and ports 80, 443 and 8080, and calculates what a trusted, direct-connected observation would qualify for. Each legacy policy candidate is assessed outside the previous candidate's rolling window. The scores are calculated independently of this policy projection. All actual replay records are refused by the active gateway policy. Each denominator is 200 labeled flows. Candidates may become a single lease if they share the same service tuple.

| Saved cohort | Benign detector alerts | Attack detector alerts | Legacy host candidates, benign / attack | Gateway candidates with fixture attribution, benign / attack | Replay gateway candidates |
|---|---:|---:|---:|---:|---:|
| Development-exposed diagnostic | 6 | 142 | 5 / 142 | 0 / 50 | 0 |
| External PDMFC, author labels | 56 | 5 | 56 / 5 | 0 / 0 | 0 |

The diagnostic comparison shows fewer benign candidates and lower candidate coverage of attacks. The external sample shows no gateway candidate coverage. These counts describe policy behavior under the stated topology assumptions. Successful mitigation requires independently observed packet loss on the intended path and continued availability for the other probes. The PDMFC author labels have known ambiguity. Neither cohort is a fresh deployment holdout.

The saved-flow rerun scored each 400-flow batch in about 166 ms for diagnostic and 45 ms for PDMFC on this Windows host. These are batch scoring timings. The gateway cutoff of `0.95` is on the sigmoid-transformed margin scale and corresponds to a raw margin of about `2.9444`.

The historical simulated benchmark reported 5/20 benign IPs false-blocked, 20/20 attack IPs blocked, and 42.07 ms combined p95 after flow finalization. Its synthetic per-label address assignment and IP-level denominators differ from this comparison. In the lab, capture first packet, flow completion, score, sidecar receipt, lease application and observed block timestamps. Use the event ID in `ingested_alerts`, the decision's `alert_id`, and the lease's `decision_id` to correlate stages. Capture a packet-counter delta and independent client and server observations to confirm the result.

## Supervised lab runbook

Use a dedicated Linux VM as a router between isolated IPv4 client and server segments. Have an authorized administrator provide symmetric routes, IPv4 forwarding, an existing allow policy for the lab services, an independent management console, and ingress source validation. Verify the protected services and management network lie outside the enrolled endpoints and ports. Use dedicated addresses with no shared clients, proxies, NAT, alternate paths, or flowtable offload. The gateway preflight checks for nftables NAT chains and flowtables. The administrator verifies topology and other packet-processing systems.

The forward rule bypasses essential source ports and policy excludes essential destination ports from enrollment. A manual allowlist entry affects subsequent decisions. Disarm and roll back existing leases when changing protected addresses. Operate the gateway through the private Unix-socket API. The bundled dashboard remains the Windows host operator surface.

Example layout uses `client0` on `10.31.0.0/24` and `server0` on `10.32.0.0/24`. Give the gateway `.1` on each interface, the target client `10.31.0.10`, a control client `10.31.0.11`, and the application server `10.32.0.20`. Run harmless HTTP on ports 8080 and 8081 on the server. Enroll only the target client and port 8080. Install a current nftables release with JSON output, element comments, exclusive `create element` and concatenation support. Use a Python environment with the root and IPS requirements, the Champion model bundle, and a configured `FYDP_DATA_ROOT`.

### 1. Provision the isolated gateway

Use a dedicated trusted service account for both processes. The sensor needs `CAP_NET_RAW` for capture. The sidecar needs `CAP_NET_ADMIN` for its nft subprocess. The lab administrator grants these capabilities through the service manager. The service account must own a private, real directory `/run/aegis` with mode `0700`, and a separate durable directory for the lease journal. Use one sidecar worker and one durable journal for the managed table. Reserve the table and element set for AEGIS during the lab. Run the instances with a restrictive umask and private Unix sockets. Confirm the table name is unused before installation.

Save this config as `/etc/aegis/gateway.json` in the lab environment.

```json
{
  "ingress": "client0",
  "egress": "server0",
  "client_network": "10.31.0.0/24",
  "server_network": "10.32.0.0/24",
  "clients": ["10.31.0.10"],
  "servers": ["10.32.0.20"],
  "service_ports": [8080],
  "protected_networks": ["10.31.0.1/32", "10.32.0.1/32"],
  "ids_socket": "/run/aegis/ids.sock",
  "min_attack_score": 0.95,
  "ttl_sec": 60
}
```

On the lab VM, render, check and apply the dedicated ruleset once. Table creation fails if its name already exists. The rest of the existing filter policy remains administrator-managed. [Netfilter nftables manual](https://netfilter.org/projects/nftables/manpage.html)

```bash
python -m IPS.sidecar.gateway /etc/aegis/gateway.json > /run/aegis/gateway.nft
sudo nft --check -f /run/aegis/gateway.nft
sudo nft -f /run/aegis/gateway.nft
```

Start the sensor and IPS as separate processes under their assigned capabilities, from the repository root. `AEGIS_IPS_ENABLE_GATEWAY=1` makes the active mode available. The process still starts in `dry_run`.

```bash
AEGIS_GATEWAY_SENSOR_INTERFACE=client0 \
  python -m uvicorn demo.backend.app:app --uds /run/aegis/ids.sock --no-proxy-headers --workers 1

AEGIS_IPS_GATEWAY_CONFIG=/etc/aegis/gateway.json AEGIS_IPS_ENABLE_GATEWAY=1 \
AEGIS_IPS_DB_PATH=/var/lib/aegis/ips.sqlite3 \
  python -m uvicorn IPS.sidecar.app:app --uds /run/aegis/ips.sock --no-proxy-headers --workers 1
```

Use the private sockets as the service account. Freeze the model and policy before the run.

```bash
curl -fsS --unix-socket /run/aegis/ids.sock -H 'Content-Type: application/json' \
  -d '{"model":"xgboost"}' http://localhost/api/models/select
curl -fsS --unix-socket /run/aegis/ids.sock -H 'Content-Type: application/json' \
  -d '{"interface_id":"client0"}' http://localhost/api/monitoring/start
curl -fsS --unix-socket /run/aegis/ips.sock http://localhost/api/ips/status
```

### 2. Measure baseline and active behavior

1. From both clients, request `http://10.32.0.20:8080/` and `http://10.32.0.20:8081/` with a bounded timeout and verify successful replies. Independently verify management reachability.
2. Use a supervisor-approved harmless TCP workload on the enrolled service to produce a real live classifier event. Run it first in dry-run. Confirm a `would_block` decision, the correct client, server and service, and the recorded event ID. If the workload never qualifies, record the missing event and keep dry-run enabled. Keep replay, simulator and fabricated event submissions outside this acceptance test.
3. Arm the gateway explicitly using the command below. Repeat the qualified workload. Wait for flow completion, then record the new decision and the `applied` lease. Verify the owner comment and timeout in `sudo nft -j -n list set ip aegis_ips blocked_tcp`.
4. While the lease is active, use a fresh bounded probe from `10.31.0.10` to port 8080. Expect connection timeout and an increased drop counter in `sudo nft -n list chain ip aegis_ips forward_guard`. Verify port 8081 from that client, port 8080 from `10.31.0.11`, and management all continue to pass. Capture the timestamps and result for each probe.

```bash
curl -fsS --unix-socket /run/aegis/ips.sock -H 'Content-Type: application/json' \
  -d '{"mode":"active_nftables_gateway"}' http://localhost/api/ips/mode
curl -fsS --unix-socket /run/aegis/ips.sock http://localhost/api/ips/gateway/leases
curl -fsS --unix-socket /run/aegis/ips.sock http://localhost/api/ips/decisions
```

### 3. Verify recovery and restore connectivity

1. Let one lease expire and verify connectivity, the kernel set, the lease status and unrelated probes. Repeat with a fresh event and use the lease ID to verify manual rollback. To exercise crash recovery, have the lab administrator terminate the sidecar abruptly on the disposable VM while a new lease is active. Verify the owner element persists before its kernel timeout, restart the sidecar before that timeout, and confirm startup rollback, dry-run and restored connectivity.
2. Switch to dry-run, confirm the open lease endpoint is empty and the kernel set contains no AEGIS elements, then stop sensor and sidecar. Verify original connectivity from both clients. After collecting evidence, the lab administrator can remove the dedicated table if the lab provisioned it for this run. Preserve the journal and the rest of the gateway policy.

```bash
curl -fsS --unix-socket /run/aegis/ips.sock -H 'Content-Type: application/json' \
  -d '{"lease_id":"PASTE_APPLIED_LEASE_ID"}' http://localhost/api/ips/gateway/rollback
curl -fsS --unix-socket /run/aegis/ips.sock -H 'Content-Type: application/json' \
  -d '{"mode":"dry_run"}' http://localhost/api/ips/mode
sudo nft -j -n list set ip aegis_ips blocked_tcp
```

## Remaining supervisor decisions and checks

- Approve the isolated lab topology and controlled workload, the final live milestone, and quantitative false-block, response latency and availability targets. Decide whether wider traffic coverage or first-packet blocking belongs in the final scope.
- Confirm whether FastAPI and SQLite satisfy the final planned Node.js and PostgreSQL deliverable. Agree on the actual CAGE Scenario 2 baseline and PPO comparison, seeds, disruption metrics and the proposal's LSTM/Transformer sequence-model objectives.
- Approve capture-disjoint evaluation data with verified topology and labels before drawing a generalization conclusion. Resolve the Hybrid guardrail discrepancy before extending gateway enforcement to Hybrid.
- Complete the supervised Linux check to verify nft JSON and grammar compatibility, actual kernel rule installation, path counters, packet delivery and restoration. If a cleanup call fails, the sidecar reports the unresolved lease and moves to dry-run. Use the independent management path to inspect the dedicated table and native timeout.
