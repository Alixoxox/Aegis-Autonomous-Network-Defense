# AEGIS — Installation, Operation, and Troubleshooting Guide

## 1. Local startup

Activate the project environment and install the `backend` and `dev` extras described in the [IDS quickstart](../readme.md). Run the commands below from `IDS/`.

```powershell
python -m uvicorn demo.backend.app:app --host 127.0.0.1 --port 8000
```

The local API and React dashboard are served on `http://127.0.0.1:8000`. For safe verification, leave capture and traffic generation stopped and use the backend test suite.

```powershell
python -m pytest demo/backend/tests -q
```

Live capture and persistent Windows service operation require their own supervised setup. For a joint dry-run startup, follow the [IPS startup instructions](../../IPS/README.md#startup).

## 3. Operating Modes & Limitations
1. **Passive Live Monitoring:** Captures packets on the selected host adapter (Wi-Fi, Ethernet, or Loopback) using `AsyncSniffer(..., store=False)`. Host-only capture sees traffic entering and leaving this Windows machine—it does **not** claim visibility into switched traffic between other LAN devices.
2. **Traffic Simulation:** Generates real packets to `127.0.0.1` only (loopback-restricted), captures them via Npcap, extracts canonical flows, and compares model predictions against ground truth kept outside model inputs.
3. **External Dataset Evaluation & Offline PCAP Replay:** Evaluates held-out `.parquet` datasets (checking `split_counts.csv` for zero train/val overlap) and offline `.pcap` files through the same canonical preprocessing pipeline without retraining.

## 4. Troubleshooting
- **No interfaces or permission error starting capture:** Verify Npcap is installed and run the monitoring agent with capture privileges (Administrator or Npcap non-admin user access).
- **Frontend shows "Agent Disconnected":** Confirm `python demo/model_server.py` is running on `127.0.0.1:8000`.
- **No flows appearing during Loopback simulation:** Ensure Npcap Loopback Adapter (`Loopback Pseudo-Interface 1`) was installed with Npcap.
