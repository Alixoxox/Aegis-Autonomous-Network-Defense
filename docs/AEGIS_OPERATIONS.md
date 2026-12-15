# AEGIS — Installation, Operation, and Troubleshooting Guide

## 1. Prerequisites
- **Windows 10/11** with **Npcap** installed (with WinPcap API-compatible mode and Loopback support enabled).
- **Python 3.10+** with project dependencies (`scapy`, `fastapi`, `uvicorn`, `xgboost`, `torch`, `pyarrow`, `psutil`, `pywin32`).
- **Node.js 18+** (only required when rebuilding `demo/frontend`).

## 2. Running the Monitoring Agent
### Standalone Background Process (Browser-Independent)
```powershell
python -m demo.backend.agent.service run
```
Or via the unified server entrypoint:
```powershell
python demo/model_server.py
```
The local API and React dashboard are served strictly on `http://127.0.0.1:8000`. Closing the browser tab does **not** stop packet capture or flow inference.

### Native Windows Service (requires Administrator PowerShell)
```powershell
python -m demo.backend.agent.service install
python -m demo.backend.agent.service start
python -m demo.backend.agent.service stop
python -m demo.backend.agent.service remove
```
For non-admin automatic startup on Windows login, toggle **Start Monitoring Agent on Windows Login** in the Dashboard **Settings** tab (uses `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`).

## 3. Operating Modes & Limitations
1. **Passive Live Monitoring:** Captures packets on the selected host adapter (Wi-Fi, Ethernet, or Loopback) using `AsyncSniffer(..., store=False)`. Host-only capture sees traffic entering and leaving this Windows machine—it does **not** claim visibility into switched traffic between other LAN devices.
2. **Traffic Simulation:** Generates real packets to `127.0.0.1` only (loopback-restricted), captures them via Npcap, extracts canonical flows, and compares model predictions against ground truth kept outside model inputs.
3. **External Dataset Evaluation & Offline PCAP Replay:** Evaluates held-out `.parquet` datasets (checking `split_counts.csv` for zero train/val overlap) and offline `.pcap` files through the same canonical preprocessing pipeline without retraining.

## 4. Troubleshooting
- **No interfaces or permission error starting capture:** Verify Npcap is installed and run the monitoring agent with capture privileges (Administrator or Npcap non-admin user access).
- **Frontend shows "Agent Disconnected":** Confirm `python demo/model_server.py` is running on `127.0.0.1:8000`.
- **No flows appearing during Loopback simulation:** Ensure Npcap Loopback Adapter (`Loopback Pseudo-Interface 1`) was installed with Npcap.
