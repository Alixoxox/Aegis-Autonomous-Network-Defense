# AEGIS — Product Context

## Product Summary
AEGIS is a host-based Network Intrusion Detection System (NIDS) for Windows that passively monitors network traffic on a selected adapter, extracts canonical bidirectional flows, and scores them in real time using Champion XGBoost (known-threat classification) and Hybrid XGBoost + Autoencoder (known-threat + unsupervised novelty detection).

## Operating Modes
1. **Live Monitoring** — Passive Npcap/Scapy capture on Wi-Fi, Ethernet, or Loopback interfaces via a persistent local Windows background agent (`127.0.0.1:8000`). Host-only visibility (traffic entering/leaving the selected adapter).
2. **Traffic Simulation** — Controlled localhost benign and attack packet generation routed through the live capture and flow extraction pipeline, with ground-truth comparison kept separate from model inputs.
3. **External Dataset Evaluation & Offline PCAP Replay** — Unseen dataset evaluation (split-isolated from training/validation) and offline PCAP replay converging on canonical preprocessing.

## Primary Surface Mode
**Operate** — Security analyst and operator workstation. Prioritizes scanability, tabular precision, explicit state feedback (running/paused/stopped/disconnected/error), and independent visibility into both detection heads.
