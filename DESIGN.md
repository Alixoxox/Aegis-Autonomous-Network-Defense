# AEGIS — Design System (`DESIGN.md`)

## Visual Direction
- **Mode:** Operate (cybersecurity monitoring workstation)
- **Theme:** Restrained dark slate (`#0B0F14` canvas, `#11161D` navigation/chrome, `#151C24` panels, `1px solid #232D3B` single-layer elevation).
- **Typography:** `Inter` for UI labels, headings, and prose; `JetBrains Mono` (`tabular-nums`) strictly for IP addresses, ports, timestamps, packet/byte counts, log-odds margins, MSE novelty scores, and inference latency.
- **Color Roles:**
  - Interactive / Active: `#3B82F6`
  - Benign / Healthy: `#10B981`
  - Known Threat: `#EF4444`
  - Novel Anomaly: `#F59E0B`
  - Critical Hybrid: `#F97316`
- **Signature Interaction:** **Dual-Head Detection Inspector** — clicking any flow opens a detail drawer showing both detection heads independently (XGBoost log-odds margin vs `0.3836` threshold, Autoencoder MSE vs `0.1080` novelty threshold), resolved tier, traffic origin, and extracted canonical features.
- **Craft Rules:** No gradient text, no neon glows, no eyebrow kickers, no decorative animations, no nested cards, 150–200ms state transitions only.
