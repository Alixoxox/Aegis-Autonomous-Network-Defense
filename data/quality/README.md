# Data Quality & Quarantine Files

This folder contains quality-audit outputs from the **data_repair_v2** pipeline.

## Contents

```
data/quality/data_quality_v2_final/
├── quality_manifest.json        # Pass/fail decision per capture file
├── quality_audit.csv            # Per-row quality scores (5.5 MB)
├── quality_report.md            # Human-readable quality summary
├── curation_manifest.json       # Which captures passed curation
├── source_audit.json            # Per-source (dataset) audit results
├── source_audit.md              # Human-readable source-level summary
├── hikari-0-quarantine.parquet  # HIKARI-2021 capture 0 — quarantined rows
└── hikari-1-quarantine.parquet  # HIKARI-2021 capture 1 — quarantined rows
```

## What "Quarantine" Means

Quarantined rows failed one or more quality checks:
- **Label ambiguity:** the same 5-tuple (src_ip, dst_ip, src_port, dst_port, proto)
  had conflicting attack/benign labels within the same capture window.
- **Extreme missingness:** >80% of network-feature columns were missing/NaN.
- **Duplicate canonical keys:** exact-duplicate flow records with conflicting labels.

These rows were **excluded** from `data_repair_v2` training/selection/test splits.
They are preserved here for auditing and future research.

## How to Regenerate

The quality pipeline is in `model/neural/` and is driven by:

```bash
cd c:\Users\Sufyan_Ali\OneDrive\Desktop\code\fydp
python -m model.neural.pipeline --stage quality --config model/neural/output/data_repair_v2/config.json
```

The output will be written to `model/neural/output/data_quality_v2_final/`.
Move the results here afterward (or update the pipeline's output path).

