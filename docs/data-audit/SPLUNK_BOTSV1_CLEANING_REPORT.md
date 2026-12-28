# Splunk BOTSv1 Flow Ingestion and Label Validation Report

**Status:** Generated; Parquet structure and evidence-based label counts audited
**Date:** 2026-12-28

## Output

`data/preProcessing/outputs/cleaning/botsv1_stratosphere_final/splunk_botsv1.parquet`

- Rows: 3,189,626
- Columns: 36 (canonical schema)
- Label 1 (evidence-backed attack): 628
- Label null (unknown/unverified): 3,188,998
- Label 0 (benign): 0

## Evidence and labeling

The adapter reads Splunk BOTSv1 flow events and Suricata alert events. Alert events are indexed and correlated with flows using protocol, endpoint direction (including reverse direction), ports where available, and an event-time tolerance.

Only flows matched to recognized alert categories receive attack label `1`. A flow without a recognized matching alert remains unknown (`null`); absence of an alert is not treated as proof of benign activity.

Recognized category distribution among labeled flows:

| Category | Rows |
|---|---:|
| reconnaissance | 455 |
| multiple_alert_categories | 99 |
| web_application_attack | 65 |
| malware_communication | 7 |
| suspicious_anonymized_traffic | 2 |
| **Total labeled** | **628** |

Alert signatures are retained as technique/evidence strings where available. These strings are not automatically asserted to be MITRE ATT&CK technique IDs.

## Validation observations

- 1,360 alerts were indexed across 14 alert groups during adapter validation.
- The audited output contains 628 recognized evidence-backed attack labels.
- All 628 labeled rows have a populated attack category and technique/evidence value.
- The output is readable as Parquet and has the canonical 36-column schema.
- No benign labels were inferred from the absence of alerts.

## Limitations

- Unmatched flows and flows without a recognized alert-category match remain unknown.
- Correlation is dependent on the fields available in the source alert and flow records.
- This output is a conservative alert-correlated subset of labeled flows, not a complete ground-truth labeling of all BOTSv1 traffic.
