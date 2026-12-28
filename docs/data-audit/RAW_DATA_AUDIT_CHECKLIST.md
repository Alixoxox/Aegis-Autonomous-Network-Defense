# Aegis — Master Raw Data Audit Checklist

**Status:** In progress
**Scope:** Original/raw dataset audit and evidence-based preparation review
**Master checklist:** Previously agreed 26 tasks
**Raw-data policy:** Original raw files and source labels must remain unchanged.

## Overall progress

- Verified: 7/26
- Partial: 13/26
- Pending: 6/26

Status key:
- [x] Verified
- [~] Partial — evidence exists, but closure requirements remain
- [ ] Pending — not yet completed

## Tasks 1–13: Raw-data provenance, labels and reporting

- [x] **1. Stratosphere per-flow malware-label provenance**
- [~] **2. Splunk WinRegistry / journal binary fields**
- [~] **3. UWF-Zeek label ambiguity**
- [~] **4. HIKARI2021 label ambiguity**
- [~] **5. ACI-IoT label ambiguity**
- [x] **6. Raw-file coverage reconciliation**
- [~] **7. Anomaly severity, confidence and root causes**
- [~] **8. Dataset-wise report finalization**
- [~] **9. Confirmed issues register**
- [~] **10. Suspicious / unresolved findings register**
- [~] **11. Attack taxonomy**
- [~] **12. Original labels → common attack categories**
- [~] **13. Binary / multiclass consistency**

## Tasks 14–21: Dataset preparation and mapping

- [x] **14. Safe normalization decisions**
- [x] **15. Records requiring flags**
- [x] **16. Anomaly handling / manual review**
- [x] **17. Original raw-data preservation policy**
- [x] **18. Exclusion recommendations**
- [ ] **19. Aegis dataset preparation audit**
- [ ] **20. Feature consistency verification**
- [ ] **21. Aegis label mapping verification**

## Tasks 22–26: Evaluation and final reporting

- [~] **22. Train/validation/test split integrity**
- [~] **23. Model evaluation reliability**
- [ ] **24. Consolidated technical report**
- [ ] **25. Final evidence/limitations review**
- [ ] **26. Ammar’s evidence-based report**

## Current evidence notes

1. Stratosphere source provenance and per-flow ground-truth limitations are documented.
2. Raw-file coverage reconciles to 158 inspected filesystem entries: 152 dataset files across 14 source groups, 4 documentation files and 2 packaging archives. This does not establish upstream release completeness.
3. Splunk journal, WinRegistry, Sysmon and process/network investigations have produced evidence, but unresolved findings remain.
4. UWF-Zeek, HIKARI2021 and ACI-IoT annotation limitations and label concerns are documented.
5. ToN_IoT numeric scan covers 22,339,021 records and 18 numeric fields. The 869 non-numeric `src_bytes` values remain unexplained. Task 7 remains Partial.
6. Master audit and issue register contain dataset findings, severity/confidence assessments, unresolved items and governance recommendations.
7. Binary/multiclass governance safeguard was added as Rule 11 in the master audit and GOV-10 in the issue register. Task 13 remains Partial pending complete task-level closure.
8. HIKARI2022 and PDMFC original raw CSVs were absent from the inspected collection; their raw-source verification remains unresolved.
9. Train/test split and evaluation concerns remain partially open.

## Closure rules

- Do not mark a task Verified without supporting evidence.
- Do not repeat completed audits unless new evidence requires rechecking.
- Do not modify original raw files or source labels.
- Keep unresolved findings explicitly unresolved.
- Preserve unrelated working-tree changes.
- Do not stage, commit, push or switch branches without user approval.
- Update this checklist only when task evidence or status actually changes.
