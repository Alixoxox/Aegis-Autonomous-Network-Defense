# Initial missing-value review

Source: the repository's saved `outputs/cleaning/cleaning_missing.csv` and
`cleaning_summary.md`, which report 25,806,855 rows. These figures have not been compared
with `C:\Users\moizh\Downloads\cleaned.parquet`; run the batch profile command in README.md
to verify the file and produce source-level counts.

## Missingness by measurement

| Measurements | Missing | Initial input policy |
| --- | ---: | --- |
| Protocol, forward/backward packet counts | 0% | Include |
| Duration | 0.62% | Include; preserve measured zeros |
| Forward/backward bytes | 0.62% | Include |
| Flow rates | About 1.02% | Reuse cleaned rates |
| Directional packet length means | 6.26% | Include with missing indicators |
| Packet length statistics, flow IAT, TCP flags | About 14.24–14.25% | Include provisionally; inspect availability by source |
| Source port | 31.19% | Include provisionally with missing indicator; evaluate usefulness on train |
| Destination port | 1.05% | Include |
| Raw source/destination IP | 30.51% | Retain as metadata; exclude from model inputs |
| Binary label | 11,847 rows (about 0.05%) | Person 2 retains unknown-label rows separately |
| Attack technique | 99.08% | Annotation, excluded from model inputs |

## Interpretation

Identical missing counts across flags and statistics suggest shared source availability,
but do not establish the cause. A source-level report is needed before deciding whether
to narrow the feature set or use source-specific models. Missing indicators can themselves
reveal collection sources, so evaluate across held-out captures rather than random row
splits.

The first feature schema uses all 24 numeric flow measurements, protocol, and six
deterministic derived features. It does not drop columns solely because they are missing
globally. Any distribution-based feature selection must use Person 2's training partition;
statistical imputation cannot reconstruct packet statistics or flags that a source never
measured.

## Update: 2026-10-17

Person 2's training partition has been verified and profiled, and preprocessing has been
fitted on all training rows. See `TRAINING_REVIEW.md` for current findings and artifact
validation. The figures above remain the historical master-dataset report and must not be
substituted for training statistics. Validation/test and additional traffic can now be
transformed using the saved artifact without refitting.
