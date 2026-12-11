# HIKARI2022 intake audit

The downloaded CSV was scanned completely in 25,000-row chunks. No training, label changes,
pipeline changes, or dataset integration were performed.

## Download verification

| Item | Value |
| --- | --- |
| Source | `C:\Users\Sufyan_Ali\Downloads\ALLFLOWMETER_HIKARI2022.csv` |
| Size | 124895052 bytes |
| MD5 | `f05b98c83f5ce2d3bc12f3451b2083e4` |

The MD5 matches the publisher listing and the replacement download.

## Contents

| Category | Rows |
| --- | ---: |
| Benign | 214,904 |
| Bruteforce | 2,104 |
| XMRIGCC CryptoMiner | 7,595 |
| Bruteforce-XML | 3,650 |

- Total: 228,253 rows, 88 columns.
- No probing category or timestamp column was found.
- Durations are text timedeltas. Candidate conversion uses seconds; IAT inputs use microseconds.
- Current automatic dataset recognition and source grouping support HIKARI2021, not this 2022 file.

## Observation ambiguity

- The candidate canonical mapping has 619 mixed-label measurement groups, including 679 attack
  and 686 benign rows. This affects 5.09% of attack rows.
- Retaining all numeric raw measurements, while excluding IPs, UID, row index and labels, still
  gives 619 mixed-label groups involving 679 attack rows.
- Three representative benign/attack pairs were compared exactly: base measurements match, and
  none of the additional numeric measurements differs.
- The raw-record census including addresses found no mixed-label groups. This does not establish
  that labels are correct or that a generalizable detector can distinguish the numeric conflicts.
  Addresses and UIDs are not proposed predictors.
- Group totals are based on paired 64-bit row hashes with forward and reversed column order. The
  three examples were independently compared field by field.

## Overlap with the existing 2021 pool

- 8,260 new rows share a candidate model observation with a 2021 row.
- Of these, 2,989 new attack rows share an observation with at least one 2021 benign row.
- Shared model observations are not proof of duplicate packets or sessions; file/capture
  provenance remains necessary.

## Recommendation

- Treat 2022 as a separate candidate source.
- Compare old-only and old-plus-2022 models on identical, frozen real evaluation data, with
  source/family weights and the same false-positive budget.
- Report 2021 and 2022 separately.
- Adding 2022 does not resolve 2021 measurement ambiguity, and its absent probing class cannot
  directly provide new probing training examples.
- More datasets should add relevant behavior and observable context, rather than only row count.

CSV-only data does not provide the timestamps needed to reconstruct missing connection histories.
No performance gain has been measured.
