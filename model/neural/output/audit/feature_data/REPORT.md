# Read-only feature/data audit of the current exported detector

Audit of the exported detector's feature and data handling. The strongest concrete
explanation is a HIKARI measurement-identifiability limit; a second verified issue is
the extreme influence of a tiny number of ToN counter artifacts on global
standardization.

## Scope and method

No accidental HIKARI label alignment or time-unit conversion defect was found. No
source data, existing model, preprocessing code, or training output was changed; the
scripts and results below live only in this audit directory.

## 1. HIKARI has opposite labels on identical model observations

This observation is exhaustively verified. Across all 555,278 cleaned HIKARI rows,
34,246 distinct 65-feature vectors contain both labels. Those groups contain 34,341 of
37,696 attack rows (91.0999%) and 35,095 benign rows. All 69,436 rows in every
candidate group were individually compared to their group representative across all 65
float64 values: zero unequal comparisons. These collisions already exist before
float32 conversion or neural clipping. Neither conversion adds any mixed-label vector
groups. DAPT has zero mixed-label groups across all 86,691 rows, both before and after
float32/clipping.

This creates a real identifiability limit for any deterministic classifier of these
observations. An optimistic fractional oracle over the full cleaned HIKARI pool,
permitted to take every pure-attack vector for free and then purchase mixed groups in
attack/benign-count ratio order, can recall at most 22.6438349% of attacks at a HIKARI
benign FPR of 1%. It even permits a fractional final group. This is a full-pool bound,
not a held-out metric or a claim that the current 0% recall is optimal.

Evidence: `full_vector_collisions_and_flags.json`,
`float64_before_clipping.exact_all_mixed_group_check` and
`full_pool_fractional_oracle_at_1pct_benign_fpr`. The downstream representation is
defined by `pipeline.py:15-25`, `46-68`, `153-170`; numeric clipping/conversion is
`data.py:331-336`.

## 2. Restoring omitted payload fields cannot resolve the verified raw pairs

This is source ambiguity rather than proven publisher mislabeling. A full streaming raw
HIKARI measurement census uses a 128-bit digest and excludes only the two sequential
row-index columns, uid, Label and traffic_category. It keeps addresses, ports and
every payload, PSH, window, active/idle and other recorded measurement. It finds the
same 34,246 mixed-label groups, containing the same 34,341 attack rows and 34,324
benign rows. The global raw count remains digest-based; three representative pairs
were verified by exact comparison of every raw field.

Zero-based raw records 526 and 311641 differ only in the two indices, uid and the
target annotations. Both are 103.255.15.23:14666 -> 128.199.242.104:443, duration
9.180389 seconds, 14 forward/13 backward packets, with identical timing, flag,
payload, window and every other measured field. Their categories are Bruteforce-XML
and Benign. The same exact result holds for 3160/339215 and 468974/531582. Different
connection IDs with opposite labels can reflect missing behavioral/context
information; this audit does not establish which target is wrong and does not suggest
using IDs as predictors.

Evidence: `hikari_full_raw_conflicting_labels.json`, `selected_pair_exact_raw_equal`
and `selected_examples`; `mixed_vector_examples.json`.

## 3. 230 ToN training rows determine 97.1210713% of rate-feature variance

This numerical issue is exhaustively quantified. The saved preprocessor fits
35,166,326 real training rows. flow_bytes_per_sec has mean 6,654,431,316.3354 and
standard deviation 1,946,535,146,038.393. Parquet footer pruning selected every
training row group whose maximum standardized rate exceeds 100. Reading only this
column and metadata from 41 groups/2,686,976 rows found exactly 230 rows above 100
standard deviations; all belong to ToN Network_dataset_12 through _17 and have attack
labels. Their sum of squared standardized deviations is 34,153,912.5521, or
97.1210713% of the full-training total. A single row at z=1093.377 accounts for
approximately 3.40% of that total.

The maximum row is a raw-source counter artifact, not an inverse-scaling error:
Network_dataset_13.csv, timestamp 1556219283, 192.168.1.30:42280 ->
192.168.1.184:443, duration 0.000001 seconds, src_pkts=1, dst_pkts=1,
src_bytes=2,128,303,571, dst_bytes=0, but src_ip_bytes=60 and dst_ip_bytes=52.
Cleaning propagates src_bytes to fwd_bytes and derives 2.128303571e15 bytes/second.
Another benign raw example has dst_pkts=3, dst_bytes=3,642,510,719, but dst_ip_bytes=1002.
A third has src_pkts=5, src_bytes=4,223,093,775 and src_ip_bytes=528.

Exact path: `schema.py:99-107` selects src_bytes/dst_bytes for ToN; `cleaning.py:191-201`
accepts finite nonnegative numeric values, and `:317-324` derives rates;
`pipeline.py:110-145` fits global observed moments, and `:153-162` applies that scale
before `data.py:331-336` clips/casts. Neural clipping cannot undo the already
compressed ordinary rate values. In the complete DAPT test attack subset, 1,650
distinct float64 standardized rate values become 738 float32 values. However, no
opposite-label full-vector collisions are introduced in DAPT. Harm to recall from this
scaling is a testable hypothesis, not a measured ablation result.

Evidence: `training_rate_tail.json`, `extreme_raw_counter_evidence.json`,
`extreme_training_rows.json`, `preprocessor_moments.csv` and
`test_full_target_feature_ranges.csv`. In `extreme_training_rows.json`, absent numeric
fields invert to imputation means; only the separately retrieved raw-counter evidence
should be called raw observations.

## 4. HIKARI missing measurements and collector differences are real, not proven causes

All 555,278 HIKARI rows lack protocol and 10 canonical numeric measurements by
explicit schema policy: forward/backward bytes, byte rate, forward/backward mean packet
length, four overall packet-length summaries, and PSH. Three derived byte features
consequently disappear too: 13/30 numerical inputs always impute to zero in
standardized space. The corresponding missing indicators preserve absence.
`schema.py:130-134` explicitly suppresses those aliases; raw HIKARI has no protocol
column. This is intentional feature policy, not an accidental train/inference
mismatch, and the verified raw pairs show omitted payload fields cannot resolve those
pairs.

All DAPT TCP flag fields stay in {0,1}; HIKARI has genuine multi-count values, with
199,495 ACK counts greater than one. Among flows exceeding 20 packets, HIKARI has
153,235 ACK counts greater than one and none equal to one; DAPT has zero greater than
one and 2,496 equal to one. This is a measured collector-distribution difference; the
audit has not established the precise flag-counter semantics from upstream collector
implementations or its isolated effect on recall.

Evidence: `clean_missing.csv`, `full_vector_collisions_and_flags.json`,
`canonical_sample_distributions.csv` and `example_vectors.json`. Distribution samples
are uniform priority reservoirs capped at 6,000 rows per dataset/class; full-scope
counts and null totals are separately marked.

## 5. Ruled-out checks

A full HIKARI raw-to-clean thin-column comparison checked all 555,278 records: zero
mismatches in binary labels, duration, forward/backward packet totals, and all four
IAT fields after intended microseconds-to-seconds conversion. Publisher
Background=170,151 and Benign=347,431 are both explicitly Label=0; their 517,582-row
sum exactly matches the cleaned benign count. The four attack categories total 37,696
Label=1 rows. Therefore collapsing Background into benign does not contradict the
supplied numeric labels.

All 86,691 DAPT rows satisfy rate*duration=total_packets at rtol=1e-4 and
mean_IAT*(total_packets-1)=duration at rtol=1e-3. This rules out a broad DAPT
second/microsecond or rate-unit mismatch on these measured relationships. HIKARI
source rates/IATs show some small internal discrepancies, but the raw-clean values
align exactly.

Numeric clipping affects only 348/5,542 HIKARI test attacks (6.28%) and 24/3,372 DAPT
test attacks (0.71%), so it cannot by itself explain all of either source's false
negatives. All 81,626 HIKARI test rows score below the exported 3.600285 threshold;
attack-score maximum is 0.921708. Threshold tradeoffs are handled by the separate
evaluation audit.

Evidence: `hikari_full_raw_clean_alignment.json`, `canonical_consistency.csv`,
`clean_label_counts.csv`, `hikari_dapt_feature_partition_counts.csv` and
`partition_score_distributions.csv`.

## Conclusion

No accidental mapping, row alignment, unit conversion, train/inference feature order,
or label-collapse confirmed defect was established in this feature audit. The HIKARI
observation ambiguity is a proven limit; the exact performance effect of global
outlier compression and collector differences remains a hypothesis until a controlled
training-only comparison is run.

## Reproduce

From the repository root with the available Anaconda Python:

```powershell
C:\Users\Sufyan_Ali\anaconda3\python.exe model/neural/output/audit/feature_data/probe.py
C:\Users\Sufyan_Ali\anaconda3\python.exe model/neural/output/audit/feature_data/deeper_probe.py
C:\Users\Sufyan_Ali\anaconda3\python.exe model/neural/output/audit/feature_data/raw_conflicts.py
```

These perform no fitting or retraining. Full scans are limited to the 555,278-row
HIKARI and 86,691-row DAPT datasets, thin columns in selected ToN raw files until
exact outlier matches, and footer-pruned subsets of existing feature partitions. No
full 35-million-row training DataFrame is materialized.
