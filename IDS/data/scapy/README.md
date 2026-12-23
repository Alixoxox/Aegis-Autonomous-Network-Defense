# Offline Scapy training supplement

This directory generates synthetic packet-pattern candidates and benign controls offline,
extracts their flows, and transforms them with the real-training preprocessor for model
experiments. Packets never leave the machine and are not saved as PCAPs.

## Adaptive combined experiment

The v2 combined experiment calls `utils.adaptive.prepare_training_supplement` on its new,
isolated real-training canonical Parquet; it does not reuse the historical `general_train`
artifact below. The adaptive manifest records training-family counts, source-specific
missingness, supported and unsupported targets, bounded payload-byte samples, and
completed capture chunks. Probing is prioritized; other eligible patterns target scarce
families. Synthetic-only recon or brute-force patterns require an observed related
training-family reference. Context-dependent C2 and infiltration proxies remain excluded.

Each attack/control pair shares an endpoint seed, network/load profile, and sampled
real-training availability pattern. Packets remain offline. Payload sizes are adjusted
only when matching real measurements exist. Connection-gap and round-trip distributions
remain simulation defaults; flow duration alone does not establish them. Parts and the
final merge are fingerprinted and resumable. Synthetic labels do not establish actual
compromise.

## Historical artifact

The current supplement has already been generated. Use `output/general_train/features.parquet`
for training experiments; no generation rerun is required to reuse it. It contains
630,040 rows with matched attack pattern and benign controls. These are synthetic
examples, not new real captures.

For an intentional new run, install dependencies from the repository root with
`python -m pip install -r requirements.txt`, configure the root `.env` as described in the
[data README](../README.md), and open `synthetic-offline-Gen.ipynb`. Run its cells in
order; the notebook is the entry point, while packet generation, flow extraction, context,
and TLS stay in the reusable `utils/` modules. Packets never leave the machine and are not
saved as PCAPs. The notebook defaults to four workers, each holding one capture; the
retained run's `settings.json` records eight workers. Only flow rows return to the writer.
Set `WORKERS = 1` for sequential execution. Existing outputs are refused; choose a new
`OUTPUT_DIR` before intentionally generating a different supplement.

## Current training plan

The notebook reads `data/preProcessing/outputs/general/features/train.parquet` and
`train_augmented.parquet` in batches. Both must already exist, together with their
matching `preprocessor.joblib` and JSON manifest. It chooses targets from training data
only. The initial setting is 50,000 real + augmented + Scapy attack rows per supported
scarce family; this is an experiment budget, not a required class balance.

| Real training gap | Scapy candidate | Budget after real + augmentation + Scapy |
| --- | --- | ---: |
| CIC web SQL/XSS patterns | `web_attempts` | 25,000 |
| CIC web credential attempts | `credential_attempts` | 25,000 |
| HIKARI HTTPS brute force | `https_auth` | 50,000 |
| HIKARI HTTPS XML-RPC attempts | `https_xmlrpc` | 50,000 |
| LITNET UDP fragmentation (`udp_0`) | `fragmented_udp` | 50,000 |
| LITNET Reaper capture pattern (`udp_reaper_w`) | `reaper_scan` | 50,000 |
| LITNET Windows service scan (`tcp_udp_win_p`) | `windows_service_scan` | 50,000 |
| LITNET SMTP connections (`smtp_b`) | `smtp_connections` | 50,000 |

Only families with fewer than 5,000 original training rows are selected. Each attack
scenario has the same number of benign controls. Capture counts round up to complete
conversations. The notebook displays the exact plan before generation. Other scanning and
flood families are not expanded by this plan.

Generated labels remain synthetic. `target_attack_family` records the intended gap as
metadata; it does not relabel a simulation as a verified real attack. Joint numeric and
protocol missingness patterns from matching real training categories are sampled for both
attack and benign captures. Actual packet protocols are measured before unavailable fields
are masked to null for transformation. Matching availability does not validate attack
identity.

LITNET targets use `measurement_profile="litnet"`: IP bytes, forward directional
measurements, and zero transport ports for UDP fragments. Existing targets retain payload
measurements. Local Reaper reference rows are TCP port 81 despite the historical
`udp_reaper_w` name; Windows references are TCP, mainly ports 445/139; SMTP uses TCP port
25. Fragmented packets use nonzero wire ports; the LITNET flow view exports zero ports to
match the source convention. Each pattern has benign controls.

## Outputs and experiments

The full supplement is written to `output/general_train/`.

- `synthetic.parquet`: 630,040 extracted flows before feature preprocessing.
- `features.parquet`: the same 630,040 rows transformed for training experiments.
- `scenario_manifest.json`: capture provenance, annotations, and measurements.
- `settings.json`: training counts, targets, artifact, and experiment file lists.

The notebook transforms Scapy using the existing real-training `preprocessor.joblib`. It
never refits preprocessing on Scapy or augmentation. Select only the manifest's ordered
`model_features` as predictors; labels, identifiers, source, scenario, and target-family
fields remain metadata.

Let R be the existing feature `train.parquet`, A its `train_augmented.parquet` additions,
and S this supplement's `features.parquet`.

| Experiment | Training files |
| --- | --- |
| Raw | R |
| Raw + Scapy | R + S |
| Raw + augmentation | R + A |
| Raw + Scapy + augmentation | R + A + S |

Both Scapy experiments use the exact same S. Every experiment uses the same real
`validation.parquet`, `test.parquet`, and `unseen_test.parquet`; files are read together by
the trainer, so this workflow does not duplicate the real dataset. The historical logistic
benchmark evaluated all four configurations. The current
[neural IDS](../../models/neural/README.md) has completed raw only; its three supplement
configurations remain deferred. Its loss weights temper source size and balance available
binary classes and attack families without removing real ToN-IoT rows. The existing Scapy
file is not used in that completed raw neural run.

Scapy traffic generation and the neural benign autoencoder serve different purposes:
Scapy produces labeled training candidates, while the independently trained autoencoder
flags unusual measured flows at inference. A novelty flag does not establish malicious
activity.

## Remaining coverage

The previous scenario names retain their seed indices; the four additional LITNET pairs
are appended and remain available through `generate_captures`. Mining, SMTP authorization,
beaconing/exfiltration intent, MITM, lateral movement, ransomware, and propagation proxies
remain diagnostic where network observations do not establish the claimed attack. Named
worms and actual compromise need verified captures; no external attack capture was
supplied.

The notebook displays and stores family/category training counts plus separate evaluation
coverage inventories, including zero-training families. Evaluation coverage is descriptive
and never tunes generation. Unsupported scarce families and zero-training families remain
explicit gaps. Reaper and Windows scenarios model observed scanning; SMTP models
connection patterns, without claiming worm execution, compromise, or verified spam.

Every selected output row must have a known binary label, `is_synthetic=True`, and
`training_eligible=True` before transformation. The frozen artifact must then produce
exactly 65 finite model features for every row. Existing partial outputs are refused
rather than overwritten; choose a new output directory for a rerun.
`training_eligible=True` marks a packet-pattern candidate, not demonstrated improvement.
Validate on the unchanged real evaluation data. The full training plan selects only
eligible scenarios and benign controls.

TLS uses Python `ssl.MemoryBIO`, without sockets. Both PEM files in `utils/fixtures/` are
required for the verified offline HTTPS handshake; they are public fixture credentials.
OpenSSL supplies ciphertext entropy, so wire bytes are not bit reproducible from the
scenario seed.

The default profile measures TCP/UDP payload or ICMP echo data. The LITNET profile
measures IP bytes with forward directional measurements and its UDP fragment zero-port
convention. Duration and IAT use seconds; standard deviations use population statistics.
ARP and default-profile IPv4 fragments are diagnostic event rows; fragments are not
reassembled. IPv6 and non-echo ICMP are not decoded.

`utils/context.py` supports capture-local context measurements. The optional
generalization workflow computes seven flow-only fields from earlier completed flows in
verified captures; the two packet-only fields remain unavailable. Its separate
context-enabled artifact must receive the same context contract during inference.
Unavailable observations remain null; the existing 65-feature artifact continues to work
without context.
