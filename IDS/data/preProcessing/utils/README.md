# Preprocessing utilities and canonical schema

These helpers prepare heterogeneous flow exports for the Aegis IDS pipeline, supporting
CIC-IDS2017/2018, UNSW, UWF-Zeek, and the newer DAPT2020, HIKARI-2021, ToN-IoT, and
LITNET-2020 inputs. Canonical flow records are data inputs; this module does not implement
a DRL state, environment, or mitigator.

## Modules

| Module | Responsibility |
| --- | --- |
| `schema.py` | Ordered canonical columns, aliases and source recognition |
| `data_loader.py` | CSV loading, header matching and source boundaries for validation |
| `cleaning.py` | Source-aware cleaning, nullable values, unit conversion and streaming resume |
| `dataset_pool.py` | Five cleaned input files, bounded batches and shared split rules |

Project paths live in [config.py](../../../config.py). See the
[data workflow](../../README.md) for setup and execution order. The in-memory CSV loader
reads complete inputs; use the validation/cleaning streaming entry points for large
folders.

## Canonical schema: 32 columns

| Column | Meaning after cleaning |
| --- | --- |
| `timestamp` | Source flow-start time; source offsets are retained and missing timezones are not invented |
| `src_ip` | Initiating/source IP address |
| `src_port` | Source transport port |
| `dst_ip` | Receiving/destination IP address |
| `dst_port` | Destination transport port |
| `protocol` | Source-supported protocol, normalized where recognized |
| `duration` | Flow duration in seconds |
| `fwd_packets` | Source-to-destination packet count |
| `bwd_packets` | Destination-to-source packet count |
| `fwd_bytes` | Forward source byte counter; accounting depends on the source |
| `bwd_bytes` | Backward source byte counter; accounting depends on the source |
| `flow_bytes_per_sec` | Source-supported or derived byte rate, bytes/second |
| `flow_packets_per_sec` | Source-supported or derived packet rate, packets/second |
| `fwd_packet_len_mean` | Mean forward packet length, bytes |
| `bwd_packet_len_mean` | Mean backward packet length, bytes |
| `packet_len_min` | Minimum recorded packet length, bytes |
| `packet_len_max` | Maximum recorded packet length, bytes |
| `packet_len_mean` | Mean recorded packet length, bytes |
| `packet_len_std` | Packet-length standard deviation, bytes; distinct from variance |
| `flow_iat_mean` | Mean interarrival time, seconds |
| `flow_iat_std` | Interarrival-time standard deviation, seconds |
| `flow_iat_max` | Maximum interarrival time, seconds |
| `flow_iat_min` | Minimum interarrival time, seconds |
| `syn_flag` | Source-supported SYN flag count |
| `ack_flag` | Source-supported ACK flag count |
| `rst_flag` | Source-supported RST flag count |
| `fin_flag` | Source-supported FIN flag count |
| `psh_flag` | Source-supported PSH flag count |
| `label` | `0` benign, `1` attack, null unknown |
| `attack_category` | Source-taxonomy attack category or MITRE tactic annotation |
| `attack_technique` | Source technique/behavior annotation where available; not always a MITRE identifier |
| `source_dataset` | Source export/capture path used for provenance and evaluation |

Cleaning preserves every canonical column with nullable types. Absent or invalid
measurements remain missing; zero is retained only when supported by the source. Do not
replace missing values globally with zero. Statistical imputation and scaling are fitted
later on real training rows only.

Shared names do not guarantee identical measurement semantics. Some sources provide
payload counters, others IP-byte totals, and some only directional IAT statistics.
Preserve source identity when auditing those differences. A TCP flag count is not a
Boolean; unsupported flags remain null. Equal projected feature vectors do not prove two
raw records are duplicates.

Category namespaces include `cic:`, `unsw:`, `mitre:`, `dapt2020:`, `hikari2021:`,
`ton_iot:`, and `litnet_2020:`. Multiple verified tactics/techniques may use semicolon
separators. Later label merging adds `attack_family`; that field and synthetic provenance
are not part of the original 32-column schema.

## Modeling boundary

[Feature engineering](../feature_engineering/README.md) derives and transforms numeric
measurements, records missingness, and encodes protocol. Consumers select only the saved
manifest's ordered `model_features`. Labels, categories, techniques, families, source
identity, raw IPs, and timestamps remain metadata. The current model includes ports
numerically; raw port metadata is preserved separately.

The original UNSW-NB15 export is excluded from the current pool. Its retained CIC2024
re-extraction is training-only. The shared splitter keeps related UNSW sources in training
if supplied, but that guard does not reintroduce an excluded input or prove independence
for other sources.
