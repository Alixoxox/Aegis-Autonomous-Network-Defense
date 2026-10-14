# Scapy flow feature contract (proposed)

Proposed definitions for synthetic flows. Assumptions below can be adjusted
later using Person 1's feature definitions.

## Observed facts and evidence

The cleaned dataset inspected on 2026-10-14 contains 25,806,855 rows and 32
columns. Labels include 0, 1, and missing values; protocol values are strings.
SYN, ACK, FIN, and PSH fields contain values above 1; observed RST values are
0 or 1. This does not establish the directionality or counting rules of any
individual source. Timestamp strings include both timezone-marked and naive
forms. Do not interpret naive historical timestamps as UTC without evidence.

`utils/cleaning.py` converts CIC and UNSW-CIC duration/IAT values from
microseconds to seconds. Other source families do not receive this conversion.
Global means alone cannot validate units: the inspected maximum IAT
(979,781) exceeds the maximum duration (8,786.637695).

Run from the repository root:

```powershell
python data/preProcessing/utils/scappy_info.py
```

Default input is `CLEANING_OUTPUT_DIR/cleaned.parquet` from shared configuration.
The script prints label values, dtypes, timing statistics, flag ranges, and
sample rows. It does not generate reports.

## Proposed synthetic schema: all 32 fields

Use the exact order in `data/preProcessing/utils/schema.py`. All types below
are nullable Arrow logical types. Dictionary encoding is a storage detail:
protocol, category, technique, and provenance currently use dictionary strings
in the cleaned Parquet. Preserve compatibility when the exporter is implemented.

| Column | Type | Proposed synthetic meaning |
|---|---|---|
| timestamp | string | First observed packet time, UTC `YYYY-MM-DDTHH:MM:SS.ffffffZ` |
| src_ip | string | First observed packet's source IP |
| src_port | uint16 | First observed packet's source transport port |
| dst_ip | string | First observed packet's destination IP |
| dst_port | uint16 | First observed packet's destination transport port |
| protocol | dictionary string | Lowercase `tcp` or `udp` for the initial release |
| duration | float64 | Last minus first observed packet time, seconds |
| fwd_packets | uint32 | Observed packets in first-packet direction |
| bwd_packets | uint32 | Observed packets in reverse direction |
| fwd_bytes | uint32 | Sum of forward transport payload bytes |
| bwd_bytes | uint32 | Sum of backward transport payload bytes |
| flow_bytes_per_sec | float64 | Sum of directional payload bytes divided by duration |
| flow_packets_per_sec | float64 | Total observed packets divided by duration |
| fwd_packet_len_mean | float64 | Mean forward transport payload length |
| bwd_packet_len_mean | float64 | Mean backward transport payload length |
| packet_len_min | float64 | Minimum payload length across both directions |
| packet_len_max | float64 | Maximum payload length across both directions |
| packet_len_mean | float64 | Mean payload length across both directions |
| packet_len_std | float64 | Population standard deviation of payload lengths |
| flow_iat_mean | float64 | Mean gap between consecutive packets across both directions, seconds |
| flow_iat_std | float64 | Population standard deviation of those gaps, seconds |
| flow_iat_max | float64 | Maximum gap, seconds |
| flow_iat_min | float64 | Minimum gap, seconds |
| syn_flag | uint32 | TCP packets containing SYN, both directions |
| ack_flag | uint32 | TCP packets containing ACK, both directions |
| rst_flag | uint32 | TCP packets containing RST, both directions |
| fin_flag | uint32 | TCP packets containing FIN, both directions |
| psh_flag | uint32 | TCP packets containing PSH, both directions |
| label | uint8 | Scenario ground truth: benign 0, attack simulation 1, uncertain null |
| attack_category | dictionary string | `benign` or explicit `synthetic:<scenario>` category |
| attack_technique | dictionary string | Null until a scenario-to-technique mapping is justified |
| source_dataset | dictionary string | `scapy/<scenario>/<capture_id>` |

## Assumptions requiring review

- **Byte semantics:** transport payload excludes Ethernet, IP, and TCP/UDP
  headers. Count zero-length payloads. A zero packet minimum suggests this
  interpretation but does not prove it; historical source families may differ.
- **Packet accounting:** count captured retransmissions and every observed flag
  occurrence. A packet can increment multiple flags. Do not imitate the observed
  RST maximum by clipping synthetic counts to one.
- **Timing:** seconds throughout; consecutive gaps across both directions,
  population standard deviation (`ddof=0`). Historical aliases include
  directional IATs, so equivalent column names need not imply equivalent values.
- **Flow boundaries:** bidirectional TCP/UDP five-tuple, first observed packet
  defines forward direction, 30-second idle timeout, 120-second active timeout,
  no joining across captures. These are proposed values, not inferred facts.
  RST or completed bidirectional FIN teardown closes a TCP flow. Half-closed
  flows remain until completion or timeout. A new SYN starts a new connection
  unless it is an opening-SYN retransmission.
- **Ordering:** sort by capture timestamp, preserving capture order for ties.
- **Missingness:** unknown or unavailable measurements remain null. A known
  empty direction has count and bytes zero but mean null. UDP flag fields are
  null. A one-packet flow has duration zero, null IATs and null rates. A single
  defined gap has standard deviation zero; a single packet length likewise.
  Any zero-duration flow has null rates, including multiple simultaneous packets.
- **Capture limitations:** report truncation, unsupported protocols, fragments
  requiring reassembly, and dropped/excluded packets. Do not invent measurements
  to fill those gaps. Check integer overflow before casting to unsigned types.

## Handoff

Person 3 will export a separate synthetic dataset and capture/label provenance.
Person 1's transformations must be fitted on the training partition; Person 2
controls integration. Validation/test remain real and unaugmented.
