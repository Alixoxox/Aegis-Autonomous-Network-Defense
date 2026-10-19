# Pre-processing Utilities & Schema

This directory contains the foundational configuration files and helper functions for the Aegis normalization pipeline. 

The primary component is `schema.py`, which defines the 32-column canonical format used to unify disparate network flow datasets (CIC-IDS, UNSW-NB15, UWF-Zeek) into a single, standardized state representation for Deep Reinforcement Learning.

## The Canonical Schema (32 Columns)

### Identifiers & Time
* **`timestamp`**: Standardized date and time the network flow began.
* **`src_ip`**: IPv4 or IPv6 address of the machine initiating the connection.
* **`src_port`**: Transport layer port used by the source machine.
* **`dst_ip`**: IP address of the receiving machine.
* **`dst_port`**: Transport layer port of the receiving machine.
* **`protocol`**: Transport protocol used (e.g., TCP, UDP, ICMP).
* **`duration`**: Total lifespan of the flow. Stage 4 standardizes this to seconds.

### Volume & Throughput Metrics
* **`fwd_packets`**: Total number of packets sent from source to destination.
* **`bwd_packets`**: Total number of packets sent from destination back to source.
* **`fwd_bytes`**: Total payload size (in bytes) sent in the forward direction.
* **`bwd_bytes`**: Total payload size (in bytes) sent in the backward direction.
* **`flow_bytes_per_sec`**: Overall throughput of the connection in bytes per second.
* **`flow_packets_per_sec`**: Overall packet rate of the connection in packets per second.

### Packet Length Statistics
* **`fwd_packet_len_mean`**: Average size of the packets sent in the forward direction.
* **`bwd_packet_len_mean`**: Average size of the packets sent in the backward direction.
* **`packet_len_min`**: Size of the smallest packet in the entire flow.
* **`packet_len_max`**: Size of the largest packet in the entire flow.
* **`packet_len_mean`**: Average size of all packets in the flow.
* **`packet_len_std`**: Standard deviation of packet sizes, distinct from variance.

### Inter-Arrival Time (IAT) Statistics
* **`flow_iat_mean`**: Average time gap between consecutive packets in the flow.
* **`flow_iat_std`**: Standard deviation of the time gaps, distinct from variance.
* **`flow_iat_max`**: Longest delay between any two consecutive packets.
* **`flow_iat_min`**: Shortest delay between any two consecutive packets.

### TCP Flags
* **`syn_flag`**: Count of packets with the Synchronize flag set (initiates connections).
* **`ack_flag`**: Count of packets with the Acknowledgment flag set.
* **`rst_flag`**: Count of packets with the Reset flag set (abruptly closes connections).
* **`fin_flag`**: Count of packets with the Finish flag set (gracefully closes connections).
* **`psh_flag`**: Count of packets with the Push flag set (bypasses buffering).

### Labels & Metadata
* **`label`**: Binary classification target indicating if the flow is normal or malicious.
* **`attack_category`**: Broad classification of the attack (e.g., "Reconnaissance", "Exploits").
* **`attack_technique`**: Specific MITRE ATT&CK identifier or granular vulnerability name.
* **`source_dataset`**: Source path or capture/release identity used to track data provenance.

Stage 4 retains all 32 columns with nullable types. Duration and flow IAT use seconds; cleaned binary labels are `0` (benign), `1` (attack), or missing (unknown). Category prefixes preserve CIC attack types, UNSW families, and MITRE tactics. Multiple tactics/techniques are separated by semicolons. Fields absent from a source remain missing until a later modeling policy is defined.
