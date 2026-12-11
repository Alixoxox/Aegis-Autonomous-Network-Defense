# PROTECTA evaluation vocabulary

Terms used to distinguish the intrusion detector's generalization goals.

## Language

### Unseen attack family

An attack family excluded from model fitting and tuning, including preprocessing fitting
and synthetic or augmented examples of that family. Detection of a held-out family is
evidence about that experiment, not a guarantee for all zero-day attacks.

### Unseen-network evaluation

Evaluation on traffic from a network or capture group excluded from training, used to
assess transfer to unfamiliar traffic conditions. Attack families may overlap with
training unless separately held out.

### False-positive rate

The fraction of benign evaluated flows that the intrusion detector labels as attacks. With
repeated assessments, a benign flow is counted once if any assessment labels it malicious;
this is distinct from the fraction of alerts that are false alarms.

### Early intrusion detection

Assessment of traffic while connections are active, using only observations available at
the decision time. It does not imply every attack is recognizable from its first packet.

### Flow-based IDS MVP

The initial detector trained and evaluated on the existing CSV/Parquet flow records.
Packet processing and assessment during active connections belong to a later version.

### Suspicious or unknown traffic

Traffic for which the detector has insufficient evidence to establish whether it is benign
or malicious. This status calls for further monitoring and does not by itself justify
blocking.
