# CIC upstream label audit

Read-only audit of upstream CIC label provenance. The scan covers 23,747,441 rows using only six
columns, of which 18,652,776 are CIC rows.

## Scope

| Item | Value |
| --- | --- |
| Rows scanned | 23,747,441 |
| Columns read | 6 |
| CIC rows | 18,652,776 |
| Label policy | `original_unverified` |
| Labels modified | 0 |
| Documented infiltration-pattern candidates | 0 |

Rule: CIC18 Feb28/Mar1 source, attack-labelled infiltration category, and exact endpoint pair
8.6.0.1 / 8.6.0.4 in either direction. The upstream study identifies misprocessed ARP for this
pair; local packets were not verified.

## Source/export evidence

| Source file | Rows | Export type | Rows with both endpoint IPs | Infiltration rows lacking endpoints |
| --- | ---: | --- | ---: | ---: |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 225,743 | original_generated_labelled_flows | 225,743 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 286,466 | original_generated_labelled_flows | 286,466 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Friday-WorkingHours-Morning.pcap_ISCX.csv | 191,031 | original_generated_labelled_flows | 191,031 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Monday-WorkingHours.pcap_ISCX.csv | 529,884 | original_generated_labelled_flows | 529,884 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 288,460 | original_generated_labelled_flows | 288,460 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 170,365 | original_generated_labelled_flows | 170,365 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Tuesday-WorkingHours.pcap_ISCX.csv | 445,905 | original_generated_labelled_flows | 445,905 | 0 |
| cic-2017\GeneratedLabelledFlows\TrafficLabelling\Wednesday-workingHours.pcap_ISCX.csv | 692,686 | original_generated_labelled_flows | 692,686 | 0 |
| cic-2018\Friday-02-03-2018_TrafficForML_CICFlowMeter.csv | 1,043,116 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Friday-16-02-2018_TrafficForML_CICFlowMeter.csv | 900,988 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Friday-23-02-2018_TrafficForML_CICFlowMeter.csv | 1,045,961 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv | 7,948,746 | original_traffic_for_ml | 7,948,746 | 0 |
| cic-2018\Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv | 331,027 | original_traffic_for_ml | 0 | 93,040 |
| cic-2018\Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv | 1,046,154 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv | 1,045,297 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv | 822,947 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv | 1,031,018 | original_traffic_for_ml | 0 | 0 |
| cic-2018\Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv | 606,982 | original_traffic_for_ml | 0 | 68,857 |

## Limitations

- Possible overlapping export groups: 0; row duplication remains unverified.
- Full corrected CIC release was not downloaded; relabeling is not proven for all rows.
- Source filenames indicate original export lineage, not cryptographic release identity.
- The documented IP pair is a suspicion rule; packet verification is required to confirm local ARP
  artifacts.
- Zero pair matches cannot exonerate rows whose source export omits endpoint IPs.
- No row-level duplicate comparison was performed across exports.
- The new split keeps all CIC18 Feb28 and Mar1 rows diagnostic, outside boosted training.

## References

- [Upstream correction documentation](https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html)
- [CIC17 correction documentation](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html)
- `audit.json` contains all source/category counts and candidate examples.

CIC17 upstream label corrections are documented; this scan inventories original exports and does
not validate individual CIC17 labels.
