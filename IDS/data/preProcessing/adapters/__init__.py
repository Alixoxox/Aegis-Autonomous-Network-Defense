"""Aegis Telemetry and Attack Dataset Ingestion Adapters.

This subpackage provides modular ingestion adapters for converting disparate commercial,
enterprise, and attack telemetry formats (NetFlow/IPFIX, Zeek conn logs, FortiGate firewall,
Splunk BOTS streams, and modern attack datasets) into the canonical 36-column Aegis schema.
"""

from data.preProcessing.adapters.ingest_enterprise_datasets import (
    EnterpriseDataIngester,
    CANONICAL_SCHEMA,
    enforce_minimum_attack_ratio,
    is_rfc1918,
    is_east_west_flow,
    map_zeek_conn_state_flags,
    map_protocol_value,
    unpack_tcp_flags_bitmask,
)
from data.preProcessing.adapters.ingest_company_telemetry import (
    parse_fortigate_traffic,
    parse_splunk_protocol_streams,
    parse_enterprise_malware_zeek,
    parse_splunk_smb_and_tcp_benign,
    parse_splunk_corporate_streams,
    build_and_export_company_datasets,
)
from data.preProcessing.adapters.ingest_attack_datasets import (
    ingest_aci_iot_2023,
    ingest_cloud_ddos_2024,
    ingest_usb_ids_1,
    ingest_insdn,
    ingest_all,
)
from data.preProcessing.adapters.ingest_splunk_bots import (
    ingest_splunk_botsv1,
)

__all__ = [
    # Enterprise Ingestion
    "EnterpriseDataIngester",
    "CANONICAL_SCHEMA",
    "enforce_minimum_attack_ratio",
    "is_rfc1918",
    "is_east_west_flow",
    "map_zeek_conn_state_flags",
    "map_protocol_value",
    "unpack_tcp_flags_bitmask",
    # Company Telemetry
    "parse_fortigate_traffic",
    "parse_splunk_protocol_streams",
    "parse_enterprise_malware_zeek",
    "parse_splunk_smb_and_tcp_benign",
    "parse_splunk_corporate_streams",
    "build_and_export_company_datasets",
    # Attack Datasets
    "ingest_aci_iot_2023",
    "ingest_cloud_ddos_2024",
    "ingest_usb_ids_1",
    "ingest_insdn",
    "ingest_all",
    # Splunk BOTS
    "ingest_splunk_botsv1",
]
