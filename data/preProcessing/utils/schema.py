import re

# CANONICAL SCHEMA (32-column legacy and 36-column corpus)
CANONICAL_COLUMNS = [
    "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "duration",
    "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
    "flow_bytes_per_sec", "flow_packets_per_sec",
    "fwd_packet_len_mean", "bwd_packet_len_mean", "packet_len_min", "packet_len_max", "packet_len_mean", "packet_len_std",
    "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
    "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag",
    "label", "attack_category", "attack_technique", "source_dataset"
]
CANONICAL_32_COLUMNS = list(CANONICAL_COLUMNS)
CANONICAL_EXTRA_COLUMNS = [
    "fwd_ip_bytes", "bwd_ip_bytes", "attack_family", "family_benign_reserved"
]
CANONICAL_36_COLUMNS = CANONICAL_32_COLUMNS + CANONICAL_EXTRA_COLUMNS

# COLUMN ALIASES
ALIASES = {
    # Network identity
    "src_ip": ["Src IP", "Source IP", "srcip", "src_ip_zeek"],
    "src_port": ["Src Port", "Source Port", "sport", "src_port_zeek"],
    "dst_ip": ["Dst IP", "Destination IP", "dest_ip", "dest_ip_zeek", "dstip"],
    "dst_port": ["Dst Port", "Destination Port", "dport", "dest_port_zeek", "dsport"],
    "protocol": ["Protocol", "proto", "conn-proto"],
    "timestamp": ["Timestamp", "Start time", "ts", "conn-ts", "datetime", "conn-datetime"],
    "duration": ["Flow Duration", "dur", "duration", "conn-duration"],
    
    # Packet counts & Bytes
    "fwd_packets": ["Tot Fwd Pkts", "Total Fwd Packet", "Total Fwd Packets", "spkts", "orig_pkts", "conn-orig_pkts"],
    "bwd_packets": ["Tot Bwd Pkts", "Total Bwd packets", "Total Backward Packets", "dpkts", "resp_pkts", "conn-resp_pkts"],
    "fwd_bytes": ["TotLen Fwd Pkts", "Total Length of Fwd Packet", "Total Length of Fwd Packets", "sbytes", "orig_bytes", "conn-orig_bytes"],
    "bwd_bytes": ["TotLen Bwd Pkts", "Total Length of Bwd Packet", "Total Length of Bwd Packets", "dbytes", "resp_bytes", "conn-resp_bytes"],
    
    # Flow rates & IAT
    "flow_bytes_per_sec": ["Flow Byts/s", "Flow Bytes/s", "Flow Bytes/s "],
    "flow_packets_per_sec": ["Flow Pkts/s", "Flow Packets/s", "Flow Packets/s "],
    "flow_iat_mean": ["Flow IAT Mean", "Fwd IAT Mean", "Bwd IAT Mean"],
    "flow_iat_std": ["Flow IAT Std", "Fwd IAT Std", "Bwd IAT Std"],
    "flow_iat_max": ["Flow IAT Max", "Fwd IAT Max", "Bwd IAT Max"],
    "flow_iat_min": ["Flow IAT Min", "Fwd IAT Min", "Bwd IAT Min"],
    
    # Packet lengths
    "fwd_packet_len_mean": ["Fwd Pkt Len Mean", "Fwd Packet Length Mean", "Avg Fwd Segment Size"],
    "bwd_packet_len_mean": ["Bwd Pkt Len Mean", "Bwd Packet Length Mean", "Avg Bwd Segment Size"],
    "packet_len_min": ["Pkt Len Min", "Packet Length Min", "Min Packet Length"],
    "packet_len_max": ["Pkt Len Max", "Packet Length Max", "Max Packet Length"],
    "packet_len_mean": ["Pkt Len Mean", "Packet Length Mean", "Average Packet Size"],
    "packet_len_std": ["Pkt Len Std", "Packet Length Std", "Packet Length Variance"],
    
    # TCP flags
    "syn_flag": ["SYN Flag Cnt", "SYN Flag Count", "SYN Flag Count "],
    "ack_flag": ["ACK Flag Cnt", "ACK Flag Count", "ACK Flag Count "],
    "rst_flag": ["RST Flag Cnt", "RST Flag Count", "RST Flag Count "],
    "fin_flag": ["FIN Flag Cnt", "FIN Flag Count", "FIN Flag Count "],
    "psh_flag": ["PSH Flag Cnt", "PSH Flag Count", "PSH Flag Count ", "Fwd PSH Flags", "Bwd PSH Flags"],
    
    # Labels & Context
    "label": ["Label", "label", "label_binary"],
    "attack_category": ["attack_cat", "Attack category", "label_tactic", "mitre_attack_tactics"],
    "attack_technique": ["label_technique"],
    "attack_family": ["attack_family", "threat_family", "family"],
    "fwd_ip_bytes": ["fwd_ip_bytes", "fwd_raw_ip_bytes", "orig_ip_bytes"],
    "bwd_ip_bytes": ["bwd_ip_bytes", "bwd_raw_ip_bytes", "resp_ip_bytes"],
    "family_benign_reserved": ["family_benign_reserved", "is_benign_reserved"],
}
UNSW_RAW_HEADERS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", 
    "dbytes", "sttl", "dttl", "sloss", "dloss", "service", "Sload", "Dload", 
    "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz", 
    "trans_depth", "res_bdy_len", "Sjit", "Djit", "Stime", "Ltime", "Sintpkt", 
    "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", 
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", 
    "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", 
    "ct_dst_src_ltm", "attack_cat", "label"
]
skip_names = {
    "nusw-nb15_features.csv",
    "nusw-nb15_gt.csv",
    "unsw-nb15_list_events.csv",
    "label.csv",
    "unsw_nb15_training-set.csv",
    "unsw_nb15_testing-set.csv",
    "UNSW_NB15_training-set.csv",
    "UNSW_NB15_testing-set.csv"
}
useful_columns = {
    "src_ip", "src_port", "dst_ip", "dst_port", "protocol", 
    "duration", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"
}

# Stage 2 selects these only for the explicitly named new dataset files.
# Keep ALIASES above unchanged for the established datasets and later stages.
NEW_DATASET_ALIASES = {
    "bot-iot": {
        "timestamp": ["stime"],
        "src_ip": ["saddr"],
        "dst_ip": ["daddr"],
        "flow_packets_per_sec": ["rate"],
        "label": ["attack"],
        "attack_category": ["category"],
        "attack_technique": ["subcategory"],
    },
    "ton-iot": {
        "src_ip": ["src_ip"],
        "src_port": ["src_port"],
        "dst_ip": ["dst_ip"],
        "dst_port": ["dst_port"],
        "fwd_packets": ["src_pkts"],
        "bwd_packets": ["dst_pkts"],
        "fwd_bytes": ["src_bytes"],
        "bwd_bytes": ["dst_bytes"],
        "attack_category": ["type"],
    },
    "dapt2020": {
        "label": ["Activity"],
        "attack_category": ["Stage"],
        "attack_technique": ["Activity"],
    },
    "hikari2021": {
        "src_ip": ["originh"],
        "src_port": ["originp"],
        "dst_ip": ["responh"],
        "dst_port": ["responp"],
        "duration": ["flow_duration"],
        "fwd_packets": ["fwd_pkts_tot"],
        "bwd_packets": ["bwd_pkts_tot"],
        "flow_packets_per_sec": ["flow_pkts_per_sec"],
        "flow_iat_mean": ["flow_iat.avg"],
        "flow_iat_std": ["flow_iat.std"],
        "flow_iat_max": ["flow_iat.max"],
        "flow_iat_min": ["flow_iat.min"],
        "syn_flag": ["flow_SYN_flag_count"],
        "ack_flag": ["flow_ACK_flag_count"],
        "rst_flag": ["flow_RST_flag_count"],
        "fin_flag": ["flow_FIN_flag_count"],
        "attack_category": ["traffic_category"],
        # Payload sizes and directional PSH counts are different measurements.
        "fwd_bytes": [], "bwd_bytes": [], "flow_bytes_per_sec": [],
        "fwd_packet_len_mean": [], "bwd_packet_len_mean": [],
        "packet_len_min": [], "packet_len_max": [],
        "packet_len_mean": [], "packet_len_std": [], "psh_flag": [],
    },
}

BOT_IOT_FEATURE_FILE = "UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv"

# Zero-based positions in the downloaded headerless LITNET 85-field export:
# ID, six start-time fields, six end-time fields, td, sa, da, sp, dp, pr, ...
# ipkt/ibyt describe this flow; opkt/obyt are not proven reverse-flow counts.
# The symbolic TCP flags report presence, not canonical packet flag counts.
# Reference: https://medium.com/@iduser/flow-based-attacks-characteristics-9cb101e07368
LITNET_COLUMN_POSITIONS = {
    "duration": 13, "src_ip": 14, "dst_ip": 15,
    "src_port": 16, "dst_port": 17, "protocol": 18,
    "fwd_packets": 27, "fwd_bytes": 28,
    "attack_category": 83, "label": 84,
}


def new_dataset_type(path):
    """Select extensions by dataset folder and file name, not generic columns."""
    folders = {part.lower() for part in path.parts[:-1]}
    name = path.name.lower()
    if any(folder.startswith("uwf-") for folder in folders) and name.endswith(".csv"):
        return "uwf"
    if "bot-iot" in folders and re.fullmatch(r"unsw_2018_iot_botnet_dataset_\d+\.csv", name):
        return "bot-iot"
    if "ton_iot" in folders and re.fullmatch(r"network_dataset_\d+\.csv", name):
        return "ton-iot"
    if "dapt2020" in folders and re.fullmatch(r"enp0s3-.*\.pcap_flow\.csv", name):
        return "dapt2020"
    if ({"hikari2021.csv", "hikari_normalized"} & folders) and name == "allflowmeter_hikari2021.csv":
        return "hikari2021"
    if ({"litnet-2020", "litnet_normalized"} & folders) and name.endswith("_flows.csv"):
        return "litnet-2020"
    if "cicddos2019" in folders and name.endswith(".csv"):
        return "cicddos2019"
    if {"cic-2017", "generatedlabelledflows", "trafficlabelling"} <= folders and name.endswith(".csv"):
        return "cic"
    if {"cic-2018", "cic_2018_normalized"} & folders and name.endswith(".csv"):
        return "cic"
    if (any("cic-version-update-2024" in folder for folder in folders)
            and name == "cicflowmeter_out.csv"):
        return "unsw_cic"
    return None
