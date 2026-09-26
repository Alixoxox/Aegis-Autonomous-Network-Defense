# CANONICAL SCHEMA
CANONICAL_COLUMNS = [
    "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "duration",
    "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
    "flow_bytes_per_sec", "flow_packets_per_sec",
    "fwd_packet_len_mean", "bwd_packet_len_mean", "packet_len_min", "packet_len_max", "packet_len_mean", "packet_len_std",
    "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
    "syn_flag", "ack_flag", "rst_flag", "fin_flag", "psh_flag",
    "label", "attack_category", "attack_technique", "source_dataset"
]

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
    
    # Labels
    "label": ["Label", "label", "label_binary"],
    "attack_category": ["attack_cat", "Attack category", "label_tactic"],
    "attack_technique": ["label_technique"]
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