# Curation report

Signature: `aafa43de200b58c45ec95b267578e6d9691aa4b083577d27eb8582b1ebf63165`

Input: 50,191,053; retained: 50,110,541; quarantined: 80,512; masked: 152,755; unresolved: 286,105.

## HIKARI

2021 rows: 555,278; quarantined benign/attack: 34,324/34,341; retained attacks: 3,355.
2022 rows: 228,253; exact conflicts: 0.

## Sources

### cic_loic

Local raw and canonical agree; the reported 284,127 is an upstream release count. Zero payload alone remains unresolved.

### uwf

Raw captures are audited independently; canonical consolidation drops exact duplicates and maps to 11,847 nonbinary/null targets. Nonbinary targets are the only quarantine candidates; annotation conflicts are raw evidence.

### dapt

Stage is the canonical category source; Activity is retained as raw evidence.
Canonical rows: 86,691; labels: {'0': 63712, '1': 22979}; categories: {'benign': 63712, 'dapt2020:lateral_movement': 2451, 'dapt2020:reconnaissance': 11909, 'dapt2020:establish_foothold': 8604, 'dapt2020:data_exfiltration': 15}.

### unsw

Data.csv is the Label.csv-aligned subset; CICFlowMeter_out.csv is the retained lineage. Original-UNSW export is not used.
Canonical rows: 3,480,335; labels: {'1': 89583, '0': 3390752}; categories: {'unsw:exploits': 30951, 'unsw:reconnaissance': 16735, 'unsw:dos': 4467, 'unsw:generic': 4632, 'benign': 3390752, 'unsw:shellcode': 2102, 'unsw:fuzzers': 29613, 'unsw:worms': 246, 'unsw:backdoor': 452, 'unsw:analysis': 385}.

### litnet

Headerless 85-field exports; position 84 is the label. All rows are attacks; LITNET remains excluded by default.
Canonical rows: 5,254,529; labels: {'1': 5254529}; categories: {'litnet_2020:tcp_w32_w': 24291, 'litnet_2020:udp_0': 477, 'litnet_2020:http_f': 22959, 'litnet_2020:icmp_f': 11628, 'litnet_2020:tcp_land': 52417, 'litnet_2020:udp_reaper_w': 1176, 'litnet_2020:tcp_red_w': 1255702, 'litnet_2020:tcp_udp_win_p': 6232, 'litnet_2020:icmp_smf': 59479, 'litnet_2020:smtp_b': 747, 'litnet_2020:tcp_syn_f': 3725838, 'litnet_2020:udp_f': 93583}.

CIC2018 LOIC zero-payload raw/canonical: 286,105/286,105; reported 284,127; difference +1,978.

