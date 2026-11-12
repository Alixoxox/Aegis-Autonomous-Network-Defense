# Raw source audit

Labels modified: 0.

## CIC2018 20-Feb LOIC

Raw rows: 7,948,748; canonical rows: 7,948,746.
Zero-payload attacks: raw 286,105; canonical 286,105; reported upstream 284,127; difference +1,978.
Raw/canonical label counts: attacks 576,191/576,191; benign 7,372,557/7,372,555.

Local raw and canonical agree; the reported 284,127 is an upstream release count. Zero payload alone remains unresolved.

## UWF

Source root: `C:\Materials\FYDP - Datasets\raw-base\UWF-ZeekData`.
Raw captures are audited independently; canonical consolidation drops exact duplicates and maps to 11,847 nonbinary/null targets. Nonbinary targets are the only quarantine candidates; annotation conflicts are raw evidence.

| File | Rows | Evidence |
| --- | ---: | --- |
| Benign.csv | 50,439 | 0 |
| Collection.csv | 2,635 | 0 |
| Credential_Access.csv | 2,635 | 2635 |
| Defense_Evasion.csv | 8,686 | 0 |
| Execution.csv | 3,515 | 0 |
| Persistence.csv | 19,034 | 3523 |
| Privilege_Escalation.csv | 14,262 | 14262 |
| part-00000-0af89d10-df53-44fd-b124-a8a496fd5023-c000.csv | 23,003 | 0 |
| part-00000-15e3dd03-ea76-429e-a52a-ce96a90517f9-c000.csv | 10,490 | 0 |
| part-00000-318611a1-7cdc-4dd0-9348-c6368917fd0c-c000.csv | 10,260 | 0 |
| part-00000-5b4f5c3f-e8a9-4020-8fa1-e8985f7c27f3-c000.csv | 1,000,386 | 0 |
| part-00000-95e0a460-e7c5-4b35-8367-c2e6fbbcf9e1-c000.csv | 1,000,595 | 0 |
| benign.csv | 47,906 | 0 |
| Credential_Access.csv | 43,494 | 0 |
| Defense_Evasion.csv | 326 | 0 |
| Exfiltration.csv | 23 | 0 |
| Initial_Access.csv | 561 | 318 |
| Persistence.csv | 326 | 326 |
| Privilege_Escalation.csv | 326 | 326 |
| Reconnaissance.csv | 2,909 | 0 |
| Benign.csv | 17,508 | 0 |
| Collection.csv | 1 | 0 |
| Command_and_Control.csv | 17 | 0 |
| Credential_Access.csv | 1 | 1 |
| Defense_Evasion.csv | 133 | 0 |
| Discovery.csv | 861 | 0 |
| Execution.csv | 30 | 0 |
| Initial_Access.csv | 19 | 0 |
| Lateral_Movement.csv | 11 | 0 |
| Persistence.csv | 10 | 1 |
| Privilege_Escalation.csv | 133 | 133 |
| Reconnaissance.csv | 2,492 | 0 |
| Resource_Development.csv | 13,644 | 0 |
| Benign.csv | 72,753 | 0 |
| Command_and_Control.csv | 3 | 0 |
| Defense_Evasion.csv | 414 | 0 |
| Discovery.csv | 66,724 | 0 |
| Execution.csv | 2 | 0 |
| Initial_Access.csv | 37 | 0 |
| Lateral_Movement.csv | 29 | 0 |
| Privilege_Escalation.csv | 414 | 414 |
| Reconnaissance.csv | 5,289 | 0 |
| Benign.csv | 28,964 | 0 |
| Defense_Evasion.csv | 173 | 0 |
| Discovery.csv | 56 | 0 |
| Initial_Access.csv | 1 | 0 |
| Lateral_Movement.csv | 20 | 0 |
| Privilege_Escalation.csv | 173 | 173 |
| Reconnaissance.csv | 28,744 | 0 |
| Benign.csv | 46,671 | 0 |
| Discovery.csv | 23,720 | 0 |
| Reconnaissance.csv | 22,860 | 0 |
## DAPT

Source root: `C:\Materials\FYDP - Datasets\attacker\dapt2020\dapt2020-main-csv\csv`.
Stage is the canonical category source; Activity is retained as raw evidence.

Canonical rows: 86,691; labels: {'0': 63712, '1': 22979}; categories: {'benign': 63712, 'dapt2020:lateral_movement': 2451, 'dapt2020:reconnaissance': 11909, 'dapt2020:establish_foothold': 8604, 'dapt2020:data_exfiltration': 15}.

| File | Rows | Evidence |
| --- | ---: | --- |
| enp0s3-monday-pvt.pcap_Flow.csv | 3,404 | {'Normal | Benign': 3404} |
| enp0s3-monday.pcap_Flow.csv | 8,728 | {'Normal | Benign': 8728} |
| enp0s3-public-thursday.pcap_Flow.csv | 9,685 | {'Normal | Benign': 9548, 'Network Scan | Lateral Movement': 117, 'Backdoor | Lateral Movement': 20} |
| enp0s3-public-tuesday.pcap_Flow.csv | 29,242 | {'BENIGN | BENIGN': 16842, 'Network Scan | Reconnaissance': 7614, 'Account Discovery | Reconnaissance': 124, 'Directory Bruteforce | Reconnaissance': 1503, 'Web Vulnerability Scan | Reconnaissance': 2574, 'Normal | Benign': 535, 'Account Bruteforce | Reconnaissance': 50} |
| enp0s3-public-wednesday.pcap_Flow.csv | 17,487 | {'Normal | Benign': 8855, 'SQL Injection | Establish Foothold': 55, 'Directory Bruteforce | Establish Foothold': 8465, 'Account Bruteforce | Establish Foothold': 47, 'Account Discovery | Establish Foothold': 12, 'Account Bruteforce | Reconnaissance': 44, 'CSRF | Establish Foothold': 7, 'Malware Download | Establish Foothold': 2} |
| enp0s3-pvt-thursday.pcap_Flow.csv | 4,114 | {'Normal | Benign': 1800, 'Account Discovery | Lateral Movement': 2272, 'SQL Injection | Lateral Movement': 29, 'Privilege Escalation | Lateral Movement': 13} |
| enp0s3-pvt-tuesday.pcap_Flow.csv | 2,615 | {'Normal | Benign': 2615} |
| enp0s3-pvt-wednesday.pcap_Flow.csv | 1,437 | {'Normal | Benign': 1433, 'Network Scan | Establish Foothold': 2, 'Directory Bruteforce | Establish Foothold': 2} |
| enp0s3-tcpdump-friday.pcap_Flow.csv | 7,361 | {'Normal | Benign': 7340, 'Network Scan | Data Exfiltration': 9, 'Command Injection | Establish Foothold': 12} |
| enp0s3-tcpdump-pvt-friday.pcap_Flow.csv | 2,618 | {'BENIGN | BENIGN': 2612, 'Data Exfiltration | Data Exfiltration': 6} |
## UNSW

Source root: `C:\Materials\FYDP - Datasets\raw-base\usnw-nb15-[CIC-Version-Update-2024]`.
Data.csv is the Label.csv-aligned subset; CICFlowMeter_out.csv is the retained lineage. Original-UNSW export is not used.

Canonical rows: 3,480,335; labels: {'1': 89583, '0': 3390752}; categories: {'unsw:exploits': 30951, 'unsw:reconnaissance': 16735, 'unsw:dos': 4467, 'unsw:generic': 4632, 'benign': 3390752, 'unsw:shellcode': 2102, 'unsw:fuzzers': 29613, 'unsw:worms': 246, 'unsw:backdoor': 452, 'unsw:analysis': 385}.

Label rows: 447,915; classes: {'4': 30951, '7': 16735, '3': 4467, '6': 4632, '0': 358332, '8': 2102, '5': 29613, '9': 246, '2': 452, '1': 385}.

## LITNET

Source root: `C:\Materials\FYDP - Datasets\attacker\LITNET-2020`.
Headerless 85-field exports; position 84 is the label. All rows are attacks; LITNET remains excluded by default.

Canonical rows: 5,254,529; labels: {'1': 5254529}; categories: {'litnet_2020:tcp_w32_w': 24291, 'litnet_2020:udp_0': 477, 'litnet_2020:http_f': 22959, 'litnet_2020:icmp_f': 11628, 'litnet_2020:tcp_land': 52417, 'litnet_2020:udp_reaper_w': 1176, 'litnet_2020:tcp_red_w': 1255702, 'litnet_2020:tcp_udp_win_p': 6232, 'litnet_2020:icmp_smf': 59479, 'litnet_2020:smtp_b': 747, 'litnet_2020:tcp_syn_f': 3725838, 'litnet_2020:udp_f': 93583}.

| File | Rows | Evidence |
| --- | ---: | --- |
| BLASTER_WORM_v2_ATTACKERS_FLOWS.csv | 24,291 | {'label:1': 24291} |
| FRAGMENTATION_v2_ATTACKERS_FLOWS.csv | 477 | {'label:1': 477} |
| HTTP_FLOOD_v2_ATTACKERS_FLOWS.csv | 22,959 | {'label:1': 22959} |
| ICMP_FLOOD_v2_ATTACKERS_FLOWS.csv | 11,628 | {'label:1': 11628} |
| LAND_ATTACK_v2_ATTACKERS_FLOWS.csv | 52,417 | {'label:1': 52417} |
| REAPER_WORM_v2_ATTACKERS_FLOWS.csv | 1,176 | {'label:1': 1176} |
| RED_WORM_v2_ATTACKERS_FLOWS.csv | 1,255,702 | {'label:1': 1255702} |
| SCANNING_SPREAD_v2_ATTACKERS_FLOWS.csv | 6,232 | {'label:1': 6232} |
| SMURF_v2_ATTACKERS_FLOWS.csv | 59,479 | {'label:1': 59479} |
| SPAM_v2_ATTACKERS_FLOWS.csv | 747 | {'label:1': 747} |
| SYN_FLOOD_ATTACKERS_FLOWS.csv | 3,725,838 | {'label:1': 3725838} |
| UDP_FLOOD_v2_ATTACKERS_FLOWS.csv | 93,583 | {'label:1': 93583} |
