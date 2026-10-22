from pathlib import Path
import sys
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.preProcessing.utils.dataset_pool import OUTPUT, BATCH_SIZE

SRC = OUTPUT / "splits"
OUT = OUTPUT / "splits_labeled"
OUT.mkdir(parents=True, exist_ok=True)
if any(OUT.glob("*.parquet*")):
    raise ValueError(f"Label output already exists: {OUT}")

CIC = {
    "ddos": "ddos", "ddos_attack_hoic": "ddos", "ddos_attack_loic_udp": "ddos",
    "ddos_attacks_loic_http": "ddos",
    "dos_attacks_goldeneye": "dos", "dos_attacks_hulk": "dos",
    "dos_attacks_slowhttptest": "dos", "dos_attacks_slowloris": "dos",
    "dos_goldeneye": "dos", "dos_hulk": "dos", "dos_slowhttptest": "dos",
    "dos_slowloris": "dos",
    "ftp_bruteforce": "bruteforce", "ftp_patator": "bruteforce",
    "ssh_bruteforce": "bruteforce", "ssh_patator": "bruteforce",
    "brute_force_web": "web_attack", "brute_force_xss": "web_attack",
    "web_attack_brute_force": "web_attack", "web_attack_xss": "web_attack",
    "web_attack_sql_injection": "web_attack", "sql_injection": "web_attack",
    "bot": "bot", "infiltration": "infiltration", "portscan": "recon",
    "heartbleed": "exploit",
}
UNSW = {"exploits": "exploit", "fuzzers": "fuzzers", "generic": "generic", "dos": "dos",
        "reconnaissance": "recon", "analysis": "analysis", "backdoor": "backdoor",
        "shellcode": "shellcode", "worms": "worms"}
NEW = {
    "dapt2020": {"data_exfiltration", "establish_foothold", "lateral_movement", "reconnaissance"},
    "hikari2021": {"bruteforce", "bruteforce_xml", "probing", "xmrigcc_cryptominer"},
    "ton_iot": {"backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"},
    "litnet_2020": {"http_f", "icmp_f", "icmp_smf", "smtp_b", "tcp_land", "tcp_red_w",
                    "tcp_syn_f", "tcp_udp_win_p", "tcp_w32_w", "udp_0", "udp_f", "udp_reaper_w"},
}
MITRE = {"reconnaissance", "resource_development", "initial_access", "execution", "persistence",
         "privilege_escalation", "defense_evasion", "credential_access", "discovery",
         "lateral_movement", "collection", "command_and_control", "exfiltration", "impact"}

def family(cat):
    if not isinstance(cat, str):
        return "unmapped"
    p, _, name = cat.partition(":")
    if p == "cic":
        return CIC.get(name, "unmapped")
    if p == "unsw":
        return UNSW.get(name, "unmapped")
    if p == "mitre":
        tactics = [part.strip().removeprefix("mitre:") for part in name.split(";")]
        if all(tactic in MITRE for tactic in tactics):
            return "mitre_multi" if len(set(tactics)) > 1 else "mitre_" + tactics[0]
    if name in NEW.get(p, set()):
        return p + "_" + name
    return "unmapped"

counts = {}
for split in ["train", "validation", "test", "unseen_test", "unknown"]:
    pf = pq.ParquetFile(SRC / f"{split}.parquet")
    schema = pf.schema_arrow.append(pa.field("attack_family", pa.string()))
    with pq.ParquetWriter(OUT / f"{split}.parquet.tmp", schema, compression="zstd") as writer:
        for batch in pf.iter_batches(batch_size=BATCH_SIZE, use_threads=False):
            t = pa.Table.from_batches([batch])
            lab = t.column("label").to_pandas().astype("float64")
            if (~lab.isin([0, 1]) & lab.notna()).any():
                raise ValueError(f"Invalid binary labels in {split}")
            cat = t.column("attack_category").to_pandas().astype(object)
            fam = cat.map(family)
            fam[lab == 0] = "benign"
            fam[lab.isna()] = "unknown"
            if (fam == "unmapped").any():
                raise ValueError(f"Unmapped attack categories in {split}: {cat[fam == 'unmapped'].value_counts(dropna=False).to_dict()}")
            for k, v in fam.value_counts().items():
                counts[(k, split)] = counts.get((k, split), 0) + int(v)
            t = t.append_column("attack_family", pa.array(fam.astype(str).tolist(), type=pa.string()))
            writer.write_table(t)
    (OUT / f"{split}.parquet.tmp").replace(OUT / f"{split}.parquet")
    pf.close()
    print(split, "done", flush=True)

rep = pd.Series(counts).unstack(fill_value=0) if counts else pd.DataFrame()
rep = rep.reindex(columns=["train", "validation", "test", "unseen_test", "unknown"], fill_value=0)
rep["total"] = rep.sum(axis=1)
rep.to_csv(OUT / "family_counts.csv")
print(rep.sort_values("total", ascending=False).to_string())
print("unmapped rows:", int(rep.loc["unmapped", "total"]) if "unmapped" in rep.index else 0)
