from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path("/mnt/c/Materials/FYDP - Datasets/splits")
OUT = SRC.parent / "splits_labeled"
OUT.mkdir(exist_ok=True)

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

def family(cat):
    if cat is None or cat != cat or cat in ("None", "nan"):
        return "unmapped"
    if ";" in cat:
        return "mitre_multi"
    p, _, name = cat.partition(":")
    if p == "cic":
        return CIC.get(name, "unmapped")
    if p == "unsw":
        return UNSW.get(name, "unmapped")
    if p == "mitre":
        return "mitre_" + name
    return "unmapped"

counts = {}
for split in ["train", "validation", "test", "unseen_test", "unknown"]:
    pf = pq.ParquetFile(SRC / f"{split}.parquet")
    writer = None
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        lab = t.column("label").to_pandas().astype("float64")
        cat = t.column("attack_category").to_pandas().astype(object)
        fam = cat.map(family)
        fam = fam.where(lab != 1, fam)
        fam[lab == 0] = "benign"
        fam[lab.isna()] = "unknown"
        for k, v in fam.value_counts().items():
            counts[(k, split)] = counts.get((k, split), 0) + int(v)
        t = t.append_column("attack_family", pa.array(fam.astype(str).tolist(), type=pa.string()))
        if writer is None:
            writer = pq.ParquetWriter(OUT / f"{split}.parquet", t.schema, compression="zstd")
        writer.write_table(t)
    writer.close()
    print(split, "done", flush=True)

rep = pd.Series(counts).unstack(fill_value=0)
rep["total"] = rep.sum(axis=1)
rep.to_csv(OUT / "family_counts.csv")
print(rep.sort_values("total", ascending=False).to_string())
print("unmapped rows:", int(rep.loc["unmapped"].sum()) if "unmapped" in rep.index else 0)
