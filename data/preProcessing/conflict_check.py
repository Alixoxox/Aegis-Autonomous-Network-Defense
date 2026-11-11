import numpy as np, pandas as pd
from pathlib import Path

D = Path("/mnt/c/Materials/FYDP - Datasets/v2/pure_raw_extracted")
BENIGN = {"benign", "0", "normal"}

def run(fname, label, ids, extra, time_col=None, out=None):
    ha, hb, ys = [], [], []
    for ch in pd.read_csv(D / fname, chunksize=200000, dtype=str, low_memory=False):
        ch = ch[ch[label] != label]
        y = ~ch[label].str.strip().str.lower().isin(BENIGN)
        feat = ch.drop(columns=[c for c in ids + [label] if c in ch.columns])
        a = pd.util.hash_pandas_object(feat, index=False).to_numpy()
        if time_col:
            b = pd.util.hash_pandas_object(feat.drop(columns=[time_col]), index=False).to_numpy()
        else:
            b = pd.util.hash_pandas_object(pd.concat([feat, ch[extra]], axis=1), index=False).to_numpy()
        ha.append(a); hb.append(b); ys.append(y.to_numpy())
    y = np.concatenate(ys)
    res = {"file": fname[:28], "rows": len(y), "attack": int(y.sum())}
    for name, h in (("A", np.concatenate(ha)), ("B", np.concatenate(hb))):
        df = pd.DataFrame({"h": h, "y": y.astype(np.int8)})
        conf = df.groupby("h").y.transform("nunique") > 1
        res[name + "_conf_rows"] = int(conf.sum())
        res[name + "_attack_in_conf"] = int((conf & (df.y == 1)).sum())
        res[name + "_attack_%"] = round(100 * res[name + "_attack_in_conf"] / max(1, int(y.sum())), 1)
    print(res, flush=True)
    return res

rows = []
for f in ["Wednesday-14-02-2018", "Wednesday-21-02-2018", "Wednesday-28-02-2018", "Thursday-22-02-2018"]:
    rows.append(run(f + "_TrafficForML_CICFlowMeter.csv", "Label", [], [], time_col="Timestamp"))
rows.append(run("ALLFLOWMETER_HIKARI2021.csv", "Label",
                ["Unnamed: 0.1", "Unnamed: 0", "uid", "originh", "originp", "responh", "responp", "traffic_category"],
                ["originh", "originp", "responh", "responp"]))
print(pd.DataFrame(rows).to_string(index=False))
