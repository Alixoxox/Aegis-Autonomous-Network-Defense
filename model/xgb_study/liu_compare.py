"""Compare our CIC18 Wed labels with the corrected labels of Liu et al. (CNS 2022).

This reads labels and flow metadata only: no model score is opened and no label is edited. Our rows have
no IPs, so they are matched on start second, destination port, protocol and the flow counters recovered
from the fitted scaler. The corrected flows come from a fixed CICFlowMeter, so a row may have no exact
partner; every result carries its match tier, and unmatched rows stay in the tables. Tiers 2-4 match by
chance too often to support conclusions, so those rest on tier 1 and its shifted-clock controls.

Run from the repository root: python -m model.xgb_study.liu_compare
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq

from model.xgb_study.audit_unseen_labels import recall_ceiling

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "model/general/features"
HOLDOUT = FEATURES / "unseen_test.parquet"
OUTPUT = Path(__file__).parent / "output/liu_compare"
CORRECTED = Path(r"D:\datasets\liu2022\Wednesday-28-02-2018.csv")
KEYS = CORRECTED.with_name("Wednesday-28-02-2018.keys.parquet")
SOURCE = r"cic-2018\Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv"
EXPECTED_ROWS, EXPECTED_ATTACKS = 606982, 68857

VICTIM = "172.31.69.24"
ATTACKER = "13.58.225.34"
OUR_WINDOWS = (("01:42:00", "02:39:59"), ("10:50:00", "12:04:59"))
COUNTERS = ["fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"]
COLUMNS = {"Src IP": "src_ip", "Dst IP": "dst_ip", "Src Port": "src_port", "Dst Port": "dst_port",
           "Protocol": "protocol", "Flow Duration": "duration_us", "Total Fwd Packet": "fwd_packets",
           "Total Bwd packets": "bwd_packets", "Total Length of Fwd Packet": "fwd_bytes",
           "Total Length of Bwd Packet": "bwd_bytes", "Label": "label", "Attempted Category": "attempted"}
TEXT = {"Src IP", "Dst IP", "Label"}
TIERS = {1: ["utc_s", "dst_port", "protocol", *COUNTERS, "duration_us"],
         2: ["utc_s", "dst_port", "protocol", *COUNTERS],
         3: ["utc_s", "dst_port", "protocol", "fwd_packets", "bwd_packets"],
         4: ["utc_s", "dst_port", "protocol"]}
BENIGN, ATTEMPTED, ATTACK = 1, 2, 4


def load_ours():
    fitted = joblib.load(FEATURES / "preprocessor.joblib")
    manifest = json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))
    numeric = [n for n in manifest["model_features"] if n.startswith("numeric__")]
    position = {name: index for index, name in enumerate(numeric)}
    protocols = {"protocol__protocol_tcp": 6, "protocol__protocol_udp": 17, "protocol__protocol_icmp": 1,
                 "protocol__protocol_hopopt": 0}
    scaled = [f"numeric__{name}" for name in ["duration", *COUNTERS]]
    parts = []
    with pq.ParquetFile(HOLDOUT) as file:
        columns = ["timestamp", "dst_port", "label", "source_dataset", *scaled, *protocols]
        for batch in file.iter_batches(batch_size=131072, columns=columns, use_threads=False):
            frame = batch.to_pandas()
            frame = frame[frame.source_dataset.astype(str) == SOURCE]
            if len(frame):
                parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    if len(frame) != EXPECTED_ROWS or frame.label.sum() != EXPECTED_ATTACKS:
        raise ValueError(f"Unexpected Wed rows: {len(frame)}, attacks {frame.label.sum()}")
    ours = pd.DataFrame({"label": frame.label.astype(np.uint8)})
    written = pd.to_datetime(frame.timestamp, format="ISO8601").astype("datetime64[s]").astype("int64")
    ours["local_s"] = written.to_numpy()
    ours["dst_port"] = frame.dst_port.astype("float64").fillna(-1).astype("int64")
    ours["protocol"] = -1
    for column, code in protocols.items():
        ours.loc[frame[column].to_numpy() > 0, "protocol"] = code
    if (ours.protocol < 0).any():
        raise ValueError("A Wed row has no known protocol")
    for name in scaled:
        index = position[name]
        raw = frame[name].to_numpy(dtype=np.float64) * fitted.scale_[index] + fitted.mean_[index]
        short = name.removeprefix("numeric__")
        raw = raw * 1e6 if short == "duration" else raw
        if np.abs(raw - np.rint(raw)).max() > 1e-2:
            raise ValueError(f"{short} did not invert to whole numbers")
        ours["duration_us" if short == "duration" else short] = np.rint(raw).astype(np.int64)
    return ours


def load_corrected(csv=CORRECTED):
    keys = csv.with_name(csv.stem + ".keys.parquet")
    if not keys.exists():
        partial = keys.with_name(keys.name + ".part")
        types = {name: pa.string() if name in TEXT else pa.int64() for name in COLUMNS}
        options = pv.ConvertOptions(include_columns=["Timestamp", *COLUMNS], column_types={**types, "Timestamp": pa.string()})
        reader = pv.open_csv(csv, read_options=pv.ReadOptions(block_size=2**26), convert_options=options)
        writer, rows = None, 0
        for batch in reader:
            frame = batch.to_pandas()
            when = pd.to_datetime(frame.pop("Timestamp"), format="ISO8601")
            frame = frame.rename(columns=COLUMNS)
            frame["ts_us"] = when.astype("datetime64[us]").astype("int64").to_numpy()
            table = pa.Table.from_pandas(frame, preserve_index=False)
            writer = writer or pq.ParquetWriter(partial, table.schema, compression="zstd")
            writer.write_table(table)
            rows += len(frame)
            print(f"Parsed {rows:,} corrected rows", flush=True)
        writer.close()
        partial.replace(keys)
    corrected = pq.read_table(keys).to_pandas()
    for name in ("src_ip", "dst_ip", "label"):
        corrected[name] = corrected[name].astype("category")
    corrected["utc_s"] = corrected.ts_us // 1_000_000
    # Our pipeline stores protocol 0 flows with a null port.
    corrected.loc[corrected.protocol == 0, "dst_port"] = -1
    return corrected


def hashed(frame, columns):
    """A 64-bit key; across 10^7 rows a chance collision is negligible."""
    total = np.zeros(len(frame), dtype=np.uint64)
    for column in columns:
        values = pd.util.hash_array(frame[column].to_numpy(dtype=np.int64), categorize=False)
        total = (total * np.uint64(1000003)) ^ values
    return total


def to_utc(local_s, twelve_hour, offset):
    seconds = local_s.to_numpy().copy()
    if twelve_hour:
        seconds = seconds + ((seconds % 86400) // 3600 < 8) * 43200
    return seconds + offset * 3600


def clock_test(ours, corrected, output=OUTPUT):
    """Find the clock from the data: exact counter matches peak only at the true conversion."""
    known = np.unique(hashed(corrected, TIERS[2]))
    trial = ours.copy()
    rows = []
    for twelve_hour in (True, False):
        for offset in range(-14, 15):
            trial["utc_s"] = to_utc(ours.local_s, twelve_hour, offset)
            rows.append(dict(twelve_hour=twelve_hour, offset_hours=offset,
                             match_share=float(np.isin(hashed(trial, TIERS[2]), known, assume_unique=False).mean())))
    table = pd.DataFrame(rows).sort_values("match_share", ascending=False, ignore_index=True)
    table.to_csv(output / "clock_test.csv", index=False)
    return table


def match(ours, corrected, windows=OUR_WINDOWS):
    """Assign each row its strictest matching tier and the labels of every candidate at that tier."""
    bits = np.full(len(corrected), BENIGN, dtype=np.uint8)
    text = corrected.label.astype(str)
    bits[text.str.contains("Attempted", regex=False).to_numpy()] = ATTEMPTED
    bits[((text.str.upper() != "BENIGN") & ~text.str.contains("Attempted", regex=False)).to_numpy()] = ATTACK
    codes = corrected.label.cat.codes.to_numpy(dtype=np.int64)
    tier = np.zeros(len(ours), dtype=np.uint8)
    flags = np.zeros(len(ours), dtype=np.uint8)
    candidates = np.zeros(len(ours), dtype=np.int64)
    low = np.full(len(ours), -1, dtype=np.int64)
    high = np.full(len(ours), -1, dtype=np.int64)
    first = np.full(len(ours), -1, dtype=np.int64)
    for level, columns in TIERS.items():
        keys, index, inverse, counts = np.unique(hashed(corrected, columns), return_index=True, return_inverse=True, return_counts=True)
        key_flags = np.zeros(len(keys), dtype=np.uint8)
        np.bitwise_or.at(key_flags, inverse, bits)
        key_low = np.full(len(keys), np.iinfo(np.int64).max, dtype=np.int64)
        key_high = np.full(len(keys), -1, dtype=np.int64)
        np.minimum.at(key_low, inverse, codes)
        np.maximum.at(key_high, inverse, codes)
        ask = hashed(ours, columns)
        spot = np.minimum(np.searchsorted(keys, ask), len(keys) - 1)
        found = (keys[spot] == ask) & (tier == 0)
        tier[found] = level
        flags[found] = key_flags[spot[found]]
        candidates[found] = counts[spot[found]]
        low[found], high[found] = key_low[spot[found]], key_high[spot[found]]
        first[found] = index[spot[found]]
        print(f"Tier {level}: {found.sum():,} new rows; {(tier == 0).sum():,} unmatched", flush=True)
    result = ours.copy()
    result["tier"], result["flags"], result["candidates"], result["first"] = tier, flags, candidates, first
    binary = np.select([tier == 0, flags == ATTACK, (flags & ATTACK) == 0], ["unmatched", "attack", "benign"], "mixed")
    result["liu_binary"] = binary
    names = corrected.label.cat.categories
    result["liu_label"] = [names[a] if a == b and a >= 0 else ("unmatched" if a < 0 else "several") for a, b in zip(low, high)]
    seconds = result.local_s % 86400
    result["in_our_window"] = False
    for start, end in windows:
        begin, finish = (pd.Timedelta(t).total_seconds() for t in (start, end))
        result.loc[(seconds >= begin) & (seconds <= finish), "in_our_window"] = True
    return result


def host_table(result, corrected, output=OUTPUT, victim=VICTIM, attacker=ATTACKER):
    """Who our attack rows really are, using rows with a single candidate at the two strict tiers."""
    single = result[(result.tier.isin([1, 2])) & (result.candidates == 1)]
    flows = corrected.iloc[single["first"].to_numpy()][["src_ip", "dst_ip", "dst_port", "label"]].astype(
        {"src_ip": str, "dst_ip": str, "label": str}).reset_index(drop=True)
    flows["our_label"] = single.label.to_numpy()
    touches = (flows.src_ip == victim) | (flows.dst_ip == victim)
    flows["victim_as_src"] = flows.src_ip == victim
    flows["touches_victim"] = touches
    flows["touches_attacker"] = (flows.src_ip == attacker) | (flows.dst_ip == attacker)
    pairs = flows.groupby(["our_label", "src_ip", "dst_ip", "label"], observed=True).size().rename("rows").reset_index()
    top = pairs.sort_values(["our_label", "rows"], ascending=[False, False]).groupby("our_label").head(40)
    top.to_csv(output / "single_match_host_pairs.csv", index=False)
    summary = {}
    for value, name in ((1, "our_attack"), (0, "our_benign")):
        part = flows[flows.our_label == value]
        summary[name] = dict(single_match_rows=int(len(part)), victim_as_src=int(part.victim_as_src.sum()),
                             touches_victim=int(part.touches_victim.sum()), touches_attacker=int(part.touches_attacker.sum()),
                             distinct_src_ips=int(part.src_ip.nunique()), distinct_dst_ips=int(part.dst_ip.nunique()),
                             top_dst_ports={str(k): int(v) for k, v in part.dst_port.value_counts().head(8).items()})
    return summary


def coverage(ours, corrected, output=OUTPUT):
    """Where the corrected attack flows went: absent from our rows, or present under which of our labels."""
    keys = hashed(ours, TIERS[2])
    table = pd.DataFrame(dict(key=keys, attack=ours.label == 1, benign=ours.label == 0)).groupby("key").max()
    flagged = corrected[corrected.label.astype(str).str.upper() != "BENIGN"].copy()
    flagged["key"] = hashed(flagged, TIERS[2])
    joined = flagged.merge(table, how="left", left_on="key", right_index=True)
    joined["our_side"] = np.select([joined.attack.isna(), (joined.attack == True) & (joined.benign == True), joined.attack == True],
                                   ["not_in_our_rows", "ours_both_labels", "ours_attack"], "ours_benign")
    out = joined.groupby([joined.label.astype(str), "our_side"]).size().rename("flows").reset_index()
    out.to_csv(output / "corrected_attack_coverage.csv", index=False)
    return out


def agreement(frame):
    """Our label against Liu's binary label, with chance-corrected agreement."""
    both = frame[frame.liu_binary.isin(["attack", "benign"])]
    ours, liu = both.label == 1, both.liu_binary == "attack"
    tp, fp, fn, tn = (int((ours & liu).sum()), int((ours & ~liu).sum()), int((~ours & liu).sum()), int((~ours & ~liu).sum()))
    rows = tp + fp + fn + tn
    observed = (tp + tn) / rows
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / rows**2
    return dict(rows=rows, both_attack=tp, ours_attack_liu_benign=fp, ours_benign_liu_attack=fn, both_benign=tn,
                liu_attack_share_of_our_attack=tp / max(tp + fp, 1), liu_attack_share_of_our_benign=fn / max(fn + tn, 1),
                raw_agreement=observed, kappa=(observed - expected) / (1 - expected) if expected < 1 else None)


def strict_view(result):
    """Conclusions use tier 1 only: start second, port, protocol, four counters and duration in microseconds."""
    exact = result[result.tier == 1]
    per_key = pd.DataFrame(dict(key=hashed(exact, TIERS[1]), label=exact.label.to_numpy())).groupby("key").label.agg(["size", "min", "max"])
    both = per_key["min"] != per_key["max"]
    return dict(
        matched_rows=len(exact), match_share_of_our_attack=float((result[result.label == 1].tier == 1).mean()),
        match_share_of_our_benign=float((result[result.label == 0].tier == 1).mean()),
        rows_with_several_candidates=int((exact.candidates > 1).sum()),
        distinct_flow_keys=len(per_key), keys_with_several_of_our_rows=int((per_key["size"] > 1).sum()),
        keys_with_both_our_labels=int(both.sum()), rows_in_keys_with_both_our_labels=int(per_key.loc[both, "size"].sum()),
        all_rows=agreement(exact), inside_our_windows=agreement(exact[exact.in_our_window]),
        outside_our_windows=agreement(exact[~exact.in_our_window]))


def controls(ours, corrected, output=OUTPUT):
    """Estimate tier 1 false matches: shift our clock by a wrong amount and match again."""
    attack = (corrected.label.astype(str).str.upper() != "BENIGN") & ~corrected.label.astype(str).str.contains("Attempted", regex=False)
    keys, inverse = np.unique(hashed(corrected, TIERS[1]), return_inverse=True)
    key_attack = np.zeros(len(keys), dtype=bool)
    np.logical_or.at(key_attack, inverse, attack.to_numpy())
    rows, trial = [], ours.copy()
    for shift in (0, 1, -1, 2, -2, 5, -5, 60, -60, 3600, -3600):
        trial["utc_s"] = ours.utc_s + shift
        ask = hashed(trial, TIERS[1])
        spot = np.minimum(np.searchsorted(keys, ask), len(keys) - 1)
        found = keys[spot] == ask
        rows.append(dict(shift_seconds=shift, matched_rows=int(found.sum()), match_share=float(found.mean()),
                         share_of_our_attack=float(found[ours.label == 1].mean()), share_of_our_benign=float(found[ours.label == 0].mean()),
                         liu_attack_among_matched=int(key_attack[spot[found]].sum())))
    table = pd.DataFrame(rows)
    table.to_csv(output / "tier1_false_match_controls.csv", index=False)
    return table


def traffic_types(result, corrected, output=OUTPUT, by=()):
    """What the matched rows inside our windows really are, from single-candidate tier 1 rows."""
    single = result[(result.tier == 1) & (result.candidates == 1) & result.in_our_window]
    flows = corrected.iloc[single["first"].to_numpy()][["src_ip", "dst_ip", "dst_port", "label"]].astype(
        {"src_ip": str, "dst_ip": str, "label": str}).reset_index(drop=True)
    flows["type"] = np.select(
        [flows.label.str.contains("NMAP", regex=False), flows.label.str.startswith("Infiltration"),
         (flows.dst_ip == "172.31.0.2") & (flows.dst_port == 53),
         ~flows.src_ip.str.startswith("172.31.") & (flows.dst_port == 3389)],
        ["victim nmap portscan", "other infiltration", "dns to vpc resolver", "inbound rdp from internet"], "other background")
    flows["our_label"] = single.label.to_numpy()
    for column in by:
        flows[column] = single[column].to_numpy()
    keys = [*by, "our_label", "type"]
    table = flows.groupby(keys).size().rename("rows").reset_index().sort_values([*by, "our_label", "rows"], ascending=[True] * len(by) + [False, False])
    table.to_csv(output / "traffic_types_inside_windows.csv", index=False)
    return table


def load_vectors():
    manifest = json.loads((FEATURES / "preprocessor.json").read_text(encoding="utf-8"))
    features = manifest["model_features"]
    parts = []
    with pq.ParquetFile(HOLDOUT) as file:
        for batch in file.iter_batches(batch_size=131072, columns=["source_dataset", *features], use_threads=False):
            frame = batch.to_pandas()
            frame = frame[frame.source_dataset.astype(str) == SOURCE]
            if len(frame):
                parts.append(frame[features])
    return pd.concat(parts, ignore_index=True)


def ceilings(groups, labels):
    """Best recall any function of the group could reach at each FPR, and the FPR that catches every attack."""
    table = pd.DataFrame(dict(group=groups, label=labels)).groupby("group").label.agg(["size", "sum"])
    mixed = table[(table["sum"] > 0) & (table["sum"] < table["size"])]
    attacks = int(table["sum"].sum())
    benign = int((table["size"] - table["sum"]).sum())
    forced = int((table["size"] - table["sum"])[table["sum"] > 0].sum())
    return dict(attack_rows_sharing_with_benign=int(mixed["sum"].sum()), share=float(mixed["sum"].sum() / attacks),
                recall_at_fpr={str(fpr): recall_ceiling(table, fpr) for fpr in (0., .01, .05)},
                fpr_to_catch_every_attack=forced / benign)


def twins(result):
    """Rows of our file that repeat an earlier flow, and how the attack label relates to them."""
    frame = result.copy()
    frame["key"] = hashed(frame, ["local_s", "dst_port", "protocol", *COUNTERS, "duration_us"])
    repeat = frame.groupby("key").cumcount().to_numpy() >= 1
    window = 1000
    running = np.cumsum(np.concatenate([[0], repeat.astype(np.int64)]))
    start = int(np.argmax(running[window:] - running[:-window] >= .99 * window))
    frame["part"] = np.where(np.arange(len(frame)) < start, "A", "B")
    per_flow = frame.groupby("key").label.agg(["size", "sum"])
    joined = frame.join(per_flow, on="key")
    pairs = joined[(joined["size"] == 2) & (joined["sum"] == 1)].sort_values(["key", "label"])
    first, second = pairs.index.to_numpy()[::2], pairs.index.to_numpy()[1::2]

    vectors = load_vectors()
    values = vectors.to_numpy()
    close = np.isclose(values[first], values[second], rtol=0, atol=1e-7)
    exact = values[first] == values[second]
    difference = pd.Series((~close).mean(axis=0), index=vectors.columns)
    labels = frame.label.to_numpy()
    groupings = dict(exact_vector_old_audit=pd.util.hash_pandas_object(vectors, index=False).to_numpy(),
                     vector_rounded_1e7=pd.util.hash_pandas_object(vectors.round(7), index=False).to_numpy(),
                     same_flow=frame.key.to_numpy())

    parts = frame.groupby(["part", "in_our_window"]).label.agg(rows="size", attacks="sum").reset_index()
    parts["attack_share"] = parts.attacks / parts.rows
    parts.to_csv(OUTPUT / "file_parts.csv", index=False)
    exact_rows = frame[frame.tier == 1]
    by_part = exact_rows.groupby(["part", "in_our_window", "label", "liu_binary"]).size().rename("rows").reset_index()
    by_part.to_csv(OUTPUT / "tier1_by_file_part.csv", index=False)
    flows = exact_rows.groupby("key").agg(has_attack_copy=("label", "max"), copies=("label", "size"), liu=("liu_binary", "first"))
    flow_table = flows.groupby(["has_attack_copy", "liu"]).size().rename("flows").reset_index()
    flow_table.to_csv(OUTPUT / "tier1_by_flow.csv", index=False)
    report = dict(
        part_b_first_row=start, part_a_rows=start, part_b_rows=len(frame) - start,
        repeats_in_part_a=int(repeat[:start].sum()), repeats_in_part_b=int(repeat[start:].sum()),
        attacks_in_part_a=int(labels[:start].sum()), attacks_in_part_b=int(labels[start:].sum()),
        flow_groups={f"{int(size)} rows, {int(attacks)} attacks": int(count) for (size, attacks), count in
                     per_flow.groupby(["size", "sum"]).size().items()},
        attack_rows_with_benign_twin=int((joined[joined.label == 1]["size"] > joined[joined.label == 1]["sum"]).sum()),
        attack_benign_pairs=len(first), benign_copy_is_earlier=float((first < second).mean()),
        twin_order_preserved=float(np.mean(np.diff(second[np.argsort(first)]) > 0)),
        pairs_exactly_equal=int(exact.all(axis=1).sum()), pairs_equal_within_1e7=int(close.all(axis=1).sum()),
        features_differing_beyond_1e7={k: float(v) for k, v in difference[difference > 0].sort_values(ascending=False).items()},
        ceilings={name: ceilings(group, labels) for name, group in groupings.items()})
    print(parts.to_string(index=False), flush=True)
    print(by_part.to_string(index=False), flush=True)
    print(flow_table.to_string(index=False), flush=True)
    return report


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ours = load_ours()
    corrected = load_corrected()
    print(f"Ours {len(ours):,} rows; corrected {len(corrected):,} rows", flush=True)

    labels = corrected.groupby([corrected.label.astype(str), "attempted"]).size().rename("flows").reset_index()
    labels.to_csv(OUTPUT / "corrected_labels.csv", index=False)
    print(labels.to_string(index=False), flush=True)

    clock = clock_test(ours, corrected)
    print(clock.head(6).to_string(index=False), flush=True)
    best = clock.iloc[0]
    ours["utc_s"] = to_utc(ours.local_s, bool(best.twelve_hour), int(best.offset_hours))

    result = match(ours, corrected)
    table = (result.groupby(["tier", "label", "in_our_window", "liu_binary", "liu_label"]).size().rename("rows").reset_index()
             .sort_values(["label", "tier", "rows"], ascending=[False, True, False]))
    table.to_csv(OUTPUT / "crosstab.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 60)
    print(table.to_string(index=False), flush=True)

    hosts = host_table(result, corrected)
    cover = coverage(ours, corrected)
    print(cover.to_string(index=False), flush=True)
    false_matches = controls(ours, corrected)
    print(false_matches.to_string(index=False), flush=True)
    types = traffic_types(result, corrected)
    print(types.to_string(index=False), flush=True)
    flagged = corrected[corrected.label.astype(str).str.upper() != "BENIGN"]
    keys = {level: float(np.isin(hashed(corrected, TIERS[level]), hashed(ours, TIERS[level])).mean()) for level in (1, 2)}
    span = pd.to_datetime(corrected.ts_us, unit="us")
    report = dict(
        ours=dict(rows=len(ours), attacks=int(ours.label.sum())),
        corrected=dict(rows=len(corrected), first_utc=str(span.min()), last_utc=str(span.max()),
                       share_with_partner_in_ours={str(k): v for k, v in keys.items()}),
        clock=dict(twelve_hour=bool(best.twelve_hour), offset_hours=int(best.offset_hours), match_share=float(best.match_share),
                   runner_up_share=float(clock.iloc[1].match_share)),
        by_tier={str(k): int(v) for k, v in result.tier.value_counts().sort_index().items()},
        by_label_and_binary={f"{'attack' if k[0] else 'benign'}/{k[1]}": int(v) for k, v in result.groupby(["label", "liu_binary"]).size().items()},
        strict_tiers_label_and_binary={f"{'attack' if k[0] else 'benign'}/{k[1]}": int(v) for k, v in
                                       result[result.tier.isin([1, 2])].groupby(["label", "liu_binary"]).size().items()},
        hosts=hosts, tier1=strict_view(result), twins=twins(result),
        corrected_flagged_flows=dict(total=len(flagged), from_victim=int((flagged.src_ip.astype(str) == VICTIM).sum()),
                                     distinct_flagged_keys_tier1=int(np.unique(hashed(flagged, TIERS[1])).size)),
        model_scores_read=False, labels_edited=False)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
