"""Evidence-conservative, separate ingestion for Splunk BOTSv1 and Stratosphere.

No cross-dataset mixing, synthetic TCP flags, forced class balancing, or
benign labels inferred from the absence of an alert.
"""
import csv
import gzip
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.adapters.ingest_enterprise_datasets import CANONICAL_SCHEMA

RAW = Path("/mnt/c/Users/nayab/Downloads/02-Uncleaned-Raw/02-Uncleaned-Raw")
BOTS = RAW / "staging/splunk_botsv1"
STRATO = RAW / "staging/stratosphere_malware"
OUT = Path("data/preProcessing/outputs/cleaning/botsv1_stratosphere_final")
BATCH = 10000


def _dt(value):
    if not value or value == "-":
        return None
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        try:
            return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%f%z")
        except (ValueError, TypeError):
            try:
                return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z")
            except (ValueError, TypeError):
                return None


def _base():
    return {field.name: None for field in CANONICAL_SCHEMA}


def _number(value, integer=False):
    if value is None or value == "-":
        return None
    try:
        n = float(value)
        if not math.isfinite(n) or n < 0:
            return None
        return int(n) if integer else n
    except (ValueError, TypeError, OverflowError):
        return None


def _protocol(value):
    if value is None:
        return None
    value = str(value).strip().lower()
    return {"6": "tcp", "17": "udp", "1": "icmp", "icmpv6": "icmp"}.get(value, value)


def _category(signature):
    s = (signature or "").lower()
    if any(x in s for x in ("sql injection", "cross site scripting", "xss", "xxe",
                             "shellshock", "script tag", "onmouseover")):
        return "web_application_attack"
    if any(x in s for x in ("acunetix", "network scan", "portscan", "scan")):
        return "reconnaissance"
    if any(x in s for x in ("trojan", "malware", "ransomware", "c2")):
        return "malware_communication"
    if "tor known" in s:
        return "suspicious_anonymized_traffic"
    return None


def _load_alerts():
    """Load Suricata alerts only; flow_id is deliberately not used as a join key."""
    alerts = []
    path = BOTS / "botsv1.suricata.csv.gz"
    with gzip.open(path, "rt", newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            try:
                event = json.loads(row.get("_raw") or "{}")
            except (ValueError, TypeError):
                continue
            if event.get("event_type") != "alert":
                continue
            alert = event.get("alert") or {}
            ts = _dt(event.get("timestamp") or row.get("_time"))
            src, dst = event.get("src_ip"), event.get("dest_ip")
            proto = _protocol(event.get("proto"))
            if not ts or not src or not dst or not proto:
                continue
            alerts.append({
                "ts": ts, "src": src, "dst": dst, "proto": proto,
                "sp": _number(event.get("src_port"), True),
                "dp": _number(event.get("dest_port"), True),
                "signature": alert.get("signature") or "",
                "category": _category(alert.get("signature") or ""),
            })
    return alerts


def _index_alerts(alerts):
    """Index alerts by protocol and endpoint pair for fast candidate lookup."""
    index = {}
    for alert in alerts:
        key = (alert["proto"], alert["src"], alert["dst"])
        index.setdefault(key, []).append(alert)
    return index


def _match_alerts(rec, alert_index, source):
    """Match endpoint pair, ports when available, and event time."""
    ts = _dt(rec.get("timestamp"))
    end = _dt(rec.get("endtime")) or ts
    src, dst = rec.get("src_ip"), rec.get("dest_ip")
    proto = "tcp" if "stream_tcp" in source else _protocol(
        rec.get("protocol") or rec.get("protoid")
    )
    sp = _number(rec.get("src_port"), True)
    dp = _number(rec.get("dest_port"), True)
    if not ts or not src or not dst or not proto:
        return []

    candidates = (
        alert_index.get((proto, src, dst), [])
        + alert_index.get((proto, dst, src), [])
    )
    matches = []
    for alert in candidates:
        direct = alert["src"] == src and alert["dst"] == dst
        if alert["sp"] is not None and alert["dp"] is not None:
            expected = (alert["sp"], alert["dp"]) if direct else (
                alert["dp"], alert["sp"]
            )
            if sp is not None and dp is not None and (sp, dp) != expected:
                continue
        if alert["ts"] < ts - timedelta(seconds=5):
            continue
        if alert["ts"] > end + timedelta(seconds=5):
            continue
        matches.append(alert)
    return matches


def _bots_row(rec, alerts, source):
    r = _base()
    ts = _dt(rec.get("timestamp"))
    end = _dt(rec.get("endtime")) or ts
    duration = (end - ts).total_seconds() if ts and end else None
    if duration is not None and duration < 0:
        duration = None

    r.update({
        "timestamp": ts.isoformat() if ts else None,
        "src_ip": rec.get("src_ip"),
        "src_port": _number(rec.get("src_port"), True),
        "dst_ip": rec.get("dest_ip"),
        "dst_port": _number(rec.get("dest_port"), True),
        "protocol": ("tcp" if "stream_tcp" in source else _protocol(
            rec.get("protocol") or rec.get("protoid")
        )),
        "duration": duration,
        "source_dataset": "splunk_botsv1",
    })

    # Stream TCP/IP counters are preserved only when actually present.
    fin = _number(rec.get("packets_in"), True)
    bout = _number(rec.get("packets_out"), True)
    bytes_in = _number(rec.get("bytes_in"), True)
    bytes_out = _number(rec.get("bytes_out"), True)
    packets = _number(rec.get("packets"), True)
    total_bytes = _number(rec.get("bytes"), True)
    if fin is not None or bout is not None:
        r["fwd_packets"], r["bwd_packets"] = fin, bout
    elif packets is not None:
        r["fwd_packets"] = packets
    if bytes_in is not None or bytes_out is not None:
        r["fwd_bytes"], r["bwd_bytes"] = bytes_in, bytes_out
    elif total_bytes is not None:
        r["fwd_bytes"] = total_bytes

    if duration is not None and duration > 0:
        known_pkts = (r["fwd_packets"] or 0) + (r["bwd_packets"] or 0)
        known_bytes = (r["fwd_bytes"] or 0) + (r["bwd_bytes"] or 0)
        if r["fwd_packets"] is not None or r["bwd_packets"] is not None:
            r["flow_packets_per_sec"] = known_pkts / duration
        if r["fwd_bytes"] is not None or r["bwd_bytes"] is not None:
            r["flow_bytes_per_sec"] = known_bytes / duration

    matches = _match_alerts(rec, alerts, source)
    categories = sorted({a["category"] for a in matches if a["category"]})
    if categories:
        r["label"] = 1
        r["attack_category"] = categories[0] if len(categories) == 1 else "multiple_alert_categories"
        r["attack_technique"] = "; ".join(sorted({
            a["signature"] for a in matches if a["category"]
        }))[:1000]
        r["attack_family"] = "splunk_botsv1_suricata_alert"
    # Unmatched or generic alerts remain unknown, never automatically benign.
    return r


def _write_rows(path, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    writer = None
    count = 0
    try:
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) >= BATCH:
                table = pa.Table.from_pylist(batch, schema=CANONICAL_SCHEMA)
                if writer is None:
                    writer = pq.ParquetWriter(path, CANONICAL_SCHEMA, compression="snappy")
                writer.write_table(table)
                count += len(batch)
                batch.clear()
        if batch:
            table = pa.Table.from_pylist(batch, schema=CANONICAL_SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(path, CANONICAL_SCHEMA, compression="snappy")
            writer.write_table(table)
            count += len(batch)
    finally:
        if writer is not None:
            writer.close()
    return count


def ingest_botsv1():
    alerts = _index_alerts(_load_alerts())

    def rows():
        for filename in ("botsv1.stream_tcp.csv.gz", "botsv1.stream_ip.csv.gz"):
            path = BOTS / filename
            with gzip.open(path, "rt", newline="", encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    try:
                        rec = json.loads(row.get("_raw") or "{}")
                    except (ValueError, TypeError):
                        continue
                    if rec:
                        yield _bots_row(rec, alerts, filename)

    path = OUT / "splunk_botsv1.parquet"
    count = _write_rows(path, rows())
    print(f"BOTSv1: rows={count}, indexed_alert_groups={len(alerts)}, output={path}")


def _strato_rows(path):
    anchor = None
    fields = None
    capture = path.name.removesuffix(".conn.log").lower()
    family = capture.split("_")[0]
    with path.open("rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#open"):
                value = line.split("\t", 1)[-1].strip()
                try:
                    anchor = datetime.strptime(value, "%Y-%m-%d-%H-%M-%S").replace(
                        tzinfo=__import__("datetime").timezone.utc
                    )
                except ValueError:
                    anchor = None
                continue
            if line.startswith("#fields"):
                fields = line.rstrip("\n").split("\t")[1:]
                continue
            if not line or line.startswith("#") or not fields:
                continue
            values = line.rstrip("\n").split("\t")
            if len(values) != len(fields):
                continue
            rec = dict(zip(fields, values))
            r = _base()
            relative = _number(rec.get("ts"))
            ts = anchor + timedelta(seconds=relative) if anchor and relative is not None else None
            duration = _number(rec.get("duration"))
            r.update({
                "timestamp": ts.isoformat() if ts else None,
                "src_ip": None if rec.get("id.orig_h") == "-" else rec.get("id.orig_h"),
                "src_port": _number(rec.get("id.orig_p"), True),
                "dst_ip": None if rec.get("id.resp_h") == "-" else rec.get("id.resp_h"),
                "dst_port": _number(rec.get("id.resp_p"), True),
                "protocol": _protocol(rec.get("proto")),
                "duration": duration,
                "fwd_packets": _number(rec.get("orig_pkts"), True),
                "bwd_packets": _number(rec.get("resp_pkts"), True),
                "fwd_bytes": _number(rec.get("orig_bytes"), True),
                "bwd_bytes": _number(rec.get("resp_bytes"), True),
                "fwd_ip_bytes": _number(rec.get("orig_ip_bytes")),
                "bwd_ip_bytes": _number(rec.get("resp_ip_bytes")),
                "source_dataset": "stratosphere_malware",
                "attack_family": family,
            })

            # Capture-specific labels derived from the official MCFP labels.config.
            # Qakbot 410: Malicious, CC rules identify these destination IPs.
            if capture == "qakbot_410" and rec.get("id.resp_h") in {
                "142.11.244.223", "23.106.122.139"
            }:
                r.update({
                    "label": 1,
                    "attack_category": "command_and_control",
                    "attack_technique": "CC",
                    "attack_family": "qakbot_410",
                })

            # Cobalt Strike 345: From-Malware-1-To-DNS rule:
            # TLS from 192.168.1.121 to 95.46.8.65:443.
            # Zeek represents the TLS service as "ssl".
            elif (
                capture == "cobalt_strike_345"
                and rec.get("id.orig_h") == "192.168.1.121"
                and rec.get("id.resp_h") == "95.46.8.65"
                and rec.get("id.resp_p") == "443"
                and rec.get("proto", "").lower() == "tcp"
                and rec.get("service", "").lower() == "ssl"
            ):
                r.update({
                    "label": 1,
                    "attack_category": "command_and_control",
                    "attack_technique": "From-Malware-1-To-DNS",
                    "attack_family": "cobalt_strike_345",
                })

            # All other flows remain unknown; capture identity alone is not
            # evidence that an individual flow is malicious or benign.
            if duration is not None and duration > 0:
                if r["fwd_packets"] is not None and r["bwd_packets"] is not None:
                    r["flow_packets_per_sec"] = (
                        r["fwd_packets"] + r["bwd_packets"]
                    ) / duration
                if r["fwd_bytes"] is not None and r["bwd_bytes"] is not None:
                    r["flow_bytes_per_sec"] = (
                        r["fwd_bytes"] + r["bwd_bytes"]
                    ) / duration
            yield r


def ingest_stratosphere():
    files = sorted(STRATO.glob("*.conn.log"))
    if not files:
        raise FileNotFoundError(f"No Stratosphere conn.log files in {STRATO}")
    total = 0
    for source in files:
        # One separate output per capture prevents family/capture mixing.
        destination = OUT / f"stratosphere_{source.stem}.parquet"
        count = _write_rows(destination, _strato_rows(source))
        total += count
        print(f"Stratosphere {source.name}: rows={count}, output={destination}")
    print(f"Stratosphere total rows={total}; evidence-backed labels applied where capture rules exist; unmatched flows remain unknown.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("botsv1", "stratosphere", "both"))
    args = parser.parse_args()
    if args.dataset in ("botsv1", "both"):
        ingest_botsv1()
    if args.dataset in ("stratosphere", "both"):
        ingest_stratosphere()
