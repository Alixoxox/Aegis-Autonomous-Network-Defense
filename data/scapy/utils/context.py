"""Capture-local, causal context derived from observable traffic only.

Rows are evaluated at their last packet time. Connection history contains only
TCP/UDP/ICMP flows that ended strictly earlier, within the trailing window;
flows ending together cannot observe one another. IPs are grouping keys only.
Byte counts measure transport payload, gaps use seconds, and standard deviation
is population standard deviation. These observations do not prove compromise.
Real captures can use this same extractor; absent real context must stay null
when combining datasets, rather than being replaced with synthetic zeroes.
"""

from collections import defaultdict, deque
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev
import json
import sqlite3
import tempfile

import numpy as np
import pandas as pd

from scapy.layers.inet import IP
from scapy.layers.l2 import ARP


CONTEXT_COLUMNS = (
    "ctx_recent_connections",
    "ctx_recent_dst_hosts",
    "ctx_recent_dst_ports",
    "ctx_recent_connection_gap_mean",
    "ctx_recent_connection_gap_std",
    "ctx_recent_outbound_bytes",
    "ctx_recent_unanswered_fraction",
    "ctx_recent_arp_conflicts",
    "ctx_recent_fragment_packets",
)


def extract_context(flows, packets, window_seconds=60.0):
    """Return aligned float/null context rows without reading annotation fields.

    ARP conflicts count observed sender-IP/MAC binding changes for the source
    host where both bindings were observed within the window. Legitimate host
    replacement/failover can also produce them. This feature is null until the
    capture has supplied an ARP sender binding. Fragment counts cover raw IPv4
    fragments sent by the source host, including fragments in the current flow.
    Packet events at the decision time are observable; future events are not.
    All state resets on each call, so pass one complete capture per call.
    """
    window_seconds = float(window_seconds)
    if not isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")

    flows = list(flows)
    rows = [None] * len(flows)
    ordered = sorted(enumerate(flows),
                     key=lambda item: float(item[1]["packets"][-1][0].time))
    packet_events = iter(sorted(packets, key=lambda packet: float(packet.time)))
    next_packet = next(packet_events, None)
    history = defaultdict(deque)
    arp_changes, fragments = defaultdict(deque), defaultdict(deque)
    bindings = {}
    arp_observed = False
    cursor = 0

    while cursor < len(ordered):
        decision = float(ordered[cursor][1]["packets"][-1][0].time)
        cutoff = decision - window_seconds
        batch_end = cursor + 1
        while (batch_end < len(ordered) and
               float(ordered[batch_end][1]["packets"][-1][0].time) == decision):
            batch_end += 1

        while next_packet is not None and float(next_packet.time) <= decision:
            timestamp = float(next_packet.time)
            if ARP in next_packet:
                arp = next_packet[ARP]
                # Ignore probes and non-IPv4 bindings; their sender is unknown.
                if int(arp.ptype) == 0x0800 and str(arp.psrc) != "0.0.0.0":
                    source, mac = str(arp.psrc), str(arp.hwsrc).lower()
                    if mac != "00:00:00:00:00:00":
                        arp_observed = True
                        previous = bindings.get(source)
                        if (previous and previous[0] != mac and
                                previous[1] >= timestamp - window_seconds):
                            arp_changes[source].append(timestamp)
                        bindings[source] = (mac, timestamp)
            if IP in next_packet:
                ip = next_packet[IP]
                if int(ip.frag) or bool(ip.flags.MF):
                    fragments[str(ip.src)].append(timestamp)
            next_packet = next(packet_events, None)

        for index, flow in ordered[cursor:batch_end]:
            source = flow["origin"][0]
            recent = history[source]
            while recent and recent[0][0] < cutoff:
                recent.popleft()
            for events in (arp_changes[source], fragments[source]):
                while events and events[0] < cutoff:
                    events.popleft()
            starts = sorted(item[1] for item in recent)
            gaps = [later - earlier for earlier, later in zip(starts, starts[1:])]
            byte_values = [item[4] for item in recent]
            values = (
                float(len(recent)),
                float(len({item[2] for item in recent})),
                float(len({item[3] for item in recent if item[3] is not None})),
                float(mean(gaps)) if gaps else None,
                float(pstdev(gaps)) if gaps else None,
                float(sum(byte_values)) if all(value is not None for value in byte_values) else None,
                float(sum(item[5] for item in recent) / len(recent)) if recent else None,
                float(len(arp_changes[source])) if arp_observed else None,
                float(len(fragments[source])),
            )
            rows[index] = dict(zip(CONTEXT_COLUMNS, values))

        # Publish an entire timestamp batch only after every row was evaluated.
        for _, flow in ordered[cursor:batch_end]:
            if flow["protocol"] not in {"tcp", "udp", "icmp"}:
                continue
            entries = flow["packets"]
            outbound = [length for _, forward, length, _ in entries if forward]
            payload_bytes = sum(outbound) if all(value is not None for value in outbound) else None
            history[flow["origin"][0]].append((
                decision, float(entries[0][0].time), flow["peer"][0],
                flow["peer"][1], payload_bytes,
                not any(not forward for _, forward, _, _ in entries),
            ))
        cursor = batch_end
    return rows


FLOW_CONTEXT_COLUMNS = CONTEXT_COLUMNS[:7]


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) and value >= 0 else None


class StreamingFlowContext:
    """Seven flow-only context values from strictly earlier completed flows.

    State holds the active group's trailing window, plus its current timestamp
    tie. All ties remain unpublished until the next later completion, including
    ties split across input batches. Memory is O(flows in the window + tie size),
    independent of total dataset size. IPs are history keys, never predictors.
    Use group_columns=('source_dataset', 'capture_id') when capture IDs exist.
    Reset between partitions, sources, captures, or independent streams.
    """
    def __init__(self, window_seconds=60., group_columns=('source_dataset',)):
        if not isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError('window_seconds must be finite and positive')
        self.window_seconds = float(window_seconds)
        self.group_columns = tuple(group_columns)
        if not self.group_columns:
            raise ValueError('At least one capture/source grouping column is required')
        self.reset()

    def reset(self):
        self._group = None
        self._last_end = None
        self._pending = []
        self._events = deque()
        self._history = defaultdict(deque)

    @property
    def retained_rows(self):
        return len(self._events) + len(self._pending)

    def _advance(self, end):
        if self._last_end is not None and end < self._last_end:
            raise ValueError('Rows must be sorted by completion time within each capture/source group')
        if self._last_end is not None and end > self._last_end:
            for source, record in self._pending:
                self._history[source].append(record)
                self._events.append((source, record))
            self._pending.clear()
        cutoff = end - self.window_seconds
        while self._events and self._events[0][1][0] < cutoff:
            source, _ = self._events.popleft()
            self._history[source].popleft()
            if not self._history[source]:
                del self._history[source]
        self._last_end = end

    def transform(self, frame):
        """Return only context columns, aligned with the original frame index.

        Null timestamp, duration, group, or source address produces all-null
        context and contributes no history. Unknown bytes/reply counts remain
        null in the corresponding aggregate rather than becoming zero.
        """
        required = set(self.group_columns) | {'duration', 'src_ip', 'dst_ip', 'dst_port',
                                              'fwd_bytes', 'bwd_packets', 'protocol'}
        if frame.columns.duplicated().any() or required - set(frame.columns):
            raise ValueError(f'Missing or duplicated canonical context inputs: {sorted(required - set(frame.columns))}')
        result = np.full((len(frame), len(FLOW_CONTEXT_COLUMNS)), np.nan)
        if 'timestamp' not in frame:
            self.reset()
            return pd.DataFrame(result, index=frame.index, columns=FLOW_CONTEXT_COLUMNS)
        for position, row in enumerate(frame.to_dict('records')):
            group = tuple(row[name] for name in self.group_columns)
            if any(pd.isna(value) for value in group):
                self.reset()
                continue
            if group != self._group:
                self.reset()
                self._group = group
            duration = _number(row['duration'])
            stamp = pd.to_datetime(row['timestamp'], utc=True, errors='coerce')
            if pd.isna(stamp) or duration is None:
                continue
            start = stamp.timestamp()
            end = start + duration
            if not isfinite(end):
                continue
            self._advance(end)
            source = row['src_ip']
            if pd.isna(source):
                continue
            recent = self._history.get(source, ())
            starts = sorted(record[1] for record in recent)
            gaps = [b - a for a, b in zip(starts, starts[1:])]
            destinations = [record[2] for record in recent]
            ports = [record[3] for record in recent]
            outbound = [record[4] for record in recent]
            unanswered = [record[5] for record in recent]
            result[position] = (
                len(recent), len(set(destinations)) if all(pd.notna(v) for v in destinations) else np.nan,
                len(set(ports)) if all(pd.notna(v) for v in ports) else np.nan,
                mean(gaps) if gaps else np.nan, pstdev(gaps) if gaps else np.nan,
                sum(outbound) if all(v is not None for v in outbound) else np.nan,
                mean(unanswered) if unanswered and all(v is not None for v in unanswered) else np.nan,
            )
            protocol = str(row['protocol']).strip().lower()
            if protocol in ('tcp', 'udp', 'icmp', '6', '17', '1'):
                backwards = _number(row['bwd_packets'])
                self._pending.append((source, (end, start, row['dst_ip'], row['dst_port'],
                                               _number(row['fwd_bytes']),
                                               None if backwards is None else float(backwards == 0))))
        return pd.DataFrame(result, index=frame.index, columns=FLOW_CONTEXT_COLUMNS)


def _known_capture(source, capture_id=None, scenario=None):
    """Only admit sources whose input provenance identifies one capture."""
    if not isinstance(source, str):
        return False
    normalized = source.replace('\\', '/').lower()
    if normalized.startswith('dapt2020'):
        return normalized.endswith('.pcap_flow.csv')
    if normalized == 'pdmfc/labeled_cicflow_genelen.csv':
        return True  # The published company CSV is derived from one PCAP.
    if normalized.startswith('scapy/'):
        parts = normalized.split('/')
        return (len(parts) == 3 and pd.notna(capture_id) and pd.notna(scenario)
                and parts[1] == str(scenario).lower() and parts[2] == str(capture_id).lower())
    return False


def build_context_index(input_path, index_path, *, batch_size=32768, window_seconds=60.):
    """Build an on-disk, capture/partition-local, completion-ordered sidecar.

    Only DAPT per-PCAP exports, the PDMFC single capture, and verified Scapy
    capture IDs are admitted. Other sources produce missing values. No label is
    read. The main Parquet stays in original row order and is never rewritten.
    """
    import pyarrow.parquet as pq
    from models.neural.pipeline.core.data import _fingerprint, _hash, _json
    input_path, index_path = Path(input_path).resolve(), Path(index_path).resolve()
    if input_path == index_path or index_path in input_path.parents or input_path in index_path.parents:
        raise ValueError('Context output overlaps the source file')
    if batch_size < 1 or not isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError('Context window and batch size must be positive')
    signature = dict(source=_fingerprint(input_path), code=_hash(Path(__file__)),
                     window_seconds=float(window_seconds), policy='verified_capture_flow_context_v1')
    manifest = index_path.with_suffix('.json')
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        state = json.loads(manifest.read_text(encoding='utf-8'))
        if state['signature'] != signature or not index_path.exists() or state['sha256'] != _hash(index_path):
            raise ValueError('Context input or index fingerprint changed')
        return index_path
    if index_path.exists():
        raise ValueError('Unrecognized context index; choose a new output directory')
    with tempfile.NamedTemporaryFile(prefix='.flow-context-', suffix='.sqlite', dir=index_path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    db = sqlite3.connect(str(temporary))
    source_rows = eligible_rows = 0
    try:
        db.execute('PRAGMA secure_delete=ON')
        db.execute('CREATE TABLE events (row_id INTEGER PRIMARY KEY, source TEXT, end REAL, stamp TEXT, duration REAL, src TEXT, dst TEXT, port REAL, bytes REAL, back REAL, protocol TEXT)')
        required = ['timestamp','source_dataset','src_ip','dst_ip','dst_port','duration','fwd_bytes','bwd_packets','protocol']
        with pq.ParquetFile(input_path) as source_file:
            names = set(source_file.schema_arrow.names)
            if set(required)-names: raise ValueError('Canonical file lacks context inputs')
            columns = required + [x for x in ('capture_id','scenario','is_synthetic','fwd_ip_bytes','bwd_ip_bytes','fwd_packets','bwd_bytes') if x in names]
            for batch in source_file.iter_batches(batch_size=batch_size, columns=columns):
                frame=batch.to_pandas()
                # Apply the same contradictory-byte policy as the real-trained model.
                if 'fwd_ip_bytes' in frame and 'fwd_packets' in frame:
                    payload=pd.to_numeric(frame['fwd_bytes'],errors='coerce')
                    packets=pd.to_numeric(frame['fwd_packets'],errors='coerce')
                    evidence=pd.to_numeric(frame['fwd_ip_bytes'],errors='coerce')
                    known=np.isfinite(evidence)&(evidence>=0)&(evidence%1==0)
                    frame['fwd_bytes']=payload.mask(known & np.isfinite(payload) & (payload>=0) & ((payload>evidence)|((packets==0)&(payload>0))))
                records=[]
                for position, row in enumerate(frame.to_dict('records')):
                    source=row['source_dataset']
                    if not _known_capture(source,row.get('capture_id'),row.get('scenario')): continue
                    if bool(row.get('is_synthetic',False)) and not str(source).lower().startswith('scapy/'): continue
                    duration=_number(row['duration'])
                    stamp=pd.to_datetime(row['timestamp'], utc=True, errors='coerce')
                    src=row['src_ip']
                    protocol=str(row['protocol']).strip().lower()
                    if duration is None or pd.isna(stamp) or pd.isna(src) or not str(src): continue
                    if protocol not in ('tcp','udp','icmp','6','17','1'): continue
                    end=stamp.timestamp()+duration
                    if not isfinite(end): continue
                    dst=None if pd.isna(row['dst_ip']) else str(row['dst_ip'])
                    records.append((source_rows+position,str(source).replace('\\','/').lower(),end,
                                    stamp.isoformat(),duration,str(src),dst,_number(row['dst_port']),
                                    _number(row['fwd_bytes']),_number(row['bwd_packets']),protocol))
                db.executemany('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?)',records)
                eligible_rows+=len(records); source_rows+=len(frame)
        db.execute('CREATE INDEX event_order ON events(source,end,row_id)')
        db.execute('CREATE TABLE context (row_id INTEGER PRIMARY KEY,c0 REAL,c1 REAL,c2 REAL,c3 REAL,c4 REAL,c5 REAL,c6 REAL)')
        stream = StreamingFlowContext(window_seconds=window_seconds)
        query = db.execute('SELECT row_id,source,stamp,duration,src,dst,port,bytes,back,protocol FROM events ORDER BY source,end,row_id')
        while True:
            batch=query.fetchmany(batch_size)
            if not batch: break
            frame=pd.DataFrame(batch,columns=['row_id','source_dataset','timestamp','duration','src_ip','dst_ip','dst_port','fwd_bytes','bwd_packets','protocol'])
            values=stream.transform(frame).to_numpy(dtype=float)
            records=[(int(row_id),*[None if not np.isfinite(v) else float(v) for v in value])
                     for row_id,value in zip(frame.row_id,values)]
            db.executemany('INSERT INTO context VALUES (?,?,?,?,?,?,?,?)',records)
        db.execute('DROP TABLE events')
        db.commit()
    finally:
        db.close()
    temporary.replace(index_path)
    _json(manifest,dict(signature=signature,sha256=_hash(index_path),source_rows=source_rows,
                        context_rows=eligible_rows,unavailable_rows=source_rows-eligible_rows,
                        features=list(FLOW_CONTEXT_COLUMNS), unavailable_packet_context=list(CONTEXT_COLUMNS[7:])))
    return index_path


class FlowContextReader:
    """Attach indexed context to bounded batches in the original Parquet order."""
    def __init__(self, index_path):
        from models.neural.pipeline.core.data import _hash
        path=Path(index_path)
        manifest=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if manifest['sha256'] != _hash(path): raise ValueError('Context index fingerprint changed')
        self.db=sqlite3.connect(f'file:{path.resolve().as_posix()}?mode=ro',uri=True)
        self.rows=manifest['source_rows']

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, offset, count, index=None):
        if offset < 0 or count < 0 or offset+count > self.rows:
            raise ValueError('Context batch lies outside its indexed partition')
        values=np.full((count,len(CONTEXT_COLUMNS)),np.nan)
        rows=self.db.execute('SELECT row_id,c0,c1,c2,c3,c4,c5,c6 FROM context WHERE row_id>=? AND row_id<?',
                             (offset,offset+count))
        for record in rows:
            values[record[0]-offset,:7]=[np.nan if x is None else x for x in record[1:]]
        return pd.DataFrame(values,index=index,columns=CONTEXT_COLUMNS)


def read_context_batch(index_path, offset, count):
    with FlowContextReader(index_path) as reader:
        return reader.read(offset,count)


def with_context(batches, index_path):
    """Yield copies augmented with flow context, retaining null availability."""
    with FlowContextReader(index_path) as reader:
        offset=0
        for frame in batches:
            context=reader.read(offset,len(frame),index=frame.index)
            offset+=len(frame)
            result=frame.copy()
            for name in CONTEXT_COLUMNS: result[name]=context[name]
            yield result
        if offset != reader.rows: raise ValueError('Context reader did not cover the complete partition')
