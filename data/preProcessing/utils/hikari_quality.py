"""Bounded, raw-field HIKARI conflict audit with ordinal Parquet decisions.

The audit never infers which label is correct. It quarantines both sides of
exactly equal recorded measurements within an export. Cross-export matches
remain diagnostic unless the measurement schemas and units are verified equal.

Decisions bind to canonical row ordinals only after every canonical-mapped raw
field agrees. If two different raw tuples project to the same canonical tuple,
the conflict is unresolved instead of quarantining a possibly shifted ordinal.
"""
import csv
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.utils.schema import NEW_DATASET_ALIASES


EXCLUDED = frozenset({'', 'Unnamed: 0', 'uid', 'Label', 'traffic_category', 'attack_category'})
POLICY = 'raw_hikari_v2'
DECISION_SCHEMA = pa.schema([('row_index', pa.uint64()), ('action', pa.string()),
                             ('reason', pa.string())])
ALIGNMENT_ALIASES = NEW_DATASET_ALIASES['hikari2021']
NUMERIC_FIELDS = frozenset({'duration', 'fwd_packets', 'bwd_packets', 'flow_packets_per_sec',
                            'flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min',
                            'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag'})


def _sha256(path):
    with Path(path).open('rb') as stream:
        return sha256_stream(stream)


def _raw_key(row, indices):
    # Hash only narrows candidate groups. The second pass checks exact tuples.
    fields = tuple(row[index] for index in indices)
    return hashlib.blake2b(repr(fields).encode('utf-8'), digest_size=16).digest()


def _row_stream(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if len(header) != len(set(header)) or 'Label' not in header:
            raise ValueError('HIKARI CSV has duplicate fields or no Label')
        category = 'traffic_category' if 'traffic_category' in header else 'attack_category'
        if category not in header:
            raise ValueError('HIKARI category is missing')
        indices = tuple(i for i, name in enumerate(header) if name not in EXCLUDED)
        for ordinal, row in enumerate(reader):
            if len(row) != len(header):
                raise ValueError(f'HIKARI CSV row {ordinal} has the wrong width')
            yield ordinal, header, indices, row, category


def discover(raw_path):
    """Return exact raw conflicts and row ordinals using two bounded CSV passes."""
    counts = Counter()
    for _, header, indices, row, _ in _row_stream(raw_path):
        label = row[header.index('Label')]
        if label not in ('0', '1'):
            raise ValueError('HIKARI label is nonbinary')
        counts[_raw_key(row, indices), label] += 1
    mixed = {key for key, label in counts if counts[key, '0'] and counts[key, '1']}
    exact = {}
    for ordinal, header, indices, row, _ in _row_stream(raw_path):
        key = _raw_key(row, indices)
        if key not in mixed:
            continue
        fields = tuple(row[index] for index in indices)
        labels = exact.setdefault(key, {}).setdefault(fields, [[], []])
        labels[int(row[header.index('Label')])].append(ordinal)
    selected = []
    attacks = benign = groups = 0
    for variants in exact.values():
        for zero, one in variants.values():
            if zero and one:
                selected.extend(zero)
                selected.extend(one)
                benign += len(zero)
                attacks += len(one)
                groups += 1
    selected.sort()
    return dict(row_indices=selected, groups=groups, benign=benign, attacks=attacks,
                raw_rows=sum(counts.values()), digest_candidates=len(mixed))


def _header_map(header):
    lookup = {name.strip().casefold(): name for name in header}
    mapping = {}
    for canonical, names in ALIGNMENT_ALIASES.items():
        for name in names:
            if name.casefold() in lookup:
                mapping[canonical] = lookup[name.casefold()]
                break
    if 'Label' in header:
        mapping['label'] = 'Label'
    for name in ('traffic_category', 'attack_category'):
        if name in header:
            mapping['attack_category'] = name
            break
    return mapping


def _dataset_name(raw_path):
    return 'hikari2022' if '2022' in Path(raw_path).name else 'hikari2021'


def _category(value, dataset):
    text = '' if value is None else str(value).strip()
    if not text or text.casefold() in {'benign', 'none', 'background'}:
        return 'benign'
    return dataset + ':' + text.lower().replace('-', '_').replace(' ', '_')


def _convert(canonical, value, dataset):
    if value is None:
        return None
    text = str(value).strip()
    if text == '' or text.casefold() in {'nan', 'none', 'null'}:
        return None
    if canonical == 'duration':
        if dataset == 'hikari2022' or ':' in text or 'day' in text.casefold():
            return float(pd.Timedelta(text).value / 1_000_000_000)
        return float(text)
    if canonical in NUMERIC_FIELDS:
        number = float(text)
        if canonical.startswith('flow_iat_'):
            number /= 1_000_000
        return int(number) if canonical in {
            'fwd_packets', 'bwd_packets', 'syn_flag', 'ack_flag', 'rst_flag', 'fin_flag'} else number
    if canonical == 'label':
        return int(text)
    if canonical == 'attack_category':
        return _category(text, dataset)
    return text


def _same(left, right):
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float, np.integer, np.floating)) or isinstance(
            right, (int, float, np.integer, np.floating)):
        try:
            return bool(np.isclose(float(left), float(right), rtol=1e-6, atol=1e-9))
        except (TypeError, ValueError):
            return False
    return str(left).strip() == str(right).strip()


def _check_alignment(raw_path, canonical_path, focus=(), batch_size=8192):
    """Validate ordered row identity across every canonical-mapped raw field.

    Returns checked fields, unverifiable fields, mapped hashes for focused
    ordinals, the set of ambiguous mapped hashes, and labels for focused rows.
    """
    dataset = _dataset_name(raw_path)
    raw = iter(_row_stream(raw_path))
    first = next(raw, None)
    if first is None:
        raise ValueError('HIKARI raw CSV is empty')
    _, header, indices, _, _ = first
    mapping = _header_map(header)
    focus = set(int(value) for value in focus)
    with pq.ParquetFile(canonical_path) as file:
        available = set(file.schema_arrow.names)
        checked = [name for name in mapping if name in available]
        projection = [name for name in checked if name not in ('label', 'attack_category')]
        missing = sorted(set(mapping) - set(checked))
        if not checked:
            raise ValueError('Canonical HIKARI has no mapped alignment fields')
        mapped_first = {}
        ambiguous = set()
        focus_mapped = {}
        focus_labels = {}
        total = 0
        stream = _row_stream(raw_path)
        for batch in file.iter_batches(batch_size=batch_size, columns=checked):
            frame = batch.to_pandas()
            for target in frame.itertuples(index=False, name=None):
                try:
                    ordinal, row_header, row_indices, row, _ = next(stream)
                except StopIteration as exc:
                    raise ValueError('Canonical HIKARI has more rows than raw CSV') from exc
                values = dict(zip(row_header, row))
                canonical_values = dict(zip(checked, target))
                raw_values = {name: _convert(name, values[mapping[name]], dataset)
                              for name in checked}
                for name in checked:
                    if not _same(raw_values[name], canonical_values[name]):
                        raise ValueError(
                            f'HIKARI raw/canonical row alignment failed at {total} field {name}')
                mapped = hashlib.blake2b(
                    repr(tuple(canonical_values[name] for name in projection)).encode('utf-8'),
                    digest_size=16).digest()
                raw_full = _raw_key(row, row_indices)
                previous = mapped_first.setdefault(mapped, raw_full)
                if previous != raw_full:
                    ambiguous.add(mapped)
                if ordinal in focus:
                    focus_mapped[ordinal] = mapped
                    focus_labels[ordinal] = int(values['Label'])
                total += 1
        if next(stream, None) is not None:
            raise ValueError('Raw HIKARI has more rows than canonical input')
    return dict(rows=total, checked=checked, unverifiable=missing,
                focus_mapped=focus_mapped, ambiguous=ambiguous,
                focus_labels=focus_labels)


def build(pairs, output, *, status='final'):
    """Build a fresh manifest for (raw CSV, canonical Parquet) pairs."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a fresh quality output directory')
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, (raw, canonical) in enumerate(pairs):
        raw, canonical = Path(raw).resolve(), Path(canonical).resolve()
        found = discover(raw)
        aligned = _check_alignment(raw, canonical, focus=found['row_indices'])
        if aligned['rows'] != found['raw_rows']:
            raise ValueError('HIKARI raw/canonical row count differs')
        ambiguous = aligned['ambiguous']
        quarantine = [ordinal for ordinal in found['row_indices']
                      if aligned['focus_mapped'].get(ordinal) not in ambiguous]
        unresolved = [ordinal for ordinal in found['row_indices']
                      if aligned['focus_mapped'].get(ordinal) in ambiguous]
        decision = output / f'hikari-{index}-quarantine.parquet'
        rows = quarantine + unresolved
        actions = (['quarantine'] * len(quarantine)
                   + ['unresolved'] * len(unresolved))
        reasons = (['confirmed exact raw measurement conflict'] * len(quarantine)
                   + ['ambiguous canonical projection; ordinal not safe to quarantine'] * len(unresolved))
        table = pa.Table.from_arrays([
            pa.array(rows, type=pa.uint64()), pa.array(actions, type=pa.string()),
            pa.array(reasons, type=pa.string())], schema=DECISION_SCHEMA)
        pq.write_table(table, decision, compression='zstd')
        labels = aligned['focus_labels']
        entries.append(dict(raw_path=str(raw), raw_sha256=_sha256(raw),
                            canonical_path=str(canonical), canonical_sha256=_sha256(canonical),
                            rows=aligned['rows'], decision_path=str(decision),
                            decision_sha256=_sha256(decision),
                            groups=found['groups'],
                            benign=sum(1 for ordinal in quarantine if labels[ordinal] == 0),
                            attacks=sum(1 for ordinal in quarantine if labels[ordinal] == 1),
                            unresolved=len(unresolved),
                            alignment_fields=aligned['checked'],
                            unverifiable_fields=aligned['unverifiable']))
    body = dict(policy=POLICY, version=2, status=status, inputs=entries,
                limitation='Only exact within-export full-raw-field conflicts are quarantined; canonical and cross-export matches are diagnostic. Ambiguous canonical projections remain unresolved.')
    body['signature'] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (output / 'quality_manifest.json').write_text(json.dumps(body, indent=2), encoding='utf-8')
    return body


class QualityReader:
    def __init__(self, path, *, canonical_paths=None, training=False):
        manifest_path = Path(path)
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        body = {key: value for key, value in self.manifest.items() if key != 'signature'}
        if self.manifest.get('policy') != POLICY or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != self.manifest.get('signature'):
            raise ValueError('Quality manifest signature changed or policy unsupported')
        if training and self.manifest.get('status') != 'final':
            raise ValueError('Provisional quality manifest cannot provide training annotations')
        self.by_hash = {}
        for entry in self.manifest['inputs']:
            decision_path = Path(entry['decision_path'])
            if not decision_path.is_file():
                # Support relocated manifest directories when decision Parquets live beside quality_manifest.json.
                sibling = manifest_path.parent / Path(str(entry['decision_path']).replace('\\', '/')).name
                if sibling.is_file():
                    decision_path = sibling
            for name, target in (('raw', entry['raw_path']), ('canonical', entry['canonical_path']), ('decision', decision_path)):
                if _sha256(target) != entry[name + '_sha256']:
                    raise ValueError(f'Quality {name} input changed')
            table = pq.read_table(decision_path, columns=['row_index', 'action'])
            row_ids = table.column('row_index').to_numpy()
            actions = np.asarray(table.column('action').to_pylist(), dtype=object)
            quarantine = row_ids[actions == 'quarantine']
            if len(row_ids) and (np.any(row_ids[1:] <= row_ids[:-1]) or row_ids[-1] >= entry['rows']):
                raise ValueError('Quality row ordinals invalid')
            self.by_hash[entry['canonical_sha256']] = (quarantine, entry)
        self.path_hashes = {}
        requested = set()
        for path in canonical_paths or [entry['canonical_path'] for entry in self.manifest['inputs']]:
            digest = _sha256(path)
            requested.add(digest)
            if digest in self.by_hash:
                self.path_hashes[str(Path(path).resolve())] = digest
        if set(self.by_hash) != requested:
            raise ValueError('Quality manifest HIKARI inputs do not match preparation inputs')

    def reasons(self, frame, source_path=None, start=0):
        if source_path is None:
            return pd.Series(pd.NA, index=frame.index, dtype='string')
        digest = self.path_hashes.get(str(Path(source_path).resolve()))
        if digest is None:
            return pd.Series(pd.NA, index=frame.index, dtype='string')
        indices, _ = self.by_hash[digest]
        flags = np.isin(np.arange(start, start + len(frame)), indices, assume_unique=True)
        result = pd.Series(pd.NA, index=frame.index, dtype='string')
        result.loc[flags] = 'confirmed exact raw measurement conflict'
        return result

    def close(self):
        pass
