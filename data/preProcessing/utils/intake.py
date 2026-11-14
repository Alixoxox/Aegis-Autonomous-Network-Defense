"""Stream downloaded HIKARI2022/PDMFC CSVs into nullable canonical flow rows.

Run with ``python -m data.preProcessing.utils.intake --dataset hikari2022 --source FILE --output DIR``.
PDMFC is external evaluation data; its provenance explicitly forbids training use.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.preProcessing.utils.cleaning import _clean_source, _mapping, _series
from data.preProcessing.utils.dataset_pool import SCHEMA as CANONICAL_SCHEMA
from data.preProcessing.utils.schema import CANONICAL_COLUMNS, NEW_DATASET_ALIASES

BATCH_SIZE = 16384
VERSION = 2
SCHEMA = CANONICAL_SCHEMA.append(pa.field('attack_family', pa.string()))
SOURCE_IDS = {'hikari2022': 'HIKARI2022/ALLFLOWMETER_HIKARI2022.csv',
              'pdmfc': 'PDMFC/labeled_cicflow_genelen.csv'}
HIKARI_FAMILIES = {'Benign': 'benign', 'Bruteforce': 'hikari2021_bruteforce',
                   'Bruteforce-XML': 'hikari2021_bruteforce_xml',
                   'Probing': 'hikari2021_probing',
                   'XMRIGCC CryptoMiner': 'hikari2021_xmrigcc_cryptominer'}
PDMFC_FAMILIES = {'Normal': 'benign', 'Web_Attack': 'web_attack', 'Reconnaissance': 'recon',
                  'FTP_BruteForce': 'bruteforce', 'SQL_Injection': 'web_attack',
                  'DB2_Enumeration': 'recon', 'SSH_BruteForce_Enumeration': 'bruteforce',
                  'RTSP_Enumeration': 'recon'}


def _json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _digests(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
            md5.update(block)
    return dict(sha256=sha.hexdigest(), md5=md5.hexdigest())


def _columns(header, dataset):
    # Exact names distinguish PDMFC's lowercase ground truth from Label placeholder.
    if len(header) != len(set(header)):
        raise ValueError('Duplicate CSV header fields')
    mapping = {key: header[index] for key, index in _mapping(header).items()
               if not key.startswith('_')}
    if dataset == 'hikari2022':
        for key, names in NEW_DATASET_ALIASES['hikari2021'].items():
            mapping.pop(key, None)
            for name in names:
                if name in header:
                    mapping[key] = name
                    break
        # HIKARI2022 has timedelta strings and a renamed category column.
        mapping.update(label='Label', attack_category='attack_category')
        mapping.pop('timestamp', None)
        mapping.pop('protocol', None)
        required = {'Label', 'attack_category', 'flow_duration'}
    else:
        mapping.update(label='label', attack_category='label')
        required = {'label', 'Flow Duration'}
    if not required.issubset(header):
        raise ValueError(f'Missing required {dataset} columns: {sorted(required - set(header))}')
    return mapping


def _code_fingerprints():
    """Invalidate caches when parsing, cleaning, aliases or canonical types change."""
    folder = Path(__file__).resolve().parent
    return {name: _digests(folder / name)['sha256'] for name in
            ('intake.py', 'cleaning.py', 'schema.py', 'dataset_pool.py', 'data_loader.py')}


def _canonical_batch(frame, mapping, dataset):
    # read_csv chunks after the first retain global row offsets. Arrow-backed
    # raw columns start at zero, so align annotations positionally as well.
    frame = frame.reset_index(drop=True)
    raw = pd.DataFrame({name: _series(pa.array(frame[source].tolist(), type=pa.string()))
                        for name, source in mapping.items()})
    categories = frame[mapping['attack_category']].str.strip()
    families = categories.map(HIKARI_FAMILIES if dataset == 'hikari2022' else PDMFC_FAMILIES)
    if families.isna().any():
        raise ValueError(f'Unknown {dataset} label/category: {categories[families.isna()].unique().tolist()}')
    if dataset == 'hikari2022':
        labels = frame['Label'].str.strip()
        expected = families.ne('benign').astype(int).astype(str)
        if not labels.isin(['0', '1']).all() or not labels.eq(expected).all():
            raise ValueError('HIKARI2022 binary label/category mismatch')
        # Pandas' vector parser can infer the unit from a 9-digit fraction at
        # the start of a chunk and divide later 6-digit values by 1000.
        try:
            duration = pd.Series([pd.Timedelta(value).value / 1_000_000_000
                                  for value in frame['flow_duration']], index=frame.index)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('Invalid HIKARI2022 timedelta duration') from exc
        if duration.isna().any() or duration.lt(0).any():
            raise ValueError('Invalid HIKARI2022 timedelta duration')
        raw['duration'] = _series(pa.array(duration.astype(str), type=pa.string()))
    else:
        raw['label'] = _series(pa.array(families.ne('benign').astype(int).astype(str), type=pa.string()))
    # Existing cleaner validates numeric/IP/protocol values and derives only supported rates.
    cleaned, _ = _clean_source(raw, mapping, SOURCE_IDS[dataset], 0,
                              family='hikari2021' if dataset == 'hikari2022' else 'cic')
    if len(cleaned) != len(frame):
        raise ValueError('Intake must preserve every CSV record')
    cleaned['attack_category'] = categories.map(lambda value: 'benign' if
        (HIKARI_FAMILIES if dataset == 'hikari2022' else PDMFC_FAMILIES)[value] == 'benign'
        else dataset + ':' + value.lower().replace('-', '_').replace(' ', '_'))
    expected_labels=families.ne('benign').astype('uint8').to_numpy()
    actual_labels=pd.to_numeric(cleaned['label'],errors='coerce').to_numpy()
    if (cleaned['attack_category'].isna().any() or not (actual_labels==expected_labels).all()
            or not (cleaned['attack_category'].eq('benign').to_numpy()==(expected_labels==0)).all()):
        raise ValueError('Intake label/category/family row invariant violated')
    table = pa.Table.from_arrays([pa.array(cleaned[name], from_pandas=True) for name in CANONICAL_COLUMNS],
                                 schema=CANONICAL_SCHEMA)
    return table.append_column('attack_family', pa.array(families.tolist(), type=pa.string()))


def prepare_csv(source: Path, dataset: str, output: Path) -> Path:
    """Return canonical Parquet, resuming batch parts only for an identical source.

    ``output`` is a directory or explicit .parquet path. A sibling
    ``.provenance.json`` records fingerprints, labels, units and allowed usage.
    Cached artifacts and interrupted parts reject changed inputs or parser settings.
    """
    source, output = Path(source).resolve(), Path(output)
    dataset = dataset.lower()
    if dataset not in SOURCE_IDS:
        raise ValueError(f'Unknown intake dataset: {dataset}')
    destination = output if output.suffix == '.parquet' else output / f'{dataset}.parquet'
    destination.parent.mkdir(parents=True, exist_ok=True)
    provenance = destination.with_suffix('.provenance.json')
    parts = destination.parent / ('.' + destination.stem + '-parts')
    stat = source.stat()
    fingerprint = dict(path=str(source), size=stat.st_size, mtime_ns=stat.st_mtime_ns, **_digests(source))
    signature = dict(version=VERSION, dataset=dataset, source=fingerprint, batch_size=BATCH_SIZE,
                     code_sha256=_code_fingerprints())
    if provenance.exists():
        saved = json.loads(provenance.read_text(encoding='utf-8'))
        if saved['signature'] != signature:
            raise ValueError('Intake source/settings fingerprint changed; choose a new output')
        if not destination.exists() or _digests(destination)['sha256'] != saved['output_sha256']:
            raise ValueError('Intake cache fingerprint mismatch')
        with pq.ParquetFile(destination) as file:
            if file.metadata.num_rows != saved['rows'] or not file.schema_arrow.equals(SCHEMA):
                raise ValueError('Intake cache schema/count mismatch')
        return destination
    parts.mkdir(exist_ok=True)
    state = parts / 'signature.json'
    if state.exists() and json.loads(state.read_text(encoding='utf-8')) != signature:
        raise ValueError('Intake resume source/settings fingerprint changed; choose a new output')
    _json(state, signature)
    with source.open(encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream))
    mapping = _columns(header, dataset)
    part_paths = []
    with pd.read_csv(source, dtype=str, keep_default_na=False,
                     usecols=sorted(set(mapping.values())), chunksize=BATCH_SIZE,
                     encoding='utf-8-sig', skip_blank_lines=False) as reader:
        for index, frame in enumerate(reader):
            path = parts / f'{index:06d}.parquet'
            marker = path.with_suffix('.json')
            if marker.exists():
                saved_part = json.loads(marker.read_text(encoding='utf-8'))
                if (not path.exists() or saved_part.get('sha256') != _digests(path)['sha256']
                        or saved_part.get('rows') != len(frame)):
                    raise ValueError('Resumed intake part fingerprint changed')
                with pq.ParquetFile(path) as file:
                    if file.metadata.num_rows != len(frame) or not file.schema_arrow.equals(SCHEMA):
                        raise ValueError('Invalid resumed intake batch')
            else:
                # Publish the marker last. A part without one is an interrupted
                # write and is replaced from its unchanged source CSV records.
                table = _canonical_batch(frame, mapping, dataset)
                temporary = path.with_suffix('.parquet.tmp')
                pq.write_table(table, temporary, compression='zstd')
                temporary.replace(path)
                _json(marker, dict(rows=len(frame), sha256=_digests(path)['sha256']))
            part_paths.append(path)
    if not part_paths:
        raise ValueError('Empty intake source')
    final_stat = source.stat()
    if (final_stat.st_size, final_stat.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError('Source fingerprint changed during intake')
    rows, labels, family_counts, missing = 0, Counter(), Counter(), Counter()
    temporary = destination.with_suffix('.parquet.tmp')
    with pq.ParquetWriter(temporary, SCHEMA, compression='zstd') as writer:
        for path in part_paths:
            with pq.ParquetFile(path) as file:
                for batch in file.iter_batches(batch_size=BATCH_SIZE):
                    table = pa.Table.from_batches([batch])
                    writer.write_table(table)
                    rows += len(table)
                    labels.update(table['label'].to_pylist())
                    family_counts.update(table['attack_family'].to_pylist())
                    missing.update({name: table[name].null_count for name in table.column_names})
    temporary.replace(destination)
    _json(provenance, dict(signature=signature, rows=rows, label_counts=dict(labels),
        family_counts=dict(family_counts), missing_counts=dict(missing), source_id=SOURCE_IDS[dataset],
        allowed_usage='external_evaluation_only' if dataset == 'pdmfc' else 'development_or_evaluation',
        units={'duration': 'seconds', 'flow_iat': 'seconds', 'flow_bytes_per_sec': 'bytes/second',
               'flow_packets_per_sec': 'packets/second'}, column_mapping=mapping,
        duplicate_policy='preserve_all_records', output_sha256=_digests(destination)['sha256']))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=tuple(SOURCE_IDS))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(prepare_csv(args.source, args.dataset, args.output), flush=True)


if __name__ == '__main__':
    main()
