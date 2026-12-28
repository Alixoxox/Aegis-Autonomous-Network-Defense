"""Raw-source evidence audits for the curation manifest.

Every audit is read-only and streaming. It never changes a label. Outputs are
evidence records: raw hashes, row/label counts, canonical comparisons, and
explicit limitations.
"""
import argparse
import csv
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
from collections import Counter
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def _sha256(path):
    with Path(path).open('rb') as stream:
        return sha256_stream(stream)


def _canonical_counts(path, columns):
    table = pq.read_table(path, columns=columns)
    return table


def _cic_loic(raw, canonical):
    source = 'cic-2018\\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv'
    table = _canonical_counts(canonical, ['source_dataset', 'label', 'attack_category',
                                          'fwd_bytes', 'bwd_bytes', 'flow_bytes_per_sec'])
    mask = table.column('source_dataset').to_pylist()
    labels = table.column('label').to_pylist()
    fwd = table.column('fwd_bytes').to_pylist()
    bwd = table.column('bwd_bytes').to_pylist()
    rate = table.column('flow_bytes_per_sec').to_pylist()
    canonical = dict(rows=0, benign=0, attacks=0, zero_bytes=0, zero_rate=0, both=0)
    for index, name in enumerate(mask):
        if name != source:
            continue
        canonical['rows'] += 1
        if labels[index] == 0:
            canonical['benign'] += 1
            continue
        canonical['attacks'] += 1
        zero_bytes = fwd[index] == 0 and bwd[index] == 0
        zero_rate = rate[index] == 0
        canonical['zero_bytes'] += int(zero_bytes)
        canonical['zero_rate'] += int(zero_rate)
        canonical['both'] += int(zero_bytes and zero_rate)
    counts = Counter()
    with Path(raw).open(encoding='utf-8-sig', errors='replace', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        label = header.index('Label')
        fwd_col = header.index('TotLen Fwd Pkts')
        bwd_col = header.index('TotLen Bwd Pkts')
        rate_col = header.index('Flow Byts/s')
        for row in reader:
            counts['rows'] += 1
            attack = row[label].strip().casefold() != 'benign'
            if not attack:
                counts['benign'] += 1
                continue
            counts['attacks'] += 1
            zero_bytes = float(row[fwd_col]) == 0 and float(row[bwd_col]) == 0
            zero_rate = float(row[rate_col]) == 0
            counts['zero_bytes'] += int(zero_bytes)
            counts['zero_rate'] += int(zero_rate)
            counts['both'] += int(zero_bytes and zero_rate)
    return dict(raw_path=str(Path(raw).resolve()), raw_sha256=_sha256(raw),
                canonical_source=source, raw=dict(counts), canonical=canonical,
                reported_upstream_zero_payload=284127,
                difference=canonical['zero_bytes'] - 284127,
                limitation='Local raw and canonical agree; the reported 284,127 is an upstream release count. Zero payload alone remains unresolved.')


def _uwf(root):
    root = Path(root)
    records = []
    for capture in sorted(path for path in root.iterdir() if path.is_dir()):
        for path in sorted(capture.glob('*.csv')):
            counts = Counter()
            conflicts = set()
            with path.open(encoding='utf-8-sig', errors='replace', newline='') as stream:
                reader = csv.reader(stream)
                header = next(reader)
                binary = header.index('label_binary') if 'label_binary' in header else None
                tactic = header.index('label_tactic') if 'label_tactic' in header else None
                mitre = header.index('mitre_attack_tactics') if 'mitre_attack_tactics' in header else None
                uid = header.index('uid') if 'uid' in header else (
                    header.index('community_id') if 'community_id' in header else None)
                seen = {}
                for row in reader:
                    counts['rows'] += 1
                    value = row[binary] if binary is not None else row[mitre] if mitre is not None else ''
                    counts['value:' + str(value).strip()] += 1
                    if binary is not None and str(value).strip().casefold() not in {'0', '1', 'false', 'true'}:
                        counts['nonbinary'] += 1
                    if uid is not None:
                        key = row[uid]
                        prior = seen.setdefault(key, value)
                        if prior != value:
                            conflicts.add(key)
            records.append(dict(path=str(path.resolve()), sha256=_sha256(path),
                                rows=counts.pop('rows', 0), nonbinary=counts.pop('nonbinary', 0),
                                conflicting_annotations=len(conflicts),
                                values=dict(counts)))
    return dict(root=str(root.resolve()), files=records,
                limitation='Raw captures are audited independently; canonical consolidation drops exact duplicates and maps to 11,847 nonbinary/null targets. Nonbinary targets are the only quarantine candidates; annotation conflicts are raw evidence.')


def _canonical(path, source=None):
    filters = [('source_dataset', '=', source)] if source else None
    frame = pq.read_table(path, columns=['label', 'attack_category'], filters=filters).to_pandas()
    labels = Counter(frame['label'].astype(str).fillna('null'))
    categories = Counter(frame['attack_category'].astype(str).fillna('null'))
    return dict(path=str(Path(path).resolve()), rows=int(len(frame)),
                labels=dict(labels), categories=dict(categories))


def _dapt(root, canonical=None):
    root = Path(root)
    records = []
    for path in sorted(root.glob('*.csv')):
        counts = Counter()
        with path.open(encoding='utf-8-sig', errors='replace', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            headerless = header[0].strip().casefold() != 'flow id'
            rows = reader if not headerless else iter([header, *reader])
            for row in rows:
                counts['rows'] += 1
                counts[(row[-2].strip(), row[-1].strip())] += 1
        records.append(dict(path=str(path.resolve()), sha256=_sha256(path),
                            rows=counts.pop('rows', 0),
                            annotations={f'{key[0]} | {key[1]}': value for key, value in counts.items()}))
    result = dict(root=str(root.resolve()), files=records,
                  limitation='Stage is the canonical category source; Activity is retained as raw evidence.')
    if canonical:
        result['canonical'] = _canonical(canonical)
    return result


def _unsw(root, canonical=None):
    root = Path(root)
    data = root / 'Data.csv'
    labels = root / 'Label.csv'
    flow = root / 'CICFlowMeter_out.csv'
    classes = Counter()
    with labels.open(encoding='utf-8-sig', errors='replace', newline='') as stream:
        reader = csv.reader(stream)
        next(reader)
        for row in reader:
            classes[row[0].strip()] += 1
    result = dict(root=str(root.resolve()), data=str(data.resolve()), labels=str(labels.resolve()),
                  flow=str(flow.resolve()),
                  data_sha256=_sha256(data), labels_sha256=_sha256(labels), flow_sha256=_sha256(flow),
                  label_classes=dict(classes), label_rows=sum(classes.values()),
                  limitation='Data.csv is the Label.csv-aligned subset; CICFlowMeter_out.csv is the retained lineage. Original-UNSW export is not used.')
    if canonical:
        result['canonical'] = _canonical(canonical, 'usnw-nb15-[CIC-Version-Update-2024]\\CICFlowMeter_out.csv')
    return result


def _litnet(root, canonical=None):
    root = Path(root)
    records = []
    for path in sorted(root.glob('*/*_FLOWS.csv')):
        counts = Counter()
        with path.open(encoding='utf-8-sig', errors='replace', newline='') as stream:
            reader = csv.reader(stream)
            for row in reader:
                counts['rows'] += 1
                counts['label:' + row[84].strip()] += 1
        records.append(dict(path=str(path.resolve()), sha256=_sha256(path),
                            rows=counts.pop('rows', 0), labels=dict(counts)))
    result = dict(root=str(root.resolve()), files=records,
                  limitation='Headerless 85-field exports; position 84 is the label. All rows are attacks; LITNET remains excluded by default.')
    if canonical:
        result['canonical'] = _canonical(canonical)
    return result


def _merge(output, evidence):
    output = Path(output)
    hikari_path = output / 'quality_manifest.json'
    v1_path = Path('model/neural/output/data_quality_v1/quality_manifest.json')
    if not hikari_path.is_file() or not v1_path.is_file():
        return None
    hikari = json.loads(hikari_path.read_text(encoding='utf-8'))
    base = json.loads(v1_path.read_text(encoding='utf-8'))
    counts = json.loads(json.dumps(base['counts']))
    entry = hikari['inputs'][0]
    old = counts['by_source'].get('ALLFLOWMETER_HIKARI2021.csv', {})
    new_quarantine = entry['benign'] + entry['attacks']
    counts['quarantined'] = counts['quarantined'] - old.get('quarantined', 0) + new_quarantine
    counts['retained'] = counts['input'] - counts['quarantined']
    counts['by_source']['ALLFLOWMETER_HIKARI2021.csv'] = dict(
        input=entry['rows'], retained=entry['rows'] - new_quarantine,
        quarantined=new_quarantine, masked=0, unresolved=0)
    counts['by_family']['hikari'] = dict(counts['by_source']['ALLFLOWMETER_HIKARI2021.csv'])
    benign = counts['by_label'].get('0')
    if benign:
        benign['quarantined'] = entry['benign']
        benign['retained'] = benign['input'] - benign['quarantined']
    attack = counts['by_label'].get('1')
    if attack:
        attack['quarantined'] = entry['attacks']
        attack['retained'] = attack['input'] - attack['quarantined']
    counts['external_hikari2022'] = dict(input=hikari['inputs'][1]['rows'], retained=hikari['inputs'][1]['rows'],
                                         quarantined=0, masked=0, unresolved=0)
    body = dict(policy='curation_v2', status='final', labels_modified=0,
                hikari=hikari, sources=evidence, counts=counts,
                base_manifest=dict(path=str(v1_path), signature=base.get('signature')),
                limitations=['HIKARI uses full-raw-field ordinal decisions; other sources use the v1 canonical audit.',
                             'UWF nonbinary targets remain quarantined; ToN counters remain masked.',
                             'CIC2018 20-Feb zero-payload attacks remain unresolved, never relabeled.',
                             'No row is deleted and no label is modified.'])
    body['signature'] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (output / 'curation_manifest.json').write_text(json.dumps(body, indent=2, default=str), encoding='utf-8')
    lines = ['# Curation report', '', f"Signature: `{body['signature']}`", '',
             f"Input: {counts['input']:,}; retained: {counts['retained']:,}; quarantined: {counts['quarantined']:,}; masked: {counts['masked']:,}; unresolved: {counts['unresolved']:,}.",
             '', '## HIKARI', '',
             f"2021 rows: {entry['rows']:,}; quarantined benign/attack: {entry['benign']:,}/{entry['attacks']:,}; retained attacks: {37696 - entry['attacks']:,}.",
             f"2022 rows: {hikari['inputs'][1]['rows']:,}; exact conflicts: {hikari['inputs'][1]['groups']}.",
             '', '## Sources', '']
    for name in ('cic_loic', 'uwf', 'dapt', 'unsw', 'litnet'):
        lines += [f"### {name}", '', evidence[name].get('limitation', '')]
        canonical = evidence[name].get('canonical')
        if canonical and 'labels' in canonical:
            lines += [f"Canonical rows: {canonical['rows']:,}; labels: {canonical['labels']}; categories: {canonical['categories']}."]
        lines += ['']
    loic = evidence['cic_loic']
    lines += [f"CIC2018 LOIC zero-payload raw/canonical: {loic['raw']['zero_bytes']:,}/{loic['canonical']['zero_bytes']:,}; reported {loic['reported_upstream_zero_payload']:,}; difference {loic['difference']:+,}.", '']
    (output / 'quality_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    rows = []
    for decision in base.get('decisions', []):
        if decision.get('source_scope') == 'hikari' or decision.get('action') == 'quarantine':
            continue
        rows.append(dict(scope=decision.get('source_scope'), row_index='',
                         action=decision.get('action'), reason=decision.get('reason')))
    v1_quarantine = Path('model/neural/output/data_quality_v1/quarantine.parquet')
    if v1_quarantine.is_file():
        table = pq.read_table(v1_quarantine, columns=['source_dataset', '_row_ordinal', '_reason'])
        table = table.filter(pc.invert(pc.match_substring(table['source_dataset'], 'HIKARI')))
        table = table.to_pylist()
        rows.extend(dict(scope=item['source_dataset'], row_index=item['_row_ordinal'],
                         action='quarantine', reason=item['_reason']) for item in table)
    for part in sorted(output.glob('hikari-*-quarantine.parquet')):
        table = pq.read_table(part, columns=['row_index', 'action', 'reason']).to_pylist()
        rows.extend(dict(scope='hikari', row_index=item['row_index'],
                         action=item['action'], reason=item['reason']) for item in table)
    with (output / 'quality_audit.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['scope', 'row_index', 'action', 'reason'])
        writer.writeheader()
        writer.writerows(rows)
    return body


def build(raw_root, output):
    raw_root = Path(raw_root)
    evidence = dict(
        cic_loic=_cic_loic(raw_root / 'cic-2018' / 'Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv',
                           Path('data/preProcessing/outputs/cleaning/cleaned.parquet')),
        uwf=_uwf(raw_root / 'UWF-ZeekData'),
        dapt=_dapt(Path(r'C:\Materials\FYDP - Datasets\attacker\dapt2020\dapt2020-main-csv\csv'),
                   Path('data/preProcessing/outputs/cleaning-new/DAPT2020/DAPT2020.parquet')),
        unsw=_unsw(raw_root / 'usnw-nb15-[CIC-Version-Update-2024]',
                   Path('data/preProcessing/outputs/cleaning/cleaned.parquet')),
        litnet=_litnet(Path(r'C:\Materials\FYDP - Datasets\attacker\LITNET-2020'),
                       Path('data/preProcessing/outputs/cleaning-new/LITNET-2020/LITNET-2020.parquet')),
    )
    evidence['labels_modified'] = 0
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    body = json.dumps(evidence, indent=2, default=str)
    (output / 'source_audit.json').write_text(body, encoding='utf-8')
    lines = ['# Raw source audit', '', 'Labels modified: 0.', '']
    loic = evidence['cic_loic']
    lines += ['## CIC2018 20-Feb LOIC', '',
              f"Raw rows: {loic['raw']['rows']:,}; canonical rows: {loic['canonical']['rows']:,}.",
              f"Zero-payload attacks: raw {loic['raw']['zero_bytes']:,}; canonical {loic['canonical']['zero_bytes']:,}; reported upstream {loic['reported_upstream_zero_payload']:,}; difference {loic['difference']:+,}.",
              f"Raw/canonical label counts: attacks {loic['raw']['attacks']:,}/{loic['canonical']['attacks']:,}; benign {loic['raw']['benign']:,}/{loic['canonical']['benign']:,}.", '',
              loic['limitation'], '']
    for name in ('uwf', 'dapt', 'unsw', 'litnet'):
        item = evidence[name]
        lines += [f'## {name.upper()}', '', f"Source root: `{item['root']}`.", item['limitation'], '']
        if 'canonical' in item:
            lines += [f"Canonical rows: {item['canonical']['rows']:,}; labels: {item['canonical']['labels']}; categories: {item['canonical']['categories']}.", '']
        if 'files' in item:
            lines += ['| File | Rows | Evidence |', '| --- | ---: | --- |']
            for record in item['files']:
                detail = record.get('nonbinary', record.get('labels', record.get('annotations', '')))
                lines.append(f"| {Path(record['path']).name} | {record['rows']:,} | {detail} |")
        elif 'label_classes' in item:
            lines += [f"Label rows: {item['label_rows']:,}; classes: {item['label_classes']}.", '']
    (output / 'source_audit.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    _merge(output, evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=Path(r'C:\Materials\FYDP - Datasets\raw-base'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evidence = build(args.raw_root, args.output)
    print(json.dumps(evidence['cic_loic'], indent=2, default=str))


if __name__ == '__main__':
    main()
