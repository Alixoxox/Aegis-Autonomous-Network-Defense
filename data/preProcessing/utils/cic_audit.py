"""Bounded, read-only upstream CIC label audit; never rewrites ground truth.

python -m data.preProcessing.utils.cic_audit --input data/preProcessing/outputs/cleaning/cleaned.parquet
"""
import argparse
import csv
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

import pandas as pd
import pyarrow.parquet as pq

COLUMNS = ['source_dataset', 'label', 'attack_category', 'src_ip', 'dst_ip', 'protocol']
PROVENANCE_URL = 'https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html'
CIC17_PROVENANCE_URL = 'https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html'
DEFAULT_INPUT = Path('data/preProcessing/outputs/cleaning/cleaned.parquet')
DEFAULT_OUTPUT = Path('data/preProcessing/reports/generalization_v2/cic_audit')


def inventory_originals(output_dir=DEFAULT_OUTPUT, raw_roots=None, full_hash=False,
                       prefix_bytes=65536, sample_records=64):
    """Inventory installed CIC CSVs with bounded header/sample reads.

    File-layout hints and prefix hashes cannot verify an upstream release. Full
    hashes are optional and still require an authoritative comparison manifest.
    No label is changed, including any observed Attempted annotation.
    """
    from config import RAW_DIR, NORMALIZED_DIR, DATA_ROOT
    if prefix_bytes < 1024 or prefix_bytes > 1048576 or not 0 <= sample_records <= 1000:
        raise ValueError('Inventory prefix/sample bounds are invalid')
    roots = list(map(Path, raw_roots)) if raw_roots is not None else [RAW_DIR, NORMALIZED_DIR, DATA_ROOT/'raw-base']
    output_dir=Path(output_dir).resolve()
    folders={}
    for root in roots:
        root=root.resolve()
        if root.name.lower() in ('cic-2017','cic-2018'):
            folders[str(root)]=root
        else:
            for name in ('cic-2017','cic-2018'):
                folder=root/name
                if folder.is_dir(): folders[str(folder.resolve())]=folder.resolve()
    records=[]
    for folder in sorted(folders.values(),key=str):
        if not folder.is_dir(): continue
        for path in sorted(folder.rglob('*.csv'),key=str):
            stat=path.stat()
            if not path.is_file(): continue
            with path.open('rb') as stream: prefix=stream.read(prefix_bytes)
            prefix_text=prefix.decode('utf-8-sig',errors='replace')
            # Never read beyond the bounded prefix, even for malformed CSVs.
            lines=prefix_text.splitlines()
            header=next(csv.reader(lines[:1]),[]) if lines else []
            source=folder.name+'/'+path.relative_to(folder).as_posix()
            hint=source_info(source)
            normalized=source.lower()
            original_hint=any(token in normalized for token in ('machinelearningcve','generatedlabelledflows','trafficlabelling','trafficforml'))
            label_positions=[i for i,name in enumerate(header) if name.strip().lower() in ('label','traffic_category','attack_category')]
            sampled_labels=Counter()
            for row in list(csv.reader(lines[1:]))[:sample_records]:
                if len(row)!=len(header): continue  # Includes a truncated final prefix record.
                for i in label_positions: sampled_labels[row[i].strip()]+=1
            digest=None
            if full_hash:
                with path.open('rb') as stream: digest=sha256_stream(stream)
            ending=path.stat()
            if (ending.st_size,ending.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):
                raise ValueError('Original CSV changed during inventory: '+str(path))
            records.append(dict(path=str(path.resolve()),source_name=source,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                header=header,header_sha256=hashlib.sha256(json.dumps(header,ensure_ascii=True).encode()).hexdigest(),
                prefix_sha256=hashlib.sha256(prefix).hexdigest(),prefix_bytes_read=len(prefix),
                full_sha256=digest,hash_scope='whole_file' if full_hash else 'bounded_prefix_only',
                release_status='original_layout_unverified' if original_hint else 'unverified',
                corrected_release_verified=False,source_layout=hint,sampled_labels=dict(sampled_labels),
                attempted_annotation_observed=any('attempt' in label.lower() for label in sampled_labels),
                attempted_policy='Keep separate; do not map to benign without documented release-specific annotation semantics',
                label_changes=0))
    manifest=dict(schema_version=1,generated_at=datetime.now(timezone.utc).isoformat(),
                  searched_roots=[dict(path=str(root.resolve()),exists=root.exists()) for root in roots],
                  files=records,files_found=len(records),labels_modified=0,corrected_release_verified=False,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cleaned_row_mapping='Not established by bounded inventory; raw file paths and cleaned source names are not assumed equivalent',
                  limits=dict(prefix_bytes=prefix_bytes,sample_records=sample_records,full_hash=bool(full_hash)),
                  limitations=['Header/filename layout is provenance evidence, not proof of a corrected or original upstream release.',
                               'Prefix hashes fingerprint inspected bytes only; they do not identify entire files.',
                               'Sampled label absence cannot establish whole-file absence, including Attempted annotations.',
                               'Attempted-to-benign conversion requires release-specific documented semantics and is not applied.'])
    from models.neural.pipeline.core.data import _json
    output_dir.mkdir(parents=True,exist_ok=True)
    _json(output_dir/'raw_inventory.json',manifest)
    lines=['# Installed CIC CSV inventory','',f'Files found: {len(records)}; labels modified: 0.',
           'Release verification: unverified; no corrected release is established from local names or headers.','',
           '| Source file | Size (bytes) | Columns | Release evidence | Hash scope |',
           '| --- | ---: | ---: | --- | --- |']
    lines += [f"| {row['source_name']} | {row['bytes']} | {len(row['header'])} | {row['release_status']} | {row['hash_scope']} |" for row in records]
    lines += ['',*manifest['limitations'],'','Complete local paths, headers, sampled labels, timestamps, and hashes are in raw_inventory.json.']
    (output_dir/'raw_inventory.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return manifest


def label_policy(sources):
    """Versioned policy for current inputs; filename lineage is not label proof."""
    records = []
    for source in sorted(set(map(str, sources))):
        info = source_info(source)
        normalized = source.replace('\\', '/').lower()
        diagnostic = bool(info and info['dataset'] == 'CSE-CIC-IDS2018'
                          and re.search(r'(?:28-02|01-03)-2018', normalized))
        records.append(dict(source_dataset=source,
                            status=('publisher_original_unverified' if info else 'publisher_labels_retained'),
                            role='diagnostic_only' if diagnostic else 'split_policy',
                            lineage=info))
    return dict(version='publisher_labels_v2', labels_modified=0,
                corrected_release_applied=False, sources=records,
                ambiguous_labels='Unknown/nonbinary rows quarantine; no automatic binary relabeling',
                correction_requirement='Versioned corrected source with documented row mapping or re-extraction; preprocessing alone does not verify labels',
                references=[CIC17_PROVENANCE_URL, PROVENANCE_URL])


def source_info(source):
    """Filename evidence identifies export lineage, never proves corrected labels."""
    source = str(source).replace('\\', '/').lower()
    if source.startswith('cic-2017/'):
        family = 'CIC-IDS2017'
    elif source.startswith('cic-2018/'):
        family = 'CSE-CIC-IDS2018'
    else:
        return None
    export = ('original_generated_labelled_flows' if 'generatedlabelledflows' in source
              else 'original_machine_learning_cve' if 'machinelearningcve' in source
              else 'original_traffic_for_ml' if 'trafficforml' in source
              else 'unknown_export')
    match = re.search(r'\d{2}-\d{2}-2018', source)
    return dict(dataset=family, export_lineage=export,
                capture=match.group() if match else source.rsplit('/', 1)[-1].replace('_iscx', ''))


def artifact_mask(frame):
    """Suspect upstream pattern only; IPs cannot establish packet-level truth."""
    source = frame.source_dataset.astype('string').fillna('').str.replace('\\', '/', regex=False).str.lower()
    category = frame.attack_category.astype('string').fillna('').str.lower()
    pair = ((frame.src_ip.eq('8.6.0.1') & frame.dst_ip.eq('8.6.0.4'))
            | (frame.src_ip.eq('8.6.0.4') & frame.dst_ip.eq('8.6.0.1')))
    return (source.str.startswith('cic-2018/')
            & source.str.contains(r'(?:28-02|01-03)-2018', regex=True)
            & category.str.contains(r'infiltr|infilter', regex=True)
            & frame.label.eq(1) & pair).fillna(False)


def diagnose_features(input_path, output_dir, batch_size=32768, sample_rows=100000):
    """Disk-backed exact observation conflicts and bounded univariate diagnostics.

    This is exploratory label/measurement analysis, never a label correction or
    a source-independent model evaluation. No predictors are fitted here.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC, REQUIRED
    from data.preProcessing.utils.splits import observation_groups
    from models.neural.pipeline.core.data import _fingerprint, _json, _hash
    if batch_size < 1 or not 1 <= sample_rows <= 100000:
        raise ValueError('Positive batch size and sample_rows between 1 and 100000 required')
    input_path,output_dir=Path(input_path).resolve(),Path(output_dir).resolve()
    if input_path == output_dir or output_dir in input_path.parents:
        raise ValueError('Diagnostic output overlaps input')
    output_dir.mkdir(parents=True,exist_ok=True)
    database=output_dir/'feature_conflicts.sqlite'
    temporary=database.with_suffix('.sqlite.tmp')
    if temporary.exists(): temporary.unlink()
    rng=np.random.default_rng(42); sample=None; scanned=0
    with closing(sqlite3.connect(temporary)) as db:
        db.execute('CREATE TABLE observations(source TEXT,key TEXT,benign INTEGER,attack INTEGER,PRIMARY KEY(source,key)) WITHOUT ROWID')
        with pq.ParquetFile(input_path) as file:
            names=set(file.schema_arrow.names)
            if not {'source_dataset','label'}.issubset(names): raise ValueError('Source and label columns required')
            columns=[name for name in (*REQUIRED,'source_dataset','label','fwd_ip_bytes','bwd_ip_bytes') if name in names]
            for batch in file.iter_batches(batch_size=batch_size,columns=columns):
                frame=batch.to_pandas()
                source=frame.source_dataset.astype('string').fillna('').str.lower().str.replace('\\','/',regex=False)
                frame=frame.loc[source.str.startswith(('cic-2017/','cic-2018/')) & frame.label.isin([0,1])].copy()
                if frame.empty: continue
                for name in REQUIRED:
                    if name not in frame: frame[name]=None
                features=FlowFeatures(counter_reliability=True).transform(frame)
                keys=observation_groups(features,NUMERIC+['protocol'])
                db.executemany('INSERT INTO observations VALUES(?,?,?,?) ON CONFLICT(source,key) DO UPDATE SET benign=benign+excluded.benign,attack=attack+excluded.attack',
                               [(str(s),str(k),int(y==0),int(y==1)) for s,k,y in zip(frame.source_dataset,keys,frame.label)])
                part=features[NUMERIC].copy()
                part['source_dataset']=frame.source_dataset.astype(str)
                part['label']=frame.label.to_numpy()
                part['_priority']=rng.random(len(part))
                sample=part if sample is None else pd.concat([sample,part],ignore_index=True)
                if len(sample)>sample_rows: sample=sample.nsmallest(sample_rows,'_priority')
                scanned+=len(frame)
        groups=[dict(source_dataset=s,groups=int(n),conflicting_groups=int(c),conflicting_rows=int(r))
                for s,n,c,r in db.execute('SELECT source,COUNT(*),SUM(benign>0 AND attack>0),SUM(CASE WHEN benign>0 AND attack>0 THEN benign+attack ELSE 0 END) FROM observations GROUP BY source')]
        examples=[dict(source_dataset=s,observation_sha256=k,benign_rows=b,attack_rows=a)
                  for s,k,b,a in db.execute('SELECT source,key,benign,attack FROM observations WHERE benign>0 AND attack>0 LIMIT 20')]
        db.commit()
    temporary.replace(database)
    records=[]
    if sample is not None:
        for source,group in sample.groupby('source_dataset',sort=True):
            for feature in NUMERIC:
                values=pd.to_numeric(group[feature],errors='coerce')
                valid=values.notna() & np.isfinite(values)
                y=group.loc[valid,'label'].to_numpy(); x=values.loc[valid].to_numpy()
                auc=float(roc_auc_score(y,x)) if len(np.unique(y))==2 else None
                records.append(dict(source_dataset=source,feature=feature,sampled_rows=len(group),observed_rows=len(x),
                                    missing_fraction=float(1-valid.mean()),auroc=auc,
                                    orientation_free_auroc=max(auc,1-auc) if auc is not None else None))
    pd.DataFrame(records).to_csv(output_dir/'univariate_separability.csv',index=False)
    result=dict(input=_fingerprint(input_path),code_sha256=_hash(Path(__file__)),rows_scanned=scanned,
                sample_rows=0 if sample is None else len(sample),sample_cap=sample_rows,seed=42,
                sources=groups,conflict_examples=examples,labels_modified=0,
                definition='Exact unscaled engineered model observations, including null availability and protocol, excluding labels/identifiers',
                limitations=['Observed conflicts concern this representation, not all possible flow signal.',
                             'Univariate AUROCs are exploratory on a bounded uniform sample, not a deployment evaluation.',
                             'Attack-window and endpoint corrections require missing source evidence; no relabeling is performed.'])
    _json(output_dir/'feature_diagnostics.json',result)
    return result


def audit(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT, batch_size=65536):
    """Full thin-column scan with O(batch size + distinct source/category) memory."""
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    input_path, output_dir = Path(input_path), Path(output_dir)
    parquet = pq.ParquetFile(input_path)
    missing = set(COLUMNS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f'Missing audit columns: {sorted(missing)}')
    source_counts, category_counts, suspicious = Counter(), Counter(), Counter()
    protocol_counts, candidate_protocols = Counter(), Counter()
    endpoint_available, infiltration_uncheckable, infiltration_protocols = Counter(), Counter(), Counter()
    examples, rows_scanned = [], 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=COLUMNS):
        frame = batch.to_pandas()
        # Parquet stores some annotations as categoricals; avoid unobserved
        # category products and dictionary-valued Categorical.map results.
        frame['source_dataset'] = frame.source_dataset.astype('string')
        source = frame.source_dataset.fillna('').str.replace('\\', '/', regex=False).str.lower()
        cic = source.str.startswith(('cic-2017/', 'cic-2018/'))
        selected = frame.loc[cic]
        source_counts.update(selected.source_dataset.value_counts(dropna=False).to_dict())
        available = selected.src_ip.notna() & selected.dst_ip.notna()
        endpoint_available.update(selected.loc[available].source_dataset.value_counts().to_dict())
        infiltration = selected.attack_category.astype('string').fillna('').str.contains('infiltr|infilter', regex=True, case=False)
        infiltration_uncheckable.update(selected.loc[infiltration & ~available].source_dataset.value_counts().to_dict())
        for (source_name, protocol), count in selected.loc[infiltration].groupby(
                ['source_dataset', 'protocol'], dropna=False, observed=True).size().items():
            infiltration_protocols[(str(source_name), str(protocol))] += int(count)
        for (source, label, category), count in selected.groupby(
                ['source_dataset', 'label', 'attack_category'], dropna=False, observed=True).size().items():
            category_counts[(str(source), str(label), str(category))] += int(count)
        protocol_counts.update(selected.protocol.astype('string').fillna('<null>').value_counts().to_dict())
        candidates = frame.loc[artifact_mask(frame)]
        suspicious.update(candidates.source_dataset.value_counts().to_dict())
        candidate_protocols.update(candidates.protocol.astype('string').fillna('<null>').value_counts().to_dict())
        for index in candidates.index[:max(0, 12 - len(examples))]:
            row = frame.loc[index]
            examples.append(dict(row_offset=rows_scanned + int(index),
                                 source_dataset=str(row.source_dataset),
                                 src_ip=str(row.src_ip), dst_ip=str(row.dst_ip)))
        rows_scanned += len(frame)
    sources = [dict(source_dataset=source, rows=int(count),
                    endpoint_pair_available_rows=int(endpoint_available[source]),
                    infiltration_endpoint_unavailable_rows=int(infiltration_uncheckable[source]),
                    **source_info(source))
               for source, count in sorted(source_counts.items())]
    # Same capture in different export lineages is a possible duplicate export,
    # not proof that any two canonical rows are identical.
    captures = {}
    for source in sources:
        captures.setdefault((source['dataset'], source['capture']), []).append(source)
    overlaps = [dict(dataset=key[0], capture=key[1],
                     sources=[row['source_dataset'] for row in group],
                     status='possible_overlapping_exports_not_row_verified')
                for key, group in captures.items()
                if len({row['export_lineage'] for row in group}) > 1]
    report = dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(),
                  input=str(input_path.resolve()), input_bytes=input_path.stat().st_size,
                  input_mtime_ns=input_path.stat().st_mtime_ns,
                  rows_scanned=rows_scanned, parquet_rows=parquet.metadata.num_rows,
                  columns_scanned=COLUMNS, cic_rows=sum(source_counts.values()),
                  label_policy='original_unverified', labels_modified=0,
                  provenance_url=PROVENANCE_URL,
                  cic17_provenance_url=CIC17_PROVENANCE_URL,
                  corrected_release_downloaded=False, packet_verification_performed=False,
                  preprocessing_error_assumed=False,
                  source_counts=sources,
                  source_label_category_counts=[dict(source_dataset=key[0], label=key[1],
                                                     attack_category=key[2], rows=value)
                                               for key, value in sorted(category_counts.items())],
                  protocol_counts=dict(protocol_counts), possible_export_overlaps=overlaps,
                  infiltration_protocol_counts=[dict(source_dataset=key[0], protocol=key[1], rows=value)
                                                for key, value in sorted(infiltration_protocols.items())],
                  suspicious_infiltration=dict(rows=sum(suspicious.values()),
                      by_source=dict(suspicious), protocol_counts=dict(candidate_protocols),
                      examples=examples, status='documented_pattern_candidates_unverified_locally',
                      action='report_only_keep_capture_days_diagnostic_never_automatically_relabel'),
                  limitations=[
                      'Full corrected CIC release was not downloaded; relabeling is not proven for all rows.',
                      'Source filenames indicate original export lineage, not cryptographic release identity.',
                      'The documented IP pair is a suspicion rule; packet verification is required to confirm local ARP artifacts.',
                      'Zero pair matches cannot exonerate rows whose source export omits endpoint IPs.',
                      'No row-level duplicate comparison was performed across exports.',
                      'The new split keeps all CIC18 Feb28 and Mar1 rows diagnostic, outside boosted training.'])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = ['# CIC upstream label audit', '',
             f'Scanned {rows_scanned:,} rows using only six columns; {report["cic_rows"]:,} CIC rows.',
             f'Label policy: `{report["label_policy"]}`. Labels modified: 0.', '',
             f'Documented infiltration-pattern candidates: {sum(suspicious.values()):,}.',
             'Rule: CIC18 Feb28/Mar1 source, attack-labelled infiltration category, and exact endpoint pair 8.6.0.1 / 8.6.0.4 in either direction.',
             'The upstream study identifies misprocessed ARP for this pair; local packets were not verified.', '',
             '## Source/export evidence', '']
    lines.extend(f'- {row["source_dataset"]}: {row["rows"]:,} rows; {row["export_lineage"]}; '
                 f'{row["endpoint_pair_available_rows"]:,} with both endpoint IPs; '
                 f'{row["infiltration_endpoint_unavailable_rows"]:,} infiltration rows lacking endpoints.' for row in sources)
    lines.extend(['', f'Possible overlapping export groups: {len(overlaps)}; row duplication remains unverified.', '',
                  *report['limitations'], '', f'[Upstream correction documentation]({PROVENANCE_URL})',
                  'See audit.json for all source/category counts and candidate examples.'])
    lines.extend([f'[CIC17 correction documentation]({CIC17_PROVENANCE_URL})',
                  'CIC17 upstream label corrections are documented; this scan inventories original exports and does not validate individual CIC17 labels.'])
    (output_dir / 'audit.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--batch-size', type=int, default=65536)
    parser.add_argument('--feature-diagnostics',action='store_true')
    parser.add_argument('--inventory',action='store_true',help='Also inventory existing CIC CSV names and bounded headers')
    parser.add_argument('--inventory-only',action='store_true',help='Inventory existing CSVs without scanning cleaned data')
    parser.add_argument('--raw-root',type=Path,action='append',help='Override raw-root discovery; may be repeated')
    parser.add_argument('--full-hash',action='store_true',help='Hash entire inventoried CSVs instead of only bounded prefixes')
    args = parser.parse_args()
    if args.inventory or args.inventory_only:
        found=inventory_originals(args.output,args.raw_root,args.full_hash)
        print(f"Installed CIC CSVs: {found['files_found']}; verified corrected release: False")
    if args.inventory_only: return
    result = audit(args.input, args.output, args.batch_size)
    if args.feature_diagnostics:
        diagnose_features(args.input,args.output/'features',args.batch_size)
    print(json.dumps({key: result[key] for key in ('rows_scanned', 'cic_rows', 'label_policy')}))
    print(f'Suspicious infiltration rows: {result["suspicious_infiltration"]["rows"]}; reports: {args.output}')


if __name__ == '__main__':
    main()
