"""Isolated, streaming CSV integration and grouped-split neural experiments."""
import argparse
from collections import Counter
import hashlib
import json
import os
import sqlite3
import shutil
from contextlib import closing
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import psutil

from models.neural import data, training
from data.preProcessing.utils import dataset_pool as pool
from data.preProcessing.feature_engineering.pipeline import StreamingPreprocessor

PARTITIONS = ('train', 'validation', 'selection', 'calibration', 'test', 'diagnostic', 'external_test', 'development_source_test')


@contextmanager
def writer_lock(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'.generalization-writer.json'
    identity=dict(pid=os.getpid(),created=psutil.Process().create_time())
    for attempt in range(2):
        try:
            descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            break
        except FileExistsError:
            previous=json.loads(lock.read_text())
            try:
                active=psutil.Process(previous['pid']).create_time()==previous['created']
            except psutil.NoSuchProcess:
                active=False
            if active: raise RuntimeError('Another generalization job is active')
            lock.unlink()
    else:
        raise RuntimeError('Could not acquire generalization writer lock')
    with os.fdopen(descriptor,'w') as stream: json.dump(identity,stream)
    try:
        yield
    finally:
        if lock.exists() and json.loads(lock.read_text())==identity: lock.unlink()


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def supplementary_inputs(config, experiment):
    """Transform training-only supplements with the frozen real preprocessor."""
    import runpy
    from .utils.splits import credentials_mask, ambiguous_credentials_mask
    if experiment == 'raw': return config
    root=Path(config['preprocessor_path']).parent
    pipeline=joblib.load(config['preprocessor_path']); names=config['model_features']
    inputs={}; masses={}; family_masses={}; provenance={}
    if 'aug' in experiment:
        source=root/'canonical/train_augmented.parquet'
        script=Path(__file__).parent/'8-augment-train.py'
        donor=root/'canonical/train.parquet'
        generated_marker=source.with_suffix('.provenance.json')
        registry=root/'ambiguity/training.sqlite'
        options=dict(family_cap=int(config.get('augmentation_cap',5000)),
                     preprocessor_path=config['preprocessor_path'],
                     numeric_clip=config.get('numeric_clip',10.),
                     training_registry=str(registry) if registry.exists() else None)
        generation=dict(donor=data._fingerprint(donor),script=data._hash(script),seed=42,
                        preprocessor=data._hash(Path(config['preprocessor_path'])),
                        registry=data._hash(registry) if registry.exists() else None,
                        family_cap=options['family_cap'],numeric_clip=options['numeric_clip'],donor_ratio=1.)
        if generated_marker.exists():
            saved=json.loads(generated_marker.read_text())
            if saved['inputs']!=generation or saved['output']!=data._fingerprint(source):
                raise ValueError('Augmentation donor/code/output changed')
        else:
            if source.exists(): raise ValueError('Unrecognized augmentation cache')
            runpy.run_path(str(script),run_name='augmentation_definitions')['augment_train'](donor,source,**options)
            data._json(generated_marker,dict(inputs=generation,output=data._fingerprint(source)))
        inputs['A']=source
    if 'scapy' in experiment:
        from data.scapy.utils.adaptive import prepare_training_supplement
        inputs['S']=prepare_training_supplement(root/'canonical/train.parquet',
            root/'scapy',seed=42,protocol=config['protocol'],
            augmented_path=inputs.get('A'))
    for key, source in inputs.items():
        destination=root/'features'/('supplement_'+key+'.parquet')
        marker=destination.with_suffix('.json')
        fingerprint=dict(source=data._fingerprint(source),preprocessor=data._hash(Path(config['preprocessor_path'])),
                         protocol=config['protocol'],code=data._hash(Path(__file__)))
        signature=_signature(fingerprint)
        if marker.exists():
            saved=json.loads(marker.read_text())
            if saved['signature']!=signature or saved['output']!=data._fingerprint(destination):
                raise ValueError('Supplement cache differs; choose a fresh preparation directory')
            masses[key]=saved['weighted_mass']; family_masses[key]=saved['family_mass']; provenance[key]=saved
        else:
            writer=None; mass=0.; rows=0; per_family=Counter()
            try:
                from data.scapy.utils.context import CONTEXT_COLUMNS, build_context_index, with_context
                def supplement_batches():
                    with pq.ParquetFile(source) as file:
                        for batch in file.iter_batches(batch_size=32768): yield batch.to_pandas()
                batches=supplement_batches()
                if config.get('context_requirements',{}).get('enabled') and key=='S':
                    batches=with_context(batches,build_context_index(source,root/'context/scapy.sqlite'))
                with pq.ParquetFile(source) as file:
                    for frame in batches:
                        if config.get('context_requirements',{}).get('enabled') and key=='A':
                            for name in CONTEXT_COLUMNS: frame[name]=float('nan')
                        if 'training_eligible' in frame:
                            frame=frame.loc[frame.training_eligible.eq(True)].copy()
                        if config['protocol']!='main':
                            family=frame.get('target_attack_family',pd.Series('',index=frame.index)).astype('string').fillna('').str.lower()
                            scenario=frame.get('scenario',pd.Series('',index=frame.index)).astype('string').fillna('').str.lower()
                            credential_pair=family.str.contains(r'brute[ _-]?force|credential|password',regex=True) | scenario.str.contains(r'auth|credential|xmlrpc',regex=True)
                            frame=frame.loc[~credentials_mask(frame)&~ambiguous_credentials_mask(frame)&~credential_pair].copy()
                        if frame.empty: continue
                        if not frame.label.isin([0,1]).all(): raise ValueError('Invalid supplement labels')
                        if key=='S':
                            frame['simulated_family']=frame.attack_family.astype('string')
                            target=frame.get('target_attack_family',frame.attack_family).astype('string')
                            frame['attack_family']=target.where(frame.label.eq(1),'benign')
                            if frame.attack_family.isna().any(): raise ValueError('Missing Scapy target family')
                        values=pipeline.transform(frame)
                        columns={n:pa.array(values[:,i]) for i,n in enumerate(names)}
                        columns.update({n:pa.array(frame[n]) for n in data.META})
                        if key=='S':
                            for name in ('simulated_family','scenario','target_attack_family'):
                                columns[name]=pa.array(frame.get(name,pd.Series(None,index=frame.index)),type=pa.string(),from_pandas=True)
                        table=pa.table(columns)
                        if writer is None: writer=pq.ParquetWriter(destination.with_suffix('.parquet.tmp'),table.schema,compression='zstd')
                        writer.write_table(table); rows+=len(frame)
                        if key=='S':
                            mass+=len(frame)
                            per_family.update(frame.attack_family.astype(str).value_counts().to_dict())
                        else:
                            for s,y,f in zip(frame.source_dataset,frame.label,frame.attack_family):
                                weight=config['real_group_weights'][data._key(data.source_group(s),int(y),f)]
                                weight*=config.get('real_capture_factors',{}).get(data._key(s,int(y),f),1.)
                                mass+=weight; per_family[str(f)]+=weight
                if writer is None:
                    table=pa.table({**{n:pa.array([],type=pa.float64()) for n in names},
                                    'label':pa.array([],type=pa.uint8()),**{n:pa.array([],type=pa.string()) for n in data.META if n!='label'}})
                    pq.write_table(table,destination.with_suffix('.parquet.tmp'))
                else: writer.close()
                destination.with_suffix('.parquet.tmp').replace(destination)
            except BaseException:
                if writer is not None: writer.close()
                raise
            saved=dict(signature=signature,inputs=fingerprint,output=data._fingerprint(destination),rows=rows,weighted_mass=mass,family_mass=dict(per_family))
            data._json(marker,saved); masses[key]=mass; family_masses[key]=dict(per_family); provenance[key]=saved
        config['training_files'][key]=str(destination)
        config['training_rows'][key]=int(saved['rows'])
    real_family=Counter()
    for row in config['weight_audit']:
        real_family[str(row['attack_family'])]+=float(row['weighted_share'])*config['training_rows']['R']
    family_scales,global_scales,audit=data.supplementary_loss_caps(dict(real_family),family_masses)
    config['supplementary_family_weights']=family_scales
    config['supplementary_loss_scales']=global_scales
    config['supplementary_loss_audit']=audit
    data._json(root/'supplementary_loss_audit.json',audit)
    config['signature']=_signature(dict(real=config['signature'],supplements=provenance,loss_scales=global_scales,family_scales=family_scales))
    return config


def _frames(paths, evidence, extra_numeric=(), with_identity=False):
    from models.neural.counter_evidence import enrich_counter_batches
    from collections import deque
    identities = deque()
    def tables():
        for path in paths:
            ordinal = 0
            with pq.ParquetFile(path) as file:
                columns = list(pool.CANONICAL_COLUMNS) + [n for n in extra_numeric if n in file.schema_arrow.names]
                for batch in file.iter_batches(batch_size=32768, columns=columns):
                    table = pa.Table.from_batches([batch])
                    # Optional raw measurements are recovered before any role split.
                    for name in extra_numeric:
                        if name not in table.column_names:
                            table = table.append_column(name, pa.nulls(len(table), type=pa.float64()))
                    if with_identity:
                        identities.append((path, ordinal))
                    ordinal += len(table)
                    yield table
    for table in enrich_counter_batches(tables(), evidence):
        frame = table.to_pandas()
        yield (frame, *identities.popleft()) if with_identity else frame


def _verified_evidence():
    folder = data.ROOT / 'model/neural/output/generalization_combined/counter_evidence'
    manifest = json.loads((folder / 'manifest.json').read_text())
    evidence = folder / 'evidence.parquet'
    if data._fingerprint(evidence) != manifest['evidence']:
        raise ValueError('Existing byte-counter evidence differs from its verified manifest')
    ton = pool.INPUTS[3]
    original = next((x for x in manifest['source_inputs'] if x['path'] == str(ton.resolve())), None)
    if original is None or original != data._fingerprint(ton):
        raise ValueError('ToN cleaned rows changed; counter evidence must be regenerated')
    return evidence


def _hikari_mask(frame):
    return frame.source_dataset.astype('string').str.contains(
        r'hikari[-_ ]?202[12]', case=False, regex=True, na=False)


def _credential_observation_index(paths, destination, signature):
    """Build/restart a transactionally checkpointed HIKARI-only credential index.

    The two HIKARI inputs are the only files read here. PDMFC and other sources
    cannot contribute keys. Each SQLite transaction commits a batch and its cursor
    together; interrupted transactions roll back before a later resume.
    """
    from .utils.splits import (canonical_observation_groups, credentials_mask,
                               ambiguous_credentials_mask)
    destination = Path(destination)
    with closing(sqlite3.connect(str(destination))) as connection:
        connection.execute('PRAGMA journal_mode=DELETE')
        connection.execute('PRAGMA synchronous=FULL')
        connection.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        connection.execute('CREATE TABLE IF NOT EXISTS observations (key TEXT PRIMARY KEY) WITHOUT ROWID')
        connection.commit()
        metadata = dict(connection.execute('SELECT key, value FROM metadata'))
        if not metadata:
            if connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0]:
                raise ValueError('Unrecognized credential observation index')
            with connection:
                connection.executemany('INSERT INTO metadata VALUES (?, ?)',
                                       [('signature', signature), ('next_batch', '0'), ('complete', '0')])
            metadata = dict(connection.execute('SELECT key, value FROM metadata'))
        if metadata.get('signature') != signature:
            raise ValueError('Credential observation index fingerprint changed')
        if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Credential observation index is corrupt')
        if metadata.get('complete') != '1':
            start = int(metadata['next_batch'])
            index = 0
            family = data._family_mapper()
            for path in paths:
                with pq.ParquetFile(path) as file:
                    for batch in file.iter_batches(batch_size=32768, columns=pool.CANONICAL_COLUMNS):
                        if index < start:
                            index += 1
                            continue
                        frame = batch.to_pandas()
                        frame = frame.loc[_hikari_mask(frame) & frame.label.eq(1)].copy()
                        if not frame.empty:
                            category = frame.attack_category.astype('string').str.replace(
                                'hikari2022:', 'hikari2021:', regex=False)
                            lookup = {name: family(name) for name in category.dropna().unique()}
                            frame['attack_family'] = category.map(lookup)
                            frame = frame.loc[credentials_mask(frame) & ~ambiguous_credentials_mask(frame)]
                        keys = canonical_observation_groups(frame).drop_duplicates().tolist() if len(frame) else []
                        with connection:
                            connection.executemany('INSERT OR IGNORE INTO observations VALUES (?)',
                                                   ((str(key),) for key in keys))
                            connection.execute("UPDATE metadata SET value=? WHERE key='next_batch'", (str(index + 1),))
                        index += 1
            if index < start:
                raise ValueError('Credential observation index exceeds available source batches')
            with connection:
                connection.execute("UPDATE metadata SET value='1' WHERE key='complete'")
        return connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0]


def _indexed_observations(destination, keys):
    """Lookup membership without materializing the index or all flows in RAM."""
    destination = Path(destination)
    if not destination.is_file():
        raise ValueError('Credential observation index is missing')
    unique = list(set(map(str, keys)))
    found = set()
    with closing(sqlite3.connect(str(destination))) as connection:
        for start in range(0, len(unique), 500):
            block = unique[start:start + 500]
            marks = ','.join('?' for _ in block)
            found.update(row[0] for row in connection.execute(
                f'SELECT key FROM observations WHERE key IN ({marks})', block))
    return found


def reuse_canonical_prefix(source_output, destination, provenance, signature):
    """Copy verified cleaned-input chunks, never CSV-intake or fitted artifacts."""
    source_output, destination=Path(source_output).resolve(),Path(destination).resolve()
    if source_output==destination or source_output in destination.parents or destination in source_output.parents:
        raise ValueError('Canonical reuse requires separate nonoverlapping output directories')
    previous=json.loads((source_output/'preparation.json').read_text())
    old=previous['provenance']
    if _signature(old)!=previous['signature']:
        raise ValueError('Canonical reuse preparation manifest fingerprint changed')
    original_manifest_hash=data._hash(source_output/'preparation.json')
    if old.get('protocol')!='main' or provenance.get('protocol')!='main':
        raise ValueError('Canonical prefix reuse supports main protocol only')
    invariant_keys=('protocol','include_hikari','include_litnet','include_context','feature_set','drop_ports',
                    'missing_indicators','scaling','role_policy','leave_unsw_out','seed','evidence','pipeline','labels',
                    'quality','selection_policy')
    if any(old.get(key)!=provenance.get(key) for key in invariant_keys):
        raise ValueError('Canonical reuse split/features/evidence settings changed')
    allowed={'data/preProcessing/generalization.py','data/preProcessing/utils/intake.py',
             'data/preProcessing/utils/cic_audit.py','data/preProcessing/utils/ambiguity.py',
             'model/neural/data.py','models/neural/pipeline/core/data.py','models/neural/pipeline/data.py'}
    old_code={key.replace('\\','/'):value for key,value in old['code'].items()}
    new_code={key.replace('\\','/'):value for key,value in provenance['code'].items()}
    for key in set(old_code)|set(new_code):
        if key not in allowed and old_code.get(key)!=new_code.get(key):
            raise ValueError('Canonical reuse semantic code changed: '+key)
    prefix=0
    for before,after in zip(old['inputs'][:len(pool.INPUTS)],provenance['inputs'][:len(pool.INPUTS)]):
        if before!=after: break
        prefix+=1
    if not prefix: raise ValueError('Canonical reuse has no unchanged input prefix')
    max_chunks=sum((int(item['rows'])+32767)//32768 for item in old['inputs'][:prefix])
    source_chunks=source_output/'canonical/chunks'; target=destination/'canonical/chunks'
    target.mkdir(parents=True,exist_ok=True)
    count=0; rows=0; mapper=data._family_mapper()
    for marker in sorted(source_chunks.glob('*.json')):
        if count>=max_chunks: break
        if marker.name!=f'{count:08d}.json': raise ValueError('Canonical reuse markers are not contiguous')
        record=json.loads(marker.read_text())
        if record['index']!=count or record['signature']!=previous['signature']:
            raise ValueError('Canonical reuse marker fingerprint changed')
        for part in record['parts'].values():
            name=part['name']
            if Path(name).name!=name: raise ValueError('Invalid canonical reuse part name')
            old_path=source_chunks/name
            if data._fingerprint(old_path)!=part['fingerprint']:
                raise ValueError('Canonical reuse part fingerprint changed')
            # model/neural/data.py also contains training weights. Permit its
            # hash to change only after checking actual stored family semantics.
            with pq.ParquetFile(old_path) as file:
                for batch in file.iter_batches(batch_size=32768,columns=['label','attack_category','attack_family']):
                    meta=batch.to_pandas()
                    category=meta.attack_category.astype('string').str.replace('hikari2022:','hikari2021:',regex=False)
                    expected=category.map({c:mapper(c) for c in category.dropna().unique()}).where(meta.label.ne(0),'benign')
                    if not expected.eq(meta.attack_family.astype('string')).fillna(False).all():
                        raise ValueError('Canonical reuse family semantics changed')
        published=target/marker.name
        if published.exists():
            existing=json.loads(published.read_text())
            if existing.get('signature')!=signature or existing.get('index')!=count:
                raise ValueError('Canonical reuse destination marker changed')
            for part in existing['parts'].values():
                if data._fingerprint(target/part['name'])!=part['fingerprint']:
                    raise ValueError('Canonical reuse destination part changed')
        else:
            copied=json.loads(json.dumps(record));copied['signature']=signature
            for part in copied['parts'].values():
                new_path=target/part['name'];temporary=new_path.with_suffix('.parquet.tmp')
                shutil.copy2(source_chunks/part['name'],temporary)
                temporary.replace(new_path)
                fingerprint=data._fingerprint(new_path)
                if {k:v for k,v in fingerprint.items() if k!='path'} != {k:v for k,v in part['fingerprint'].items() if k!='path'}:
                    raise ValueError('Canonical reuse copy fingerprint differs')
                part['fingerprint']=fingerprint
            data._json(published,copied)
        rows+=int(record['rows']);count+=1
        if count%100==0: print(f'Canonical migration verified/copied {count} chunks',flush=True)
    if data._hash(source_output/'preparation.json')!=original_manifest_hash:
        raise ValueError('Canonical reuse source preparation changed during copy')
    return dict(source=str(source_output),source_signature=previous['signature'],unchanged_inputs=prefix,
                chunks=count,rows=rows,ton_day_map=previous.get('ton_day_map'),
                scope='Verified cleaned-input prefix only; CSV intake, transforms and models are rebuilt')


def prepare(output, hikari, pdmfc, include_hikari=True, protocol='main', weighting='legacy', feature_set='full', attack_share=None, include_litnet=False, include_context=False, drop_ports=False, missing_indicators=True, scaling='standard', role_policy='legacy', leave_unsw_out=False, family_policy='sqrt', support_floor=100, reuse_canonical_from=None, capture_balance=None, input_overrides=None, extra_numeric=(), forbidden_development_sources=(), quality_manifest=None, selection_policy=None):
    from .utils.intake import prepare_csv, _code_fingerprints
    from .utils.splits import (assign_splits, build_ton_day_map, canonical_observation_groups,
                            group_partition, split_provenance)
    if include_litnet and protocol != 'main':
        raise ValueError('LITNET inclusion is a separate main-protocol ablation')
    if include_context and feature_set != 'full':
        raise ValueError('Context requires the full feature set')
    dev_role_policies = ('selection_calibration_v3', 'selection_calibration_v4', 'coverage_v5', 'coverage_v6', 'coverage_v7', 'coverage_v8')
    if role_policy not in ('legacy', *dev_role_policies):
        raise ValueError('Unknown development role policy')
    split_policy = ('coverage_v8' if role_policy == 'coverage_v8'
                    else 'coverage_v7' if role_policy == 'coverage_v7'
                    else 'coverage_v6' if role_policy == 'coverage_v6'
                    else 'coverage_v5' if role_policy == 'coverage_v5'
                    else 'coverage_v4' if role_policy == 'selection_calibration_v4'
                    else 'legacy')
    if selection_policy is None:
        selection_policy = ('shared_cutoff_v4' if role_policy in ('selection_calibration_v4', 'coverage_v5', 'coverage_v6', 'coverage_v7', 'coverage_v8')
                            else 'low_fpr_v3' if role_policy == 'selection_calibration_v3' else None)
    if selection_policy not in (None, 'low_fpr_v3', 'shared_cutoff_v4'):
        raise ValueError('Unknown selection policy')
    if quality_manifest is not None and extra_numeric:
        raise ValueError('Quality-curated recipe does not accept noncanonical extra numeric features')
    capture_balance = capture_balance or ('equal' if weighting == 'equal_dataset' else 'none')
    if capture_balance not in ('none', 'equal'): raise ValueError('Unknown capture balance')
    output = Path(output).resolve()
    protected = [p.resolve() for p in pool.INPUTS] + [Path(v).resolve() for v in (input_overrides or {}).values()] + [Path(hikari).resolve(), Path(pdmfc).resolve()]
    if any(output == p or output in p.parents for p in protected):
        raise ValueError('Output overlaps an input')
    output.mkdir(parents=True, exist_ok=True)
    intake = output.parent / 'intake' / _signature(_code_fingerprints())[:16]
    new_hikari = prepare_csv(Path(hikari), 'hikari2022', intake / 'hikari2022')
    external = prepare_csv(Path(pdmfc), 'pdmfc', intake / 'pdmfc')
    overrides = {str(Path(k).resolve()): Path(v).resolve() for k,v in (input_overrides or {}).items()}
    if set(overrides) - {str(Path(p).resolve()) for p in pool.INPUTS}:
        raise ValueError('Input overrides must replace an established canonical input')
    paths = [*(overrides.get(str(Path(p).resolve()), p) for p in pool.INPUTS), Path(new_hikari), Path(external)]
    evidence = _verified_evidence()
    quality = None
    quality_reader = None
    if quality_manifest is not None:
        # NOTE — QualityReader enforces HIKARI quarantine decisions only.
        # It reads row-ordinal Parquet decisions produced by hikari_quality.py and
        # applies them after counter-evidence enrichment and split assignment below.
        # UWF nonbinary quarantine is enforced separately in splits.assign_splits()
        # (label not in {0,1} → 'quarantine').  ToN masking is applied via
        # counter_evidence integration.  The curation_manifest.json documents combined
        # counts across all three paths but is never passed here.  Always supply the
        # final manifest path (data_quality_v2_final/quality_manifest.json), never v1.
        from .utils.hikari_quality import QualityReader
        quality_path = Path(quality_manifest).resolve()
        quality_reader = QualityReader(quality_path, canonical_paths=[p for p in paths if 'hikari' in p.name.lower()])
        quality = dict(path=str(quality_path), sha256=data._hash(quality_path),
                       signature=quality_reader.manifest['signature'],
                       policy=quality_reader.manifest['policy'],
                       usage='curation')
    provenance = dict(inputs=[data._fingerprint(p) for p in paths],
                      evidence=data._fingerprint(evidence), protocol=protocol,
                      include_hikari=include_hikari, weighting=weighting, feature_set=feature_set,
                      family_policy=family_policy,support_floor=support_floor,capture_balance=capture_balance,
                      attack_share=attack_share, include_litnet=include_litnet, include_context=include_context, seed=42,
                      drop_ports=drop_ports,missing_indicators=missing_indicators,scaling=scaling,role_policy=role_policy,leave_unsw_out=leave_unsw_out,
                      quality=quality, selection_policy=selection_policy,
                      code={str(p.relative_to(data.ROOT)):data._hash(p) for p in (
                          Path(__file__), Path(__file__).parent/'utils/intake.py',
                          Path(__file__).parent/'utils/splits.py',
                          Path(__file__).parent/'utils/cic_audit.py',
                          Path(__file__).parent/'utils/ambiguity.py',
                          Path(__file__).parent/'utils/hikari_quality.py',
                          data.ROOT/'models/neural/pipeline/core/data.py',data.ROOT/'models/neural/pipeline/data_repair/counter_evidence.py',
                          data.ROOT/'data/scapy/utils/context.py')},
                      extra_numeric=list(extra_numeric),
                      forbidden_development_sources=sorted(forbidden_development_sources),
                      pipeline=data._hash(Path(pool.__file__).parents[1]/'feature_engineering/pipeline.py'),
                      labels=data._hash(Path(pool.__file__).parents[1]/'7-label-merge.py'))
    signature = _signature(provenance)
    manifest_path = output / 'preparation.json'
    if manifest_path.exists():
        state = json.loads(manifest_path.read_text())
        if state['signature'] != signature:
            raise ValueError('Preparation inputs/settings/code changed; choose a fresh output directory')
    else:
        state = dict(signature=signature, provenance=provenance, canonical_complete=False)
        data._json(manifest_path, state)
    if reuse_canonical_from is not None and not state['canonical_complete']:
        reused=reuse_canonical_prefix(reuse_canonical_from,output,provenance,signature)
        if state.get('canonical_reuse') and state['canonical_reuse']!=reused:
            raise ValueError('Canonical reuse origin changed')
        state['canonical_reuse']=reused
        if reused.get('ton_day_map') is not None: state['ton_day_map']=reused['ton_day_map']
        data._json(manifest_path,state)
    parts = output / 'canonical'
    parts.mkdir(exist_ok=True)
    credential_index = parts / 'family_observations.sqlite'
    if protocol != 'main':
        recorded_hash = state.get('credential_index_sha256')
        if recorded_hash and (not credential_index.is_file() or data._hash(credential_index) != recorded_hash):
            raise ValueError('Credential observation index fingerprint changed')
        if not state['canonical_complete']:
            try:
                held_groups = _credential_observation_index(
                    [paths[2], Path(new_hikari)], credential_index, signature)
            except sqlite3.DatabaseError as error:
                raise ValueError('Credential observation index is corrupt') from error
            index_hash = data._hash(credential_index)
            if recorded_hash and index_hash != recorded_hash:
                raise ValueError('Credential observation index fingerprint changed')
            state['credential_index_sha256'] = index_hash
            state['credential_observation_groups'] = held_groups
            data._json(manifest_path, state)
    if not state['canonical_complete']:
        if 'ton_day_map' not in state:
            days = Counter()
            with pq.ParquetFile(paths[3]) as file:
                for batch in file.iter_batches(batch_size=65536, columns=['timestamp']):
                    column = batch.column(0)
                    if pc.all(pc.ends_with(column, 'Z')).as_py():
                        day_counts=pc.value_counts(pc.utf8_slice_codeunits(column,0,10)).to_pylist()
                        days.update({item['values']:item['counts'] for item in day_counts})
                    else:
                        values = pd.to_datetime(column.to_pandas(), utc=True, format='mixed', errors='raise')
                        days.update(values.dt.strftime('%Y-%m-%d').value_counts().to_dict())
            state['ton_day_map'] = build_ton_day_map(days, policy=split_policy)
            data._json(manifest_path, state)
        day_map = state['ton_day_map']
        family = data._family_mapper()
        chunks = parts / 'chunks'
        chunks.mkdir(exist_ok=True)
        records = []
        counts = Counter(); census = Counter(); category_census = Counter(); missing_census=Counter()
        quality_census = Counter()
        # The marker is published last: orphaned files from an interrupted batch
        # are safely replaced when that batch is replayed.
        for index, marker in enumerate(sorted(chunks.glob('*.json'))):
            if marker.name != f'{index:08d}.json':
                raise ValueError('Canonical chunk markers are not contiguous')
            record = json.loads(marker.read_text())
            if record.get('index') != index or record.get('signature') != signature:
                raise ValueError('Canonical chunk fingerprint changed')
            for info in record['parts'].values():
                path = chunks / info['name']
                try:
                    if data._fingerprint(path) != info['fingerprint']:
                        raise ValueError('Canonical chunk part changed')
                except (OSError, pa.ArrowException) as error:
                    raise ValueError('Canonical chunk part is missing or corrupt') from error
            counts.update(record['counts'])
            census.update({(item['split'], item['source'], item['label']): item['rows']
                           for item in record['census']})
            category_census.update({tuple(item[key] for key in ('split','source','label','category','family')):item['rows']
                                    for item in record.get('categories',[])})
            missing_census.update({tuple(item[key] for key in ('split','source','label','feature')):item['missing']
                                  for item in record.get('missingness',[])})
            quality_census.update({tuple(item[key] for key in ('source','label','category','family','reason')):item['rows']
                                   for item in record.get('quality',[])})
            records.append(record)
        state['completed_chunks'] = len(records)
        state['processed_rows'] = sum(record['rows'] for record in records)
        data._json(manifest_path, state)
        seen_batches = 0
        frames = _frames(paths, evidence, extra_numeric, with_identity=True) if quality_reader is not None else (
            _frames(paths, evidence, extra_numeric) if extra_numeric else _frames(paths, evidence))
        for i, item in enumerate(frames):
                frame, source_path, row_start = item if quality_reader is not None else (item, None, 0)
                seen_batches += 1
                if i < len(records):
                    if len(frame) != records[i]['rows']:
                        raise ValueError('Canonical chunk input row count changed')
                    continue
                source = frame.source_dataset.astype(str)
                # Preserve the established behavior taxonomy across HIKARI years.
                category = frame.attack_category.astype('string').str.replace('hikari2022:', 'hikari2021:', regex=False)
                family_lookup = {name:family(name) for name in category.dropna().unique()}
                frame['attack_family'] = category.map(family_lookup)
                frame.loc[frame.label.eq(0), 'attack_family'] = 'benign'
                # Intake has explicit namespaces for the external company's labels.
                pdm = source.str.startswith('PDMFC/')
                if pdm.any():
                    from .utils.intake import PDMFC_FAMILIES
                    lookup={'pdmfc:'+k.lower():v for k,v in PDMFC_FAMILIES.items()}
                    frame.loc[pdm, 'attack_family'] = category.loc[pdm].map(lookup)
                    frame.loc[pdm & frame.label.eq(0), 'attack_family'] = 'benign'
                if protocol != 'main':
                    # Never derive observation keys from PDMFC. Compute them for
                    # benign rows and all HIKARI rows; attack-only non-HIKARI
                    # batches do not need the expensive observation hash.
                    hikari_rows = _hikari_mask(frame)
                    indexed_rows = (frame.label.eq(0) & ~pdm) | hikari_rows
                    keys = canonical_observation_groups(frame.loc[indexed_rows])
                    frame['family_benign_reserved'] = False
                    reserved = pd.Series([group_partition(str(key), seed=142) == 'test' for key in keys],
                                         index=keys.index, dtype=bool)
                    frame.loc[keys.index, 'family_benign_reserved'] = (
                        frame.loc[keys.index, 'label'].eq(0) & reserved)
                assignment = assign_splits(frame, day_map, protocol=protocol, policy=split_policy)
                if protocol != 'main' and hikari_rows.any():
                    from .utils.splits import credentials_mask, ambiguous_credentials_mask
                    hikari_keys = keys.loc[hikari_rows[hikari_rows].index]
                    indexed = _indexed_observations(credential_index, hikari_keys)
                    matched = pd.Series(False, index=frame.index)
                    matched.loc[hikari_keys.index] = hikari_keys.isin(indexed)
                    credentials = credentials_mask(frame) & ~ambiguous_credentials_mask(frame)
                    assignment.loc[matched & frame.label.eq(0)] = 'family_test'
                    assignment.loc[matched & frame.label.eq(1) & ~credentials] = 'quarantine'
                if include_litnet:
                    litnet=source.str.lower().str.contains('attackers_only|litnet',regex=True)
                    assignment.loc[litnet & frame.label.isin([0,1])]='train'
                if not include_hikari:
                    hikari_rows = _hikari_mask(frame)
                    assignment.loc[hikari_rows & assignment.isin(
                        ['train', 'validation', 'selection', 'calibration'])] = 'excluded'
                if role_policy in dev_role_policies:
                    from .utils.splits import split_development
                    assignment = split_development(frame, assignment, day_map, policy=split_policy)
                if leave_unsw_out:
                    unsw=source.str.lower().str.startswith(('unsw','usnw')) | source.str.lower().str.contains('cic-version-update-2024',regex=False)
                    assignment.loc[unsw & frame.label.isin([0,1])]='development_source_test'
                batch_quality=Counter()
                if quality_reader is not None:
                    quality_reasons = quality_reader.reasons(frame, source_path, row_start)
                    quality_flags = quality_reasons.notna()
                    if quality_flags.any():
                        assignment.loc[quality_flags] = 'quality_quarantine'
                        subset = frame.loc[quality_flags, ['source_dataset', 'label', 'attack_category', 'attack_family']].copy()
                        subset['reason'] = quality_reasons.loc[quality_flags].astype(str)
                        subset['attack_family'] = subset['attack_family'].fillna('unmapped')
                        for (src, lab, cat, fam, reason), n in subset.groupby(
                                ['source_dataset', 'label', 'attack_category', 'attack_family', 'reason'],
                                dropna=False, observed=True).size().items():
                            batch_quality[str(src), str(lab), str(cat), str(fam), str(reason)] += int(n)
                if (frame.source_dataset.isin(forbidden_development_sources) &
                        assignment.isin(['train','validation','selection','calibration'])).any():
                    raise ValueError('Protected benchmark source entered a development role before preprocessing fit')
                bad_family=frame.attack_family.isna() | frame.attack_family.astype('string').str.strip().isin(['','unmapped'])
                if (bad_family & frame.label.eq(1) & assignment.isin(['train','validation','selection','calibration'])).any():
                    raise ValueError('Training source contains unmapped families')
                batch_counts = Counter(); batch_census = Counter(); batch_parts = {}; batch_categories=Counter(); batch_missing=Counter()
                for split in assignment.unique():
                    sub = frame.loc[assignment.eq(split)].copy()
                    batch_counts[str(split)] += len(sub)
                    for (src, label), n in sub.groupby(['source_dataset','label'], dropna=False).size().items():
                        batch_census[str(split),str(src),str(label)] += int(n)
                    from .feature_engineering.pipeline import BASE_NUMERIC
                    for (src,label),group in sub.groupby(['source_dataset','label'],dropna=False,observed=True):
                        for feature,n in group[BASE_NUMERIC+['protocol']].isna().sum().items():
                            batch_missing[str(split),str(src),str(label),feature]+=int(n)
                    for (src,label,category,family_name),n in sub.groupby(['source_dataset','label','attack_category','attack_family'],dropna=False,observed=True).size().items():
                        batch_categories[str(split),str(src),str(label),str(category),str(family_name)]+=int(n)
                    if split not in PARTITIONS and split not in ('family_test','quality_quarantine'):
                        continue
                    if 'family_benign_reserved' not in sub:
                        sub['family_benign_reserved'] = False
                    schema = pool.SCHEMA.append(pa.field('fwd_ip_bytes',pa.float64())).append(
                        pa.field('bwd_ip_bytes',pa.float64())).append(pa.field('attack_family',pa.string())).append(
                        pa.field('family_benign_reserved',pa.bool_()))
                    for name in extra_numeric:
                        schema = schema.append(pa.field(name, pa.float64()))
                    table = pa.Table.from_pandas(sub[schema.names], schema=schema, preserve_index=False)
                    destination = chunks / f'{i:08d}-{split}.parquet'
                    temporary = destination.with_suffix('.parquet.tmp')
                    pq.write_table(table, temporary, compression='zstd')
                    temporary.replace(destination)
                    batch_parts[str(split)] = {'name': destination.name,
                                               'fingerprint': data._fingerprint(destination)}
                if sum(batch_counts.values()) != len(frame):
                    raise ValueError('Canonical split did not account for every input row')
                record = dict(index=i, signature=signature, rows=len(frame),
                              counts=dict(batch_counts), parts=batch_parts,
                              categories=[dict(split=s,source=src,label=lab,category=c,family=f,rows=n)
                                          for (s,src,lab,c,f),n in batch_categories.items()],
                              missingness=[dict(split=s,source=src,label=lab,feature=f,missing=n)
                                           for (s,src,lab,f),n in batch_missing.items()],
                              census=[dict(split=s,source=src,label=lab,rows=n)
                                      for (s,src,lab),n in batch_census.items()],
                              quality=[dict(source=src,label=lab,category=cat,family=fam,reason=reason,rows=n)
                                       for (src,lab,cat,fam,reason),n in batch_quality.items()])
                data._json(chunks / f'{i:08d}.json', record)
                records.append(record); counts.update(batch_counts); census.update(batch_census)
                category_census.update(batch_categories)
                missing_census.update(batch_missing)
                quality_census.update(batch_quality)
                state['completed_chunks'] = len(records)
                state['processed_rows'] = sum(counts.values())
                data._json(manifest_path, state)
                if i % 50 == 0:
                    print('Canonical preparation batch', i, dict(counts), flush=True)
        if seen_batches != len(records):
            raise ValueError('Canonical input has fewer batches than the completed checkpoint')
        # Merge only verified, complete parquet parts; final publication is atomic.
        for split in (*PARTITIONS, 'family_test', 'quality_quarantine'):
            sources = [chunks / record['parts'][split]['name'] for record in records
                       if split in record['parts']]
            if not sources:
                continue
            destination = parts / (split + '.parquet')
            temporary = destination.with_suffix('.parquet.tmp')
            writer = None
            try:
                for path in sources:
                    with pq.ParquetFile(path) as part:
                        if writer is None:
                            writer = pq.ParquetWriter(temporary, part.schema_arrow, compression='zstd')
                        for batch in part.iter_batches(batch_size=32768):
                            writer.write_batch(batch)
                writer.close()
                writer = None
                if pq.ParquetFile(temporary).metadata.num_rows != counts[split]:
                    raise ValueError('Merged canonical chunk row count mismatch')
                temporary.replace(destination)
            finally:
                if writer is not None:
                    writer.close()
        if protocol != 'main' and counts['family_test']:
            # Family test replaces the internal held-out set; remains real and unaugmented.
            state['family_test'] = str(parts / 'family_test.parquet')
        state.update(canonical_complete=True, split_counts=dict(counts), ton_day_map=day_map,
                     split_policy=split_provenance(day_map, policy=split_policy),
                     canonical_fingerprints={p.name:data._fingerprint(p) for p in parts.glob('*.parquet')})
        if protocol != 'main':
            state['split_policy']['hikari_credential_collisions'] = (
                'Identical held-credential observations: benign to family_test; '
                'noncredential attacks quarantine; 2021 and 2022 grouped together')
        pd.DataFrame([dict(split=s,source_dataset=src,label=lab,rows=n) for (s,src,lab),n in census.items()]).to_csv(output/'split_counts.csv',index=False)
        category_rows=[dict(split=s,source_dataset=src,label=lab,attack_category=c,attack_family=f,rows=n)
                       for (s,src,lab,c,f),n in category_census.items()]
        pd.DataFrame(category_rows).to_csv(output/'category_coverage.csv',index=False)
        pd.DataFrame([dict(split=s,source_dataset=src,label=lab,feature=f,missing=n,rows=census[s,src,lab],
                          fraction=n/census[s,src,lab],measurement='canonical_null_before_engineering')
                      for (s,src,lab,f),n in missing_census.items()]).to_csv(output/'missingness_by_source_class.csv',index=False)
        quarantined=[dict(row,reason='nonbinary_or_unknown_label' if row['label'] not in ('0','1')
                          else 'unsafe_or_ambiguous_group') for row in category_rows if row['split']=='quarantine']
        pd.DataFrame(quarantined,columns=['split','source_dataset','label','attack_category','attack_family','rows','reason']).to_csv(output/'quarantine.csv',index=False)
        if quality_reader is not None:
            quality_rows=[dict(source_dataset=src,label=lab,attack_category=cat,attack_family=fam,
                               reason=reason,rows=n)
                          for (src,lab,cat,fam,reason),n in quality_census.items()]
            pd.DataFrame(quality_rows,columns=['source_dataset','label','attack_category','attack_family','reason','rows']).to_csv(
                output/'quality_quarantine.csv',index=False)
            input_rows=sum(counts.values())
            quarantined_rows=int(counts.get('quality_quarantine',0))
            data._json(output/'repair_ledger.json',dict(
                policy=quality['policy'],manifest=quality,labels_modified=0,
                counts=dict(input=input_rows,retained=input_rows-quarantined_rows,
                            quarantined=quarantined_rows),
                quarantine=quality_rows,
                decisions=quality_reader.manifest.get('counts',{}),
                limitations=['Quarantine is reversible; original inputs are unchanged.',
                             'Quality manifest raw-label coverage may be narrower than its canonical census.']))
            quality_reader.close()
        coverage=pd.DataFrame(category_rows)
        family_splits=coverage.groupby(['attack_family','split'],observed=True).rows.sum().unstack(fill_value=0)
        missing={name:[str(f) for f,row in family_splits.iterrows() if row.get('train',0)>0 and row.get(name,0)==0]
                 for name in ('selection','calibration','validation','test')}
        data._json(output/'coverage.json',dict(categories=category_rows,missing_training_family_coverage=missing,
                   excluded_rows={s:int(n) for s,n in counts.items() if s not in PARTITIONS and s!='family_test'},
                   quality_quarantine_rows=int(counts.get('quality_quarantine',0)),
                   quality_manifest=quality,
                   holdout_family='credentials' if protocol!='main' else None,
                   unsupported_source_evaluation=['UNSW remains training-only; no independent capture/session provenance'],
                   grouping_limitation='Source exports are not necessarily independent physical captures'))
        data._json(manifest_path,state)
    for name, fingerprint in state['canonical_fingerprints'].items():
        if data._fingerprint(parts/name) != fingerprint:
            raise ValueError('Canonical split artifact changed: '+name)
    if role_policy in dev_role_policies:
        role_counts=pd.read_csv(output/'split_counts.csv')
        labels=pd.to_numeric(role_counts.label,errors='coerce')
        selection_labels=set(labels[role_counts.split.eq('selection') & role_counts.rows.gt(0)].dropna())
        calibration_labels=set(labels[role_counts.split.eq('calibration') & role_counts.rows.gt(0)].dropna())
        if not {0,1}.issubset(selection_labels) or 0 not in calibration_labels:
            raise ValueError('Development coverage requires selection attacks and benign, and calibration benign; provide independent groups rather than splitting rows')
    artifact = output/'preprocessor.joblib'
    pre_manifest = output/'preprocessor.json'
    from data.scapy.utils.context import build_context_index, with_context
    def input_batches(path):
        def batches():
            with pq.ParquetFile(path) as file:
                for batch in file.iter_batches(batch_size=32768): yield batch.to_pandas()
        if not include_context: return batches()
        index=build_context_index(path,output/'context'/(path.stem+'.sqlite'))
        return with_context(batches(),index)
    if not artifact.exists() or not pre_manifest.exists():
        pipeline=StreamingPreprocessor(include_context=include_context,log_byte_features=True,counter_reliability=True,scaling=scaling,extra_numeric=tuple(extra_numeric)).fit_batches(input_batches(parts/'train.parquet'))
        if feature_set != 'full' or drop_ports or not missing_indicators:
            from .feature_engineering.pipeline import SelectedPreprocessor
            pipeline=SelectedPreprocessor(pipeline,feature_set=feature_set,drop_ports=drop_ports,missing_indicators=missing_indicators)
        temporary=artifact.with_suffix('.joblib.tmp'); joblib.dump(pipeline,temporary); temporary.replace(artifact)
        data._json(pre_manifest,dict(model_features=list(pipeline.get_feature_names_out()),feature_profile='reliable_log_bytes',include_context=include_context,
                  scaling=scaling,drop_ports=drop_ports,missing_indicators=missing_indicators,
                  robust_quantile_sample_cap=100000,robust_quantile_seed=42,signature=signature,training_rows=pipeline.training_rows_,artifact_sha256=data._hash(artifact)))
    saved_preprocessor=json.loads(pre_manifest.read_text())
    if saved_preprocessor['signature'] != signature or saved_preprocessor.get('artifact_sha256') != data._hash(artifact):
        raise ValueError('Preprocessor provenance mismatch')
    pipeline=joblib.load(artifact)
    names=list(pipeline.get_feature_names_out())
    from .utils.ambiguity import build_registry, AmbiguityReader, FLAGS
    ambiguity_dir=output/'ambiguity'; ambiguity_dir.mkdir(exist_ok=True)
    training_registry=ambiguity_dir/'training.sqlite'
    ambiguity_training=build_registry(parts/'train.parquet',training_registry,
        feature_set=feature_set,drop_ports=drop_ports,usage='training')
    ambiguity_partitions={}
    features=output/'features'; features.mkdir(exist_ok=True)
    for path in (parts/(split+'.parquet') for split in (*PARTITIONS,'family_test')):
        if not path.exists(): continue
        own_registry=training_registry if path.stem=='train' else ambiguity_dir/(path.stem+'.sqlite')
        own=ambiguity_training if path.stem=='train' else build_registry(path,own_registry,
            feature_set=feature_set,drop_ports=drop_ports,usage='evaluation_diagnostic')
        ambiguity_partitions[path.stem]=dict(registry=str(own_registry),manifest=own)
        destination=features/path.name
        saved_feature=state.get('features',{}).get(path.name)
        if saved_feature is not None:
            if not destination.exists() or data._fingerprint(destination) != saved_feature:
                raise ValueError('Feature cache changed: '+str(destination))
            continue
        if destination.exists():
            raise ValueError('Unrecognized feature cache: '+str(destination))
        writer=None; context_sources=Counter(); ambiguity_counts=Counter()
        try:
            with AmbiguityReader(training_registry,training=True) as known, AmbiguityReader(own_registry) as diagnostic:
                for frame in input_batches(path):
                    if include_context:
                        for source,group in frame.groupby('source_dataset',dropna=False,observed=True):
                            context_sources[str(source),'rows']+=len(group)
                            context_sources[str(source),'context_rows']+=int(group['ctx_recent_connections'].notna().sum())
                    values=pipeline.transform(frame)
                    columns={n:pa.array(values[:,j]) for j,n in enumerate(names)}
                    columns.update({n:pa.array(frame[n]) for n in data.META})
                    if 'timestamp' in frame:
                        columns['timestamp']=pa.array(frame['timestamp'], type=pa.string())
                    for flag,reader in zip(FLAGS,(known,diagnostic)):
                        flags=reader.flags(frame)
                        columns[flag]=pa.array(flags,type=pa.bool_())
                        ambiguity_counts[flag]+=int(flags.sum())
                    table=pa.table(columns)
                    if writer is None: writer=pq.ParquetWriter(destination.with_suffix('.parquet.tmp'),table.schema,compression='zstd')
                    writer.write_table(table)
            if writer is not None:
                writer.close()
                destination.with_suffix('.parquet.tmp').replace(destination)
                if pq.ParquetFile(destination).metadata.num_rows != pq.ParquetFile(path).metadata.num_rows:
                    raise ValueError('Feature row count differs from canonical input')
                state.setdefault('features',{})[path.name]=data._fingerprint(destination)
                state.setdefault('ambiguity_counts',{})[path.stem]=dict(ambiguity_counts)
                if include_context:
                    state.setdefault('context_source_counts',{})[path.stem]=[
                        dict(source_dataset=s,rows=context_sources[s,'rows'],context_rows=context_sources[s,'context_rows'],
                             unavailable_rows=context_sources[s,'rows']-context_sources[s,'context_rows'])
                        for s in sorted({s for s,_ in context_sources})]
                data._json(manifest_path,state)
        except BaseException:
            if writer is not None: writer.close()
            raise
    if include_context:
        availability={}
        for path in sorted((output/'context').glob('*.json')):
            info=json.loads(path.read_text(encoding='utf-8'))
            availability[path.stem]={key:info[key] for key in ('source_rows','context_rows','unavailable_rows')}
        data._json(output/'context_availability.json',dict(partitions=availability,by_source=state.get('context_source_counts',{}),
            limitations='Only verified capture sources and rows with usable timestamps, duration, source identity and protocol receive flow history; packet context is unavailable. Augmented rows have no context.'))
    ambiguity_manifest=output/'ambiguity.json'
    data._json(ambiguity_manifest,dict(training_registry=str(training_registry),training=ambiguity_training,
        partitions=ambiguity_partitions,flag_counts=state.get('ambiguity_counts',{}),
        annotation_columns=list(FLAGS),labels_modified=0,rows_removed=0,
        limitation=ambiguity_training['limitation']))
    counts=data._census(features/'train.parquet')
    from .utils.cic_audit import label_policy
    source_census=pd.read_csv(output/'split_counts.csv')
    policy=label_policy(source_census.source_dataset)
    data._json(output/'label_policy.json',policy)
    weights,benign,audit=data.training_weights(counts,policy=weighting,attack_share=attack_share,
                                             family_policy=family_policy,support_floor=support_floor)
    captures=data._census(features/'train.parquet',by_capture=True)
    capture_weights=data.capture_factors(captures, policy=capture_balance)
    concentration=data.weight_concentration_audit(captures,weights,capture_weights)
    data._json(output/'weight_concentration.json',concentration)
    capture_audit=[dict(source_dataset=s,label=y,attack_family=f,rows=n,
                        multiplier=capture_weights.get(data._key(s,y,f),1.))
                   for (s,y,f),n in captures.items()]
    pd.DataFrame(capture_audit).to_csv(output/'capture_weights.csv',index=False)
    evaluations={s:str(features/(s+'.parquet')) for s in ('validation','test')}
    if role_policy in dev_role_policies:
        evaluations={s:str(features/(s+'.parquet')) for s in ('selection','calibration','test')}
        evaluations['validation']=evaluations['selection']
    evaluations['unseen_test']=str(features/('family_test.parquet' if protocol!='main' else 'diagnostic.parquet'))
    from data.scapy.utils.context import CONTEXT_COLUMNS
    config=dict(protocol=protocol,feature_profile='reliable_log_bytes',feature_set=feature_set,
                family_policy=family_policy,support_floor=support_floor,capture_balance=capture_balance,
                drop_ports=drop_ports,missing_indicators=missing_indicators,scaling=scaling,role_policy=role_policy,
                context_requirements=dict(enabled=include_context,window_seconds=60,
                    source_policy='verified_capture_flow_context_v1',columns=list(CONTEXT_COLUMNS),
                    ordering='earlier completed flows within the same verified capture',
                    packet_context_available=False),
                output_dir=str(output),model_features=names,
                preprocessor_path=str(artifact),preprocessor_manifest_path=str(pre_manifest),training_files={'R':str(features/'train.parquet')},
                evaluation_files=evaluations,external_test_file=str(features/'external_test.parquet'),
                real_group_weights=weights,real_capture_factors=capture_weights,
                benign_source_weights=benign,weight_audit=audit,signature=signature,
                seed=42,read_batch_size=32768,shuffle_rows=262144,per_source_fpr=True,evaluation_group='source',
                label_policy_version=policy['version'],label_policy=policy,
                split_provenance=state['split_policy'],
                training_settings=dict(learning_rate=.0003,selection_metric='macro_recall'),
                training_rows={'R':pq.ParquetFile(features/'train.parquet').metadata.num_rows},
                evaluation_rows={s:pq.ParquetFile(p).metadata.num_rows for s,p in evaluations.items()},
                real_benign_rows=sum(n for (_,y,_),n in counts.items() if y==0))
    if role_policy in dev_role_policies:
        config.update(selection_policy=selection_policy,
                      protocol_version=(8 if role_policy == 'coverage_v8'
                                        else 7 if role_policy == 'coverage_v7'
                                        else 6 if role_policy == 'coverage_v6'
                                        else 5 if role_policy == 'coverage_v5'
                                        else 4 if role_policy == 'selection_calibration_v4' else 3),
                      selection_file=evaluations['selection'],calibration_file=evaluations['calibration'])
    config['leave_unsw_out']=leave_unsw_out
    if leave_unsw_out:
        config['development_source_test_file']=str(features/'development_source_test.parquet')
    config['ambiguity_manifest_path']=str(ambiguity_manifest)
    config['ambiguity_manifest_sha256']=data._hash(ambiguity_manifest)
    data._json(output/'config.json',config)
    pd.DataFrame(audit).to_csv(output/'training_weights.csv',index=False)
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/preProcessing/outputs/generalization_v2/combined'))
    parser.add_argument('--hikari',type=Path,default=Path.home()/'Downloads/ALLFLOWMETER_HIKARI2022.csv')
    parser.add_argument('--pdmfc',type=Path,default=Path.home()/'Downloads/labeled_cicflow_genelen.csv')
    parser.add_argument('--old-only',action='store_true')
    parser.add_argument('--protocol',choices=('main','credentials_holdout'),default='main')
    parser.add_argument('--weighting',choices=('legacy','equal_dataset'),default='equal_dataset')
    parser.add_argument('--family-policy',choices=('sqrt','equal','guarded_equal'),default='guarded_equal')
    parser.add_argument('--support-floor',type=int,default=100)
    parser.add_argument('--augmentation-cap',type=int,default=5000)
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--recovery',action='store_true',help='Unimplemented legacy recovery flag; use --role-policy coverage_v5 instead')
    parser.add_argument('--feature-set',choices=('full','common'),default='full')
    parser.add_argument('--drop-ports',action='store_true')
    parser.add_argument('--no-missing-indicators',action='store_true')
    parser.add_argument('--scaling',choices=('standard','robust'),default='standard')
    parser.add_argument('--role-policy',choices=('legacy','selection_calibration_v3','selection_calibration_v4','coverage_v5','coverage_v6','coverage_v7','coverage_v8'),default='selection_calibration_v3')
    parser.add_argument('--numeric-clip',choices=('10','none'),default='10')
    parser.add_argument('--leave-unsw-out',action='store_true',help='Reserve all UNSW as a development source-transfer diagnostic')
    parser.add_argument('--reuse-canonical-from',type=Path,help='Copy verified unchanged cleaned-input prefix chunks into a fresh output')
    parser.add_argument('--rebuild-from-canonical',type=Path,default=None,help='Repartition existing verified canonical parquets under --role-policy and refit/transform features')
    parser.add_argument('--extra-canonical',nargs='*',type=Path,default=None,help='Additional verified canonical .parquet files or directories to include with --rebuild-from-canonical')
    parser.add_argument('--architecture',choices=('mlp','residual_mlp'),default='mlp')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--attack-share',type=float,default=None,help='Optional training loss share, e.g. 0.7; never resamples tests')
    parser.add_argument('--evaluate-external',action='store_true',help='Score PDMFC only after final configuration is frozen')
    parser.add_argument('--experiment',choices=tuple(data.EXPERIMENTS),default='raw+scapy+aug')
    parser.add_argument('--include-litnet',action='store_true',help='Separate attack-only training ablation; no source FPR claim')
    parser.add_argument('--include-context',action='store_true',help='Use verified capture-local trailing flow context')
    parser.add_argument('--quality-manifest',type=Path,default=None,help='Verified data quality curation manifest')
    parser.add_argument('--selection-policy',choices=('low_fpr_v3','shared_cutoff_v4'),default=None,help='Model selection policy override')
    args=parser.parse_args()
    with writer_lock(args.output.parent):
        run(args)


def _resolve_extra_canonical_paths(extra_canonical):
    """Expand extra canonical .parquet files or directories deterministically."""
    if not extra_canonical:
        return []
    paths = [extra_canonical] if isinstance(extra_canonical, (str, Path)) else list(extra_canonical)
    resolved = []
    for item in paths:
        target = Path(item).resolve()
        if target.is_dir():
            resolved.extend(sorted(p for p in target.rglob('*.parquet') if p.is_file()))
        elif target.is_file():
            resolved.append(target)
        else:
            raise FileNotFoundError(f'Extra canonical path not found: {target}')
    return list(dict.fromkeys(resolved))


def rebuild_from_canonical(source_dir, output_dir, *, policy='coverage_v6', seed=42, batch_size=131072, extra_canonical=None):
    """Repartition verified canonical splits under a new split policy and fit/transform features on train only."""
    from .utils.splits import assign_splits, build_ton_day_map, split_development, split_provenance

    src_root = Path(source_dir).resolve()
    src_canonical = src_root / 'canonical'
    source_splits = [src_canonical / f'{s}.parquet' for s in ('train', 'selection', 'calibration', 'test', 'diagnostic', 'external_test') if (src_canonical / f'{s}.parquet').is_file()]
    if not source_splits:
        raise ValueError(f'No source canonical parquets found in {src_canonical}')
    extra_paths = _resolve_extra_canonical_paths(extra_canonical)
    source_splits.extend(extra_paths)

    out = Path(output_dir).resolve()
    if out == src_root:
        raise ValueError('Output directory must differ from source directory')
    parts = out / 'canonical'
    features = out / 'features'
    parts.mkdir(parents=True, exist_ok=True)
    features.mkdir(parents=True, exist_ok=True)

    days = Counter()
    for path in source_splits:
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=batch_size, columns=['source_dataset', 'timestamp']):
                tbl = pa.Table.from_batches([batch])
                src_col = (
                    tbl.column('source_dataset')
                    .to_pandas()
                    .astype(str)
                    .str.replace('\\', '/', regex=False)
                    .str.lower()
                )
                ton_mask = src_col.str.contains(r'processed_network_dataset|ton[-_ ]?iot', regex=True).to_numpy()
                if ton_mask.any():
                    ts = tbl.column('timestamp').filter(pa.array(ton_mask))
                    parsed = pd.to_datetime(ts.to_pandas(), utc=True, format='mixed', errors='coerce')
                    days.update(parsed.dt.strftime('%Y-%m-%d').dropna().value_counts().to_dict())
    day_map = build_ton_day_map(days, policy=policy) if days else {}

    feature_splits = ('train', 'selection', 'calibration', 'test', 'diagnostic', 'external_test')
    canonical_splits = feature_splits + ('quarantine',)
    base_schema = pq.read_schema(source_splits[0]).remove_metadata()
    writers = {}
    split_counts = Counter()
    split_source_counts = Counter()
    try:
        for path in source_splits:
            with pq.ParquetFile(path) as file:
                for batch in file.iter_batches(batch_size=batch_size):
                    frame = batch.to_pandas()
                    assigned = assign_splits(frame, ton_day_map=day_map, seed=seed, policy=policy)
                    dev = split_development(frame, assigned, ton_day_map=day_map, seed=seed, policy=policy)
                    for split_name, grp in frame.groupby(dev, observed=True, sort=False):
                        split_key = str(split_name)
                        split_counts[split_key] += len(grp)
                        for (src, lab), cnt in grp.groupby(['source_dataset', 'label'], dropna=False, observed=True).size().items():
                            split_source_counts[(split_key, str(src), int(lab))] += int(cnt)
                        if split_key not in canonical_splits:
                            continue
                        table = pa.Table.from_pandas(grp[base_schema.names], schema=base_schema, preserve_index=False)
                        if split_key not in writers:
                            writers[split_key] = pq.ParquetWriter(
                                parts / f'{split_key}.parquet.tmp', base_schema, compression='zstd'
                            )
                        writers[split_key].write_table(table)
    finally:
        for writer in writers.values():
            writer.close()

    for split_key in list(writers):
        tmp_path = parts / f'{split_key}.parquet.tmp'
        final_path = parts / f'{split_key}.parquet'
        tmp_path.replace(final_path)

    def _canonical_batches(path):
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=32768):
                yield batch.to_pandas()

    pipeline = StreamingPreprocessor(
        include_context=False, log_byte_features=True, counter_reliability=True, scaling='standard'
    ).fit_batches(_canonical_batches(parts / 'train.parquet'))
    names = list(pipeline.get_feature_names_out())
    artifact = out / 'preprocessor.joblib'
    tmp_art = artifact.with_suffix('.joblib.tmp')
    joblib.dump(pipeline, tmp_art)
    tmp_art.replace(artifact)
    pre_manifest = out / 'preprocessor.json'
    data._json(pre_manifest, dict(
        model_features=names, feature_profile='reliable_log_bytes', include_context=False,
        scaling='standard', drop_ports=False, missing_indicators=True,
        training_rows=pipeline.training_rows_, artifact_sha256=data._hash(artifact),
    ))

    feature_fingerprints = {}
    for split_key in feature_splits:
        canon_path = parts / f'{split_key}.parquet'
        if not canon_path.exists():
            continue
        dest = features / f'{split_key}.parquet'
        tmp_dest = dest.with_suffix('.parquet.tmp')
        writer = None
        try:
            for frame in _canonical_batches(canon_path):
                values = pipeline.transform(frame)
                cols = {n: pa.array(values[:, j]) for j, n in enumerate(names)}
                cols.update({n: pa.array(frame[n]) for n in data.META})
                if 'timestamp' in frame:
                    cols['timestamp'] = pa.array(frame['timestamp'], type=pa.string())
                table = pa.table(cols)
                if writer is None:
                    writer = pq.ParquetWriter(tmp_dest, table.schema, compression='zstd')
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        if tmp_dest.exists():
            tmp_dest.replace(dest)
            feature_fingerprints[dest.name] = data._fingerprint(dest)

    pd.DataFrame(
        [dict(split=s, source_dataset=src, label=lab, rows=cnt) for (s, src, lab), cnt in sorted(split_source_counts.items())]
    ).to_csv(out / 'split_counts.csv', index=False)
    state = dict(
        rebuilt_from=str(src_root),
        extra_canonical=[str(p) for p in extra_paths],
        policy=policy,
        ton_day_map=day_map,
        split_counts=dict(split_counts),
        split_policy=split_provenance(day_map, seed=seed, policy=policy),
        features=feature_fingerprints,
    )
    data._json(out / 'preparation.json', state)
    print(f'Rebuilt canonical + features ({policy}) -> {out}: {dict(split_counts)}', flush=True)
    return state


def run(args):
    if getattr(args, 'recovery', False):
        raise NotImplementedError('--recovery workflow is not implemented; use --role-policy coverage_v5 instead')
    if getattr(args, 'rebuild_from_canonical', None) is not None:
        rebuild_from_canonical(
            args.rebuild_from_canonical,
            args.output,
            policy=getattr(args, 'role_policy', 'coverage_v6'),
            seed=getattr(args, 'seed', 42),
            extra_canonical=getattr(args, 'extra_canonical', None),
        )
        return
    config=prepare(args.output,args.hikari,args.pdmfc,not args.old_only,args.protocol,args.weighting,args.feature_set,args.attack_share,getattr(args,'include_litnet',False),
        include_context=getattr(args,'include_context',False),drop_ports=getattr(args,'drop_ports',False),
        missing_indicators=not getattr(args,'no_missing_indicators',False),scaling=getattr(args,'scaling','standard'),
        role_policy=getattr(args,'role_policy','legacy'),leave_unsw_out=getattr(args,'leave_unsw_out',False),
        family_policy=getattr(args,'family_policy','sqrt'),support_floor=getattr(args,'support_floor',100),
        reuse_canonical_from=getattr(args,'reuse_canonical_from',None),
        quality_manifest=getattr(args,'quality_manifest',None),
        selection_policy=getattr(args,'selection_policy',None))
    config['classifier_architecture']=args.architecture
    config['training_settings']['seed']=args.seed
    config['seed']=args.seed
    config['augmentation_cap']=getattr(args,'augmentation_cap',5000)
    config['numeric_clip']=None if getattr(args,'numeric_clip','10')=='none' else 10.
    config=supplementary_inputs(config,args.experiment)
    config['experiment']=args.experiment
    if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4'):
        config.update(contract_version=3,alert_policy='classifier_only',measurement_policy='explicit_profile_v1',
                      numeric_clip=None if getattr(args,'numeric_clip','10')=='none' else 10.)
        config['classifier_weight_normalizer']=data.classifier_weight_normalizer(config,args.experiment)
    if args.train or args.evaluate_external:
        config['output_dir']=str(data.ROOT/'model/neural/output/generalization_v2'/Path(args.output).name/'runs'/(args.architecture+'_seed'+str(args.seed)+'_'+args.experiment.replace('+','_')))
        Path(config['output_dir']).mkdir(parents=True,exist_ok=True)
        data._json(Path(config['output_dir'])/'config.json',config)
        if args.train:
            training.train_novelty(config)
            training.train_experiment(config,args.experiment)
            if config.get('selection_policy') in ('low_fpr_v3','shared_cutoff_v4'):
                training.calibrate_frozen(config,args.experiment)
            training.evaluate_experiment(config,args.experiment)
            calibration=json.loads((training._directory(config,args.experiment)/'calibration.json').read_text())
            training._bundle(config,args.experiment,calibration['threshold'],calibration['novelty_threshold'],Path(config['output_dir'])/'final_model')
            data._json(Path(config['output_dir'])/'selection.json',dict(
                experiment=args.experiment,signature=training._signature(config),test_used_for_selection=False,
                criterion='Requested neural candidate, best validation checkpoint at per-source and pooled FPR budget'))
        if args.evaluate_external:
            training.evaluate_external(config,args.experiment)
    print('Prepared v2 inputs:',config['output_dir'],flush=True)


if __name__=='__main__': main()
