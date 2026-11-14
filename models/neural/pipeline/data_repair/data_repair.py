"""Controlled raw-data repair comparison. Default action prepares; --run trains.

The previously exposed benchmark is a fixed regression cohort, not new unseen
evidence. Preparation preserves it in full and never uses it for selection.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..core import data

ROOT = data.ROOT
EXPECTED_BENCHMARK_ROWS = 1117007
FIXED = dict(seed=42, tree_profile='legacy', experiment='raw',
             tree_settings=dict(max_rounds=300, patience=20),
             training_settings=dict(seed=42, max_fpr=.01))


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _identity(path):
    return dict(path=str(Path(path).resolve()), sha256=data._hash(path))


def cohort(path):
    """Bounded metadata-only identity independent of Parquet row group layout."""
    counts = Counter(); digest = hashlib.sha256(); rows = 0
    with pq.ParquetFile(path) as file:
        columns = data.META + [n for n in ('timestamp','src_ip','dst_ip','src_port','dst_port')
                               if n in file.schema_arrow.names]
        for batch in file.iter_batches(batch_size=32768, columns=columns):
            frame = batch.to_pandas()
            if not frame.label.isin([0, 1]).all():
                raise ValueError('Cohort labels must remain binary')
            # Normalize categoricals so dictionary encoding does not affect identity.
            normalized = frame.astype('string').fillna('<null>')
            digest.update(pd.util.hash_pandas_object(normalized, index=False).to_numpy().tobytes())
            counts.update((str(s), int(y)) for s,y in zip(frame.source_dataset, frame.label))
            rows += len(frame)
    return dict(rows=rows, ordered_metadata_sha256=digest.hexdigest(),
                source_class=[dict(source=s,label=y,rows=n) for (s,y),n in sorted(counts.items())])


def _same_metadata(left, right):
    # Feature caches omit endpoint fields, so compare the shared metadata contract.
    def records(path):
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=32768, columns=data.META):
                frame=batch.to_pandas().astype('string').fillna('<null>')
                yield pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()
    a=hashlib.sha256(); b=hashlib.sha256()
    for block in records(left): a.update(block)
    for block in records(right): b.update(block)
    if a.digest()!=b.digest():
        raise ValueError('Repair changed ordered labels/source/category/family metadata')


def _transform(source, destination, pipeline):
    if Path(destination).exists(): raise ValueError('Refusing to replace a feature artifact')
    names=list(pipeline.get_feature_names_out()); writer=None
    temporary=Path(destination).with_suffix('.parquet.tmp')
    try:
        with pq.ParquetFile(source) as file:
            for batch in file.iter_batches(batch_size=32768):
                frame=batch.to_pandas(); values=pipeline.transform(frame)
                if values.shape!=(len(frame),len(names)) or not np.isfinite(values).all():
                    raise ValueError('Invalid repaired feature matrix')
                metadata=data.META + [n for n in ('timestamp','evaluation_capture') if n in batch.schema.names]
                table=pa.table({**{n:pa.array(values[:,i]) for i,n in enumerate(names)},
                                **{n:batch.column(n) for n in metadata}})
                if writer is None: writer=pq.ParquetWriter(temporary,table.schema,compression='zstd')
                writer.write_table(table)
        if writer is None: raise ValueError('Empty fixed evaluation cohort')
        writer.close(); writer=None; temporary.replace(destination)
    finally:
        if writer is not None: writer.close()
        temporary.unlink(missing_ok=True)


def _recovered_batches(recovered, extras):
    from data.preProcessing.utils import dataset_pool as pool
    for original in pool.INPUTS:
        path=recovered if Path(original).resolve()==Path(pool.INPUTS[0]).resolve() else original
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=pool.BATCH_SIZE, use_threads=False):
                table=pa.Table.from_batches([batch])
                base=table.select(pool.SCHEMA.names).cast(pool.SCHEMA)
                for name in extras:
                    values=table.column(name) if name in table.column_names else pa.nulls(len(table),type=pa.float64())
                    base=base.append_column(name,values)
                yield base


def _fixed_canonical(destination, recovered, extras, evidence):
    from data.preProcessing.utils import dataset_pool as pool
    from .repair_inputs import _matched_frames
    legacy={s:data.FEATURES/(s+'.parquet') for s in ('test','unseen_test')}
    total,new_sources=pool.source_totals()
    writers={}; paths={s:destination/(s+'.parquet') for s in legacy}
    try:
        for split,table in _matched_frames(total,new_sources,set(legacy),legacy,evidence,
                input_batches=_recovered_batches(recovered,extras)):
            if split not in writers:
                writers[split]=pq.ParquetWriter(paths[split].with_suffix('.parquet.tmp'),table.schema,compression='zstd')
            writers[split].write_table(table)
        for split,writer in list(writers.items()):
            writer.close(); del writers[split]
            paths[split].with_suffix('.parquet.tmp').replace(paths[split])
            _same_metadata(paths[split],legacy[split])
    finally:
        for writer in writers.values(): writer.close()
    if cohort(paths['unseen_test'])['rows'] != EXPECTED_BENCHMARK_ROWS:
        raise ValueError('Fixed exposed benchmark must contain all 1,117,007 original rows')
    return paths


def _coverage(config):
    records={role:cohort(config['evaluation_files'][role]) for role in ('selection','calibration')}
    for role,record in records.items():
        present=defaultdict(set)
        for row in record['source_class']:
            present[data.source_group(row['source'])].add(row['label'])
        for group in ('ToN-IoT','UWF-Zeek'):
            if present.get(group)!= {0,1}:
                raise ValueError(f'{role} needs independently grouped benign and attacks for {group}')
    if Path(config['selection_file']).resolve()==Path(config['calibration_file']).resolve():
        raise ValueError('Selection and calibration must be independent roles')
    return records


def validate(output):
    """Reject changed artifacts before training, calibration, or report reuse."""
    output=Path(output); manifest=_read(output/'prepared.json')
    for identity in manifest['artifacts']:
        if _identity(identity['path']) != identity:
            raise ValueError('Frozen preparation artifact changed: '+identity['path'])
    for arm in ('baseline','candidate'):
        config=_read(output/arm/'config.json')
        if any(config.get(k)!=v for k,v in FIXED.items()):
            raise ValueError('Fixed classifier settings changed')
        if config.get('selection_policy')!='shared_cutoff_v4':
            raise ValueError('Controlled comparison requires independent v4 development roles')
    return manifest


def prepare(output, raw_root, hikari, pdmfc):
    """Recover a whole canonical source, then split, fit and freeze both arms."""
    from data.preProcessing import generalization
    from data.preProcessing.utils import dataset_pool as pool
    from data.preProcessing.utils.extended_cic import recover_extended, EXTENDED_COLUMNS
    output=Path(output).resolve()
    if (output/'prepared.json').exists(): return validate(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Incomplete/unrecognized preparation: choose a fresh output directory')
    output.mkdir(parents=True,exist_ok=True)
    recovery=output/'recovery'; recovery.mkdir()
    recovered=recovery/'cleaned_extended.parquet'
    print('Repair preparation: verify full cleaned CIC cohorts against raw records.',flush=True)
    recover_extended(pool.INPUTS[0],Path(raw_root),recovered)
    benchmark_reference=cohort(data.FEATURES/'unseen_test.parquet')
    if benchmark_reference['rows']!=EXPECTED_BENCHMARK_ROWS:
        raise ValueError('Original benchmark cohort differs from the frozen experiment requirement')
    forbidden={row['source'] for row in benchmark_reference['source_class']}
    configs={}
    for arm,extras in (('baseline',()),('candidate',tuple(EXTENDED_COLUMNS))):
        print(f'Repair preparation: {arm} grouped roles and training-only preprocessing.',flush=True)
        config=generalization.prepare(output/arm,hikari,pdmfc,role_policy='selection_calibration_v4',
            weighting='legacy',family_policy='sqrt',capture_balance='none',
            input_overrides={pool.INPUTS[0]:recovered},extra_numeric=extras,
            forbidden_development_sources=forbidden)
        config.update(FIXED)
        config['numeric_clip']=10.
        config['exposed_regression_diagnostic']=True
        configs[arm]=config
    fixed=output/'fixed_canonical'; fixed.mkdir()
    evidence=generalization._verified_evidence()
    canonical=_fixed_canonical(fixed,recovered,EXTENDED_COLUMNS,evidence)
    benchmark=cohort(canonical['unseen_test'])
    forbidden={row['source'] for row in benchmark['source_class']}
    for arm,config in configs.items():
        print(f'Repair preparation: validate {arm} development coverage and fixed evaluation cohorts.',flush=True)
        for path in (config['training_files']['R'],config['selection_file'],config['calibration_file']):
            sources={row['source'] for row in cohort(path)['source_class']}
            if forbidden & sources:
                raise ValueError('Fixed benchmark source appears in a development role: '+str(sorted(forbidden & sources)))
        _coverage(config)
        pipeline=joblib.load(config['preprocessor_path'])
        for split,path in canonical.items():
            destination=output/arm/'features'/('original_'+split+'.parquet')
            _transform(path,destination,pipeline)
            config['evaluation_files']['fixed_benchmark' if split=='unseen_test' else 'ordinary_test']=str(destination)
            config['evaluation_rows']['fixed_benchmark' if split=='unseen_test' else 'ordinary_test']=pq.ParquetFile(destination).metadata.num_rows
        config['signature']=_digest(dict(preparation=config['signature'],fixed=FIXED,
            benchmark=benchmark,ordinary=cohort(canonical['test'])))
        data._json(output/arm/'config.json',config)
    for split in ('train','selection','calibration','test','fixed_benchmark','ordinary_test'):
        def path(arm):
            c=configs[arm]
            return c['training_files']['R'] if split=='train' else c['evaluation_files'][split]
        _same_metadata(path('baseline'),path('candidate'))
    artifacts=[]
    for arm,config in configs.items():
        paths={output/arm/'config.json',Path(config['preprocessor_path']),Path(config['preprocessor_manifest_path']),
               *map(Path,config['training_files'].values()),*map(Path,config['evaluation_files'].values())}
        artifacts.extend(_identity(path) for path in sorted(paths))
    # Code is part of the frozen recipe; subsequent edits require a fresh preparation.
    from models.xgboost_final import tree_baseline
    artifacts.extend(_identity(path) for path in (Path(__file__),Path(generalization.__file__),
        ROOT/'data/preProcessing/utils/extended_cic.py',ROOT/'data/preProcessing/feature_engineering/pipeline.py',
        Path(tree_baseline.__file__)))
    recovery_manifest=Path(str(recovered)+'.manifest.json')
    if recovery_manifest.exists(): artifacts.append(_identity(recovery_manifest))
    manifest=dict(version=1,artifacts=artifacts,benchmark=benchmark,targets=dict(recall=.85,f1=.85,max_fpr=.01,min_capture_benign=1000),
        model_settings=FIXED,labels_modified=0,rows_removed=0,ambiguity_usage='diagnostic only',
        verified_repairs=['whole-source raw replay and optional CIC measurements; see recovery manifest'],
        limitations=['Fixed benchmark was previously exposed; no new unseen-generalization claim.',
            'Original ordinary test is an exposed regression diagnostic and may overlap the new training cohort.',
            'Capture names identify source exports, not proven independent physical captures.'])
    data._json(output/'prepared.json',manifest)
    print('Repair preparation: frozen manifests written; validating complete artifact hashes.',flush=True)
    (output/'REPAIR_REPORT.md').write_text(
        '# Controlled data repair preparation\n\n'
        'Prepared and validated both arms; training and benchmark evaluation have not run.\n\n'
        f'Fixed exposed benchmark: {benchmark["rows"]:,} rows, original labels and order preserved.\n'
        'Both arms use identical source cohorts, train-only preprocessing, seed 42 and the legacy '
        'XGBoost recipe (300 rounds maximum, patience 20). Candidate adds 24 optional CIC measurements.\n\n'
        'Selection and calibration use distinct grouped roles with ToN and UWF coverage. '
        'Protected benchmark source exports are excluded from all development roles. '
        'Ambiguity annotations remain diagnostic and never change labels or filter rows.\n\n'
        'No performance target is claimed before frozen evaluation. Required: recall and F1 at least '
        '85%, pooled FPR at most 1%, capture FPR at most 1% with at least 1,000 benign rows, '
        'and strict improvements in overall and dataset macro recall/F1 versus the matched baseline.\n\n'
        + '\n'.join('- '+item for item in manifest['limitations'])+'\n',encoding='utf-8')
    return validate(output)


def _score_batches(config,path,model):
    from models.xgboost_final.tree_utils import score_tree
    names=config['model_features']
    with pq.ParquetFile(path) as file:
        metadata=data.META + [n for n in ('timestamp','evaluation_capture') if n in file.schema_arrow.names]
        for batch in file.iter_batches(batch_size=32768,columns=names+metadata):
            frame=batch.to_pandas()
            yield frame,score_tree(model,frame[names].to_numpy(),names,config['numeric_clip'])


def calibrate(config, model):
    from ..core.training import select_threshold, capture_group_names
    labels=[]; scores=[]; sources=[]
    for frame,values in _score_batches(config,config['calibration_file'],model):
        labels.append(frame.label.to_numpy(dtype=np.uint8)); scores.append(values)
        sources.append(capture_group_names(frame,config,'calibration').to_numpy())
    y=np.concatenate(labels); z=np.concatenate(scores); s=np.concatenate(sources)
    threshold=select_threshold(z,y,.01)
    for source in np.unique(s[y==0]):
        mask=s==source
        threshold=max(threshold,select_threshold(z[mask],y[mask],.01))
    return dict(threshold=float(threshold),rows=len(y),budget=.01,
                policy='max pooled and per source-export benign calibration cutoff')


def evaluate(config,path,model,threshold):
    from models.base_logistic.evaluation import _count_metrics
    from ..core.training import capture_group_names
    counts=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    for frame,scores in _score_batches(config,path,model):
        codes=2*frame.label.to_numpy(dtype=np.uint8)+(scores>=threshold).astype(np.uint8)
        counts['overall','all']+=np.bincount(codes,minlength=4)
        for grouping,values in (('capture',capture_group_names(frame,config)),
                                ('dataset',frame.source_dataset.map(data.source_group))):
            for value,positions in values.groupby(values,sort=False).indices.items():
                counts[grouping,str(value)]+=np.bincount(codes[positions],minlength=4)
    result=dict(overall=_count_metrics(counts.pop(('overall','all'))),
        groups=[dict(grouping=k,value=v,**_count_metrics(n)) for (k,v),n in sorted(counts.items())])
    eligible=[r for r in result['groups'] if r['grouping']=='dataset' and r['attack_rows']]
    result['macro_recall']=float(np.mean([r['recall'] for r in eligible])) if eligible else None
    result['macro_f1']=float(np.mean([r['f1'] for r in eligible])) if eligible else None
    return result


def acceptance(baseline,candidate):
    overall=candidate['overall']; failures=[]
    for name in ('recall','f1'):
        if overall[name] is None or not np.isfinite(overall[name]) or overall[name]<.85: failures.append('overall '+name+' below 0.85 or unsupported')
    if overall['false_positive_rate'] is None or not np.isfinite(overall['false_positive_rate']) or overall['false_positive_rate']>.01:
        failures.append('pooled FPR exceeds 0.01 or lacks benign support')
    for row in candidate['groups']:
        if row['grouping']=='capture' and row['benign_rows']>=1000 and (row['false_positive_rate'] is None or not np.isfinite(row['false_positive_rate']) or row['false_positive_rate']>.01):
            failures.append('capture FPR exceeds 0.01: '+row['value'])
    for name in ('macro_recall','macro_f1'):
        if candidate[name] is None or baseline[name] is None or not np.isfinite([candidate[name],baseline[name]]).all() or candidate[name]<=baseline[name]: failures.append(name+' did not improve or unsupported')
    for name in ('recall','f1'):
        if baseline['overall'][name] is None or overall[name] is None or not np.isfinite([overall[name],baseline['overall'][name]]).all() or overall[name]<=baseline['overall'][name]: failures.append('overall '+name+' did not improve or unsupported')
    return dict(passed=not failures,failed_gates=failures,
        unsupported_captures=[r['value'] for r in candidate['groups'] if r['grouping']=='capture' and r['benign_rows']<1000])


def run(output):
    from models.xgboost_final import tree_baseline
    output=Path(output).resolve(); manifest=validate(output); reports={}
    models={}
    # Both checkpoint selections finish before either fixed benchmark is scored.
    for arm in ('baseline','candidate'):
        config=_read(output/arm/'config.json')
        print(f'Repair training: {arm}, fixed seed 42 legacy XGBoost recipe.',flush=True)
        models[arm]=tree_baseline.train_tree(config,output/arm/'tree')
    validate(output)
    for arm in ('baseline','candidate'):
        config=_read(output/arm/'config.json'); directory=output/arm/'tree'
        frozen=dict(model=_identity(models[arm]),config=_identity(output/arm/'config.json'),
                    calibration=_identity(config['calibration_file']))
        freeze=directory/'operating_point.json'
        cutoff_freeze=directory/'operating_point.freeze.json'
        if freeze.exists():
            calibration=_read(freeze)
            if calibration['inputs']!=frozen: raise ValueError('Frozen operating point changed')
            if not cutoff_freeze.exists() or _read(cutoff_freeze)!=_identity(freeze):
                raise ValueError('Frozen cutoff changed or was not committed')
        else:
            print(f'Repair calibration: {arm}, calibration-only shared cutoff.',flush=True)
            model=tree_baseline.load_tree(models[arm]); calibration=dict(inputs=frozen,**calibrate(config,model))
            data._json(freeze,calibration)
            data._json(cutoff_freeze,_identity(freeze))
        report_path=directory/'fixed_evaluation.json'
        report_freeze=directory/'fixed_evaluation.freeze.json'
        evaluation_inputs=dict(operating_point=_identity(freeze),
            benchmark=_identity(config['evaluation_files']['fixed_benchmark']),
            ordinary_test=_identity(config['evaluation_files']['ordinary_test']))
        if report_path.exists():
            report=_read(report_path)
            if report['inputs']!=evaluation_inputs: raise ValueError('Frozen evaluation inputs changed')
            if not report_freeze.exists() or _read(report_freeze)!=_identity(report_path):
                raise ValueError('Frozen evaluation report changed or was not committed')
        else:
            # The marker prevents a failed/interrupted fixed evaluation being rerun silently.
            marker=directory/'fixed_evaluation.started.json'
            if marker.exists(): raise ValueError('Fixed evaluation was interrupted; inspect its marker before further use')
            data._json(marker,evaluation_inputs)
            print(f'Repair evaluation: {arm}, one frozen fixed-benchmark and ordinary-test pass.',flush=True)
            model=tree_baseline.load_tree(models[arm])
            report=dict(inputs=evaluation_inputs,**{name:evaluate(config,config['evaluation_files'][name],model,calibration['threshold'])
                for name in ('fixed_benchmark','ordinary_test')})
            data._json(report_path,report)
            data._json(report_freeze,_identity(report_path))
        reports[arm]=report
    result=dict(acceptance=acceptance(reports['baseline']['fixed_benchmark'],reports['candidate']['fixed_benchmark']),
        arms=reports,verified_repairs=manifest['verified_repairs'],limitations=manifest['limitations'],
        ordinary_test_usage='Exposed regression diagnostic only; not an acceptance or model-selection input.')
    data._json(output/'comparison.json',result)
    (output/'REPAIR_REPORT.md').write_text(
        '# Controlled data repair result\n\n'
        + ('All required acceptance gates passed.\n\n' if result['acceptance']['passed'] else 'Acceptance gates failed; the target is not established.\n\n')
        + '\n'.join('- '+item for item in result['acceptance']['failed_gates'])
        + '\n\nComplete frozen metrics: comparison.json.\n\n'
        + '\n'.join('- '+item for item in manifest['limitations'])+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'model/neural/output/data_repair_v1')
    parser.add_argument('--raw-root',type=Path,default=Path('C:/Materials/FYDP - Datasets/raw-base'))
    parser.add_argument('--hikari',type=Path,default=Path.home()/'Downloads/ALLFLOWMETER_HIKARI2022.csv')
    parser.add_argument('--pdmfc',type=Path,default=Path.home()/'Downloads/labeled_cicflow_genelen.csv')
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--prepare',action='store_true',help='Prepare and validate only (default)')
    actions.add_argument('--run',action='store_true',help='Explicitly prepare, validate, train, calibrate and evaluate')
    args=parser.parse_args()
    try:
        prepare(args.output,args.raw_root,args.hikari,args.pdmfc)
        if args.run: run(args.output)
    except Exception as error:
        # Publish a readable blocker without replacing existing artifacts or claiming metrics.
        report=args.output/'REPAIR_REPORT.md'
        if args.output.is_dir() and not report.exists():
            report.write_text('# Controlled data repair blocked\n\n'
                +type(error).__name__+': '+str(error)+'\n\n'
                'Preparation/evaluation is incomplete. No target or repair efficacy is established. '
                'Existing artifacts were preserved. Use a fresh output for a changed preparation recipe.\n',encoding='utf-8')
        raise
    print(str(args.output/('comparison.json' if args.run else 'prepared.json')))


if __name__=='__main__': main()
