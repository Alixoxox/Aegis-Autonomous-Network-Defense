"""Generate a training-only flow-statistic augmentation supplement."""
from pathlib import Path
import sys
import argparse
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.preProcessing.utils.dataset_pool import OUTPUT, BATCH_SIZE
from data.preProcessing.utils.schema import CANONICAL_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_TRAIN = REPO_ROOT / "data/data_repair_v5/canonical/train.parquet"
D = CANONICAL_TRAIN.parent if CANONICAL_TRAIN.exists() else OUTPUT / "splits_labeled"


def _validate_donors(frame):
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Only binary-labeled real training donors are allowed")
    if (frame['label'].eq(0) & frame['attack_family'].ne('benign')).any():
        raise ValueError('Benign training donors must have benign attack_family')
    if "is_synthetic" in frame and frame["is_synthetic"].fillna(False).any():
        raise ValueError("Only real training donors are allowed")
    source = frame["source_dataset"].astype("string").fillna("").str.lower()
    if source.str.contains(r"pdmfc|scapy|synthetic|augmentation", regex=True).any():
        raise ValueError("Only real training donors are allowed")
    for column in ("split", "partition"):
        if column in frame and not frame[column].eq("train").all():
            raise ValueError("Only training partition donors are allowed")


def augment_train(input_path, output_path, report_path=None, seed=42, *, family_cap=5000,
                  preprocessor_path=None, training_registry=None, max_attempts_per_row=20,
                  numeric_clip=10., min_donors=30):
    """Augment toward the largest real attack family, bounded by donor diversity.

    Outputs contain additions only. All original training rows remain untouched.
    A frozen preprocessor checks equality in the actual model representation;
    legacy callers without one use logged, reliability-aware observed features.
    Context is unavailable for interpolations and is explicitly null for hashing.
    """
    import hashlib
    import sqlite3
    import tempfile
    from contextlib import ExitStack
    import joblib
    from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC
    from data.scapy.utils.context import CONTEXT_COLUMNS
    from models.neural.pipeline.core.inference import prepare_values
    input_path, output_path = Path(input_path), Path(output_path)
    report_path = Path(report_path) if report_path else output_path.parent / 'augmentation_report.csv'
    if isinstance(family_cap,bool) or not isinstance(family_cap,int) or family_cap<1:
        raise ValueError('family_cap must be a positive integer')
    if not isinstance(max_attempts_per_row,int) or max_attempts_per_row<1:
        raise ValueError('max_attempts_per_row must be a positive integer')
    if any(token in input_path.stem.lower() for token in ('validation','selection','calibration','test','diagnostic','holdout','unseen','external')):
        raise ValueError('Augmentation input must be an isolated training partition')
    if input_path.resolve() in {output_path.resolve(),report_path.resolve()}:
        raise ValueError('Augmentation outputs must not replace training donors')
    if output_path.resolve()==report_path.resolve(): raise ValueError('Supplement and report paths must differ')
    output_path.parent.mkdir(parents=True,exist_ok=True); report_path.parent.mkdir(parents=True,exist_ok=True)
    if output_path.exists() or report_path.exists(): raise ValueError('Augmentation output already exists')
    pipeline=joblib.load(preprocessor_path) if preprocessor_path else None
    def observation_keys(frame):
        frame=frame.copy()
        for name in CONTEXT_COLUMNS: frame[name]=np.nan
        if pipeline is not None:
            names=list(pipeline.get_feature_names_out())
            values=prepare_values(pipeline.transform(frame),names,numeric_clip)
            return [hashlib.sha256(row.tobytes()).digest() for row in values]
        observed=FlowFeatures(log_byte_features=True,counter_reliability=True).transform(frame)
        values=observed[NUMERIC].to_numpy(dtype=np.float64)
        values[np.isnan(values)]=np.nan; values[values==0]=0.
        return [hashlib.sha256(row.tobytes()+str(proto).encode()).digest()
                for row,proto in zip(values,observed.protocol)]
    rng=np.random.default_rng(seed); skip={'benign','unknown','unmapped'}
    with ExitStack() as stack:
        pf=stack.enter_context(pq.ParquetFile(input_path))
        temporary=stack.enter_context(tempfile.TemporaryDirectory(prefix='.aegis-aug-',dir=output_path.parent))
        connection=sqlite3.connect(str(Path(temporary)/'observations.sqlite'))
        stack.callback(connection.close)
        connection.execute('CREATE TABLE observations (key BLOB PRIMARY KEY) WITHOUT ROWID')
        registry=None
        if training_registry:
            from data.preProcessing.utils.ambiguity import AmbiguityReader
            registry=stack.enter_context(AmbiguityReader(training_registry,training=True))
        counts={}; excluded={}
        # Every real model observation is indexed, including other families and benign.
        for batch in pf.iter_batches(batch_size=BATCH_SIZE,use_threads=False):
            frame=batch.to_pandas(); _validate_donors(frame)
            for family,n in frame.attack_family.astype(str).value_counts().items(): counts[family]=counts.get(family,0)+int(n)
            connection.executemany('INSERT OR IGNORE INTO observations VALUES (?)',((key,) for key in observation_keys(frame)))
            if registry:
                ambiguous=registry.flags(frame)
                for family,n in frame.loc[ambiguous,'attack_family'].astype(str).value_counts().items(): excluded[family]=excluded.get(family,0)+int(n)
        connection.commit()
        largest=max((n for family,n in counts.items() if family not in skip),default=0)
        target=min(family_cap,largest)
        targets={family:n for family,n in counts.items() if family not in skip and n<target}
        a,b=CANONICAL_COLUMNS.index('duration'),CANONICAL_COLUMNS.index('psh_flag')
        candidates=CANONICAL_COLUMNS[a:b+1]+[name for name in ('fwd_ip_bytes','bwd_ip_bytes') if name in pf.schema_arrow.names]
        features=[name for name in candidates if pa.types.is_integer(pf.schema_arrow.field(name).type) or pa.types.is_floating(pf.schema_arrow.field(name).type)]
        additions=[]; reports=[]; accepted=set()
        for family,n in counts.items():
            report=dict(attack_family=family,before=n,target_total=max(n,target) if family not in skip else n,
                        requested_added=max(0,target-n) if family in targets else 0,eligible_distinct_donors=0,
                        distinct_observed_donors=0,duplicate_donor_rows=0,ambiguous_donor_rows=excluded.get(family,0),
                        diversity_limited_requested=0,synthetic_added=0,duplicate_candidate_skips=0,attempted_candidates=0,
                        reason='excluded_family' if family in skip else 'already_at_target')
            if family not in targets:
                report['skipped_added']=0; report['after']=n; reports.append(report); continue
            parts=[]
            for batch in pf.iter_batches(batch_size=BATCH_SIZE,use_threads=False):
                frame=batch.to_pandas(); frame=frame.loc[frame.attack_family.astype(str).eq(family)].copy()
                if registry and len(frame): frame=frame.loc[~registry.flags(frame)].copy()
                if len(frame): parts.append(frame)
            sub=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=pf.schema_arrow.names)
            if len(sub):
                sub['_observation_key']=observation_keys(sub)
                distinct=sub.drop_duplicates('_observation_key').copy()
                report['duplicate_donor_rows']=len(sub)-len(distinct)
                sub=distinct.reset_index(drop=True)
            report['distinct_observed_donors']=len(sub)
            groups=[]
            if len(sub):
                keys=[sub[name] for name in ('source_dataset','protocol','attack_category','attack_technique')]
                keys.append(sub[features].isna().apply(tuple,axis=1))
                groups=[np.asarray(indices) for indices in sub.groupby(keys,dropna=False,sort=False).indices.values() if len(indices)>=2]
            eligible=np.concatenate(groups) if groups else np.array([],dtype=int)
            report['eligible_distinct_donors']=len(eligible)
            effective_cap = len(eligible) if len(eligible) >= min_donors else len(eligible) * max(1, min_donors // max(1, len(eligible)))
            need = min(report['requested_added'], effective_cap) if len(eligible) >= min_donors else 0
            report['reason'] = 'too_few_distinct_compatible_donors' if len(eligible) < min_donors else 'diversity_cap' if need < report['requested_added'] else 'target_reached'
            report['diversity_limited_requested']=need
            budget=need*max_attempts_per_row; made=[]
            while len(made)<need and report['attempted_candidates']<budget:
                size=min(128,max(1,2*(need-len(made))),budget-report['attempted_candidates'])
                ia=rng.choice(eligible,size=size); ib=np.empty(size,dtype=int)
                for indices in groups:
                    pos=np.flatnonzero(np.isin(ia,indices)); starts=np.searchsorted(indices,ia[pos])
                    ib[pos]=indices[(starts+rng.integers(1,len(indices),len(pos)))%len(indices)]
                lam=rng.uniform(.05,.95,size)
                synthetic=sub.iloc[ia].drop(columns='_observation_key').reset_index(drop=True).copy()
                for name in features:
                    values=sub[name].to_numpy(dtype='float64',na_value=np.nan)
                    mixed=values[ia]+lam*(values[ib]-values[ia]); dtype=pf.schema_arrow.field(name).type
                    if pa.types.is_integer(dtype): mixed=np.rint(mixed)
                    synthetic[name]=pd.Series(pa.array(mixed,type=dtype,from_pandas=True),dtype=pd.ArrowDtype(dtype))
                for rate,left,right in (('flow_bytes_per_sec','fwd_bytes','bwd_bytes'),('flow_packets_per_sec','fwd_packets','bwd_packets')):
                    valid = synthetic[left].notna() & synthetic[right].notna() & synthetic.duration.gt(0)
                    safe_dur=np.maximum(pd.to_numeric(synthetic.duration).astype(float), 0.001)
                    calculated=(pd.to_numeric(synthetic[left]).astype(float)+pd.to_numeric(synthetic[right]).astype(float))/safe_dur
                    if rate == 'flow_packets_per_sec':
                        calculated = np.clip(calculated, 0.0, 20000.0)
                    elif rate == 'flow_bytes_per_sec':
                        calculated = np.clip(calculated, 0.0, 1.25e9)
                    synthetic[rate]=synthetic[rate].where(~valid,calculated)
                for flag in ('syn_flag', 'ack_flag', 'rst_flag', 'fin_flag', 'psh_flag'):
                    if flag in synthetic:
                        f_vals = pd.to_numeric(synthetic[flag], errors='coerce')
                        synthetic[flag] = synthetic[flag].where(f_vals.isna(), f_vals.clip(0, 1).round())
                if all(col in synthetic for col in ('packet_len_min', 'packet_len_mean', 'packet_len_max')):
                    p_min, p_mean, p_max = (pd.to_numeric(synthetic[c], errors='coerce') for c in ('packet_len_min', 'packet_len_mean', 'packet_len_max'))
                    valid_p = p_min.notna() & p_mean.notna() & p_max.notna()
                    if valid_p.any():
                        synthetic.loc[valid_p, 'packet_len_min'] = np.minimum(p_min[valid_p], p_mean[valid_p])
                        synthetic.loc[valid_p, 'packet_len_max'] = np.maximum(p_max[valid_p], p_mean[valid_p])
                if all(col in synthetic for col in ('flow_iat_min', 'flow_iat_mean', 'flow_iat_max')):
                    i_min, i_mean, i_max = (pd.to_numeric(synthetic[c], errors='coerce') for c in ('flow_iat_min', 'flow_iat_mean', 'flow_iat_max'))
                    valid_i = i_min.notna() & i_mean.notna() & i_max.notna()
                    if valid_i.any():
                        synthetic.loc[valid_i, 'flow_iat_min'] = np.minimum(i_min[valid_i], i_mean[valid_i])
                        synthetic.loc[valid_i, 'flow_iat_max'] = np.maximum(i_max[valid_i], i_mean[valid_i])
                synthetic['is_synthetic']=True
                for name in CONTEXT_COLUMNS:
                    if name in synthetic: synthetic[name]=np.nan
                hashes=observation_keys(synthetic)
                for position,key in enumerate(hashes):
                    report['attempted_candidates']+=1
                    exists=key in accepted or connection.execute('SELECT 1 FROM observations WHERE key=?',(key,)).fetchone() is not None
                    if exists:
                        report['duplicate_candidate_skips']+=1; continue
                    accepted.add(key); made.append(synthetic.iloc[[position]])
                    if len(made)>=need: break
            if made: additions.append(pd.concat(made,ignore_index=True))
            report['synthetic_added']=len(made); report['after']=n+len(made)
            if len(made)<need: report['reason']='bounded_attempts_no_more_novel_observations'
            report['skipped_added']=report['requested_added']-len(made)
            reports.append(report)
        schema=pf.schema_arrow
        if 'is_synthetic' not in schema.names: schema=schema.append(pa.field('is_synthetic',pa.bool_()))
        result=pd.concat(additions,ignore_index=True) if additions else pa.Table.from_batches([],schema=schema).to_pandas()
        table=pa.Table.from_pandas(result,schema=schema,preserve_index=False)
        pq.write_table(table,output_path.with_suffix(output_path.suffix+'.tmp'),compression='zstd')
        output_path.with_suffix(output_path.suffix+'.tmp').replace(output_path)
    report=pd.DataFrame(reports).set_index('attack_family') if reports else pd.DataFrame()
    report.to_csv(report_path.with_suffix(report_path.suffix+'.tmp'))
    report_path.with_suffix(report_path.suffix+'.tmp').replace(report_path)
    print('Augmentation rows:',len(table),'real max family:',largest,'target cap:',target,flush=True)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=D / "train.parquet")
    parser.add_argument("--output", type=Path, default=D / "train_augmented.parquet")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--family-cap',type=int,default=5000)
    parser.add_argument('--preprocessor',type=Path)
    parser.add_argument('--training-registry',type=Path)
    parser.add_argument('--numeric-clip',choices=('10','none'),default='10')
    parser.add_argument('--min-donors',type=int,default=30)
    args = parser.parse_args()
    augment_train(args.input, args.output, args.report, args.seed,family_cap=args.family_cap,
                  preprocessor_path=args.preprocessor,training_registry=args.training_registry,
                  numeric_clip=None if args.numeric_clip=='none' else 10.,
                  min_donors=args.min_donors)


if __name__ == "__main__":
    main()
