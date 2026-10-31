"""Read-only feature/schema diagnostics; writes only to this audit directory."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
import csv
import importlib.util
import itertools
import json
from collections import Counter, defaultdict
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC

OUT = Path(__file__).resolve().parent
BASE = ROOT / 'data/preProcessing/outputs'
FEATURES = BASE / 'general/features'
RAW = Path(r'C:\Materials\FYDP - Datasets\attacker')
MODEL = ROOT / 'model/neural/output/main'
P = joblib.load(MODEL / 'final_model/preprocessor.joblib')
CONTRACT = json.loads((MODEL / 'final_model/contract.json').read_text())
NAMES = CONTRACT['model_features']
RNG = np.random.default_rng(871)
REPORT = {}

def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')

def stats_rows(values, prefix):
    rows = []
    for name in values.columns:
        a = pd.to_numeric(values[name], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        good = a[np.isfinite(a)]
        if len(good):
            q = np.quantile(good, [0, .01, .25, .5, .75, .99, 1])
            rows.append(dict(prefix, feature=name, n=len(a), observed=len(good), mean=good.mean(),
                             std=good.std(), **dict(zip(('min','p01','p25','p50','p75','p99','max'), q))))
        else:
            rows.append(dict(prefix, feature=name, n=len(a), observed=0))
    return rows

def reservoir_add(current, frame, limit=6000):
    keys = RNG.random(len(frame))
    frame = frame.copy()
    frame['_priority'] = keys
    joined = pd.concat([current, frame], ignore_index=True) if current is not None else frame
    if len(joined) > limit:
        joined = joined.nsmallest(limit, '_priority')
    return joined

def source_group(s):
    s = str(s)
    if 'HIKARI' in s: return 'HIKARI-2021'
    if 'dapt2020' in s: return 'DAPT2020'
    if 'Network_dataset_' in s: return 'ToN-IoT'
    if 'cic-2017' in s: return 'CIC-IDS2017'
    if 'cic-2018' in s: return 'CIC-IDS2018'
    if 'UWF-' in s: return 'UWF-ZeekData'
    if 'nb15' in s.lower(): return 'UNSW-CIC'
    return 'LITNET-2020'

def clean_diagnostics():
    missing, counts, canonical_stats, feature_stats, examples, consistency = [], [], [], [], [], []
    for ds in ('HIKARI-2021', 'DAPT2020'):
        f = pq.ParquetFile(BASE / 'cleaning-new' / ds / (ds + '.parquet'))
        for j,n in enumerate(f.schema_arrow.names):
            missing.append(dict(dataset=ds, column=n, rows=f.metadata.num_rows,
                nulls=sum(f.metadata.row_group(i).column(j).statistics.null_count for i in range(f.num_row_groups))))
        buckets = {}
        all_counts = Counter()
        relations = Counter()
        for batch in f.iter_batches(batch_size=32768, use_threads=False):
            df = batch.to_pandas()
            all_counts.update(zip(df.label.astype(str), df.attack_category.astype(str)))
            num = df.select_dtypes(include='number').astype(float)
            dur = num.duration.to_numpy()
            pkts = (num.fwd_packets + num.bwd_packets).to_numpy()
            rate = num.flow_packets_per_sec.to_numpy()
            mean = num.flow_iat_mean.to_numpy()
            iatmax = num.flow_iat_max.to_numpy()
            positive = np.isfinite(dur) & (dur > 0)
            relations['rows'] += len(df)
            relations['positive_duration'] += positive.sum().item()
            valid = positive & np.isfinite(rate) & (pkts > 0)
            relations['rate_checkable'] += valid.sum().item()
            relations['rate_times_duration_equals_packets_rtol_1e-4'] += np.isclose(rate[valid]*dur[valid],pkts[valid],rtol=1e-4,atol=1e-4).sum().item()
            valid = positive & np.isfinite(mean) & (pkts > 1)
            relations['iat_checkable'] += valid.sum().item()
            relations['mean_iat_times_nminus1_equals_duration_rtol_1e-3'] += np.isclose(mean[valid]*(pkts[valid]-1),dur[valid],rtol=1e-3,atol=1e-5).sum().item()
            relations['iat_max_gt_duration_plus_1ms'] += np.count_nonzero(iatmax > dur + .001).item()
            for label, group in df.groupby('label'):
                buckets[int(label)] = reservoir_add(buckets.get(int(label)), group)
        for (label, cat), n in sorted(all_counts.items()):
            counts.append(dict(dataset=ds,label=label,category=cat,rows=n))
        consistency.append(dict(dataset=ds, **relations))
        for label, sample in buckets.items():
            sample = sample.drop(columns=['_priority'])
            engineered = FlowFeatures().transform(sample)
            canonical_stats.extend(stats_rows(engineered[NUMERIC], dict(dataset=ds,label=label,scope='uniform_priority_reservoir_max_6000_per_class')))
            feats = P.transform(sample)
            feat_df = pd.DataFrame(feats, columns=NAMES)
            feature_stats.extend(stats_rows(feat_df.iloc[:,:30], dict(dataset=ds,label=label,scope='uniform_priority_reservoir_max_6000_per_class')))
            for j in range(min(4,len(sample))):
                examples.append(dict(dataset=ds, label=label, canonical=sample.iloc[j].to_dict(),
                    engineered=engineered.iloc[j].to_dict(), feature_vector=dict(zip(NAMES,feats[j].tolist())),
                    float32_numeric_clipped=dict(zip(NAMES,np.column_stack([np.clip(feats[:,:30],-10,10),feats[:,30:]]).astype('float32')[j].tolist()))))
        print('Clean scan complete',ds,f.metadata.num_rows,flush=True)
    pd.DataFrame(missing).to_csv(OUT/'clean_missing.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'clean_label_counts.csv',index=False)
    pd.DataFrame(canonical_stats).to_csv(OUT/'canonical_sample_distributions.csv',index=False)
    pd.DataFrame(feature_stats).to_csv(OUT/'scaled_sample_distributions.csv',index=False)
    pd.DataFrame(consistency).to_csv(OUT/'canonical_consistency.csv',index=False)
    save_json('example_vectors.json',examples)

def raw_headers_and_alignment():
    spec=importlib.util.spec_from_file_location('audit_normalize',ROOT/'data/preProcessing/2-nomalize.py')
    normalizer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(normalizer)
    prefixes=[]
    for ds,path,kind in [('HIKARI-2021',RAW/'HIKARI2021.csv/ALLFLOWMETER_HIKARI2021.csv','hikari2021'),
                         ('DAPT2020',RAW/'dapt2020/dapt2020-main-csv/csv/enp0s3-public-thursday.pcap_Flow.csv','dapt2020'),
                         ('ToN-IoT',RAW/'TON_IOT/Processed_Network_dataset/Network_dataset_1.csv','ton-iot')]:
        with path.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.reader(stream)
            header=next(reader)
            rows=list(itertools.islice(reader,5))
        prefixes.append(dict(dataset=ds,path=str(path),header=header,prefix_rows=rows,
                             mapping=normalizer.create_column_map(header,kind)))
    save_json('raw_prefixes_and_mapping.json',prefixes)
    # Full thin-column HIKARI label census and retained canonical equality.
    rawpath=RAW/'HIKARI2021.csv/ALLFLOWMETER_HIKARI2021.csv'
    select=['Label','traffic_category','flow_duration','fwd_pkts_tot','bwd_pkts_tot','flow_iat.avg','flow_iat.std','flow_iat.max','flow_iat.min']
    raw=pcsv.read_csv(rawpath,convert_options=pcsv.ConvertOptions(include_columns=select))
    clean=pq.read_table(BASE/'cleaning-new/HIKARI-2021/HIKARI-2021.parquet',columns=['label','attack_category','duration','fwd_packets','bwd_packets','flow_iat_mean','flow_iat_std','flow_iat_max','flow_iat_min'])
    pairs=[('Label','label',1),('flow_duration','duration',1),('fwd_pkts_tot','fwd_packets',1),('bwd_pkts_tot','bwd_packets',1),
           ('flow_iat.avg','flow_iat_mean',1e-6),('flow_iat.std','flow_iat_std',1e-6),('flow_iat.max','flow_iat_max',1e-6),('flow_iat.min','flow_iat_min',1e-6)]
    alignment=dict(raw_rows=len(raw),clean_rows=len(clean),columns=[])
    if len(raw)==len(clean):
        for rn,cn,factor in pairs:
            x=raw[rn].to_numpy().astype(float)*factor
            y=clean[cn].to_numpy().astype(float)
            alignment['columns'].append(dict(raw=rn,canonical=cn,scaling=factor,checked=len(x),mismatches=int(np.count_nonzero(~np.isclose(x,y,rtol=1e-12,atol=1e-12,equal_nan=True)))))
    grouped=raw.select(['Label','traffic_category']).group_by(['Label','traffic_category']).aggregate([('Label','count')])
    alignment['raw_label_category_counts']=grouped.to_pylist()
    save_json('hikari_full_raw_clean_alignment.json',alignment)
    print('HIKARI full thin-column raw-clean alignment complete',alignment['raw_rows'],flush=True)

def feature_partitions():
    rows, dists, score_rows, saved_examples=[],[],[],[]
    all_test=[]
    for split in ('train','validation','test'):
        pf=pq.ParquetFile(FEATURES/(split+'.parquet'))
        srcidx=pf.schema_arrow.get_field_index('source_dataset')
        targets=set()
        for i in range(pf.num_row_groups):
            st=pf.metadata.row_group(i).column(srcidx).statistics
            if st.min <= 'ALLFLOWMETER_HIKARI2021.csv' <= st.max or ('dapt2020' in st.min or 'dapt2020' in st.max):
                targets.add(i)
        offsets=np.cumsum([0]+[pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
        scores=np.load(MODEL/'raw'/(split+'_scores.npy'),mmap_mode='r') if split!='train' else None
        samples={}
        summary=defaultdict(Counter)
        observed_meta=Counter()
        for i in sorted(targets):
            tab=pf.read_row_group(i,columns=NAMES+['source_dataset','label','attack_category','attack_family','src_port','dst_port'],use_threads=False)
            df=tab.to_pandas()
            dataset=df.source_dataset.map(source_group)
            keep=dataset.isin(['HIKARI-2021','DAPT2020'])
            if not keep.any(): continue
            df=df.loc[keep].copy()
            df['dataset']=dataset.loc[keep]
            if scores is not None:
                saved=scores[offsets[i]:offsets[i+1]][keep.to_numpy()]
                assert np.array_equal(saved['label'],df.label.to_numpy())
                df['score']=saved['score']
                df['error']=saved['error']
            if split=='test': all_test.append(df)
            for (ds,lab),g in df.groupby(['dataset','label']):
                key=(ds,int(lab))
                observed_meta[(ds,int(lab),str(g.attack_category.iloc[0]))]+=len(g)
                vals=g[NAMES[:30]].to_numpy()
                counter=summary[key]
                counter['rows']+=len(g)
                counter['rows_any_numeric_clipped']+=int((np.abs(vals)>10).any(axis=1).sum())
                counter['clipped_cells']+=int((np.abs(vals)>10).sum())
                if scores is not None:
                    counter['predicted_attack']+=int((g.score>=CONTRACT['threshold']).sum())
                    counter['score_ge_zero']+=int((g.score>=0).sum())
                samples[key]=reservoir_add(samples.get(key),g,limit=6000)
        for (ds,lab),counter in summary.items(): rows.append(dict(split=split,dataset=ds,label=lab,row_groups_read=sorted(targets),**counter))
        for (ds,lab),sample in samples.items():
            dists.extend(stats_rows(sample[NAMES[:30]],dict(split=split,dataset=ds,label=lab,scope='uniform_priority_reservoir_max_6000_per_class')))
            if 'score' in sample:
                score_rows.extend(stats_rows(sample[['score','error']],dict(split=split,dataset=ds,label=lab,scope='uniform_priority_reservoir_max_6000_per_class')))
            saved_examples.extend([dict(split=split,**sample.iloc[j].drop(labels='_priority').to_dict()) for j in range(min(2,len(sample)))])
        print('Feature partition complete',split,dict(summary),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'hikari_dapt_feature_partition_counts.csv',index=False)
    pd.DataFrame(dists).to_csv(OUT/'partition_scaled_distributions.csv',index=False)
    pd.DataFrame(score_rows).to_csv(OUT/'partition_score_distributions.csv',index=False)
    save_json('saved_feature_examples.json',saved_examples)
    test=pd.concat(all_test,ignore_index=True)
    # Test-only empirical clipping/precision diagnostics; no training.
    detailed=[]
    for (ds,lab),g in test.groupby(['dataset','label']):
        for name in NAMES[:30]:
            v=g[name].to_numpy()
            q=np.quantile(v,[0,.5,.99,1])
            detailed.append(dict(dataset=ds,label=lab,feature=name,rows=len(v),min=q[0],median=q[1],p99=q[2],max=q[3],
                                 clipped=int((np.abs(v)>10).sum()),unique_float64=len(np.unique(v)),unique_float32=len(np.unique(np.clip(v,-10,10).astype(np.float32)))))
    pd.DataFrame(detailed).to_csv(OUT/'test_full_target_feature_ranges.csv',index=False)
    return test

def scaling_table():
    table=pd.DataFrame(dict(feature=NUMERIC,mean=P.mean_,std=P.scale_,observed=P.observed_counts_,training_rows=P.training_rows_))
    table['observed_fraction']=table.observed/table.training_rows
    table.to_csv(OUT/'preprocessor_moments.csv',index=False)

if __name__=='__main__':
    print('Audit root',ROOT,flush=True)
    scaling_table()
    clean_diagnostics()
    raw_headers_and_alignment()
    feature_partitions()
    print('Finished feature diagnostics',flush=True)
