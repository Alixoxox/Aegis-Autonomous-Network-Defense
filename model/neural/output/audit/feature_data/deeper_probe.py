"""Hash full retained vectors and trace bounded outlier sources, without fitting."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT))
import json
from collections import Counter, defaultdict
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
from data.preProcessing.feature_engineering.pipeline import NUMERIC

OUT=Path(__file__).resolve().parent
BASE=ROOT/'data/preProcessing/outputs'
RAW=Path(r'C:\Materials\FYDP - Datasets\attacker')
P=joblib.load(ROOT/'model/neural/output/main/final_model/preprocessor.joblib')

def js(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,default=str),encoding='utf-8')

def vectors():
    summaries=[]
    examples=[]
    for ds in ('HIKARI-2021','DAPT2020'):
        path=BASE/'cleaning-new'/ds/(ds+'.parquet')
        labels=[]
        variants=defaultdict(list)
        flags=Counter()
        flag_categories=defaultdict(Counter)
        index=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32768,use_threads=False):
            df=batch.to_pandas()
            x=P.transform(df)
            variants['float64_before_clipping'].append(pd.util.hash_pandas_object(pd.DataFrame(x),index=False).to_numpy())
            variants['float32_before_clipping'].append(pd.util.hash_pandas_object(pd.DataFrame(x.astype(np.float32)),index=False).to_numpy())
            clipped=x.copy();clipped[:,:30]=np.clip(clipped[:,:30],-10,10)
            variants['float32_after_clipping'].append(pd.util.hash_pandas_object(pd.DataFrame(clipped.astype(np.float32)),index=False).to_numpy())
            labels.append(df.label.to_numpy(dtype=np.uint8))
            cats=df.attack_category.to_numpy()
            for name in ['syn_flag','ack_flag','rst_flag','fin_flag','psh_flag']:
                vals=df[name].to_numpy(dtype=float,na_value=np.nan)
                flags[name+'_valid']+=int(np.isfinite(vals).sum())
                flags[name+'_gt1']+=int((vals>1).sum())
                flags[name+'_positive']+=int((vals>0).sum())
                for cat in np.unique(cats):
                    cvals=vals[cats==cat]
                    flag_categories[(cat,name)]['valid']+=int(np.isfinite(cvals).sum())
                    flag_categories[(cat,name)]['positive']+=int((cvals>0).sum())
                    flag_categories[(cat,name)]['gt1']+=int((cvals>1).sum())
            pkts=df.fwd_packets.to_numpy(dtype=float)+df.bwd_packets.to_numpy(dtype=float)
            ack=df.ack_flag.to_numpy(dtype=float,na_value=np.nan)
            flags['gt20_packets']+=int((pkts>20).sum())
            flags['gt20_packets_ack_eq1']+=int(((pkts>20)&(ack==1)).sum())
            flags['gt20_packets_ack_gt1']+=int(((pkts>20)&(ack>1)).sum())
            index+=len(df)
        y=np.concatenate(labels)
        result=dict(dataset=ds,rows=len(y),flag_counts=dict(flags),flag_category_counts=[dict(category=cat,feature=name,**v) for (cat,name),v in flag_categories.items()],variants={})
        for variant,parts in variants.items():
            h=np.concatenate(parts)
            unique,inv,cnt=np.unique(h,return_inverse=True,return_counts=True)
            positive=np.bincount(inv,weights=y,minlength=len(unique)).astype(np.int64)
            negative=cnt-positive
            mix=(positive>0)&(negative>0)
            entry=dict(unique_vectors=len(unique),duplicate_rows=int((cnt-1).sum()),
                mixed_label_vector_groups=int(mix.sum()),mixed_label_rows=int(cnt[mix].sum()),
                attack_rows_in_mixed_groups=int(positive[mix].sum()),benign_rows_in_mixed_groups=int(negative[mix].sum()),
                minimum_errors_from_mixed_groups=int(np.minimum(positive,negative)[mix].sum()),
                caution='64-bit vector hashes; exact mixed-group row equality is checked separately when groups exist')
            free_attack=int(positive[negative==0].sum())
            costs=negative[mix].astype(float)
            gains=positive[mix].astype(float)
            order=np.argsort(-(gains/costs))
            budget=float((y==0).sum())*.01
            remaining=budget
            upper_gain=float(free_attack)
            for j in order:
                fraction=min(1.,remaining/costs[j])
                upper_gain+=fraction*gains[j]
                remaining-=fraction*costs[j]
                if remaining<=0:break
            entry['full_pool_fractional_oracle_at_1pct_benign_fpr']=dict(
                benign_budget=budget,pure_attack_rows_free=free_attack,
                fractional_attack_rows_upper_bound=upper_gain,
                recall_upper_bound=upper_gain/float(y.sum()),
                scope='Full cleaned source pool, not a held-out estimate; even fractional last-group selection allowed')
            if variant=='float64_before_clipping' and mix.any():
                candidate=set(unique[mix].tolist())
                representatives={}
                checked=0
                unequal=0
                cursor=0
                for cb in pq.ParquetFile(path).iter_batches(batch_size=32768,use_threads=False):
                    cx=P.transform(cb.to_pandas())
                    hashes=h[cursor:cursor+len(cb)]
                    for j,hv in enumerate(hashes):
                        hv=int(hv)
                        if hv not in candidate:continue
                        checked+=1
                        if hv not in representatives:representatives[hv]=cx[j].copy()
                        elif not np.array_equal(representatives[hv],cx[j]):unequal+=1
                    cursor+=len(cb)
                entry['exact_all_mixed_group_check']=dict(groups=len(representatives),rows_checked=checked,
                    unequal_vectors_in_same_hash_group=unequal,
                    method='Every full 65-value float64 vector in every mixed-label hash group compared to its group representative')
                del representatives
            result['variants'][variant]=entry
            if mix.any():
                selected_hashes=unique[mix][:3]
                wanted=set(np.flatnonzero(np.isin(h,selected_hashes)).tolist())
                pos=0
                for batch in pq.ParquetFile(path).iter_batches(batch_size=32768,use_threads=False):
                    these=[i-pos for i in wanted if pos<=i<pos+len(batch)]
                    if these:
                        df=batch.to_pandas()
                        x=P.transform(df)
                        if variant=='float32_after_clipping':x[:,:30]=np.clip(x[:,:30],-10,10)
                        if variant.startswith('float32'):x=x.astype(np.float32)
                        for j in these[:10]:
                            examples.append(dict(dataset=ds,variant=variant,row_index=pos+j,label=int(df.label.iloc[j]),
                                category=df.attack_category.iloc[j],hash=int(h[pos+j]),vector=x[j].tolist(),canonical=df.iloc[j].to_dict()))
                    pos+=len(batch)
        summaries.append(result)
        print('Vector hashes completed',ds,result['variants'],flush=True)
    js('full_vector_collisions_and_flags.json',summaries)
    js('mixed_vector_examples.json',examples)

def extreme_raw():
    targets=json.loads((OUT/'extreme_training_rows.json').read_text())
    found=[]
    include=['ts','src_ip','src_port','dst_ip','dst_port','proto','duration','src_bytes','dst_bytes','src_pkts','dst_pkts','src_ip_bytes','dst_ip_bytes','conn_state','missed_bytes','label','type']
    for target in targets:
        m=target['metadata']
        path=RAW/'TON_IOT'/Path(m['source_dataset'].replace('\\','/'))
        reader=pcsv.open_csv(path,read_options=pcsv.ReadOptions(block_size=8*1024*1024),
            convert_options=pcsv.ConvertOptions(include_columns=include,column_types={n:pa.string() for n in include}))
        expected_ts=int(pd.Timestamp(m['timestamp']).timestamp())
        scanned=0
        matches=[]
        for batch in reader:
            scanned+=len(batch)
            mask=pc.and_(pc.equal(batch['src_ip'],m['src_ip']),pc.equal(batch['dst_ip'],m['dst_ip']))
            mask=pc.and_(mask,pc.equal(batch['src_port'],str(int(m['src_port']))))
            mask=pc.and_(mask,pc.equal(batch['dst_port'],str(int(m['dst_port']))))
            mask=pc.and_(mask,pc.equal(batch['ts'],str(expected_ts)))
            matches.extend(batch.filter(mask).to_pylist())
            if matches:break
        found.append(dict(source_file=str(path),physical_rows_scanned_until_match_batch=scanned,metadata=m,raw_matches=matches,
                          rate_z=target['observed_values']['flow_bytes_per_sec']/P.scale_[NUMERIC.index('flow_bytes_per_sec')]-P.mean_[NUMERIC.index('flow_bytes_per_sec')]/P.scale_[NUMERIC.index('flow_bytes_per_sec')]))
        print('Raw outlier trace',path.name,scanned,'rows scanned',len(matches),'matches',flush=True)
    js('extreme_raw_counter_evidence.json',found)

def train_tail():
    path=BASE/'general/features/train.parquet'
    f=pq.ParquetFile(path)
    name='numeric__flow_bytes_per_sec'
    ix=f.schema_arrow.get_field_index(name)
    groups=[i for i in range(f.num_row_groups) if f.metadata.row_group(i).column(ix).statistics.max>100]
    total_rows=0
    large_n=0
    ss=0.
    records=[]
    for i in groups:
        df=f.read_row_group(i,columns=[name,'source_dataset','label','src_ip','dst_ip','src_port','dst_port','timestamp']).to_pandas()
        v=df[name].to_numpy()
        keep=v>100
        total_rows+=len(df)
        large_n+=int(keep.sum())
        ss+=float(np.square(v[keep]).sum())
        for _,row in df.loc[keep].iterrows():
            records.append(dict(row_group=i,**row.to_dict()))
    result=dict(threshold_z=100,row_groups_read=groups,rows_physically_read=total_rows,
                rows_with_z_over_100=large_n,sum_squared_z_over_100=ss,full_training_rows=P.training_rows_,
                fraction_full_training_rate_sum_squared_z=ss/P.training_rows_,
                rows=records)
    js('training_rate_tail.json',result)
    print('Training rate tail',large_n,'z>100 rows contribute',ss/P.training_rows_,'fraction variance',flush=True)

if __name__=='__main__':
    extreme_raw()
    train_tail()
    vectors()
