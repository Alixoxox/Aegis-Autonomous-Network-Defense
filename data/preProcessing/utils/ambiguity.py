"""Disk-backed HIKARI measurement conflicts; annotations never repair labels.

Audit canonical inputs without preparing/training a model::
    python -m data.preProcessing.utils.ambiguity --inputs YEAR1.parquet YEAR2.parquet --output audit.sqlite
"""
import argparse
from contextlib import closing
import hashlib
from data.preProcessing.utils.hashing import sha256_stream
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC, COMMON_NUMERIC, BASE_NUMERIC
from data.preProcessing.utils.splits import observation_groups

FLAGS=('hikari_training_known_ambiguous','hikari_partition_ambiguous')


def _hash(path):
    with Path(path).open('rb') as stream: return sha256_stream(stream)


def hikari_mask(frame):
    return frame.source_dataset.astype('string').str.contains(r'hikari[-_ ]?202[12]',case=False,regex=True,na=False)


def observation_keys(frame,feature_set='full',drop_ports=False):
    if feature_set not in ('full','common'): raise ValueError('Unknown feature set')
    columns=[name for name in NUMERIC if (feature_set=='full' or name in COMMON_NUMERIC)
             and (not drop_ports or name not in ('src_port','dst_port'))]+['protocol']
    observations=FlowFeatures(log_byte_features=True,counter_reliability=True).transform(frame)
    return observation_groups(observations,columns)


def build_registry(inputs,output,*,feature_set='full',drop_ports=False,usage='training',batch_size=32768):
    """Transactional batch resume, bounded RAM; counts binary HIKARI labels only.

    Training callers must pass only canonical training inputs. Evaluation-own
    registries are diagnostic and cannot be supplied as a training registry.
    """
    if usage not in ('training','evaluation_diagnostic','full_source_diagnostic'): raise ValueError('Unknown registry usage')
    if batch_size<1: raise ValueError('batch_size must be positive')
    paths=[Path(inputs)] if isinstance(inputs,(str,Path)) else list(map(Path,inputs))
    if not paths: raise ValueError('At least one input is required')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    if output.resolve() in {path.resolve() for path in paths}: raise ValueError('Registry overlaps input')
    code_files=[Path(__file__),Path(__file__).parents[1]/'feature_engineering/pipeline.py',Path(__file__).with_name('splits.py')]
    provenance=dict(inputs=[dict(path=str(path.resolve()),sha256=_hash(path)) for path in paths],
        feature_set=feature_set,drop_ports=bool(drop_ports),usage=usage,batch_size=batch_size,
        code={path.name:_hash(path) for path in code_files},version=1)
    signature=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    marker=output.with_suffix('.json')
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['signature']!=signature or not output.exists() or saved['sha256']!=_hash(output):
            raise ValueError('Ambiguity registry fingerprint changed')
        return saved
    with closing(sqlite3.connect(str(output))) as connection:
        connection.execute('PRAGMA journal_mode=DELETE')
        connection.execute('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        connection.execute('CREATE TABLE IF NOT EXISTS observations(key TEXT PRIMARY KEY,benign INTEGER NOT NULL,attack INTEGER NOT NULL) WITHOUT ROWID')
        connection.commit()
        state=dict(connection.execute('SELECT key,value FROM metadata'))
        if state and state.get('signature')!=signature: raise ValueError('Ambiguity resume signature changed')
        if not state:
            if connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0]: raise ValueError('Unrecognized ambiguity registry')
            with connection:
                connection.executemany('INSERT INTO metadata VALUES (?,?)',[('signature',signature),('next_batch','0'),('rows','0')])
            state=dict(connection.execute('SELECT key,value FROM metadata'))
        if connection.execute('PRAGMA quick_check').fetchone()[0]!='ok': raise ValueError('Ambiguity registry corrupt')
        completed=int(state['next_batch']); index=0
        for path in paths:
            with pq.ParquetFile(path) as file:
                required=BASE_NUMERIC+['protocol','label','source_dataset']
                columns=required+[name for name in ('fwd_ip_bytes','bwd_ip_bytes') if name in file.schema_arrow.names]
                for batch in file.iter_batches(batch_size=batch_size,columns=columns):
                    if index<completed: index+=1; continue
                    frame=batch.to_pandas()
                    frame=frame.loc[hikari_mask(frame)&frame.label.isin([0,1])]
                    if len(frame):
                        keys=observation_keys(frame,feature_set,drop_ports)
                        counts=pd.DataFrame({'key':keys,'label':frame.label}).groupby(['key','label'],observed=True).size()
                        records=[(key,int(n) if label==0 else 0,int(n) if label==1 else 0) for (key,label),n in counts.items()]
                    else: records=[]
                    with connection:
                        connection.executemany('INSERT INTO observations VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET benign=benign+excluded.benign,attack=attack+excluded.attack',records)
                        connection.execute("UPDATE metadata SET value=? WHERE key='next_batch'",(str(index+1),))
                        connection.execute("UPDATE metadata SET value=CAST(value AS INTEGER)+? WHERE key='rows'",(len(frame),))
                    index+=1
        if index<completed: raise ValueError('Ambiguity cursor exceeds input')
        groups,conflicts,rows=connection.execute('SELECT COUNT(*),COALESCE(SUM(benign>0 AND attack>0),0),COALESCE(SUM(CASE WHEN benign>0 AND attack>0 THEN benign+attack ELSE 0 END),0) FROM observations').fetchone()
        selected=int(dict(connection.execute('SELECT key,value FROM metadata'))['rows'])
    from models.neural.pipeline.core.data import _json
    saved=dict(signature=signature,sha256=_hash(output),provenance=provenance,hikari_rows=selected,
        observation_groups=groups,conflicting_groups=conflicts,conflicting_rows=rows,
        limitation='Exact selected unscaled observed-feature conflicts before imputation; absence of flags does not prove separability. Labels and rows retained.')
    _json(marker,saved)
    return saved


class AmbiguityReader:
    def __init__(self,path,*,training=False):
        path=Path(path); self.manifest=json.loads(path.with_suffix('.json').read_text())
        if self.manifest['sha256']!=_hash(path): raise ValueError('Ambiguity registry fingerprint changed')
        if training and self.manifest['provenance']['usage']!='training':
            raise ValueError('Evaluation registry cannot provide training-known annotations')
        self.connection=sqlite3.connect(f'file:{path.resolve().as_posix()}?mode=ro',uri=True)

    def close(self): self.connection.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def flags(self,frame):
        result=pd.Series(False,index=frame.index,dtype=bool)
        subset=frame.loc[hikari_mask(frame)]
        if subset.empty: return result
        profile=self.manifest['provenance']
        keys=observation_keys(subset,profile['feature_set'],profile['drop_ports'])
        unique=keys.drop_duplicates().tolist(); found=set()
        for offset in range(0,len(unique),500):
            block=unique[offset:offset+500]; marks=','.join('?' for _ in block)
            found.update(row[0] for row in self.connection.execute(f'SELECT key FROM observations WHERE benign>0 AND attack>0 AND key IN ({marks})',block))
        result.loc[keys.index]=keys.isin(found)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--feature-set',choices=('full','common'),default='full')
    parser.add_argument('--drop-ports',action='store_true')
    args=parser.parse_args()
    print(json.dumps(build_registry(args.inputs,args.output,feature_set=args.feature_set,
        drop_ports=args.drop_ports,usage='full_source_diagnostic'),indent=2))


if __name__=='__main__': main()
