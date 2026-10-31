"""Full HIKARI streaming raw-record label conflict census, bounded memory."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter,defaultdict
OUT=Path(__file__).resolve().parent
RAW=Path(r'C:\Materials\FYDP - Datasets\attacker\HIKARI2021.csv\ALLFLOWMETER_HIKARI2021.csv')
examples=json.loads((OUT/'mixed_vector_examples.json').read_text())
wanted={d['row_index'] for d in examples if d['dataset']=='HIKARI-2021' and d['variant']=='float64_before_clipping'}
groups={}
selected={}
categories=Counter()
with RAW.open(encoding='utf-8-sig',newline='') as stream:
    reader=csv.reader(stream)
    header=next(reader)
    lab=header.index('Label');cat=header.index('traffic_category')
    # Exclude only record/connection identifiers and annotations; keep all measured fields and addresses.
    exclude={'','Unnamed: 0','uid','Label','traffic_category'}
    selected_ix=[i for i,n in enumerate(header) if n not in exclude]
    for i,row in enumerate(reader):
        vals=tuple(row[j] for j in selected_ix)
        digest=hashlib.blake2b(repr(vals).encode('utf-8'),digest_size=16).digest()
        key=(digest,int(row[lab]))
        groups[key]=groups.get(key,0)+1
        categories[row[cat]]+=1
        if i in wanted:selected[i]=dict(zip(header,row))
rows=i+1
positive={h:n for (h,y),n in groups.items() if y==1}
negative={h:n for (h,y),n in groups.items() if y==0}
mixed=set(positive)&set(negative)
result=dict(source=str(RAW),rows=rows,hash='blake2b-128',excluded_columns=sorted(exclude),
    included_columns=[header[j] for j in selected_ix],
    mixed_label_raw_record_groups=len(mixed),
    attack_rows_with_identical_raw_benign_record=sum(positive[h] for h in mixed),
    benign_rows_with_identical_raw_attack_record=sum(negative[h] for h in mixed),
    minimum_errors_from_raw_mixed_groups=sum(min(positive[h],negative[h]) for h in mixed),
    raw_categories=dict(categories),selected_examples=selected,
    selected_pair_exact_raw_equal=[])
items=list(selected.items())
for ix,(i,a) in enumerate(items):
    for j,b in items[ix+1:]:
        differences=[n for n in header if n not in exclude and a[n]!=b[n]]
        if a['Label']!=b['Label'] and not differences:
            result['selected_pair_exact_raw_equal'].append(dict(first_row_index=i,second_row_index=j,
                only_differing_columns=[n for n in header if a[n]!=b[n]],
                categories=[a['traffic_category'],b['traffic_category']],uid=a['uid']))
(OUT/'hikari_full_raw_conflicting_labels.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in {'selected_examples','included_columns'}},indent=2))
