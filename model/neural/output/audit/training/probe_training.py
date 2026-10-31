"""Read-only model audit plus disposable, bounded checkpoint clone probes.

Run from repo root with the Anaconda Python interpreter. Writes JSON only to this
audit directory; never saves modified model parameters or changes input data.
The update probes are local sensitivity experiments, not a new trained detector.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from model.neural.data import BATCH_SIZE, SHUFFLE_ROWS, _key, _values, source_group
from model.neural.inference import build_classifier, load_detector, predict_features, prepare_values
from model.neural.training import _settings, _signature, select_threshold

OUT = Path(__file__).resolve().parent
MAIN = ROOT / 'model/neural/output/main'
CONFIG = json.loads((MAIN / 'config.json').read_text())
NAMES = CONFIG['model_features']
SETTINGS = _settings(CONFIG)
torch.set_num_threads(2)
TRAIN = pq.ParquetFile(CONFIG['training_files']['R'])
VALID = pq.ParquetFile(CONFIG['evaluation_files']['validation'])


def save(value):
    (OUT / 'results.json').write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat(file, rg, col):
    s = file.metadata.row_group(rg).column(file.schema_arrow.names.index(col)).statistics
    return None if s is None or not s.has_min_max else (s.min, s.max)


def layout(epoch):
    rng = np.random.default_rng(CONFIG['seed'] + epoch)
    tasks = list(range(TRAIN.num_row_groups))
    rng.shuffle(tasks)
    buffers, parts, rows = [], [], 0
    for rg in tasks:
        for start in range(0, TRAIN.metadata.row_group(rg).num_rows, BATCH_SIZE):
            n = min(BATCH_SIZE, TRAIN.metadata.row_group(rg).num_rows - start)
            parts.append((rg, start, n))
            rows += n
            if rows >= SHUFFLE_ROWS:
                buffers.append(parts)
                parts, rows = [], 0
    if parts:
        buffers.append(parts)
    return rng, buffers


def read_buffer(epoch, index):
    rng, buffers = layout(epoch)
    for i, chunks in enumerate(buffers):
        order = rng.permutation(sum(n for _, _, n in chunks))
        if i == index:
            frames = []
            for rg, start, n in chunks:
                frames.append(TRAIN.read_row_group(rg, columns=NAMES + ['label', 'source_dataset', 'attack_family']).slice(start, n).to_pandas())
            frame = pd.concat(frames, ignore_index=True).iloc[order].reset_index(drop=True)
            x = prepare_values(frame[NAMES].to_numpy(), NAMES)
            y = frame.label.to_numpy(dtype=np.float32)
            ds = frame.source_dataset.map(source_group)
            keys = [_key(d, int(y), fam) for d, y, fam in zip(ds, y, frame.attack_family)]
            w = np.asarray([CONFIG['real_group_weights'][key] for key in keys], dtype=np.float32)
            return x, y, w, frame.assign(dataset=ds, group_key=keys)
    raise IndexError(index)


def tail_summary(epoch):
    _, buffers = layout(epoch)
    chunks = buffers[-1]
    frame = pd.concat([TRAIN.read_row_group(rg, columns=['label','source_dataset','attack_family']).slice(start, n).to_pandas() for rg,start,n in chunks], ignore_index=True)
    ds = frame.source_dataset.map(source_group)
    w = np.asarray([CONFIG['real_group_weights'][_key(d, int(y), fam)] for d,y,fam in zip(ds,frame.label,frame.attack_family)])
    return dict(epoch=epoch, buffer_index=len(buffers)-1, chunks=chunks, rows=len(frame), optimizer_updates=int(np.ceil(len(frame)/SETTINGS['minibatch'])), attack_rows=int(frame.label.sum()), mean_weight=float(w.mean()), weighted_attack_mass_fraction=float(w[frame.label.eq(1)].sum()/w.sum()), source_counts=frame.source_dataset.value_counts().to_dict(), dataset_counts=ds.value_counts().to_dict())


def sample_validation():
    candidates = defaultdict(set)
    for rg in range(VALID.num_row_groups):
        ends = stat(VALID, rg, 'source_dataset')
        if ends:
            for source in ends:
                candidates[source_group(source)].add(rg)
    rng = np.random.default_rng(20261101)
    chosen = set()
    selected_by_source = {}
    for ds, rgs in sorted(candidates.items()):
        pick = rng.choice(sorted(rgs), size=min(2,len(rgs)), replace=False).tolist()
        chosen.update(pick)
        selected_by_source[ds] = pick
    parts = []
    for rg in sorted(chosen):
        frame = VALID.read_row_group(rg, columns=NAMES+['label','source_dataset']).to_pandas()
        frame['dataset'] = frame.source_dataset.map(source_group)
        for _, group in frame.groupby(['dataset','label'], sort=False):
            pos = rng.choice(len(group), size=min(1024,len(group)), replace=False)
            parts.append(group.iloc[pos])
    frame = pd.concat(parts,ignore_index=True)
    kept = []
    for _, group in frame.groupby(['dataset','label'], sort=False):
        kept.append(group.iloc[rng.choice(len(group),size=min(2048,len(group)),replace=False)])
    frame = pd.concat(kept,ignore_index=True)
    return prepare_values(frame[NAMES].to_numpy(),NAMES), frame, dict(selection='Two seeded footer-identified row groups per dataset, at most 1024 random rows per dataset/class/rowgroup, capped at 2048 per dataset/class. A bounded diagnostic sample, not a validation estimate.',seed=20261101,rowgroups=sorted(chosen),selected_by_source=selected_by_source,rows=len(frame),counts=[dict(dataset=d,label=int(y),rows=len(g)) for (d,y),g in frame.groupby(['dataset','label'])])


def score(model,x):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i+32768])).flatten().numpy().astype(np.float64) for i in range(0,len(x),32768)])


def metrics(z, frame, threshold):
    y = frame.label.to_numpy()
    t = select_threshold(z,y,.01)
    by = []
    for ds,g in frame.groupby('dataset',sort=True):
        p = g.index.to_numpy()
        labels = y[p]
        by.append(dict(dataset=ds, mean_logit=float(z[p].mean()),attack_rows=int(labels.sum()), benign_rows=int((labels==0).sum()), fixed_recall=float((z[p][labels==1]>=threshold).mean()) if (labels==1).any() else None, recalibrated_recall=float((z[p][labels==1]>=t).mean()) if (labels==1).any() else None))
    return dict(fixed_threshold=threshold,sample_threshold=t,fixed_fpr=float((z[y==0]>=threshold).mean()), fixed_attack_recall=float((z[y==1]>=threshold).mean()),sample_recalibrated_fpr=float((z[y==0]>=t).mean()),sample_recalibrated_macro_recall=float(np.mean([r['recalibrated_recall'] for r in by if r['recalibrated_recall'] is not None])),by_dataset=by)


def flattened_grad(model):
    return torch.cat([p.grad.flatten().detach().clone() if p.grad is not None else torch.zeros_like(p).flatten() for p in model.parameters()])


def gradient(model,x,y,w,mask=None):
    model.eval() # Frozen deterministic comparison; update probes below use train().
    model.zero_grad(set_to_none=True)
    logits=model(torch.from_numpy(x)).flatten()
    rows=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(y),reduction='none')
    tw=torch.from_numpy(w)
    if mask is not None:
        tw=tw*torch.from_numpy(mask.astype(np.float32))
    loss=(rows*tw).mean()
    loss.backward()
    g=flattened_grad(model)
    return g, dict(loss=float(loss.detach()), grad_norm=float(g.norm()),output_bias_grad=float(list(model.parameters())[-1].grad.item()),mean_weight=float(tw.mean()))


def clone_update(saved, x,y,w, eval_x,eval_frame,threshold):
    model=build_classifier(len(NAMES))
    model.load_state_dict(saved['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=SETTINGS['learning_rate'],weight_decay=SETTINGS['weight_decay'])
    optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
    torch.manual_seed(42001)
    model.train()
    norms,losses=[],[]
    for start in range(0,32768,SETTINGS['minibatch']):
        tensor=torch.from_numpy(x[start:start+2048]); target=torch.from_numpy(y[start:start+2048]); weight=torch.from_numpy(w[start:start+2048])
        optimizer.zero_grad(set_to_none=True)
        loss=(torch.nn.functional.binary_cross_entropy_with_logits(model(tensor).flatten(),target,reduction='none')*weight).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        norms.append(float(norm));losses.append(float(loss.detach()))
    z=score(model,eval_x)
    return z,dict(updates=16,rows=32768,attack_rows=int(y[:32768].sum()),mean_weight=float(w[:32768].mean()),mean_training_loss=float(np.mean(losses)),min_preclip_norm=min(norms),max_preclip_norm=max(norms),clipped_updates=int(sum(n>1 for n in norms)),metrics=metrics(z,eval_frame,threshold))


def early_stop(history,col,delta):
    significant=-float('inf');stale=0; resets=[];stopped=None
    for row in history.itertuples(index=False):
        v=float(getattr(row,col));s=-v if col=='validation_mse' else v
        if s>significant+delta:
            significant=s;stale=0;resets.append(int(row.epoch))
        else:
            stale+=1
        if stale>=10 and stopped is None:
            stopped=int(row.epoch)
    return dict(min_delta=delta,reset_epochs=resets,stale_at_last_observed_epoch=stale,first_stop_epoch=stopped)


def main():
    results=dict(scope='Read-only audit. The only parameter updates occur on disposable in-memory clones for 16 updates per arm. No model saved or main training run started.',settings=SETTINGS,input_feature_count=len(NAMES))
    saved=torch.load(MAIN/'raw/last.pt',map_location='cpu',weights_only=False)
    best=build_classifier(len(NAMES));best.load_state_dict(torch.load(MAIN/'raw/best.pt',weights_only=True));best.eval()
    last=build_classifier(len(NAMES));last.load_state_dict(saved['model']);last.eval()
    done=json.loads((MAIN/'raw/completed.json').read_text())
    threshold=done['best_validation']['threshold']
    results['optimizer']=dict(type='AdamW',saved_lrs=[g['lr'] for g in saved['optimizer']['param_groups']],saved_steps=sorted(set(float(v['step']) for v in saved['optimizer']['state'].values())),last_epoch=saved['progress']['epoch']-1,best_epoch=done['best_epoch'])
    weights=pd.read_csv(MAIN/'training_weights.csv')
    results['objective']=dict(real_rows=int(weights.rows.sum()),global_mean_weight=float((weights.rows*weights.row_weight).sum()/weights.rows.sum()),weight_min=float(weights.row_weight.min()),weight_max=float(weights.row_weight.max()),weight_ratio=float(weights.row_weight.max()/weights.row_weight.min()),dataset=[dict(dataset=d,rows=int(g.rows.sum()),weighted_share=float(g.weighted_share.sum()),attack_weighted_share=float(g.loc[g.label.eq(1),'weighted_share'].sum())) for d,g in weights.groupby('dataset')],largest_row_weights=weights.nlargest(5,'row_weight').to_dict(orient='records'))
    results['tails']=[tail_summary(e) for e in (1,2,3,4,5,21,26,36)]
    print('Tail metadata reconstructed',flush=True)
    ae=pd.read_csv(MAIN/'novelty/history.csv'); raw=pd.read_csv(MAIN/'raw/history.csv')
    ae_done=json.loads((MAIN/'novelty/completed.json').read_text())
    results['early_stopping']=dict(autoencoder_observed=early_stop(ae,'validation_mse',1e-4),autoencoder_delta_zero_counterfactual_on_observed_history=early_stop(ae,'validation_mse',0),autoencoder_ignored_relative_improvement=float(1-ae_done['best_loss']/(-ae_done['significant_score'])),classifier_observed=early_stop(raw,'macro_recall',1e-4),classifier_delta_zero_on_observed_history=early_stop(raw,'macro_recall',0))
    eval_x,eval_frame,selection=sample_validation()
    results['diagnostic_sample']=selection
    initial_z=score(last,eval_x)
    results['clone_probe']=dict(initial=metrics(initial_z,eval_frame,threshold),arms={},interpretation='Causal local susceptibility at the epoch-36 saved state, not a reconstruction of an earlier pre-tail checkpoint or proof of a full-validation improvement. Sample metrics are diagnostic only.')
    save(results)
    for epoch in (1,2,3):
        _,buffers=layout(epoch)
        x,y,w,_=read_buffer(epoch,len(buffers)-1)
        z,record=clone_update(saved,x,y,w,eval_x,eval_frame,threshold)
        record['logit_shift_mean']=float((z-initial_z).mean());record['logit_shift_std']=float((z-initial_z).std());record['source_epoch']=epoch
        results['clone_probe']['arms'][f'benign_tail_epoch_{epoch}']=record
        save(results)
        print('Clone tail arm',epoch,'done',flush=True)
    x,y,w,frame=read_buffer(36,0)
    z,record=clone_update(saved,x,y,w,eval_x,eval_frame,threshold)
    record['logit_shift_mean']=float((z-initial_z).mean());record['logit_shift_std']=float((z-initial_z).std())
    results['clone_probe']['arms']['mixed_epoch_36_first_buffer_prefix']=record
    del x,y,w,frame
    save(results)
    # Locate the highest-weight real training family using footer-bounded metadata reads.
    rare_key='["CIC-IDS2017",1,"exploit"]'
    rare_groups=[]
    for rg in range(TRAIN.num_row_groups):
        ends=stat(TRAIN,rg,'source_dataset')
        if ends is None or not any(source_group(s)=='CIC-IDS2017' for s in ends):continue
        meta=TRAIN.read_row_group(rg,columns=['label','source_dataset','attack_family']).to_pandas()
        mask=meta.attack_family.eq('exploit') & meta.label.eq(1) & meta.source_dataset.map(source_group).eq('CIC-IDS2017')
        if mask.any():rare_groups.append(rg)
    _,buffers=layout(26)
    target=next(i for i,chunks in enumerate(buffers) if any(rg in rare_groups for rg,_,_ in chunks))
    x,y,w,frame=read_buffer(26,target)
    rare=frame.group_key.eq(rare_key).to_numpy()
    pos=int(np.flatnonzero(rare)[0]);start=(pos//2048)*2048;end=start+2048
    sx,sy,sw=x[start:end],y[start:end],w[start:end];rm=rare[start:end]
    all_g,all_rec=gradient(best,sx,sy,sw)
    rare_g,rare_rec=gradient(best,sx,sy,sw,rm)
    common_g,common_rec=gradient(best,sx,sy,sw,~rm)
    unweighted_g,unweighted_rec=gradient(best,sx,sy,np.ones_like(sw))
    cosine=lambda a,b:float(torch.dot(a,b)/(a.norm()*b.norm()))
    results['rare_batch_gradient']=dict(checkpoint='raw/best.pt epoch 26',mode='eval to disable dropout and isolate weighted objective',epoch_buffer_order=26,buffer_index=target,minibatch_index=start//2048,rare_rowgroups=rare_groups,rare_rows_in_buffer=int(rare.sum()),rare_rows_in_minibatch=int(rm.sum()),batch_rows=len(sy),attack_rows=int(sy.sum()),weighted_all=all_rec,weighted_rare=rare_rec,weighted_rest=common_rec,unweighted_all=unweighted_rec,rare_loss_fraction=float(rare_rec['loss']/all_rec['loss']),rare_gradient_norm_over_total=float(rare_g.norm()/all_g.norm()),cosine_all_vs_no_rare=cosine(all_g,common_g),cosine_weighted_vs_unweighted=cosine(all_g,unweighted_g),linear_decomposition_max_abs_error=float((all_g-rare_g-common_g).abs().max()),interpretation='One exact epoch-26 minibatch at a frozen saved model. Large per-row weights do not imply global dominance; this measures a real localized gradient contribution.')
    # Confirm common clipping and exported feature ordering numerically on bounded rows.
    detector=load_detector(MAIN/'final_model')
    probe=eval_frame[NAMES].iloc[:4096]
    p1=predict_features(probe,detector)
    p2=predict_features(probe[list(reversed(NAMES))],detector)
    best_z=score(best,prepare_values(probe.to_numpy(),NAMES))
    results['contract_checks']=dict(best_hash=sha(MAIN/'raw/best.pt'),final_hash=sha(MAIN/'final_model/classifier.pt'),raw_best_and_final_same_bytes=sha(MAIN/'raw/best.pt')==sha(MAIN/'final_model/classifier.pt'),feature_names_match=detector['contract']['model_features']==NAMES,max_abs_logit_difference_final_vs_raw=float(np.max(np.abs(p1.attack_score.to_numpy()-best_z))),max_abs_logit_difference_reversed_dataframe_columns=float(np.max(np.abs(p1.attack_score.to_numpy()-p2.attack_score.to_numpy()))),repeated_clip_identical=bool(np.array_equal(prepare_values(eval_x,NAMES),prepare_values(prepare_values(eval_x,NAMES),NAMES))),classifier_eval=not detector['classifier'].training,novelty_eval=not detector['novelty'].training)
    results['contract_checks']['current_code_signature_matches_saved_training']=_signature(CONFIG)==done['signature']
    ties=[]
    for s,y in [(np.zeros(101),np.r_[np.zeros(100),1]),(np.r_[np.zeros(99),1.,2.],np.r_[np.zeros(100),1]),(np.r_[np.ones(99),2.,2.],np.r_[np.zeros(100),1])]:
        t=select_threshold(s,y,.01);ties.append(dict(threshold=t,fpr=float((s[y==0]>=t).mean())))
    results['threshold_tie_checks']=ties
    save(results)
    print('Completed audit results:',OUT/'results.json',flush=True)


if __name__=='__main__':
    main()
