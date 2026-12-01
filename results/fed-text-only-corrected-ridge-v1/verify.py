#!/usr/bin/env python3
"""Independent frozen-head reconstruction and date-block scoring, no fitting."""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FREEZE='f68e30fa6b28347ecd7352efc53bdb10a695331ba04ae21a55a0823112015de4'
ARMS=('MetadataAvailability','FullText+MetadataAvailability')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
    return h.hexdigest()

def raw(rows,availability,embedding,cat0,cat1):
    matrix=[]
    for i,row in enumerate(rows):
        t=datetime.fromisoformat(row['market_et'].replace('Z','+00:00')).astimezone(ZoneInfo('America/New_York'))
        theta=(t.hour*60+t.minute)*2*np.pi/1440
        vec=[float(row['event_type']==v) for v in cat0]+[float(str(t.weekday())==v) for v in cat1]
        vec.extend([np.sin(theta),np.cos(theta)]);vec.extend(availability[i].tolist())
        if embedding is not None:vec.extend(embedding[i].tolist())
        matrix.append(vec)
    return np.asarray(matrix,dtype=np.float64)

def bootstrap(errors,weights,instants,block):
    dates=np.array([x[:10] for x in instants.astype(str)]);unique=sorted(set(dates))
    numerator=np.array([np.sum(weights[dates==d]*errors[dates==d]) for d in unique]);denominator=np.array([np.sum(weights[dates==d]) for d in unique])
    rng=np.random.default_rng(20261128);starts=rng.integers(0,len(unique),size=(2000,int(np.ceil(len(unique)/block))))
    indexes=((starts[:,:,None]+np.arange(block))%len(unique)).reshape(2000,-1)[:,:len(unique)]
    draws=numerator[indexes].sum(axis=1)/denominator[indexes].sum(axis=1)
    return float(numerator.sum()/denominator.sum()),np.quantile(draws,[.025,.975])

def main():
    p=argparse.ArgumentParser();
    for name in ('campaign','prepared','labels','reference','train-events','price-train'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();frozen_dir=a.campaign/'frozen';frozen=json.loads((frozen_dir/'frozen.json').read_text())
    assert sha(frozen_dir/'frozen.json')==FREEZE and frozen['validation_labels_opened'] is False
    for name,key in [('heads.npz','heads_sha256'),('predictions.npz','predictions_sha256'),('selection.json','selection_sha256')]:assert sha(frozen_dir/name)==frozen[key]
    for name,digest in frozen['source_sha256'].items():assert sha(ROOT/name)==digest
    for name,path in [('prepared',a.prepared/'prepared.json'),('features',a.prepared/'features.npz'),('metadata',a.prepared/'metadata.json'),('train_events',a.train_events),('labels',a.labels)]:assert sha(path)==frozen['input_sha256'][name]
    assert sha(a.reference)==frozen['reference_sha256']
    sel=json.loads((frozen_dir/'selection.json').read_text());assert sel['train_folds_only'] and not sel['validation_labels_opened']
    meta=json.loads((a.prepared/'metadata.json').read_text());train=meta['rows']['train'];dev=meta['rows']['val'];assert len(train)==171 and len(dev)==149
    assert sha(a.price_train)=='30d50d2b954bcec22ef58324c353c1753a2dadb807cde1c77e0cb6a0981dd00d'
    with np.load(a.price_train,allow_pickle=False) as price:
        assert np.array_equal(price['event_ids'].astype(str),np.asarray([r['event_id'] for r in train]))
        anchors=price['anchor_times'].copy();minutes=price['past_minutes'].copy()
    dates=np.asarray([r['market_et'][:10] for r in train]);blocks=np.array_split(np.unique(dates),4);supports=[]
    for anchor,offsets in zip(anchors,minutes):
        decision=pd.Timestamp(str(anchor)).tz_localize('America/New_York').tz_convert('UTC')+pd.Timedelta(minutes=5)
        support={int((decision+pd.Timedelta(minutes=int(m))).value) for m in offsets}
        support.update(int((decision+pd.Timedelta(minutes=5*j)).value) for j in range(7));supports.append(support)
    for number,(fold,audit,shape) in enumerate(zip(meta['folds'],meta['fold_audit']['folds'],((42,42),(84,45),(129,42))),1):
        fi,di=fold['fit'],fold['dev'];assert (len(fi),len(di))==shape and not set(fi)&set(di) and audit['cross_fold_shared_bars']==0
        assert max(train[i]['market_et'][:10] for i in fi)<min(train[i]['market_et'][:10] for i in di)
        dev_expected=[i for i,d in enumerate(dates) if d in blocks[number]]
        forbidden=set().union(*(supports[i] for i in dev_expected));earlier=set(np.concatenate(blocks[:number]))
        fit_expected=[i for i,d in enumerate(dates) if d in earlier and not supports[i]&forbidden]
        assert fi==fit_expected and di==dev_expected
    cert=[]
    for arm in ARMS:
        entries=sel['curves'][arm];assert [x['alpha'] for x in entries]==[1.,100.,10000.]
        assert min(entries,key=lambda x:(x['pooled_mean_mae_bp'],-x['alpha']))['alpha']==sel['selected'][arm]==10000.
        cert.extend(f['solver'] for row in entries for f in row['folds']);cert.append(sel['curves'][arm+'_full_fit_certificate'])
    assert len(cert)==20 and all(np.isfinite(c['normal_equation_relative_residual']) and np.isfinite(c['intercept_abs_residual']) and all(0<n<10000 for n in c['iterations']) for c in cert)
    with np.load(a.prepared/'features.npz',allow_pickle=False) as data,np.load(frozen_dir/'heads.npz',allow_pickle=False) as heads,np.load(frozen_dir/'predictions.npz',allow_pickle=False) as saved,np.load(a.reference,allow_pickle=False) as reference,np.load(a.train_events,allow_pickle=False) as events,np.load(a.labels,allow_pickle=False) as labels:
        for field in ('event_ids','release_instants','weights'):assert np.array_equal(saved[field],reference[field]) and saved[field].dtype==reference[field].dtype
        assert np.array_equal(saved['event_ids'].astype(str),labels['event_ids'].astype(str))
        assert np.array_equal(np.asarray([r['event_id'] for r in train]),events['event_ids'].astype(str))
        assert np.array_equal(np.asarray([r['market_et'] for r in train]),events['release_instants'].astype(str))
        assert np.allclose(data['train_y'],events['targets_bp'][:,[3,5]],atol=1e-11,rtol=0)
        assert np.array_equal(np.asarray([r['event_id'] for r in dev]),saved['event_ids'].astype(str))
        y=labels['truth'][:,[3,5]];w=saved['weights'].astype(np.float64);instants=saved['release_instants'];recomputed={};max_pred=max_scaler=0.
        train_instants=np.array([r['market_et'] for r in train]);counts={t:sum(train_instants==t) for t in set(train_instants)};tw=np.array([1/counts[t] for t in train_instants]);tw/=tw.sum()
        for arm in ARMS:
            c0=heads[arm+'_categories_0'].astype(str);c1=heads[arm+'_categories_1'].astype(str)
            use=arm==ARMS[1];x=raw(train,data['train_availability'],data['train_model-default-v2_full'] if use else None,c0,c1)
            z=raw(dev,data['val_availability'],data['val_model-default-v2_full'] if use else None,c0,c1)
            assert x.shape[1]==len(c0)+len(c1)+2+3+(1024 if use else 0)
            mean=np.sum(x*tw[:,None],axis=0);variance=np.sum((x-mean)**2*tw[:,None],axis=0);scale=np.sqrt(variance);scale[scale<1e-12]=1
            max_scaler=max(max_scaler,float(np.max(np.abs(mean-heads[arm+'_scaler_mean']))),float(np.max(np.abs(scale-heads[arm+'_scaler_scale']))))
            pred=((z-heads[arm+'_scaler_mean'])/heads[arm+'_scaler_scale'])@heads[arm+'_coef'].T+heads[arm+'_intercept']
            max_pred=max(max_pred,float(np.max(np.abs(pred-saved[arm]))))
            absolute=np.abs(y-pred);recomputed[arm]={'mean_mae_bp':float(np.average(absolute.mean(axis=1),weights=w)),'horizon_mae_bp':np.average(absolute,axis=0,weights=w).tolist()}
            if not use:base=absolute.mean(axis=1)
            else:gain=base-absolute.mean(axis=1)
        assert max_pred<1e-8 and max_scaler<1e-8
        score=json.loads((a.campaign/'score/metrics.json').read_text());max_metric=0.
        for arm in ARMS:
            max_metric=max(max_metric,abs(score['metrics'][arm]['mean_mae_bp']-recomputed[arm]['mean_mae_bp']),float(np.max(np.abs(np.array(score['metrics'][arm]['horizon_mae_bp'])-recomputed[arm]['horizon_mae_bp']))))
        ci={}
        for block in (5,10):
            point,interval=bootstrap(gain,w,instants,block);original=score['text_plus_metadata_gain_vs_metadata'][f'date_block_{block}']
            max_metric=max(max_metric,abs(point-original['gain_bp']),float(np.max(np.abs(interval-original['ci95_bp']))));ci[str(block)]={'gain_bp':point,'ci95_bp':interval.tolist()}
        assert max_metric<1e-10
    result={'frozen_sha256':FREEZE,'documents':149,'training_documents':171,'fold_fit_development_counts':[[42,42],[84,45],[129,42]],
        'source_input_and_freeze_sha256_verified':True,'training_identity_and_targets_match':True,'development_reference_identity_and_weight_bytes_match':True,'fold_dates_and_support_independently_reconstructed':True,
        'no_price_design_verified':True,'full_refit_head_scaler_max_absolute_difference':max_scaler,'frozen_head_prediction_max_absolute_difference_bp':max_pred,
        'solver_certificates':len(cert),'max_normal_equation_relative_residual':max(c['normal_equation_relative_residual'] for c in cert),
        'score_and_ci_max_absolute_difference_bp':max_metric,'independent_metrics':recomputed,'independent_intervals':ci,
        'scope':'Read-only, no fitting; independently reconstruct full-fit scaler, design, heads, scores and date-block bootstrap.'}
    (HERE/'verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
