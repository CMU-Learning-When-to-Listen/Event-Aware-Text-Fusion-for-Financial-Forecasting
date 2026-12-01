#!/usr/bin/env python3
"""Freeze two corrected-Qwen text/metadata Ridge references without validation labels."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CAMPAIGN='fed-text-only-corrected-ridge-v1'
PINS={'prepared':'be2737df277429edc3ad2e8844690b69692ddbda02f5a93b004cadc6a20b027b','features':'ce46d960f0de292eda2b3c231c56a28de7fc66e221877192915e52a6e6b9808e','metadata':'7410065ed354c02b5526aeab9e9c5dd16695886500f4a93a2bf5a2da8ed09a1c','train_events':'ef98da18cc6d70fe240c20fa454fc16b721d07a945f43a065e5fd7606015ef92','full_reference_receipt':'481b9ace48f221141d89c8feff9d7a73f329cf8d782def19c58421b2c2eb03d1','labels':'18279c1f4a5ba88ab0849e371abaf39d9482ac7bff08cb299c9fbb1e949205c1','full_freeze':'36d0e5c7a24404d984caba813565fe5c81713f9646bf72174ef9b0828d65cf39'}
ALPHAS=(1.,100.,10000.)
ARMS=('MetadataAvailability','FullText+MetadataAvailability')
FEATURE_KEYS=('train_y','train_availability','val_availability','train_model-default-v2_full','val_model-default-v2_full')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def pin(path,digest):
    if sha(path)!=digest:raise ValueError('input hash mismatch: '+str(path))

def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def weights(instants):
    _,inv,n=np.unique(np.asarray(instants).astype(str),return_inverse=True,return_counts=True)
    return 1./n[inv]

def adopt_reference_weights(instants, reference_weights):
    """Retain the reference bytes after checking inverse-instant agreement."""
    expected=weights(instants); actual=np.asarray(reference_weights)
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.allclose(actual,expected,rtol=1e-6,atol=1e-7):raise ValueError('reference weights mismatch')
    return actual.copy(),float(np.max(np.abs(actual.astype(np.float64)-expected)))

def raw_categories(rows):
    from datetime import datetime
    categories=[];cyclic=[]
    for r in rows:
        t=datetime.fromisoformat(r['market_et'].replace('Z','+00:00'))
        if t.tzinfo is None:raise ValueError('timezone required')
        # The frozen source represents the release in New York wall time.
        from zoneinfo import ZoneInfo
        t=t.astimezone(ZoneInfo('America/New_York'))
        categories.append([r['event_type'],str(t.weekday())]);a=(t.hour*60+t.minute)*2*np.pi/1440
        cyclic.append([np.sin(a),np.cos(a)])
    return np.asarray(categories),np.asarray(cyclic,dtype=np.float64)

def design(fit_rows,other_rows,fit_avail,other_avail,fit_full=None,other_full=None):
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    ca,xa=raw_categories(fit_rows);cb,xb=raw_categories(other_rows)
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False);ma=enc.fit_transform(ca);mb=enc.transform(cb)
    x=np.column_stack((ma,xa,fit_avail));v=np.column_stack((mb,xb,other_avail))
    if (fit_full is None)!=(other_full is None):raise ValueError('missing representation')
    if fit_full is not None:x=np.column_stack((x,fit_full));v=np.column_stack((v,other_full))
    scale=StandardScaler().fit(x,sample_weight=weights([r['market_et'] for r in fit_rows]))
    return scale.transform(x),scale.transform(v),{'mean':scale.mean_,'scale':scale.scale_,'categories':[x.tolist() for x in enc.categories_]}

def fit_solver(x,v,y,w,alpha):
    from sklearn.linear_model import Ridge
    model=Ridge(alpha=alpha,solver='lsqr',tol=1e-8,max_iter=10000).fit(x,y,sample_weight=w)
    residual=model.predict(x)-y;gradient=x.T@(w[:,None]*residual)+alpha*model.coef_.T
    centered=y-np.average(y,axis=0,weights=w);den=max(float(np.linalg.norm(x.T@(w[:,None]*centered))),1e-30)
    cert={'normal_equation_relative_residual':float(np.linalg.norm(gradient)/den),'intercept_abs_residual':float(np.max(np.abs(np.sum(w[:,None]*residual,axis=0)))),'iterations':np.asarray(model.n_iter_).tolist()}
    if not np.isfinite(list(cert.values())[:2]).all() or max(cert['iterations'])>=10000:raise ValueError('LSQR certificate invalid or iteration cap reached')
    return model.predict(v),model,cert

def validate_folds(rows,folds,audit):
    if len(folds)!=3 or len(audit['folds'])!=3:raise ValueError('fold count')
    for (f,v),item,expected in zip(folds,audit['folds'],((42,42),(84,45),(129,42))):
        if (len(f),len(v))!=expected or len(set(f))!=len(f) or len(set(v))!=len(v) or set(f)&set(v) or min(f)<0 or min(v)<0 or max(f)>=171 or max(v)>=171:raise ValueError('fold indices')
        if max(rows[i]['market_et'][:10] for i in f)>=min(rows[i]['market_et'][:10] for i in v) or item['cross_fold_shared_bars']!=0 or item['fit_docs']!=len(f) or item['development_docs']!=len(v):raise ValueError('fold chronology/support')

def fit(a):
    from threadpoolctl import threadpool_limits
    from sklearn import __version__ as sklearn_version
    for name,path in [('prepared',a.prepared/'prepared.json'),('features',a.prepared/'features.npz'),('metadata',a.prepared/'metadata.json'),('train_events',a.train_events),('full_reference_receipt',a.reference_receipt),('full_freeze',a.full_freeze)]:pin(path,PINS[name])
    prep=json.loads((a.prepared/'prepared.json').read_text());meta=json.loads((a.prepared/'metadata.json').read_text());ref=json.loads(a.reference_receipt.read_text());freeze=json.loads(a.full_freeze.read_text())
    if prep['feature_sha256']!=PINS['features'] or prep['metadata_sha256']!=PINS['metadata'] or meta['encoding_sha256']['train_model-default-v2']!='a6984387a100fcd5df0f05d94c682875e846eebdc93930216e6fcd451283abc4' or meta['encoding_sha256']['val_model-default-v2']!='8a55e6fe5fa726f7a902350cb26248fe97c5297460be9340ec375c0b3e47727a' or meta['cross_split_shared_support']!=0:raise ValueError('corrected encoding provenance')
    if ref['status']!='frozen' or ref['freeze_sha256']!=PINS['full_freeze'] or ref['labels_sha256']!=PINS['labels'] or freeze['event_pack_sha256']!=PINS['train_events']:raise ValueError('full refit provenance')
    pin(a.reference,ref['predictions_sha256'])
    with np.load(a.prepared/'features.npz',allow_pickle=False) as z:
        if any(k.startswith('val_') and any(t in k for t in ('truth','return','target','_y')) for k in z.files):raise ValueError('validation labels in input')
        d={k:z[k].copy() for k in FEATURE_KEYS}
    train=meta['rows']['train'];val=meta['rows']['val'];folds=[(np.asarray(x['fit'],int),np.asarray(x['dev'],int)) for x in meta['folds']]
    if len(train)!=171 or len(val)!=149 or d['train_y'].shape!=(171,2) or d['train_availability'].shape!=(171,3) or d['val_availability'].shape!=(149,3):raise ValueError('cohort shape')
    for key,n in (('train_model-default-v2_full',171),('val_model-default-v2_full',149)):
        x=d[key]
        if x.shape!=(n,1024) or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5,rtol=1e-5):raise ValueError('full embeddings')
    if not all(np.isfinite(d[k]).all() for k in FEATURE_KEYS):raise ValueError('nonfinite inputs')
    validate_folds(train,folds,meta['fold_audit']); tids=np.asarray([r['event_id'] for r in train]);vids=np.asarray([r['event_id'] for r in val]);ti=np.asarray([r['market_et'] for r in train]);vi=np.asarray([r['market_et'] for r in val])
    if len(set(tids))!=171 or len(set(vids))!=149 or set(tids)&set(vids):raise ValueError('identity')
    with np.load(a.train_events,allow_pickle=False) as e:
        if not np.array_equal(tids,e['event_ids'].astype(str)) or not np.array_equal(ti,e['release_instants'].astype(str)) or not np.allclose(d['train_y'],e['targets_bp'][:,[3,5]],rtol=0,atol=1e-11) or not np.allclose(weights(ti),e['weights'],rtol=1e-6,atol=1e-7):raise ValueError('training identity/target mismatch')
    with np.load(a.reference,allow_pickle=False) as z:
        if not np.array_equal(vids,z['event_ids'].astype(str)) or not np.array_equal(vi,z['release_instants'].astype(str)):raise ValueError('development identity mismatch')
        val_weights,weight_difference=adopt_reference_weights(vi,z['weights'])
    if a.out.name!='frozen' or a.out.exists():raise ValueError('new campaign-local frozen directory required')
    curves={};selected={};heads={};out={'event_ids':vids,'release_instants':vi,'weights':val_weights}
    def rows_at(rows,ii):return [rows[i] for i in ii]
    with threadpool_limits(limits=4):
        for arm in ARMS:
            all_scores=[]
            for alpha in ALPHAS:
                total=den=0.;details=[]
                for fi,di in folds:
                    use=arm!='MetadataAvailability'
                    x,v,_=design(rows_at(train,fi),rows_at(train,di),d['train_availability'][fi],d['train_availability'][di],d['train_model-default-v2_full'][fi] if use else None,d['train_model-default-v2_full'][di] if use else None)
                    pred,_,cert=fit_solver(x,v,d['train_y'][fi],weights(ti[fi]),alpha);w=weights(ti[di]);mae=float(np.average(np.abs(pred-d['train_y'][di]).mean(axis=1),weights=w))
                    total+=mae*w.sum();den+=w.sum();details.append({'fit_documents':len(fi),'development_documents':len(di),'mean_mae_bp':mae,'solver':cert})
                all_scores.append({'alpha':alpha,'pooled_mean_mae_bp':total/den,'folds':details})
            choice=min(all_scores,key=lambda x:(x['pooled_mean_mae_bp'],-x['alpha']));selected[arm]=choice['alpha'];curves[arm]=all_scores
            use=arm!='MetadataAvailability';x,v,scaler=design(train,val,d['train_availability'],d['val_availability'],d['train_model-default-v2_full'] if use else None,d['val_model-default-v2_full'] if use else None)
            prediction,model,cert=fit_solver(x,v,d['train_y'],weights(ti),choice['alpha']);out[arm]=prediction
            heads[arm+'_coef']=model.coef_;heads[arm+'_intercept']=model.intercept_;heads[arm+'_scaler_mean']=scaler['mean'];heads[arm+'_scaler_scale']=scaler['scale'];heads[arm+'_categories_0']=np.array(scaler['categories'][0]);heads[arm+'_categories_1']=np.array(scaler['categories'][1]);heads[arm+'_alpha']=np.array(choice['alpha']);curves[arm+'_full_fit_certificate']=cert
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/'heads.npz',**heads);np.savez_compressed(a.out/'predictions.npz',**out)
    dump(a.out/'selection.json',{'train_folds_only':True,'alphas':list(ALPHAS),'selected':selected,'curves':curves,'tie_break':'larger alpha','validation_labels_opened':False})
    source={'scripts/fed_text_only_corrected_ridge.py':sha(Path(__file__)),'scripts/score_fed_text_only_corrected_ridge.py':sha(ROOT/'scripts/score_fed_text_only_corrected_ridge.py')}
    dump(a.out/'frozen.json',{'schema':CAMPAIGN+'-frozen-v1','status':'frozen','campaign_id':CAMPAIGN,'input_sha256':PINS,'reference_sha256':ref['predictions_sha256'],'heads_sha256':sha(a.out/'heads.npz'),'predictions_sha256':sha(a.out/'predictions.npz'),'selection_sha256':sha(a.out/'selection.json'),'source_sha256':source,'validation_labels_opened':False,'development_weights':'exact bytes from hash-pinned full-refit reference','development_weights_max_abs_difference_from_float64_inverse_instant':weight_difference,'numpy':np.__version__,'sklearn':sklearn_version,'limitation':'Corrected full text plus event metadata; not pure text or causal comparison.'})

def main():
    p=argparse.ArgumentParser()
    for name in ('prepared','train-events','full-freeze','reference','reference-receipt','out'):p.add_argument('--'+name,type=Path,required=True)
    fit(p.parse_args())
if __name__=='__main__':main()
