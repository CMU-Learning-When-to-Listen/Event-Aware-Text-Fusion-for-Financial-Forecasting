"""Stage-separated framing Ridge. Never train on validation outcomes.

prepare creates feature-only arrays and a separate outcome file; move the outcome
file out of reach before fit. fit writes frozen predictions/receipt; score is
once-only and requires those hashes. This is an operational, not OS, boundary.
"""
import argparse, hashlib, json, pickle, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.audit_fed_text_semantics import previous_public
from scripts.run_fed_text_information import date_folds, full_embeddings, instant_weights, weighted_metrics, weighted_median, block_gain
from scripts.run_fed_price_text_references import price_features, physical_support, matrices, fit_predict, subset

POLICIES=('raw-content-v1','model-default-v2')
ARMS=('PriceMetadata','raw-content-v1-Full','model-default-v2-Full','raw-content-v1-Delta','model-default-v2-Delta')
ALPHAS=(1.,100.,10000.)
DEPENDENCIES=('scripts/run_fed_price_text_references.py','scripts/run_fed_text_information.py',
              'scripts/encode_fed_qwen_chunks.py','scripts/audit_fed_text_semantics.py',
              'data/fed_spx_endpoints.py','scripts/qwen_input_policy.py',
              'experiments/fed-qwen-model-default-v2/train-cache.json')
def dependency_hashes(): return {k:sha(ROOT/k) for k in DEPENDENCIES}
def dump(path,obj):
    with path.open('x') as f: json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def checked_cache(directory, split):
    report=json.loads((directory/'aggregate.json').read_text()); path=directory/(split+'.npz')
    if sha(path)!=report['private_file_sha256'][path.name]: raise ValueError('embedding cache hash mismatch')
    return np.load(path,allow_pickle=False)
def prepare(a):
    if a.out.exists() or a.labels.exists(): raise FileExistsError('Output already exists')
    if a.out.resolve() in a.labels.resolve().parents: raise ValueError('Labels must be outside prepared workspace')
    pm=json.loads((a.price_cache/'metrics.json').read_text()); rows={}; prices={}; embeds={}; data={}; supports={}; reports=[]
    if pm['cohort_id']!='FED-PX6TX-ALL-CAL-REL5-EMB-v1': raise ValueError('Unexpected price cohort')
    model_manifest=json.loads((ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json').read_text())
    for split in ('train','val'):
        pp=a.price_cache/(split+'.npz')
        if sha(pp)!=pm['private_file_sha256'][pp.name]: raise ValueError('price cache hash mismatch')
        source=load_rows(a.text_dir,split); lookup={r['event_id']:r for r in source}
        with np.load(pp,allow_pickle=False) as z:
            ids=z['event_ids'].astype(str); anchors=z['anchor_times'].copy(); mins=z['past_minutes'].copy()
            if len(set(ids))!=len(ids) or set(ids)!=set(lookup): raise ValueError('event identity mismatch')
            rows[split]=[{k:lookup[x][k] for k in ('event_id','event_type','market_et','text_cutoff_utc')} for x in ids]
            prices[split]=price_features(z['history'],mins); supports[split]=physical_support(anchors,mins)
            # Training targets only until the final explicitly separated extraction.
            if split=='train': data['train_y']=z['returns'][:,[3,5]].copy()
        paired=[]
        for policy in POLICIES:
            directory=getattr(a,split+'_'+('raw' if policy==POLICIES[0] else 'default'))
            report=json.loads((directory/'aggregate.json').read_text())
            if report['input_policy']!=policy or report['source_jsonl_sha256'].get(split)!=sha(a.text_dir/(split+'.jsonl')):
                raise ValueError('Qwen policy or text source mismatch')
            if (report['model_revision']!=model_manifest['revision'] or report['model_id']!=model_manifest['model_id']
                or report['model_source_file_sha256']!=model_manifest['model_files_sha256']
                or report['batch_size']!=model_manifest['batch_size'] or report['dtype']!=model_manifest['dtype']
                or report['chunk_tokens']!=model_manifest['chunk_content_tokens']
                or report['script_sha256']!=sha(ROOT/'scripts/encode_fed_qwen_chunks.py')
                or report['input_policy_helper_sha256']!=sha(ROOT/'scripts/qwen_input_policy.py')
                or report['splits'][split]['tokens_lost']!=0):
                raise ValueError('Qwen model or token accounting mismatch')
            reports.append(report)
            with checked_cache(directory,split) as q:
                qids=q['event_ids'].astype(str); pos={x:i for i,x in enumerate(qids)}
                if len(pos)!=len(qids) or set(qids)!=set(ids): raise ValueError('embedding event mismatch')
                # Require same source order for the accounting comparison.
                paired.append({k:q[k].copy() for k in ('event_ids','doc_offsets','chunk_token_counts','doc_token_counts')})
                embeds[(split,policy)]=full_embeddings(q)[[pos[x] for x in ids]]
        for k in paired[0]:
            if not np.array_equal(paired[0][k],paired[1][k]): raise ValueError('policy metadata differs: '+k)
        token_order={v:i for i,v in enumerate(paired[0]['event_ids'].astype(str))}
        data[split+'_length']=np.log1p(paired[0]['doc_token_counts'][[token_order[x] for x in ids]]).astype(float)[:,None]
        data[split+'_price']=prices[split]
    for key in ('model_id','model_revision','model_source_file_sha256','chunk_tokens','batch_size','dtype','pooling','torch'):
        if any(r[key]!=reports[0][key] for r in reports[1:]): raise ValueError('Qwen environment differs: '+key)
    if len(rows['train'])!=171 or len(rows['val'])!=149: raise ValueError('Unexpected cohort size')
    if set().union(*supports['train']) & set().union(*supports['val']): raise ValueError('train/validation support overlap')
    folds,fold_audit=date_folds(rows['train'],supports['train']); combined=rows['train']+rows['val']; prior=previous_public(combined)
    for policy in POLICIES:
        full=np.concatenate([embeds[(s,policy)] for s in ('train','val')]); mask=prior>=0
        delta=(full-full[np.maximum(prior,0)])*mask[:,None]
        for split,sl in [('train',slice(0,171)),('val',slice(171,None))]:
            data[split+'_'+policy+'_full']=full[sl]; data[split+'_'+policy+'_delta']=delta[sl]
    gap=np.array([0 if j<0 else (pd.Timestamp(combined[i]['market_et'])-pd.Timestamp(combined[j]['market_et'])).total_seconds()/86400 for i,j in enumerate(prior)])
    for split,sl in [('train',slice(0,171)),('val',slice(171,None))]:
        data[split+'_availability']=np.column_stack([data.pop(split+'_length'),(prior[sl]>=0),np.log1p(gap[sl])])
    metadata={'rows':rows,'folds':[{'fit':i.tolist(),'dev':j.tolist()} for i,j in folds], 'fold_audit':fold_audit,
        'source_sha256':{str(p):sha(p) for p in (a.price_cache/'metrics.json',a.price_cache/'train.npz',a.price_cache/'val.npz',a.text_dir/'train.jsonl',a.text_dir/'val.jsonl')},
        'encoding_sha256':{s+'_'+p:sha(getattr(a,s+'_'+('raw' if p==POLICIES[0] else 'default'))/(s+'.npz')) for s in ('train','val') for p in POLICIES},
        'token_metadata_equal':True,'cross_split_shared_support':0,'development_role':'previously exposed, not independent', 'source_script_sha256':sha(Path(__file__)), 'dependencies_sha256':dependency_hashes(), 'encoder_model_source_sha256':reports[0]['model_source_file_sha256'], 'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'encoder_torch':reports[0]['torch']}}
    # Trusted preparation is the only step before scoring that accesses old val labels.
    with np.load(a.price_cache/'val.npz',allow_pickle=False) as z:
        label_ids=z['event_ids'].astype(str); labels=z['returns'][:,[3,5]].copy()
    a.out.mkdir(parents=True,exist_ok=False); np.savez_compressed(a.out/'features.npz',**data);dump(a.out/'metadata.json',metadata)
    with a.labels.open('xb') as f: np.savez_compressed(f,event_ids=label_ids,truth=labels)
    dump(a.out/'prepared.json',{'feature_sha256':sha(a.out/'features.npz'),'metadata_sha256':sha(a.out/'metadata.json'),
        'labels_sha256':sha(a.labels),'dependencies_sha256':dependency_hashes(),'validation_labels_separate':True,'label_extraction':'trusted prepare only; not used for selection','source_sha256':sha(Path(__file__))})

def features(z,split,policy):
    return {'price':z[split+'_price'],'availability':z[split+'_availability'], 'full':z[split+'_'+policy+'_full'], 'delta':z[split+'_'+policy+'_delta']}
def fit(a):
    if a.out.exists(): raise FileExistsError('Fit output exists')
    if sha(a.prepared/'prepared.json')!=a.reviewed_prepared_sha256: raise ValueError('Prepared receipt not reviewed')
    prepared=json.loads((a.prepared/'prepared.json').read_text())
    if sha(a.prepared/'features.npz')!=prepared['feature_sha256'] or sha(a.prepared/'metadata.json')!=prepared['metadata_sha256'] or sha(Path(__file__))!=prepared['source_sha256'] or dependency_hashes()!=prepared['dependencies_sha256']: raise ValueError('prepared hash changed')
    if any(p.name.endswith('.npz') and p.name!='features.npz' for p in a.prepared.iterdir()): raise ValueError('Unexpected NPZ in fit workspace')
    m=json.loads((a.prepared/'metadata.json').read_text()); tr=m['rows']['train']; va=m['rows']['val']; folds=[(np.array(x['fit']),np.array(x['dev'])) for x in m['folds']]
    if len(tr)!=171 or len(va)!=149 or len(folds)!=3: raise ValueError('unexpected metadata')
    with np.load(a.prepared/'features.npz',allow_pickle=False) as z: d={k:z[k].copy() for k in z.files}
    if any('val_y' in k or 'val_truth' in k or 'val_returns' in k for k in d): raise ValueError('Development targets in fit input')
    y=d['train_y']; allrows={'train':tr,'val':va}; training={p:features(d,'train',p) for p in POLICIES}; future={p:features(d,'val',p) for p in POLICIES}
    if not all(np.array_equal(training[POLICIES[0]][k],training[POLICIES[1]][k]) and np.array_equal(future[POLICIES[0]][k],future[POLICIES[1]][k]) for k in ('price','availability')): raise ValueError('common features changed')
    selected={}; curves={}; predictions={}; weights={}; solver_audit={}; n=len(tr)
    with threadpool_limits(limits=4):
        for arm in ARMS:
            policy=POLICIES[0] if arm=='PriceMetadata' else arm.rsplit('-',1)[0]
            name='PriceMetadata' if arm=='PriceMetadata' else 'PriceMetadata'+arm.rsplit('-',1)[1]
            f=training[policy]; candidates=[]
            for alpha in ALPHAS:
                loss=total=0.;details=[]
                for fit_ix,dev_ix in folds:
                    score=fit_predict(name,alpha,[tr[i] for i in fit_ix],[tr[i] for i in dev_ix],subset(f,fit_ix),subset(f,dev_ix),y[fit_ix]); w=instant_weights([tr[i]['market_et'] for i in dev_ix]); metric=weighted_metrics(y[dev_ix],score,w); loss+=metric['mean_mae_bp']*w.sum();total+=w.sum();details.append(metric)
                candidates.append({'alpha':alpha,'pooled_mae_bp':loss/total,'folds':details})
            chosen=min(candidates,key=lambda x:(x['pooled_mae_bp'],-x['alpha']));selected[arm]=chosen['alpha'];curves[arm]=candidates
            x,v,scaler=matrices(name,tr,va,f,future[policy]); model=Ridge(alpha=chosen['alpha'],solver='lsqr',tol=1e-8,max_iter=10000).fit(x,y,sample_weight=instant_weights([r['market_et'] for r in tr])); predictions[arm]=model.predict(v);weights[arm]={'model':model,'scaler':scaler,'design':v}
            w=instant_weights([r['market_et'] for r in tr]); residual=model.predict(x)-y
            gradient=x.T@(w[:,None]*residual)+chosen['alpha']*model.coef_.T
            scale=max(float(np.linalg.norm(x.T@(w[:,None]*y))),1e-30)
            solver_audit[arm]={'relative_normal_equation_residual':float(np.linalg.norm(gradient)/scale),'iterations':np.asarray(model.n_iter_).tolist()}
            if not np.isfinite(solver_audit[arm]['relative_normal_equation_residual']): raise ValueError('Nonfinite Ridge certificate')
        predictions['TrainMedian']=np.broadcast_to(weighted_median(y,instant_weights([r['market_et'] for r in tr])),(len(va),2)).copy()
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'weights.pkl').open('xb') as f: pickle.dump(weights,f,protocol=pickle.HIGHEST_PROTOCOL)
    np.savez_compressed(a.out/'predictions.npz',event_ids=np.array([r['event_id'] for r in va]),instants=np.array([r['market_et'] for r in va]),**predictions)
    dump(a.out/'selection.json',{'selected':selected,'folds':curves,'full_fit_solver_audit':solver_audit,'validation_outcomes_accessed':False})
    dump(a.out/'frozen.json',{'prepared_sha256':sha(a.prepared/'prepared.json'),'labels_sha256':prepared['labels_sha256'], 'source_sha256':sha(Path(__file__)),'weights_sha256':sha(a.out/'weights.pkl'),'predictions_sha256':sha(a.out/'predictions.npz'),'selection_sha256':sha(a.out/'selection.json'),'dependencies_sha256':dependency_hashes(),'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'validation_labels_accessed':False,'status':'frozen'})

def score(a):
    if sha(a.frozen/'frozen.json')!=a.reviewed_frozen_sha256: raise ValueError('Frozen receipt not reviewed')
    fr=json.loads((a.frozen/'frozen.json').read_text())
    for name,key in [('weights.pkl','weights_sha256'),('predictions.npz','predictions_sha256'),('selection.json','selection_sha256')]:
        if sha(a.frozen/name)!=fr[key]: raise ValueError('Frozen file mismatch: '+name)
    if sha(Path(__file__))!=fr['source_sha256'] or dependency_hashes()!=fr['dependencies_sha256'] or fr['status']!='frozen': raise ValueError('Source or status mismatch')
    if a.out.exists(): raise FileExistsError('Score attempt already exists')
    marker={'frozen_sha256':sha(a.frozen/'frozen.json'),'status':'started'}
    dump(a.frozen/'scoring-started.json',marker)
    a.out.mkdir(parents=True,exist_ok=False);dump(a.out/'scoring-started.json',marker)
    # No label bytes are accessed before the immutable marker above.
    if sha(a.labels)!=fr['labels_sha256']: raise ValueError('label mismatch')
    with np.load(a.frozen/'predictions.npz',allow_pickle=False) as z: d={k:z[k].copy() for k in z.files}
    with np.load(a.labels,allow_pickle=False) as z: ids=z['event_ids'].astype(str); y=z['truth'].copy()
    if not np.array_equal(ids,d['event_ids'].astype(str)) or y.shape!=(149,2) or not np.isfinite(y).all(): raise ValueError('labels do not match frozen order')
    w=instant_weights(d['instants']); metrics={k:weighted_metrics(y,d[k],w) for k in (*ARMS,'TrainMedian')}
    pairs=[(arm,'PriceMetadata') for arm in ARMS if arm!='PriceMetadata']+[(POLICIES[1]+'-'+form,POLICIES[0]+'-'+form) for form in ('Full','Delta')]
    comparisons={f'{x}_vs_{b}':{str(n):block_gain(y,d[b],d[x],d['instants'],block=n,draws=2000) for n in (5,10)} for x,b in pairs}
    np.savez_compressed(a.out/'private-predictions.npz',truth=y,weights=w,**d)
    dump(a.out/'metrics.json',{'status':'completed_exploratory','documents':len(ids),'dates':len(set(d['instants'].astype('U10'))),'metrics':metrics,'paired_gain':comparisons,'frozen_sha256':sha(a.frozen/'frozen.json'),'limitation':'Previously exposed validation outcomes; no independent confirmation.'})

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='stage',required=True)
    q=sp.add_parser('prepare')
    for key in ('price-cache','text-dir','train-raw','train-default','val-raw','val-default','out','labels'):q.add_argument('--'+key,type=Path,required=True)
    q=sp.add_parser('fit');q.add_argument('--prepared',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--reviewed-prepared-sha256',required=True)
    q=sp.add_parser('score');q.add_argument('--frozen',type=Path,required=True);q.add_argument('--labels',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--reviewed-frozen-sha256',required=True)
    a=p.parse_args();globals()[a.stage](a)
if __name__=='__main__': main()
