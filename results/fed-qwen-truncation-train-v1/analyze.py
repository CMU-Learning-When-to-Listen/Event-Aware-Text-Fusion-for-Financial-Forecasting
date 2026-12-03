#!/usr/bin/env python3
"""Corrected Qwen prefix/full versus price+metadata on train-only purged folds."""
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.linear_model import Ridge
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits
from scripts.fed_reference_training import load_train
from scripts.run_fed_price_text_references import ALPHAS,matrices,subset
from scripts.run_fed_text_information import instant_weights,weighted_metrics
from scripts.encode_fed_qwen_chunks import sha

PINS={'price':'30d50d2b954bcec22ef58324c353c1753a2dadb807cde1c77e0cb6a0981dd00d','qwen':'a6984387a100fcd5df0f05d94c682875e846eebdc93930216e6fcd451283abc4','text':'7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'}
SOURCES=('scripts/fed_reference_training.py','scripts/run_fed_price_text_references.py','scripts/run_fed_text_information.py','scripts/audit_fed_text_semantics.py','scripts/encode_fed_qwen_chunks.py')
ARMS=('PriceMetadata','CorrectedPrefix2048','CorrectedFull')
def solve(x,z,y,w,alpha):
    model=Ridge(alpha=alpha,solver='lsqr',tol=1e-8,max_iter=10000).fit(x,y,sample_weight=w)
    train=model.predict(x);gradient=x.T@(w[:,None]*(train-y))+alpha*model.coef_.T
    centered=y-np.average(y,axis=0,weights=w);scale=max(float(np.linalg.norm(x.T@(w[:,None]*centered))),1e-30)
    intercept=np.sum(w[:,None]*(train-y),axis=0)
    cert={'normal_equation_relative_residual':float(np.linalg.norm(gradient)/scale),'intercept_abs_residual':float(np.max(np.abs(intercept))),
          'iterations':np.asarray(model.n_iter_).tolist()}
    if not all(np.isfinite(v) for v in (cert['normal_equation_relative_residual'],cert['intercept_abs_residual'])):
        raise ValueError('Nonfinite solver certificate')
    return model.predict(z),cert

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('price-cache','qwen-cache','text-dir','out','private-out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.private_out.exists():raise FileExistsError('Output already exists')
    files={'price':a.price_cache/'train.npz','qwen':a.qwen_cache/'train.npz','text':a.text_dir/'train.jsonl'}
    for k,path in files.items():
        if sha(path)!=PINS[k]:raise ValueError('Pinned '+k+' mismatch')
    pm=json.loads((a.price_cache/'metrics.json').read_text());qm=json.loads((a.qwen_cache/'aggregate.json').read_text())
    if pm['cohort_id']!='FED-PX6TX-ALL-CAL-REL5-EMB-v1' or pm['private_file_sha256']['train.npz']!=PINS['price'] or qm['input_policy']!='model-default-v2' or qm['private_file_sha256']['train.npz']!=PINS['qwen'] or qm['source_jsonl_sha256']!={'train':PINS['text']}:
        raise ValueError('Input audit/policy mismatch')
    resource.setrlimit(resource.RLIMIT_CPU,(180,180));start=time.monotonic()
    rows,features,y,folds,prov=load_train(a,include_embeddings=True)
    with np.load(files['qwen'],allow_pickle=False) as z:
        ids=z['event_ids'].astype(str);lookup={k:i for i,k in enumerate(ids)};order=[lookup[r['event_id']] for r in rows]
        prefix=z['first2048_embeddings'][order].astype(np.float64);counts=z['doc_token_counts'][order];first=z['first2048_token_counts'][order]
    if prefix.shape!=(171,1024) or not np.isfinite(prefix).all() or not np.array_equal(first,np.minimum(counts,2048)) or (np.linalg.norm(prefix,axis=1)<=0).any():
        raise ValueError('Prefix vectors or token counts invalid')
    full=features['full'].copy(); outputs={k:[] for k in ARMS};private={}
    # No arm-specific metadata, price, prior-availability, scaler rule, folds or labels.
    with threadpool_limits(limits=4):
        for arm in ARMS:
            for alpha in ALPHAS:
                detail=[];weight_sum=weighted_error=0.
                for number,(fit,dev) in enumerate(folds,1):
                    fr=[rows[i] for i in fit];dr=[rows[i] for i in dev];ff=subset(features,fit);df=subset(features,dev)
                    name='PriceMetadata' if arm=='PriceMetadata' else 'PriceMetadataFull'
                    if arm!='PriceMetadata':
                        representation=prefix if arm=='CorrectedPrefix2048' else full;ff['full']=representation[fit];df['full']=representation[dev]
                    x,z,_=matrices(name,fr,dr,ff,df);wfit=instant_weights([r['market_et'] for r in fr]);wdev=instant_weights([r['market_et'] for r in dr])
                    pred,cert=solve(x,z,y[fit],wfit,alpha);metric=weighted_metrics(y[dev],pred,wdev)
                    detail.append({'fold':number,'fit_documents':len(fit),'development_documents':len(dev),'development_instants':float(wdev.sum()),'mae':metric,'solver':cert})
                    weighted_error+=metric['mean_mae_bp']*wdev.sum();weight_sum+=wdev.sum()
                    k=arm+'_a'+str(int(alpha))+'_fold'+str(number)
                    private[k+'_prediction']=pred;private[k+'_truth']=y[dev];private[k+'_weights']=wdev;private[k+'_event_ids']=np.array([r['event_id'] for r in dr]);private[k+'_instants']=np.array([r['market_et'] for r in dr])
                outputs[arm].append({'alpha':alpha,'pooled_mae_bp':weighted_error/weight_sum,'folds':detail})
    selected={k:min(v,key=lambda t:(t['pooled_mae_bp'],-t['alpha']))['alpha'] for k,v in outputs.items()}
    maxres=max(f['solver']['normal_equation_relative_residual'] for values in outputs.values() for row in values for f in row['folds'])
    metrics={'run_id':'fed-qwen-truncation-train-v1','status':'completed_exploratory_train_only','cohort_id':pm['cohort_id'],'documents':171,
             'arms':outputs,'selected_alpha':selected,'selection':'earliest minimum pooled instant-weighted 20/30 MAE, alpha ties choose larger',
             'oof_unique_documents':len(set(i for _,ix in folds for i in ix)), 'max_normal_equation_relative_residual':maxres,
             'input_policy':'model-default-v2','first2048_unit':'Qwen content token IDs','longer_than_2048_documents':int((counts>2048).sum()),
             'limitation':'Fold selection and score reuse the same original-training dates; not independent confirmation; token chunks are not linguistic paragraphs.'}
    # Record exact source and audited private-file bytes, but no event rows in public output.
    prov['qwen_input_policy']='model-default-v2';prov['source_sha256']={k:sha(ROOT/k) for k in SOURCES};prov['analyzer_sha256']=sha(Path(__file__))
    prov['input_sha256']={k:sha(v) for k,v in files.items()};prov['input_bytes']={k:v.stat().st_size for k,v in files.items()};prov['qwen_revision']=qm['model_revision'];prov['environment']={'python':sys.version.split()[0],'numpy':np.__version__,'scikit_learn':sklearn_version};prov['runtime_seconds']=time.monotonic()-start
    # Fold audit can contain event IDs; retain full version privately.
    full_folds=prov.pop('folds');prov['fold_summary']=[{k:v for k,v in f.items() if k!='purged_event_ids'} for f in full_folds['folds']]
    a.private_out.mkdir(parents=True,exist_ok=False);np.savez_compressed(a.private_out/'predictions.npz',**private);(a.private_out/'fold-audit.json').write_text(json.dumps(full_folds,indent=2)+'\n');prov['private_prediction_sha256']=sha(a.private_out/'predictions.npz')
    a.out.mkdir(parents=True,exist_ok=False)
    for name,obj in (('metrics.json',metrics),('provenance.json',prov)):(a.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'selected_alpha':selected,'max_normal_equation_relative_residual':maxres,'pooled_mae':{k:[x['pooled_mae_bp'] for x in v] for k,v in outputs.items()}},indent=2))
if __name__=='__main__':main()
