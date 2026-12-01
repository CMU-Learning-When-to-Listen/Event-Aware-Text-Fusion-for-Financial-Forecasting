#!/usr/bin/env python3
"""Fixed training-fold Ridge comparison of paragraph text representations."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits
from scripts.fed_reference_training import load_train
from scripts.run_fed_price_text_references import ALPHAS, matrices, subset
from scripts.run_fed_text_information import instant_weights, weighted_metrics
from scripts.encode_fed_qwen_chunks import sha

REFERENCE=ROOT/'results/fed-qwen-truncation-train-v1/analyze.py'
_spec=importlib.util.spec_from_file_location('qwen_train_truncation_reference',REFERENCE)
_reference=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reference)
solve=_reference.solve
PINS=_reference.PINS
UNKNOWN='testimony_quarles20181114a'
MAP_SHA='53f082812e0bbb7446a1383aa677ffed6e6faa6861b0b47e69516097ce8e89d2'
ENCODER_COMMIT='958e6885ff61bf2e151247c85cad7dc173175617'
ENCODER_SOURCES=frozenset(('scripts/encode_fed_qwen_paragraphs.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py'))
ARMS=('PriceMetadata','ContinuousFull','FullParagraph','ParagraphPrefix2048')


def validate_paragraph_audit(pa,manifest,manifest_sha,paragraph_sha,source_hash):
    if (pa.get('train_npz_sha256')!=paragraph_sha or pa.get('source_train_jsonl_sha256')!=PINS['text']
        or pa.get('map_sha256')!=MAP_SHA or pa.get('documents')!=170 or pa.get('paragraphs')!=5359
        or pa.get('excluded_unknown_id')!=UNKNOWN or pa.get('input_policy')!='model-default-v2'
        or pa.get('model_revision')!=manifest['revision'] or pa.get('model_files_sha256')!=manifest['model_files_sha256']
        or pa.get('model_manifest_sha256')!=manifest_sha or pa.get('code_commit')!=ENCODER_COMMIT
        or pa.get('validation_or_test_opened') is not False):
        raise ValueError('paragraph audit mismatch')
    sources=pa.get('source_sha256')
    if not isinstance(sources,dict) or set(sources)!=ENCODER_SOURCES:
        raise ValueError('paragraph encoder source set mismatch')
    for source,digest in sources.items():
        if source_hash(source)!=digest:raise ValueError('paragraph source differs: '+source)


def verify_cache_event_ids(ids,expected_sha):
    ids=np.asarray(ids).astype(str)
    if ids.ndim!=1 or hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=expected_sha:
        raise ValueError('paragraph cache event ID order SHA mismatch')


def restrict_folds(rows,folds,eligible):
    ids=[r['event_id'] for r in rows]
    if len(set(ids))!=len(ids) or len(set(eligible))!=len(eligible) or set(ids)-set(eligible)!={UNKNOWN} or set(eligible)-set(ids):
        raise ValueError('eligible cohort does not match fixed 170-document exclusion')
    mask=np.array([i in set(eligible) for i in ids],dtype=bool)
    output=[]
    for fit,dev in folds:
        fit=np.asarray(fit,dtype=int);dev=np.asarray(dev,dtype=int)
        if set(fit)&set(dev):raise ValueError('overlapping fold')
        fit=fit[mask[fit]];dev=dev[mask[dev]]
        if not len(fit) or not len(dev):raise ValueError('empty restricted fold')
        output.append((fit,dev))
    if len(output)!=3 or sum(len(dev) for _,dev in output)!=len({int(i) for _,dev in output for i in dev}):
        raise ValueError('expected three disjoint development blocks')
    return output


def align_paragraphs(rows,ids,full,prefix):
    ids=np.asarray(ids).astype(str);lookup={event:i for i,event in enumerate(ids)}
    if len(ids)!=170 or len(lookup)!=170 or full.shape!=(170,1024) or prefix.shape!=(170,1024):
        raise ValueError('paragraph representation shape or identity mismatch')
    for v in (full,prefix):
        if not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5,rtol=1e-5):
            raise ValueError('paragraph embeddings nonfinite or nonunit')
    eligible=[row['event_id'] for row in rows if row['event_id']!=UNKNOWN]
    if set(lookup)!=set(eligible):raise ValueError('paragraph IDs mismatch')
    aligned={name:np.zeros((len(rows),1024),dtype=np.float64) for name in ('FullParagraph','ParagraphPrefix2048')}
    for i,row in enumerate(rows):
        if row['event_id'] in lookup:
            j=lookup[row['event_id']];aligned['FullParagraph'][i]=full[j];aligned['ParagraphPrefix2048'][i]=prefix[j]
    return aligned,eligible


def compare(rows,features,y,folds,representations):
    results={arm:[] for arm in ARMS};private={};scalers={}
    with threadpool_limits(limits=4):
        for arm in ARMS:
            for alpha in ALPHAS:
                details=[];weighted_error=weight_sum=0.
                for number,(fit,dev) in enumerate(folds,1):
                    fr=[rows[i] for i in fit];dr=[rows[i] for i in dev]
                    ff=subset(features,fit);df=subset(features,dev)
                    name='PriceMetadata' if arm=='PriceMetadata' else 'PriceMetadataFull'
                    if arm!='PriceMetadata':
                        ff['full']=representations[arm][fit];df['full']=representations[arm][dev]
                    x,z,scale=matrices(name,fr,dr,ff,df)
                    wf=instant_weights([r['market_et'] for r in fr]);wd=instant_weights([r['market_et'] for r in dr])
                    pred,cert=solve(x,z,y[fit],wf,alpha);metric=weighted_metrics(y[dev],pred,wd)
                    details.append({'fold':number,'fit_documents':len(fit),'development_documents':len(dev),
                        'development_instants':float(wd.sum()),'mae':metric,'solver':cert})
                    weighted_error+=metric['mean_mae_bp']*wd.sum();weight_sum+=wd.sum()
                    key=arm+'_a'+str(int(alpha))+'_fold'+str(number)
                    private[key+'_prediction']=pred;private[key+'_truth']=y[dev];private[key+'_weights']=wd
                    private[key+'_event_ids']=np.asarray([r['event_id'] for r in dr]);private[key+'_instants']=np.asarray([r['market_et'] for r in dr])
                    scaler_key=arm+'_fold'+str(number)
                    scalers[scaler_key+'_mean']=scale.mean_;scalers[scaler_key+'_scale']=scale.scale_
                    scalers[scaler_key+'_variance']=scale.var_
                    scalers[scaler_key+'_fit_event_ids']=np.asarray([r['event_id'] for r in fr])
                    scalers[scaler_key+'_dev_event_ids']=np.asarray([r['event_id'] for r in dr])
                results[arm].append({'alpha':alpha,'pooled_mae_bp':weighted_error/weight_sum,'folds':details})
    selected={arm:min(values,key=lambda t:(t['pooled_mae_bp'],-t['alpha']))['alpha'] for arm,values in results.items()}
    # Same-alpha contrasts disclose sensitivity across the whole predeclared grid.
    sensitivity={arm:{str(int(row['alpha'])):{'pooled':row['pooled_mae_bp']-results['PriceMetadata'][i]['pooled_mae_bp'],
        'folds':[fold['mae']['mean_mae_bp']-baseline['mae']['mean_mae_bp']
                 for fold,baseline in zip(row['folds'],results['PriceMetadata'][i]['folds'])]}
        for i,row in enumerate(results[arm])} for arm in ARMS[1:]}
    return results,selected,sensitivity,private,scalers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('price-cache','qwen-cache','text-dir','paragraph-cache','out','private-out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--paragraph-sha256',required=True);p.add_argument('--paragraph-aggregate-sha256',required=True)
    a=p.parse_args()
    if a.out.exists() or a.private_out.exists():raise FileExistsError('output already exists')
    if any(not re.fullmatch(r'[0-9a-f]{64}',s) for s in (a.paragraph_sha256,a.paragraph_aggregate_sha256)):
        raise ValueError('invalid paragraph SHA pin')
    files={'price':a.price_cache/'train.npz','qwen':a.qwen_cache/'train.npz','text':a.text_dir/'train.jsonl',
           'paragraph':a.paragraph_cache/'train.npz','paragraph_audit':a.paragraph_cache/'aggregate.json'}
    for key,pin in {**PINS,'paragraph':a.paragraph_sha256,'paragraph_audit':a.paragraph_aggregate_sha256}.items():
        if sha(files[key])!=pin:raise ValueError('input SHA mismatch: '+key)
    pm=json.loads((a.price_cache/'metrics.json').read_text());qm=json.loads((a.qwen_cache/'aggregate.json').read_text())
    pa=json.loads(files['paragraph_audit'].read_text());manifest=json.loads((ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json').read_text())
    if (pm['cohort_id']!='FED-PX6TX-ALL-CAL-REL5-EMB-v1' or pm['private_file_sha256']['train.npz']!=PINS['price']
        or qm['input_policy']!='model-default-v2' or qm['private_file_sha256']['train.npz']!=PINS['qwen']
        or qm['source_jsonl_sha256']!={'train':PINS['text']} or qm['model_revision']!=manifest['revision']
        or qm['model_source_file_sha256']!=manifest['model_files_sha256']):raise ValueError('existing reference audit mismatch')
    manifest_sha=sha(ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json')
    validate_paragraph_audit(pa,manifest,manifest_sha,a.paragraph_sha256,lambda source:sha(ROOT/source))
    with np.load(files['paragraph'],allow_pickle=False) as z:
        ids=z['event_ids'].copy();full=z['full_paragraph_embeddings'].copy();prefix=z['paragraph_prefix2048_embeddings'].copy()
    verify_cache_event_ids(ids,pa.get('event_ids_sha256'))
    rows,features,y,folds,provenance=load_train(a,include_embeddings=True)
    aligned,eligible=align_paragraphs(rows,ids,full,prefix)
    folds=restrict_folds(rows,folds,eligible)
    representations={'ContinuousFull':features['full'],**aligned}
    results,selected,sensitivity,private,scalers=compare(rows,features,y,folds,representations)
    metrics={'run_id':'fed-qwen-paragraph-comparison-v1','status':'completed_exploratory_train_only',
        'cohort_id':'FED-PX6TX-ALL-CAL-REL5-EMB-train-PARA170-v1','documents':len(eligible),
        'oof_unique_documents':len({int(i) for _,dev in folds for i in dev}),
        'arms':results,'selected_alpha':selected,'same_alpha_mae_difference_vs_price_metadata_bp':sensitivity,
        'selection':'minimum pooled instant-weighted 20/30 MAE; ties choose larger alpha',
        'limitations':['Same original-training folds select alpha and report results; no independent inference.',
            'Paragraph tokenization and coverage differ from continuous-token representation; package comparison.',
            'Builder-normalized paragraphs do not certify original PDF layout or historical publication bytes.']}
    fold_audit=provenance.pop('folds')
    provenance['input_sha256'].update({k:sha(v) for k,v in files.items()})
    provenance.update(analyzer_sha256=sha(Path(__file__)),solver_reference_sha256=sha(REFERENCE),
        model_manifest_sha256=sha(ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json'),
        environment={'python':sys.version.split()[0],'numpy':np.__version__,'scikit_learn':sklearn_version},
        excluded_unknown_id=UNKNOWN,original_qwen_token_length_and_availability_retained=True,
        qwen_input_policy='model-default-v2',validation_opened=False,test_opened=False)
    a.private_out.mkdir(parents=True);np.savez_compressed(a.private_out/'oof.npz',**private)
    np.savez_compressed(a.private_out/'scalers-and-fold-ids.npz',**scalers)
    (a.private_out/'original-fold-audit.json').write_text(json.dumps(fold_audit,indent=2)+'\n')
    provenance['private_sha256']={f.name:sha(f) for f in a.private_out.iterdir() if f.is_file()}
    a.out.mkdir(parents=True)
    for name,obj in (('metrics.json',metrics),('provenance.json',provenance)):
        (a.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'selected_alpha':selected,'oof_documents':metrics['oof_unique_documents']}))

if __name__=='__main__':main()
