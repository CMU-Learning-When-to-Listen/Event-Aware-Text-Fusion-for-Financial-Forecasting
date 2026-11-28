"""Fixed CPU price/metadata/text-change references; train-only selection."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import (instant_weights, weighted_median, weighted_metrics,
    date_folds, full_embeddings, representations, block_gain, write_json)
from scripts.audit_fed_text_semantics import previous_public

NAMES = ('TrainMedian', 'MetadataAvailability', 'PriceMetadata', 'PriceMetadataFull', 'PriceMetadataDelta')
ALPHAS = (1., 100., 10000.)
ARCHITECTURES = {'TrainMedian':'TrainMedian', 'MetadataAvailability':'EventMetadata-Availability',
    'PriceMetadata':'none+PriceFeatures~none~Ridge',
    'PriceMetadataFull':'Qwen3-Embedding-0.6B(frozen)+PriceFeatures~TokenWeightedPool~Ridge',
    'PriceMetadataDelta':'Qwen3-Embedding-0.6B(frozen)+PriceFeatures~PastChangePool~Ridge'}


def price_features(history, minutes):
    """Twelve fixed observed-price summaries; no targets or fitted thresholds."""
    history, minutes = np.asarray(history,dtype=np.float64), np.asarray(minutes,dtype=np.float64)
    if history.ndim != 3 or history.shape[1:] != (4, 35) or minutes.shape != (len(history), 35):
        raise ValueError('Expected35 observed OHLC bars and matching PE')
    if not np.isfinite(history).all() or not np.isfinite(minutes).all() or np.any(minutes > 0):
        raise ValueError('Past features must be finite and available at decision')
    gaps = np.diff(minutes, axis=1)
    if np.any(gaps <= 0):
        raise ValueError('Observed times must increase')
    high, low, close = history[:, 1], history[:, 2], history[:, 3]
    if np.any(high < low):
        raise ValueError('Invalid observed OHLC range')
    values = [close[:, -1] - close[:, -1-lag] for lag in (1, 3, 6, 12, 34)]
    values.extend([high.max(1)-low.min(1), (high-low).mean(1)])
    mask = gaps == 5
    rms = np.sqrt(np.divide((np.diff(close, axis=1)**2 * mask).sum(1), mask.sum(1),
                           out=np.zeros(len(history)), where=mask.sum(1)>0))
    values.extend([rms, np.log1p(gaps.max(1)/5), -minutes[:, -1]/60,
                   (gaps > 5).any(1), high[:, -6:].max(1)-low[:, -6:].min(1)])
    return np.column_stack(values).astype(np.float64)


def physical_support(anchor_times, minutes):
    if not np.isfinite(minutes).all() or np.any(minutes != np.round(minutes)):
        raise ValueError('Expected integral observed minute offsets')
    end = ((pd.DatetimeIndex(anchor_times).tz_localize('America/New_York') + pd.Timedelta(minutes=5))
           .tz_convert('UTC').tz_localize(None).to_numpy())
    past = end[:, None] + minutes.astype(np.int64) * np.timedelta64(1,'m')
    target = end[:, None] + np.arange(7) * np.timedelta64(5, 'm')
    return [set(a.astype(np.int64)) | set(b.astype(np.int64)) for a, b in zip(past, target)]


def load_inputs(args):
    pm = json.loads((args.price_cache/'metrics.json').read_text())
    qm = json.loads((args.qwen_cache/'aggregate.json').read_text())
    rows, features, truth, supports = {}, {}, {}, {}
    for split in ('train', 'val'):
        pfile, tfile = args.price_cache/(split+'.npz'), args.qwen_cache/(split+'.npz')
        if sha(pfile) != pm['private_file_sha256'][pfile.name] or sha(tfile) != qm['private_file_sha256'][tfile.name]:
            raise ValueError('Audited cache bytes changed')
        p, t = np.load(pfile, allow_pickle=False), np.load(tfile, allow_pickle=False)
        source = {r['event_id']: r for r in load_rows(args.text_dir, split)}
        ids = p['event_ids'].astype(str)
        if set(ids) != set(source) or len(set(ids)) != len(ids):
            raise ValueError('Price/text document membership mismatch')
        rows[split] = [source[event] for event in ids]
        lookup = {event:i for i,event in enumerate(t['event_ids'].astype(str))}
        text_order = [lookup[event] for event in ids]
        features[split] = {'price': price_features(p['history'],p['past_minutes']),
            'full': full_embeddings(t)[text_order],
            'length': np.log1p(t['doc_token_counts'][text_order]).astype(float)[:,None]}
        supports[split] = physical_support(p['anchor_times'],p['past_minutes'])
        # Selection boundaries are fixed from metadata before targets are accessed.
        if split == 'train':
            _, initial = date_folds(rows[split], [set() for _ in rows[split]])
            write_json(args.out/'metadata-plan.json', initial)
        truth[split] = p['returns'][:,[3,5]]
    if set().union(*supports['train']) & set().union(*supports['val']):
        raise ValueError('Cross-split price support')
    combined = rows['train'] + rows['val']
    full = np.concatenate([features[s]['full'] for s in ('train','val')])
    previous = previous_public(combined)  # Fixed statement/minutes novelty rule.
    # Deterministic past-only same-kind donor for a secondary inference comparison.
    donor = previous_public(combined, tuple(sorted({r['event_type'] for r in combined})))
    offset = 0
    for split in ('train','val'):
        n = len(rows[split]); ix = np.arange(offset,offset+n); prior = previous[ix]; mask=prior>=0
        features[split]['delta'] = (full[ix]-full[np.maximum(prior,0)]) * mask[:,None]
        gap=np.zeros(n)
        for j,k in enumerate(prior):
            if k>=0:
                gap[j]=(pd.Timestamp(combined[ix[j]]['market_et'])-pd.Timestamp(combined[k]['market_et'])).total_seconds()/86400
        # Availability, length and gap are included in every nonconstant reference.
        features[split]['availability'] = np.column_stack([features[split]['length'],mask,np.log1p(gap)])
        offset += n
    folds, audit_folds = date_folds(rows['train'],supports['train'])
    if audit_folds['date_blocks'] != initial['date_blocks']:
        raise ValueError('Metadata date boundaries changed')
    report = {'run_id':'fed-price-text-references-v1','code_commit':args.code_commit,
        'cohort_id':pm['cohort_id'],'splits':{s:{'documents':len(rows[s]),
            'instants':len({r['market_et'] for r in rows[s]}),'dates':len({r['market_et'][:10] for r in rows[s]}),
            'novelty_with_previous':int(features[s]['availability'][:,1].sum()),
            'target_sha256':hashlib.sha256(truth[s].tobytes()).hexdigest()} for s in rows},
        'folds':audit_folds,'price_features':12,'text_features':1024,'alphas':list(ALPHAS),
        'candidates':list(NAMES),'architectures':ARCHITECTURES,
        'objective':'instant-weighted squared-error Ridge; selected on mean20/30minute MAE',
        'selection':'three expanding date-grouped support-purged train folds; pooled instant-weighted MAE; ties larger alpha',
        'metadata':'fit-local type/weekday onehot, release-hour sin/cos; log token count, has_previous, log previous-gap-days in all nonconstant arms',
        'novelty':'same-kind statement/minutes strictly previously public; zero+mask for missing; not monetary surprise',
        'donor':'latest eligible prior same-type document, all types; earlier cutoff/market and prior market+5min<current cutoff; inference only',
        'input_sha256':{p:sha(q) for p,q in {'price_audit':args.price_cache/'metrics.json','qwen_aggregate':args.qwen_cache/'aggregate.json',
            'train_jsonl':args.text_dir/'train.jsonl','val_jsonl':args.text_dir/'val.jsonl'}.items()},
        'source_sha256':{p:sha(ROOT/p) for p in ['scripts/run_fed_price_text_references.py','scripts/run_fed_text_information.py','scripts/audit_fed_text_semantics.py']},
        'market_test_scored':False,'validation_role':'reused exploratory validation; fixed candidates once'}
    return rows,features,truth,folds,report,full,donor[len(rows['train']):]


def matrices(name, fit_rows, eval_rows, fit, other):
    meta, value = representations('EventMetadata',fit_rows,eval_rows,{}, {})
    x=np.column_stack([meta,fit['availability']]);z=np.column_stack([value,other['availability']])
    if name!='MetadataAvailability':
        x=np.column_stack([x,fit['price']]);z=np.column_stack([z,other['price']])
    key={'PriceMetadataFull':'full','PriceMetadataDelta':'delta'}.get(name)
    if key:
        x=np.column_stack([x,fit[key]]);z=np.column_stack([z,other[key]])
    scale=StandardScaler().fit(x,sample_weight=instant_weights([r['market_et'] for r in fit_rows]))
    return scale.transform(x),scale.transform(z),scale


def fit_predict(name, alpha, rows, future_rows, features, other, truth):
    w=instant_weights([r['market_et'] for r in rows])
    if name=='TrainMedian':
        return np.broadcast_to(weighted_median(truth,w),(len(future_rows),2)).copy()
    x,z,_=matrices(name,rows,future_rows,features,other)
    model=Ridge(alpha=alpha,solver='lsqr',tol=1e-8,max_iter=10000).fit(x,truth,sample_weight=w)
    return model.predict(z)


def subset(features, ids):
    return {k:v[ids] for k,v in features.items()}


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'validation-started.json').exists() or (args.out/'metrics.json').exists():
        raise ValueError('Already scored; preserve existing outputs')
    rows,features,y,folds,audit,full,donor=load_inputs(args)
    encoded=json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+'\n';path=args.out/'audit.json'
    if not args.audit_only and (not path.exists() or sha(path)!=args.reviewed_audit_sha256 or path.read_text()!=encoded):
        raise ValueError('Requires exact reviewed audit before fitting')
    path.write_text(encoded)
    if args.audit_only:
        print(json.dumps({'audit_sha256':sha(path),'splits':audit['splits'],'folds':audit['folds']}));return
    selected,selection={},{}
    with threadpool_limits(limits=4):
        for name in NAMES:
            candidates=[]
            for alpha in ((0.,) if name=='TrainMedian' else ALPHAS):
                errors,total,detail=0.,0.,[]
                for fit,dev in folds:
                    pred=fit_predict(name,alpha,[rows['train'][i] for i in fit],[rows['train'][i] for i in dev],
                        subset(features['train'],fit),subset(features['train'],dev),y['train'][fit])
                    w=instant_weights([rows['train'][i]['market_et'] for i in dev]);m=weighted_metrics(y['train'][dev],pred,w)
                    errors+=m['mean_mae_bp']*w.sum();total+=w.sum();detail.append(m)
                candidates.append({'alpha':alpha,'pooled_mae_bp':errors/total,'folds':detail})
            selection[name]=candidates;selected[name]=min(candidates,key=lambda v:(v['pooled_mae_bp'],-v['alpha']))['alpha']
        write_json(args.out/'selection.json',{'selected':selected,'train_only':selection})
        write_json(args.out/'validation-started.json',{'code_commit':args.code_commit,'audit_sha256':sha(path)})
        predictions={'TrainMedian':fit_predict('TrainMedian',0,rows['train'],rows['val'],features['train'],features['val'],y['train'])}
        fitted={}
        for name in NAMES[1:]:
            x,z,scale=matrices(name,rows['train'],rows['val'],features['train'],features['val'])
            model=Ridge(alpha=selected[name],solver='lsqr',tol=1e-8,max_iter=10000).fit(x,y['train'],
                sample_weight=instant_weights([r['market_et'] for r in rows['train']]))
            predictions[name]=model.predict(z)
            fitted[name]={'model':model,'scale':scale,'validation_design':z}
        # Change only text columns at inference; reuse the very same fitted head.
        state=fitted['PriceMetadataFull'];alternate=state['validation_design'].copy();eligible=donor>=0
        alternate[:,-1024:] = (full[np.maximum(donor,0)]-state['scale'].mean_[-1024:])/state['scale'].scale_[-1024:]
        donor_prediction=state['model'].predict(alternate)
        with (args.out/'private-weights.pkl').open('wb') as stream:
            pickle.dump(fitted,stream,protocol=pickle.HIGHEST_PROTOCOL)
    instants=np.array([r['market_et'] for r in rows['val']]);w=instant_weights(instants)
    comparison={}
    for candidate,baseline in [('PriceMetadata','MetadataAvailability'),('PriceMetadataFull','PriceMetadata'),('PriceMetadataDelta','PriceMetadata')]:
        comparison[candidate+'_vs_'+baseline]={str(b):block_gain(y['val'],predictions[baseline],predictions[candidate],instants,b) for b in [5,10]}
    comparison['true_full_vs_past_donor']=({str(b):block_gain(y['val'][eligible],donor_prediction[eligible],predictions['PriceMetadataFull'][eligible],instants[eligible],b) for b in [5,10]} if eligible.any() else {'status':'no eligible donor'})
    np.savez_compressed(args.out/'private-val-predictions.npz',truth=y['val'],event_ids=np.array([r['event_id'] for r in rows['val']]),
        market_et=instants,weights=w,donor_indices=donor,donor_eligible=eligible,past_donor_prediction=donor_prediction,**predictions)
    result={'audit':audit,'selected_alpha':selected,'selection':selection,'validation':{k:weighted_metrics(y['val'],v,w) for k,v in predictions.items()},
        'paired_gain':comparison,'donor_eligible_documents':int(eligible.sum()),'validation_evaluations':1,
        'market_test_scored':False,'limitations':['Reused validation and conditional exploratory intervals; no independent confirmation or multiplicity adjustment.',
            'Direct event-trained linear references do not replace a densely trained nonlinear price backbone.',
            'Squared fitting objective differs from MAE selection; a linear concatenation cannot test arbitrary price-conditioned language interactions.',
            'Previous document is nearest available in the cache, not an exhaustive public history or measured policy surprise.',
            'Modern encoder vintage and source/model_text scope limitations remain.']}
    write_json(args.out/'metrics.json',result)
    print(json.dumps({'validation':result['validation'],'selected_alpha':selected,'donor_eligible':int(eligible.sum())}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['price-cache','qwen-cache','text-dir','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--code-commit',required=True);p.add_argument('--audit-only',action='store_true');p.add_argument('--reviewed-audit-sha256')
    run(p.parse_args())
