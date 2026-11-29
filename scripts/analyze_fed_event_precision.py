"""TRAIN-only event concentration and conditional paired-precision planning.

Reconstructs already specified fixed Ridge references on the existing three
forward development folds, retaining their per-event errors for planning.
No validation/test file is opened and no new model/hyperparameter is selected.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.encode_fed_qwen_chunks import sha, load_rows
from scripts.run_fed_price_text_references import price_features, physical_support, fit_predict, subset
from scripts.run_fed_text_information import full_embeddings, date_folds, instant_weights, weighted_metrics, write_json
from scripts.audit_fed_text_semantics import previous_public

RUN_ID='fed-event-precision-v1'
NAMES=('PriceMetadata','PriceMetadataFull','PriceMetadataDelta')
SETTINGS=dict(block_lengths=[5,10],bootstrap_draws=5000,confidence=.95,
    planning_power=.8,provisional_relative_effect=.01,fixed_ridge_alpha=10000.)


def date_totals(gain,instants):
    gain=np.asarray(gain,dtype=float);instants=np.asarray(instants).astype(str)
    if gain.ndim!=1 or len(gain)!=len(instants) or not np.isfinite(gain).all():
        raise ValueError('Aligned finite document gains required')
    dates,inverse=np.unique(instants.astype('U10'),return_inverse=True)
    weights=instant_weights(instants)
    return dates,np.bincount(inverse,weights=weights*gain),np.bincount(inverse,weights=weights)


def precision(gain,instants,baseline_mae,block,draws=5000):
    """Fixed-fold-mix location-shift model, not universal model power.

    e*=resampled paired mean minus the observed paired mean. A positive lower
    endpoint of a two-sided95% basic interval requires delta+e*>q.975(e*).
    Thus delta80=q.975(e*)-q.2(e*). This treats the empirical noise shape and
    baseline MAE as fixed; it does not simulate model training or regime shifts.
    """
    dates,num,den=date_totals(gain,instants)
    if len(dates)<2*block or baseline_mae<=0:
        raise ValueError('At least two event-date blocks and positive baseline required')
    observed=float(num.sum()/den.sum())
    rng=np.random.default_rng(20261128+block)
    starts=rng.integers(0,len(dates),size=(draws,int(np.ceil(len(dates)/block))))
    ids=((starts[:,:,None]+np.arange(block))%len(dates)).reshape(draws,-1)[:,:len(dates)]
    error=(num[ids].sum(1)/den[ids].sum(1))-observed
    if np.ptp(error)<1e-12:
        return dict(status='degenerate_not_informative',dates=len(dates),block_length=block,
                    observed_gain_bp=observed,minimum_detectable_gain_bp=None)
    lo,hi=np.quantile(error,[.025,.975]);mde=float(hi-np.quantile(error,.2))
    target=baseline_mae*SETTINGS['provisional_relative_effect']
    return dict(status='conditional_planning_only',dates=len(dates),block_length=block,draws=draws,
        observed_gain_bp=observed,observed_basic_ci95_bp=[float(observed-hi),float(observed-lo)],
        centered_mean_error_quantiles_bp=dict(q025=float(lo),q20=float(np.quantile(error,.2)),q975=float(hi)),
        minimum_detectable_gain_bp=mde,minimum_detectable_relative_pct=100*mde/baseline_mae,
        provisional_1pct_effect_bp=float(target),
        estimated_positive_ci_probability_at_1pct=float(np.mean(target+error>hi)),
        minimum_detectable_effect_positive_ci_probability=float(np.mean(mde+error>hi)),
        warning='Conditional empirical location-shift planning; no universal sufficiency/required-sample-size claim; correlated regimes and trained-model uncertainty not covered.')


def coverage(rows):
    instants=[r['market_et'] for r in rows];w=instant_weights(instants)
    groups={key:dict(Counter(r[field] if field=='event_type' else r['market_et'][:4] for r in rows))
            for key,field in [('documents_by_type','event_type'),('documents_by_year','year')]}
    groups['instant_weight_by_type']={kind:float(sum(v for r,v in zip(rows,w) if r['event_type']==kind))
                                     for kind in sorted({r['event_type'] for r in rows})}
    return dict(documents=len(rows),instants=len(set(instants)),dates=len({s[:10] for s in instants}),
        first_date=min(instants)[:10],last_date=max(instants)[:10],**groups)


def load_train(args):
    pinfo=json.loads((args.price_cache/'metrics.json').read_text())
    tinfo=json.loads((args.qwen_cache/'aggregate.json').read_text())
    pfile,tfile=args.price_cache/'train.npz',args.qwen_cache/'train.npz'
    if sha(pfile)!=pinfo['private_file_sha256']['train.npz'] or sha(tfile)!=tinfo['private_file_sha256']['train.npz']:
        raise ValueError('Training cache changed')
    reference=json.loads((ROOT/'results/fed-price-text-references-v1/metrics.json').read_text())
    provenance=json.loads((ROOT/'results/fed-price-text-references-v1/provenance.json').read_text())
    for f,digest in provenance['source_sha256'].items():
        if sha(ROOT/f)!=digest:
            raise ValueError('Reference implementation changed')
    if any(reference['selected_alpha'][n]!=SETTINGS['fixed_ridge_alpha'] for n in NAMES):
        raise ValueError('Do not introduce a new selected hyperparameter')
    p,t=np.load(pfile,allow_pickle=False),np.load(tfile,allow_pickle=False)
    by_id={r['event_id']:r for r in load_rows(args.text_dir,'train')}
    ids=p['event_ids'].astype(str)
    if set(ids)!=set(by_id) or len(set(ids))!=len(ids):raise ValueError('Document identity mismatch')
    rows=[by_id[k] for k in ids]
    ti={v:i for i,v in enumerate(t['event_ids'].astype(str))}
    if set(ti)!=set(ids):raise ValueError('Embedding identity mismatch')
    order=np.array([ti[k] for k in ids]);full=full_embeddings(t)[order]
    previous=previous_public(rows);has=previous>=0
    gap=np.zeros(len(rows))
    for i,k in enumerate(previous):
        if k>=0:gap[i]=(pd.Timestamp(rows[i]['market_et'])-pd.Timestamp(rows[k]['market_et'])).total_seconds()/86400
    features=dict(price=price_features(p['history'],p['past_minutes']),full=full,
        delta=(full-full[np.maximum(previous,0)])*has[:,None],
        availability=np.column_stack([np.log1p(t['doc_token_counts'][order]),has,np.log1p(gap)]))
    folds,fa=date_folds(rows,physical_support(p['anchor_times'],p['past_minutes']))
    if fa!=reference['audit']['folds']:raise ValueError('Frozen chronological fold changed')
    sources=['scripts/analyze_fed_event_precision.py','scripts/run_fed_price_text_references.py',
        'scripts/run_fed_text_information.py','scripts/audit_fed_text_semantics.py','scripts/encode_fed_qwen_chunks.py']
    audit=dict(run_id=RUN_ID,code_commit=args.code_commit,cohort_id=pinfo['cohort_id'],settings=SETTINGS,
        train_coverage=coverage(rows),folds=fa,candidates=list(NAMES),
        reference_run='fed-price-text-references-v1',selection='none; reconstruct fixed already-selected alpha10000 references for planning',
        source_sha256={s:sha(ROOT/s) for s in sources},input_sha256=dict(price_train=sha(pfile),text_train=sha(tfile),
            text_jsonl=sha(args.text_dir/'train.jsonl'),reference_metrics=sha(ROOT/'results/fed-price-text-references-v1/metrics.json')),
        validation_or_test_inputs_opened=False,external_asset_outcomes_used=False,
        assumptions=['Empirical paired-gain noise in these reused training-era forward folds approximates the precision planning population.',
            'A future gain shifts mean paired errors without changing their variance/dependence or baseline scale.',
            'Circular blocks represent dependence over adjacent event dates; they are not calendar-day blocks.',
            'No future-regime or model-training variability is represented. Alpha had already been selected using these development folds.'])
    return rows,features,p['returns'][:,[3,5]],folds,audit,reference


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'metrics.json').exists() or (args.out/'fit-started.json').exists():
        raise ValueError('Preserve previous attempt')
    rows,features,y,folds,audit,reference=load_train(args)
    path=args.out/'audit.json';encoded=json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if not args.audit_only and (not path.exists() or sha(path)!=args.reviewed_audit_sha256 or path.read_text()!=encoded):
        raise ValueError('Requires the exact reviewed training-only audit')
    path.write_text(encoded)
    if args.audit_only:
        print(json.dumps(dict(audit_sha256=sha(path),coverage=audit['train_coverage'],folds=audit['folds'])));return
    write_json(args.out/'fit-started.json',dict(audit_sha256=sha(path),code_commit=args.code_commit))
    preds={n:[] for n in NAMES};allids=[];per_fold=[]
    with threadpool_limits(limits=4):
        for fold_index,(fit,dev) in enumerate(folds):
            item=dict(fold=fold_index+1,coverage=coverage([rows[i] for i in dev]),metrics={},precision={})
            for name in NAMES:
                pred=fit_predict(name,10000.,[rows[i] for i in fit],[rows[i] for i in dev],
                    subset(features,fit),subset(features,dev),y[fit]);preds[name].append(pred)
                instants=np.array([rows[i]['market_et'] for i in dev]);w=instant_weights(instants)
                m=weighted_metrics(y[dev],pred,w);item['metrics'][name]=m
                original=next(r for r in reference['selection'][name] if r['alpha']==10000.)['folds'][fold_index]
                if not np.isclose(m['mean_mae_bp'],original['mean_mae_bp'],rtol=0,atol=1e-9):
                    raise ValueError('Fixed reference reconstruction differs from original fold result')
            for name in NAMES[1:]:
                gain=(np.abs(y[dev]-preds[NAMES[0]][-1])-np.abs(y[dev]-preds[name][-1])).mean(1)
                item['precision'][name]={str(b):precision(gain,instants,item['metrics'][NAMES[0]]['mean_mae_bp'],b) for b in SETTINGS['block_lengths']}
            per_fold.append(item);allids.extend(dev.tolist())
    allids=np.array(allids);preds={n:np.concatenate(v) for n,v in preds.items()}
    instants=np.array([rows[i]['market_et'] for i in allids]);w=instant_weights(instants)
    pooled_metrics={n:weighted_metrics(y[allids],v,w) for n,v in preds.items()}
    pooled={}
    for name in NAMES[1:]:
        gain=(np.abs(y[allids]-preds[NAMES[0]])-np.abs(y[allids]-preds[name])).mean(1)
        pooled[name]={str(b):precision(gain,instants,pooled_metrics[NAMES[0]]['mean_mae_bp'],b) for b in SETTINGS['block_lengths']}
    np.savez_compressed(args.out/'private-training-oof.npz',truth=y[allids],event_ids=np.array([rows[i]['event_id'] for i in allids]),
        market_et=instants,weights=w,fold=np.concatenate([np.full(len(dev),i+1) for i,(_,dev) in enumerate(folds)]),**preds)
    result=dict(audit=audit,oof_coverage=coverage([rows[i] for i in allids]),per_fold=per_fold,
        pooled_metrics=pooled_metrics,pooled_precision=pooled,
        verification=dict(original_fold_metrics_reconstructed=True,hyperparameters_selected=0,validation_or_test_inputs_opened=False),
        limitations=['Planning is candidate-dependent and based on reused train-era folds, not an independent text-value result.',
            'Pooled bootstrap crosses development-era boundaries and assumes the pooled event-date process is representative; per-fold results are primary for shift sensitivity.',
            'A provisional1% engineering goal is not a financial profitability threshold. No required future sample size is extrapolated.',
            'New event types or assets change the noise distribution. More assets per announcement do not create independent announcements.'])
    write_json(args.out/'metrics.json',result)
    print(json.dumps(dict(oof_coverage=result['oof_coverage'],pooled_precision=pooled)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('price-cache','qwen-cache','text-dir','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--code-commit',required=True);p.add_argument('--audit-only',action='store_true');p.add_argument('--reviewed-audit-sha256')
    run(p.parse_args())
