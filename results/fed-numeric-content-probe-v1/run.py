#!/usr/bin/env python3
"""Fixed train-only probe for explicit target-rate numbers; no prices/outcomes."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import full_embeddings, instant_weights

CLAUSE = re.compile(r'\b(?:decided(?: today)? to|will)\s+(raise|lower|keep|maintain)\b[^.]{0,130}\bfederal funds rate\b[^.]{0,90}', re.I)
TARGET = re.compile(r'(?:to|at)\s+(\d+(?:-\d+/\d+)?|\d+/\d+)(?:\s+to\s+(\d+(?:-\d+/\d+)?|\d+/\d+))?\s+percent', re.I)
SAMPLES = ('stmt_20080130a','stmt_20080318a','stmt_20080625a','stmt_20090318a',
           'stmt_20151216a','stmt_20170614a','stmt_20180321a','stmt_20181219a','stmt_20190130a')
SAMPLE_BOUNDS = ((3,3),(2.25,2.25),(2,2),(0,.25),(.25,.5),(1,1.25),(1.5,1.75),(2.25,2.5),(2.25,2.5))


def parse_fraction(value):
    if '-' in value:
        whole, frac = value.split('-', 1)
        return float(Fraction(whole) + Fraction(frac))
    return float(Fraction(value))


def extract(row):
    if row['event_type'] != 'fomc_statement': return None
    text = re.sub(r'\s+', ' ', row['model_text'])
    matches = list(CLAUSE.finditer(text))
    actions = {('maintain' if m.group(1).lower() in ('keep','maintain') else m.group(1).lower()) for m in matches}
    numeric = [(m, TARGET.search(m.group(0))) for m in matches]
    numeric = [(m, n) for m,n in numeric if n is not None]
    if len(actions) != 1 or len(numeric) != 1: return None
    m, target = numeric[0]
    lower, upper = target.groups(); low = parse_fraction(lower); high = parse_fraction(upper) if upper else low
    if low > high: raise ValueError('Target bounds reversed')
    return {'event_id':row['event_id'], 'market_et':row['market_et'],
            'text_cutoff_utc':row['text_cutoff_utc'], 'action':next(iter(actions)),
            'lower':low, 'upper':high, 'clause':m.group(0)}


def metrics(y, prediction, weights):
    err = np.average(np.abs(y - prediction), weights=weights, axis=0)
    return {'mean_bound_mae_percentage_points':float(err.mean()),
            'lower_bound_mae_percentage_points':float(err[0]),
            'upper_bound_mae_percentage_points':float(err[1])}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('text-dir','raw-cache','default-cache','private-out','out'):
        p.add_argument('--'+name, type=Path, required=True)
    a=p.parse_args()
    if a.private_out.exists() or a.out.exists(): raise FileExistsError('Use new private and public output directories')
    assert parse_fraction('2-1/4') == 2.25 and parse_fraction('3/4') == .75 and parse_fraction('0') == 0
    rows=load_rows(a.text_dir,'train')
    labeled=[label for row in rows if (label:=extract(row)) is not None]
    labels={r['event_id']:r for r in labeled}
    if len(rows)!=171 or sum(r['event_type']=='fomc_statement' for r in rows)!=87 or len(labeled)!=71 or len(labels)!=71:
        raise ValueError('Frozen input/explicit clause coverage changed')
    for event, expected in zip(SAMPLES, SAMPLE_BOUNDS):
        if (labels[event]['lower'],labels[event]['upper']) != expected:
            raise ValueError('Sampled clause verification failed: '+event)
    ids=[r['event_id'] for r in labeled]
    y=np.array([[r['lower'],r['upper']] for r in labeled], dtype=float)
    instants=np.array([r['market_et'] for r in labeled]); fit=np.array([s[:10]<'2018-01-01' for s in instants]); dev=~fit
    if fit.sum()!=60 or dev.sum()!=11: raise ValueError('Unexpected fixed temporal split')
    train_weights=instant_weights(instants[fit]); dev_weights=instant_weights(instants[dev])
    median=np.array([sorted(y[fit,j])[int((fit.sum()-1)/2)] for j in range(2)])
    predictions={'fit_median':np.tile(median,(dev.sum(),1))}
    donor_indices=[]
    for i in np.flatnonzero(dev):
        current=labels[ids[i]]; cutoff=pd.Timestamp(current['text_cutoff_utc']); event_time=pd.Timestamp(current['market_et'])
        eligible=[j for j, prior in enumerate(labeled) if pd.Timestamp(prior['text_cutoff_utc'])<cutoff
                  and pd.Timestamp(prior['market_et'])<event_time
                  and pd.Timestamp(prior['market_et'])+pd.Timedelta(minutes=5)<cutoff]
        if not eligible: raise ValueError('No strictly prior available labeled statement')
        donor_indices.append(max(eligible,key=lambda j:(pd.Timestamp(labeled[j]['market_et']),ids[j])))
    predictions['previous_available_labeled_statement']=y[donor_indices]
    provenance={}; model_details={}
    for name, folder, policy in [('raw',a.raw_cache,'raw-content-v1'),('model_default',a.default_cache,'model-default-v2')]:
        agg=json.loads((folder/'aggregate.json').read_text()); path=folder/'train.npz'
        if (agg['input_policy']!=policy or set(agg['splits'])!={'train'} or
            agg['source_jsonl_sha256']!={'train':sha(a.text_dir/'train.jsonl')} or
            agg['private_file_sha256']['train.npz']!=sha(path)):
            raise ValueError('Cache policy, source or hash mismatch')
        with np.load(path,allow_pickle=False) as z:
            cached_ids=z['event_ids'].astype(str).tolist()
            if len(cached_ids)!=171 or len(set(cached_ids))!=171 or set(cached_ids)!={r['event_id'] for r in rows}:
                raise ValueError('Qwen embedding membership mismatch')
            vectors=full_embeddings(z)
        order={event:i for i,event in enumerate(cached_ids)}
        x=vectors[[order[event] for event in ids]]
        if not np.isfinite(x).all(): raise ValueError('Nonfinite embeddings')
        scaler=StandardScaler().fit(x[fit],sample_weight=train_weights)
        reg=Ridge(alpha=100.,solver='svd')
        train_x = scaler.transform(x[fit])
        reg.fit(train_x,y[fit],sample_weight=train_weights)
        residual = reg.predict(train_x) - y[fit]
        gradient = train_x.T @ (train_weights[:,None]*residual) + 100.*reg.coef_.T
        denominator = np.linalg.norm(train_x.T @ (train_weights[:,None]*y[fit])) + 100.*np.linalg.norm(reg.coef_) + 1e-15
        normal_residual = float(np.linalg.norm(gradient)/denominator)
        intercept_residual = float(np.linalg.norm((train_weights[:,None]*residual).sum(axis=0))/train_weights.sum())
        if normal_residual > 1e-8 or intercept_residual > 1e-8:
            raise ValueError('Ridge normal-equation verification failed')
        predictions['ridge_'+name]=reg.predict(scaler.transform(x[dev]))
        provenance[name]={'npz_sha256':sha(path),'aggregate_sha256':sha(folder/'aggregate.json'),'input_policy':policy}
        model_details[name]={'fit_documents':int(fit.sum()),'alpha':100.,'scaler':'fit-only weighted StandardScaler','solver':'svd', 'normalized_normal_equation_residual':normal_residual, 'mean_weighted_intercept_residual':intercept_residual}
    reference=set(map(tuple,y[fit])); unseen=sum(tuple(v) not in reference for v in y[dev])
    out={'status':'completed','cohort':'explicit policy action and target within frozen original-training FOMC statement text',
         'documents':171,'statement_documents':87,'eligible_statements':71,'statement_abstentions':16,
         'fit_documents':60,'dev_documents':11,'fit_dates':len(set(instants[fit].astype('U10'))),
         'dev_dates':len(set(instants[dev].astype('U10'))),'dev_exact_ranges_unseen_in_fit':int(unseen),
         'action_counts':{'fit':dict(Counter(r['action'] for r,k in zip(labeled,fit) if k)),
                          'development':dict(Counter(r['action'] for r,k in zip(labeled,dev) if k))},
         'endpoint':'mean weighted MAE of target lower and upper bounds in percentage points; single target repeated',
         'results':{name:metrics(y[dev],pred,dev_weights) for name,pred in predictions.items()},
         'label_derived_oracle':{'mean_bound_mae_percentage_points':0.0,'definition':'directly uses extracted development labels; upper control, not an embedding result'},
         'limitations':['The 11 later original-training statements are development data, not independent confirmation.',
           'Target levels are confounded with calendar era; exact ranges are mostly unseen in fit.',
           'Previous available statement uses extracted labels, including earlier public development statements; this is a label-derived control.',
           'Regex-derived labels reflect explicit current target clauses only; the 16 abstentions are not assumed unchanged.',
           'A negative fixed linear probe does not demonstrate absence of encoded numeric information.',
           'This tests target-rate text content, not surprise, market returns, or trading performance.']}
    private={'labels':labeled,'sample_verification':[labels[i] for i in SAMPLES],
             'development_predictions':{k:v.tolist() for k,v in predictions.items()},
             'development_event_ids':np.array(ids)[dev].tolist(), 'previous_donor_ids':[ids[i] for i in donor_indices]}
    provenance.update({'source_train_jsonl_sha256':sha(a.text_dir/'train.jsonl'),
        'script_sha256':sha(Path(__file__)), 'selection':'fixed explicit-clause regex and 2018 chronological boundary',
        'embedding_pooling':'token-weighted full-document chunk average, L2 normalized',
        'fit_weights':'inverse documents per release instant; weighted scaler and Ridge alpha100',
        'development_weights':'inverse documents per release instant', 'model_details':model_details,
        'market_outcomes_opened':False,'validation_or_test_opened':False})
    a.private_out.mkdir(parents=True,mode=0o700,exist_ok=False)
    (a.private_out/'labels-and-predictions.json').write_text(json.dumps(private,indent=2)+'\n')
    (a.private_out/'labels-and-predictions.json').chmod(0o600)
    a.out.mkdir(parents=True,exist_ok=False)
    for filename,obj in [('metrics.json',out),('provenance.json',provenance)]:
        (a.out/filename).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__': main()
