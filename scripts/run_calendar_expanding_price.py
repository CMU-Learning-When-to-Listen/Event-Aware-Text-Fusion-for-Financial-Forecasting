#!/usr/bin/env python3
"""Three fixed expanding-window development folds; reuse the completed third fold."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from scripts.run_calendar_price_baselines import ALPHAS,GBDT,all_metrics,choose_ridge,scale_features
from scripts.run_calendar_price_features import past_only_features

FOLDS={
 'outer2014_15':('2012-01-01','2014-01-01','2016-01-01'),
 'outer2016_17':('2014-01-01','2016-01-01','2018-01-01'),
 'outer2018_19':('2016-01-01','2018-01-01','2019-05-22T14:05:00'),
}
EXPECTED_THIRD={'fit':144244,'select':36032,'score':24855}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def make_folds(bars,ordinal,spec):
    from data.decision_price_endpoints import CHANNELS,TRAIN_END,calendar_anchor_indices,make_clock_cohort
    times=bars.date.to_numpy(dtype='datetime64[ns]')
    values=bars[CHANNELS].to_numpy(dtype=np.float64)
    if np.any(times+np.timedelta64(5,'m')>np.datetime64(TRAIN_END)):
        raise ValueError('Expanding development must exclude original validation prices')
    boundaries=[times[0],np.datetime64(spec[0]),np.datetime64(spec[1]),np.datetime64(pd.Timestamp(spec[2]))]
    if any(a>=b for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError('Expected increasing expanding-fold boundaries')
    cohorts={};report={}
    for index,name in enumerate(('fit','select','score')):
        anchors,selection=calendar_anchor_indices(times,ordinal,boundaries[index],boundaries[index+1],True)
        if not len(anchors):raise ValueError('Empty development fold')
        cohort=make_clock_cohort(values,times,anchors,'decision');cohorts[name]=cohort
        used=np.flatnonzero(cohort.used_bar_mask)
        report[name]={**selection,'lower_bar_start_inclusive':str(boundaries[index]),
            'upper_bar_end_inclusive':str(boundaries[index+1]),
            'first_anchor':str(cohort.times[0]),'last_anchor':str(cohort.times[-1]),
            'first_support_start':str(times[used[0]]),'last_support_end':str(times[used[-1]]+np.timedelta64(5,'m')),
            'dates':len(np.unique(cohort.times.astype('datetime64[D]'))),
            'anchor_digest':hashlib.sha256(cohort.times.tobytes()).hexdigest(),
            'target_digest':hashlib.sha256(cohort.returns.tobytes()).hexdigest()}
    shared={f'{a}_{b}':int((cohorts[a].used_bar_mask&cohorts[b].used_bar_mask).sum())
            for a,b in [('fit','select'),('fit','score'),('select','score')]}
    if any(shared.values()):raise ValueError('Shared price-support bars within outer fold')
    return cohorts,{'folds':report,'cross_fold_shared_bars':shared}


def past_volatility(cohort):
    changes=np.diff(cohort.history[:,3,:].astype(np.float64),axis=1)
    mask=np.diff(cohort.past_minutes,axis=1)==5
    counts=mask.sum(axis=1)
    if np.any(counts==0):raise ValueError('No observed intraday increment')
    return np.sqrt((changes**2*mask).sum(axis=1)/counts)


def summarize_score(truth,predictions,volatility,fit_terciles,times):
    """Report predetermined volatility bins; no model selection or thresholds fitted here."""
    bins=np.digitize(volatility,fit_terciles)
    dates=np.asarray(times,dtype='datetime64[ns]').astype('datetime64[D]')
    return {'overall':{name:all_metrics(truth,pred) for name,pred in predictions.items()},
        'past_volatility_groups':{label:{'windows':int((bins==index).sum()),
            'dates':len(np.unique(dates[bins==index])),
            'metrics':{name:all_metrics(truth[bins==index],pred[bins==index]) for name,pred in predictions.items()}}
            for index,label in enumerate(('low','middle','high'))}}


def reuse_third(folds,baseline,features):
    """Read saved third-fold forecasts; no estimator refit or prediction call."""
    old=json.loads((baseline/'metrics.json').read_text())
    augmented=json.loads((features/'metrics.json').read_text())
    with np.load(baseline/'private-score-predictions.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(folds['score'].returns,z['truth'])
        np.testing.assert_array_equal(folds['score'].times,z['anchor_times'].astype('datetime64[ns]'))
        predictions={'Ridge':z['ridge'],'TrainMedian':z['trainMedian']}
    with np.load(features/'private-score-predictions.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(folds['score'].returns,z['truth'])
        np.testing.assert_array_equal(folds['score'].times,z['anchor_times'].astype('datetime64[ns]'))
        predictions['AugmentedGBDT-MAE']=z['feature_gbdt_mae']
        np.testing.assert_array_equal(predictions['TrainMedian'],z['TrainMedian'])
    fit_select={split:{'Ridge':old['fold_metrics'][split]['ridge'],'TrainMedian':old['fold_metrics'][split]['trainMedian'],
        'AugmentedGBDT-MAE':augmented['fold_metrics'][split]['feature_gbdt_mae']} for split in ('fit','select')}
    return predictions,fit_select,old['selected_alpha']


def run(args):
    from data.decision_price_endpoints import load_calendar_prices,TRAIN_END,PRICE_SHA256,CLOCK_IDS
    import sklearn
    started=time.perf_counter();args.out.mkdir(parents=True,exist_ok=False)
    bars,ordinal,cleaning=load_calendar_prices(args.prices,upper=TRAIN_END)
    cohorts={};audits={}
    for name,spec in FOLDS.items():cohorts[name],audits[name]=make_folds(bars,ordinal,spec)
    third=cohorts['outer2018_19']
    if {name:len(value.history) for name,value in third.items()}!=EXPECTED_THIRD:
        raise ValueError('Third-fold windows changed')
    for location in (args.baseline,args.features):
        old_audit=json.loads((location/'audit.json').read_text())
        if old_audit!={'cleaning':cleaning,**audits['outer2018_19']}:
            raise ValueError('Third-fold audit must match completed reference exactly')
    # Different outer score periods must have no shared target/history support.
    score_shared={f'{a}_{b}':int((cohorts[a]['score'].used_bar_mask&cohorts[b]['score'].used_bar_mask).sum())
                  for a,b in [('outer2014_15','outer2016_17'),('outer2014_15','outer2018_19'),('outer2016_17','outer2018_19')]}
    if any(score_shared.values()):raise ValueError('Outer score support overlaps')
    config={'run_id':'calendar-price-expanding-v1','code_commit':args.code_commit,'cohort_id':CLOCK_IDS['decision'],
        'clock':'decision','price_sha256':PRICE_SHA256,'upper':str(TRAIN_END),'fold_specs':FOLDS,
        'architectures':{'Ridge':'none+Ridge~none~none','AugmentedGBDT-MAE':'none+GBDT~none~none','TrainMedian':'TrainMedian'},
        'ridge_alphas':ALPHAS,'ridge_selection':'inner select mean six-horizon MAE, ties smaller alpha; no refit',
        'gbdt_parameters':HistGradientBoostingRegressor(loss='absolute_error',**GBDT).get_params(),
        'features':{'Ridge':140,'AugmentedGBDT-MAE':167,'definition':'unchanged scripts/run_calendar_price_features.py past_only_features'},
        'scaling':'separate raw and augmented StandardScalers, fitted only on each outer fit; no target scaling',
        'score_policy':'first two outer folds one score pass after all inner choices fixed; third fold saved forecasts reused without fitting/prediction',
        'consistency_policy':'report all3folds and fixed fit-tercile past-volatility groups; no best-fold promotion',
        'volatility_policy':'observed35bar RMS close increments between5minute pairs only; fit-only terciles separately per outer fold',
        'primary_contrasts':['Ridge vs TrainMedian','AugmentedGBDT-MAE vs TrainMedian'],
        'third_fold_references':{'baseline_run':'calendar-price-baselines-v1','features_run':'calendar-price-features-v1',
            'baseline_score_sha256':sha(args.baseline/'private-score-predictions.npz'),'features_score_sha256':sha(args.features/'private-score-predictions.npz')},
        'source_sha256':{p:sha(ROOT/p) for p in ('scripts/run_calendar_expanding_price.py','scripts/run_calendar_price_features.py','scripts/run_calendar_price_baselines.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')},
        'environment':{'sklearn':sklearn.__version__,'numpy':np.__version__},'threadpool_limit':4,
        'market_test_scored':False,'original_validation_labels_computed':False}
    write_json(args.out/'config.json',config)
    write_json(args.out/'audit.json',{'cleaning':cleaning,'outer_folds':audits,'outer_score_shared_bars':score_shared})
    if args.audit_only:
        print('EXPANDING_PRICE_AUDIT_ONLY_OK',flush=True);return
    results={}
    with threadpool_limits(limits=4):
        for outer_name,folds in cohorts.items():
            directory=args.out/outer_name;directory.mkdir()
            fit=folds['fit'];score=folds['score']
            thresholds=np.quantile(past_volatility(fit),[1/3,2/3])
            if outer_name=='outer2018_19':
                predictions,fit_select,alpha=reuse_third(folds,args.baseline,args.features)
                chosen_candidates=None;new_fits=0;new_score_calls=0
            else:
                raw={name:fold.history.reshape(len(fold.history),-1).astype(np.float64) for name,fold in folds.items()}
                augmented={name:past_only_features(fold.history,fold.past_minutes,fold.times)[0] for name,fold in folds.items()}
                raw_scaler,raw_scaled=scale_features(*(raw[name] for name in ('fit','select','score')))
                feature_scaler,feature_scaled=scale_features(*(augmented[name] for name in ('fit','select','score')))
                ridge,alpha,chosen_candidates=choose_ridge(raw_scaled[0],fit.returns,raw_scaled[1],folds['select'].returns)
                trees=[HistGradientBoostingRegressor(loss='absolute_error',**GBDT).fit(feature_scaled[0],fit.returns[:,h]) for h in range(6)]
                median=np.median(fit.returns,axis=0)
                with (directory/'private-weights.pkl').open('wb') as stream:
                    pickle.dump({'raw_scaler':raw_scaler,'feature_scaler':feature_scaler,'Ridge':ridge,'trees':trees,'fit_median':median,'config':config,'outer_fold':outer_name},stream,protocol=pickle.HIGHEST_PROTOCOL)
                fit_select={}
                for split_index,split in enumerate(('fit','select','score')):
                    truth=folds[split].returns
                    current={'Ridge':ridge.predict(raw_scaled[split_index]),
                        'AugmentedGBDT-MAE':np.column_stack([tree.predict(feature_scaled[split_index]) for tree in trees]),
                        'TrainMedian':np.broadcast_to(median,truth.shape)}
                    if split=='score':predictions=current
                    else:fit_select[split]={name:all_metrics(truth,pred) for name,pred in current.items()}
                new_fits=9;new_score_calls=1 # three Ridge candidates and six horizon trees
            vol=past_volatility(score)
            np.savez_compressed(directory/'private-score-predictions.npz',truth=score.returns,anchor_times=score.times.astype(str),past_volatility_bp=vol,**predictions)
            results[outer_name]={'selected_ridge_alpha':alpha,'ridge_candidate_fit_select_metrics':chosen_candidates,
                'fit_select_metrics':fit_select,'score':summarize_score(score.returns,predictions,vol,thresholds,score.times),
                'fit_volatility_terciles_bp':thresholds.tolist(),'new_estimator_fits':new_fits,
                'new_score_passes':new_score_calls,'third_fold_reused':outer_name=='outer2018_19'}
            write_json(directory/'metrics.json',results[outer_name])
            print('EXPANDING_FOLD_FINISHED '+outer_name,flush=True)
    write_json(args.out/'metrics.json',{'configuration':config,'outer_folds':results,'runtime_seconds':time.perf_counter()-started,
        'market_test_scored':False,'original_validation_labels_computed':False,
        'limitations':['All periods are previously exposed project development, not independent final tests.','Expanding training periods overlap by design; outer score supports are disjoint.','Two model families with fixed feature definitions do not exhaust price prediction.','Fit-only volatility groups and all folds are reported without choosing a favorable subset.']})
    write_json(args.out/'checksums.json',{p.relative_to(args.out).as_posix():sha(p) for p in sorted(args.out.rglob('*')) if p.is_file() and p.name!='checksums.json'})
    print('CALENDAR_EXPANDING_PRICE_FINISHED',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prices','out','baseline','features'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--code-commit',required=True);parser.add_argument('--audit-only',action='store_true')
    run(parser.parse_args())


if __name__=='__main__':main()
