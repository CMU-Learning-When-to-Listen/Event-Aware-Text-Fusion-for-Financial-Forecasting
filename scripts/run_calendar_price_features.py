#!/usr/bin/env python3
"""Fixed past-only feature/loss package on existing DEC development windows."""
from __future__ import annotations

import argparse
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
from scripts.run_calendar_price_baselines import GBDT, HORIZONS, all_metrics, scale_features

CLOSE_LAGS=(1,3,6,12,34)
RANGE_WINDOWS=(1,3,6,12,35)


def decision_calendar(anchor_times):
    """Anchor timestamps are naive ET bar starts; decision is five minutes later."""
    anchors=pd.DatetimeIndex(np.asarray(anchor_times,dtype='datetime64[ns]'))
    if anchors.hasnans:
        raise ValueError('Missing anchor time')
    decision=anchors+pd.Timedelta(minutes=5)
    minutes=np.asarray(decision.hour*60+decision.minute,dtype=np.int64)
    weekdays=np.asarray(decision.dayofweek,dtype=np.int64)
    if np.any(weekdays>4) or np.any(minutes<570) or np.any(minutes>960):
        raise ValueError('Expected a regular-session weekday decision time')
    return minutes,weekdays


def past_only_features(history,past_minutes,anchor_times):
    """Use only 35 observed bars, their availability offsets, and decision calendar.

    Returns the original 140 features followed by 27 fixed derived features.
    No target, future price, fitted threshold, or evaluation statistic is accepted.
    """
    history=np.asarray(history,dtype=np.float64)
    past_minutes=np.asarray(past_minutes,dtype=np.float64)
    if history.ndim!=3 or history.shape[1:]!=(4,35):
        raise ValueError('Expected exactly 35 observed OHLC bars [N,4,35]')
    if past_minutes.shape!=(len(history),35) or len(anchor_times)!=len(history):
        raise ValueError('Observed prices/times must align')
    if not np.isfinite(history).all() or not np.isfinite(past_minutes).all():
        raise ValueError('Nonfinite observed inputs')
    gaps=np.diff(past_minutes,axis=1)
    if np.any(past_minutes>0) or np.any(gaps<=0) or np.any(past_minutes[:,-1]!=0):
        raise ValueError('DEC history must be increasing and end at decision time0')
    high,low,close=history[:,1,:],history[:,2,:],history[:,3,:]
    if np.any(high<low):
        raise ValueError('Observed high is below low')
    minutes,weekday=decision_calendar(anchor_times)
    values=[history.reshape(len(history),-1)]
    names=[f'{channel}_observed_{index-34}' for channel in ('Open','High','Low','Close') for index in range(35)]
    calendar=[np.sin(2*np.pi*minutes/1440),np.cos(2*np.pi*minutes/1440)]
    calendar.extend([(weekday==day).astype(np.float64) for day in range(5)])
    values.append(np.column_stack(calendar))
    names+=['decision_minute_sin','decision_minute_cos']+[f'weekday_{day}' for day in range(5)]
    derived=[]
    for lag in CLOSE_LAGS:
        derived.append(close[:,-1]-close[:,-1-lag]); names.append(f'close_change_{lag}_observed_intervals_bp')
    for window in RANGE_WINDOWS:
        derived.append(high[:,-window:].max(axis=1)-low[:,-window:].min(axis=1)); names.append(f'ohlc_range_last{window}_bars_bp')
    bar_ranges=high-low
    derived.extend([bar_ranges.mean(axis=1),bar_ranges.max(axis=1)])
    names+=['mean_bar_range_35_bp','max_bar_range_35_bp']
    changes=np.diff(close,axis=1)
    for lag in CLOSE_LAGS:
        mask=gaps[:,-lag:]==5
        counts=mask.sum(axis=1)
        rms=np.sqrt(np.divide((changes[:,-lag:]**2*mask).sum(axis=1),counts,
                             out=np.zeros(len(history)),where=counts>0))
        derived.append(rms);names.append(f'intraday_close_rms_last{lag}_intervals_bp')
    derived.extend([gaps.max(axis=1),gaps[:,-1],(gaps>5).any(axis=1).astype(np.float64)])
    names+=['max_observed_gap_minutes','latest_observed_gap_minutes','history_has_session_gap']
    values.append(np.column_stack(derived))
    features=np.column_stack(values)
    if features.shape!=(len(history),167) or len(names)!=167 or not np.isfinite(features).all():
        raise ValueError('Invalid derived features')
    return features,names


class CalendarMedian:
    """Fit-only weekday×30-minute medians with fixed count-based fallback."""
    def __init__(self,min_samples=50):
        self.min_samples=min_samples

    def fit(self,anchor_times,targets):
        targets=np.asarray(targets,dtype=np.float64)
        minutes,weekday=decision_calendar(anchor_times)
        if targets.shape!=(len(minutes),6) or not len(minutes) or not np.isfinite(targets).all():
            raise ValueError('Expected nonempty finite six-horizon training targets')
        bucket=minutes//30
        self.global_median_=np.median(targets,axis=0)
        self.time_medians_={};self.weekday_time_medians_={}
        for b in np.unique(bucket):
            mask=bucket==b
            if mask.sum()>=self.min_samples:
                self.time_medians_[int(b)]=np.median(targets[mask],axis=0)
            for day in range(5):
                joint=mask&(weekday==day)
                if joint.sum()>=self.min_samples:
                    self.weekday_time_medians_[int(day),int(b)]=np.median(targets[joint],axis=0)
        self.fit_samples_=len(targets)
        return self

    def predict(self,anchor_times):
        if not hasattr(self,'global_median_'):
            raise ValueError('CalendarMedian must be fitted first')
        minutes,weekday=decision_calendar(anchor_times)
        return np.asarray([self.weekday_time_medians_.get((int(day),int(minute//30)),
            self.time_medians_.get(int(minute//30),self.global_median_))
            for minute,day in zip(minutes,weekday)],dtype=np.float64).reshape(-1,6)


def run(args):
    from scripts.run_calendar_clock_pair import build_folds,sha,write_json
    from data.decision_price_endpoints import load_calendar_prices,TRAIN_END,PRICE_SHA256,CLOCK_IDS
    import sklearn
    started=time.perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    bars,ordinal,cleaning=load_calendar_prices(args.prices,upper=TRAIN_END)
    folds,audit=build_folds(bars,ordinal,'decision')
    expected={'fit':144244,'select':36032,'score':24855}
    features={}
    for name,fold in folds.items():
        if len(fold.history)!=expected[name]:raise ValueError('Unexpected development count')
        features[name],names=past_only_features(fold.history,fold.past_minutes,fold.times)
    reference_config=__import__('json').loads((args.reference/'config.json').read_text())
    reference_audit=__import__('json').loads((args.reference/'audit.json').read_text())
    if reference_config['clock']!='decision' or reference_config['price_sha256']!=PRICE_SHA256:
        raise ValueError('Reference must be the frozen DEC baseline')
    if reference_audit!={'cleaning':cleaning,**audit}:raise ValueError('Reference folds differ')
    config={'run_id':'calendar-price-features-v1','code_commit':args.code_commit,'clock':'decision',
        'cohort_id':CLOCK_IDS['decision'],'price_sha256':PRICE_SHA256,'upper':str(TRAIN_END),
        'feature_names':names,'features':167,'base_features':140,'derived_features':27,
        'architectures':{'feature_gbdt_mse':'none+GBDT~none~none','feature_gbdt_mae':'none+GBDT~none~none','CalendarMedian':'CalendarMedian'},
        'gbdt_fixed_parameters':GBDT,'losses':['squared_error','absolute_error'],
        'resolved_parameters':{loss:HistGradientBoostingRegressor(loss=loss,**GBDT).get_params() for loss in ('squared_error','absolute_error')},
        'calendar_median':{'time_bucket_minutes':30,'weekday_conditioning':True,'minimum_fit_samples':50,'fallback':'weekday×time -> time -> global'},
        'scaler_policy':'StandardScaler fitted only on fit; no target scaling',
        'selection_policy':'No tuning or estimator/checkpoint selection; fixed100 iterations, all settings declared before fit',
        'score_policy':'one final development score pass after all estimators are fixed; reused old-train score is exploratory',
        'reference_run':'calendar-price-baselines-v1','reference_score_sha256':sha(args.reference/'private-score-predictions.npz'),
        'reference_config_sha256':sha(args.reference/'config.json'),
        'source_sha256':{p:sha(ROOT/p) for p in ('scripts/run_calendar_price_features.py','scripts/run_calendar_price_baselines.py','scripts/run_calendar_clock_pair.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')},
        'environment':{'sklearn':sklearn.__version__,'numpy':np.__version__},'threadpool_limit':4,
        'original_validation_labels_computed':False,'market_test_scored':False}
    write_json(args.out/'config.json',config);write_json(args.out/'audit.json',{'cleaning':cleaning,**audit})
    if args.audit_only:
        print('PRICE_FEATURE_AUDIT_ONLY_OK',flush=True);return
    with threadpool_limits(limits=4):
        scaler,scaled=scale_features(*(features[s] for s in ('fit','select','score')))
        xfit=scaled[0]; yfit=folds['fit'].returns
        trees={label:[HistGradientBoostingRegressor(loss=loss,**GBDT).fit(xfit,yfit[:,h]) for h in range(6)]
               for label,loss in [('feature_gbdt_mse','squared_error'),('feature_gbdt_mae','absolute_error')]}
        calendar=CalendarMedian().fit(folds['fit'].times,yfit)
        median=np.median(yfit,axis=0)
        with (args.out/'private-weights.pkl').open('wb') as stream:
            pickle.dump({'scaler':scaler,'trees':trees,'CalendarMedian':calendar,'fit_train_median':median,'config':config},stream,protocol=pickle.HIGHEST_PROTOCOL)
        results={}
        for name,x in zip(('fit','select','score'),scaled):
            fold=folds[name];truth=fold.returns
            predictions={label:np.column_stack([tree.predict(x) for tree in estimators]) for label,estimators in trees.items()}
            predictions.update(CalendarMedian=calendar.predict(fold.times),TrainMedian=np.broadcast_to(median,truth.shape),Persistence=np.zeros_like(truth))
            if name=='score':
                with np.load(args.reference/'private-score-predictions.npz',allow_pickle=False) as z:
                    np.testing.assert_array_equal(truth,z['truth']);np.testing.assert_array_equal(fold.times,z['anchor_times'].astype('datetime64[ns]'))
                    predictions['raw_gbdt_mse']=z['gbdt']
                np.savez_compressed(args.out/'private-score-predictions.npz',anchor_times=fold.times.astype(str),truth=truth,**predictions)
            results[name]={key:all_metrics(truth,prediction) for key,prediction in predictions.items()}
        reference_metrics=__import__('json').loads((args.reference/'metrics.json').read_text())
        for name in ('fit','select'):
            results[name]['raw_gbdt_mse']=reference_metrics['fold_metrics'][name]['gbdt']
    result={'configuration':config,'fold_metrics':results,'runtime_seconds':time.perf_counter()-started,
        'score_evaluations_per_new_estimator':1,'calendar_cells':{'weekday_time':len(calendar.weekday_time_medians_),'time':len(calendar.time_medians_)},
        'market_test_scored':False,'original_validation_labels_computed':False,
        'limitations':['Former training-era development and reused score: exploratory only.','Feature package effect is not attribution to individual added features.','Fixed100-iteration tree budgets do not establish optimization to the population optimum.','Overlapping windows and previous model selection limit generalization claims.']}
    write_json(args.out/'metrics.json',result)
    write_json(args.out/'checksums.json',{p.name:sha(p) for p in sorted(args.out.iterdir()) if p.is_file() and p.name!='checksums.json'})
    print('CALENDAR_PRICE_FEATURES_FINISHED',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prices','out','reference'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--code-commit',required=True)
    parser.add_argument('--audit-only',action='store_true')
    run(parser.parse_args())


if __name__=='__main__':main()
