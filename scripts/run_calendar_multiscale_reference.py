#!/usr/bin/env python3
"""Frozen three-fold DEC multiscale Ridge development comparison."""
from pathlib import Path
import argparse, hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer
from threadpoolctl import threadpool_limits
from scripts.run_calendar_expanding_price import FOLDS, sha
from scripts.run_calendar_price_features import past_only_features, CalendarMedian
from scripts.run_calendar_price_baselines import scale_features, choose_ridge, all_metrics, ALPHAS

class Starts(BaseIndexer):
    def __init__(self, starts):
        super().__init__(); self.starts=np.asarray(starts,dtype=np.int64)
    def get_window_bounds(self,num_values,min_periods,center,closed,step):
        return self.starts, np.arange(1,num_values+1,dtype=np.int64)

def support(times, ordinal, grid, lower, upper):
    """20 sessions including current; reject any missing ordinal and purge all support."""
    times=np.asarray(times,dtype='datetime64[ns]'); ordinal=np.asarray(ordinal)
    days=grid.astype('datetime64[D]'); _, first=np.unique(days,return_index=True)
    session=np.searchsorted(first,ordinal,side='right')-1
    valid=session>=19
    starts=np.maximum(session-19,0)
    start_ord=first[starts]
    start_idx=np.searchsorted(ordinal,start_ord)
    j=np.arange(len(times)); end=np.minimum(j+6,len(times)-1)
    enough=(j+6<len(times)) & valid & (start_idx<len(times))
    # Equal differences guarantee all expected ordinals are present, including the target.
    continuous=(ordinal[end]-ordinal[np.minimum(start_idx,len(times)-1)] == end-start_idx) & (ordinal[np.minimum(start_idx,len(times)-1)]==start_ord)
    bounded=(times[np.minimum(start_idx,len(times)-1)]>=np.datetime64(lower)) & (times[end]+np.timedelta64(5,'m')<=np.datetime64(upper))
    intraday=times[end]==times+np.timedelta64(30,'m')
    keep=enough & continuous & bounded & intraday
    return j[keep], start_idx[keep], {'candidate_bounded_intraday':int((enough&bounded&intraday).sum()), 'rejected_missing_support':int((enough&bounded&intraday&~continuous).sum()), 'retained':int(keep.sum())}

def long_features(values, ordinal, grid, anchors):
    """For 1/5/20 sessions including current, cumulative log return, RMS close change, range."""
    days=grid.astype('datetime64[D]'); _,first=np.unique(days,return_index=True)
    session=np.searchsorted(first,ordinal,side='right')-1
    logv=10000*np.log(values); close=logv[:,3]
    change=np.r_[0.,np.diff(close)]; cs=np.r_[0.,np.cumsum(change**2)]
    out=[]
    for n in (1,5,20):
        start_ord=first[np.maximum(session-n+1,0)]
        starts=np.searchsorted(ordinal,start_ord)
        ix=Starts(starts)
        high=pd.Series(logv[:,1]).rolling(ix,min_periods=1).max().to_numpy()
        low=pd.Series(logv[:,2]).rolling(ix,min_periods=1).min().to_numpy()
        # Exclude the change into the first bar: it lies outside this support.
        count=np.maximum(np.arange(len(close))-starts,1)
        rms=np.sqrt(np.maximum(0,(cs[np.arange(len(close))+1]-cs[starts+1])/count))
        out.extend([close[anchors]-logv[starts[anchors],0],rms[anchors],high[anchors]-low[anchors]])
    return np.column_stack(out)

def intervals(dates,lossdiff):
    days,inv=np.unique(dates.astype('datetime64[D]'),return_inverse=True)
    sums=np.bincount(inv,weights=lossdiff); counts=np.bincount(inv)
    rng=np.random.default_rng(23); ans={}
    for block in (5,10):
        draws=[]; blocks=(len(days)+block-1)//block
        for _ in range(2000):
            indexes=((rng.integers(0,len(days),size=blocks)[:,None]+np.arange(block))%len(days)).ravel()[:len(days)]
            draws.append(float(sums[indexes].sum()/counts[indexes].sum()))
        ans[str(block)]=np.quantile(draws,[.025,.975]).tolist()
    return ans

def run(args):
    from data.decision_price_endpoints import load_calendar_prices, calendar_grid, make_clock_cohort, TRAIN_END, CHANNELS
    import sklearn
    out=args.out; out.mkdir(parents=True,exist_ok=False)
    src=['scripts/run_calendar_multiscale_reference.py','scripts/run_calendar_expanding_price.py','scripts/run_calendar_price_features.py','scripts/run_calendar_price_baselines.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py']
    protocol={'run_id':'calendar-multiscale-reference-v1','source_sha256':{p:sha(ROOT/p) for p in src},'price_sha256':'6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a','folds':FOLDS,'definition':'XNYS session boundaries, 1/5/20 sessions including current through decision anchor; 20-session full ordinal continuity through six intraday target bars; full support purged at every boundary. Short167 vs short167 plus 9 multiscale features: log close/first open bp, RMS consecutive close changes bp excluding incoming edge, high-low log range bp per horizon. Both have same calendar features.','ridge_alphas':ALPHAS,'selection':'fit-only scaler, select-only MAE, no refit; fixed original recipe','references':'fit-only per-horizon median and weekday x 30-minute CalendarMedian with fallback, zero','paired':'date circular blocks 5 and 10, seed23, 2000 replicates, equal windows','threads':4,'original_validation_and_test_numeric':False,'sklearn':sklearn.__version__,'numpy':np.__version__}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    # Nothing numeric from prices is read until protocol and source hashes are frozen.
    t=time.time(); bars,ordinals,cleaning=load_calendar_prices(args.prices,upper=TRAIN_END)
    times=bars.date.to_numpy(dtype='datetime64[ns]'); values=bars[CHANNELS].to_numpy(dtype=float); grid=calendar_grid(times[0],TRAIN_END)
    results={}; audits={}; score_masks=[]
    with threadpool_limits(limits=4):
      for name,spec in FOLDS.items():
        bounds=[times[0],*map(np.datetime64,spec)]; folds={}; features={}; masks=[]; audits[name]={}
        for i,part in enumerate(('fit','select','score')):
            a,starts,report=support(times,ordinals,grid,bounds[i],bounds[i+1])
            if len(a)==0: raise ValueError('empty support '+name+' '+part)
            fold=make_clock_cohort(values,times,a,'decision'); folds[part]=fold
            short,_=past_only_features(fold.history,fold.past_minutes,fold.times)
            features[part]=(short,np.column_stack([short,long_features(values,ordinals,grid,a)]))
            delta=np.zeros(len(times)+1,dtype=np.int64); np.add.at(delta,starts,1); np.add.at(delta,a+7,-1); mask=np.cumsum(delta[:-1])>0; masks.append(mask)
            audits[name][part]={**report,'dates':int(len(np.unique(fold.times.astype('datetime64[D]')))),'anchor_sha256':hashlib.sha256(fold.times.tobytes()).hexdigest(),'first_anchor':str(fold.times[0]),'last_anchor':str(fold.times[-1])}
        if any((masks[i]&masks[j]).any() for i,j in ((0,1),(0,2),(1,2))):raise ValueError('overlapping full support')
        score_masks.append(masks[2]); fit,select,score=(folds[k] for k in ('fit','select','score'))
        preds={'TrainMedian':np.broadcast_to(np.median(fit.returns,axis=0),score.returns.shape),'CalendarMedian':CalendarMedian().fit(fit.times,fit.returns).predict(score.times),'Zero':np.zeros_like(score.returns)}
        choices={}
        for arm,index in [('Short',0),('Multiscale',1)]:
            scaler,arrays=scale_features(*(features[k][index] for k in ('fit','select','score')))
            model,alpha,records=choose_ridge(arrays[0],fit.returns,arrays[1],select.returns)
            preds[arm]=model.predict(arrays[2]); choices[arm]={'alpha':alpha,'candidates':records,'feature_count':int(arrays[0].shape[1]),'scaler_fit_samples':int(scaler.n_samples_seen_)}
        comparisons={}
        for a,b in [('Multiscale','Short'),('Short','TrainMedian'),('Multiscale','TrainMedian'),('Short','CalendarMedian'),('Multiscale','CalendarMedian')]:
            diff=np.abs(score.returns-preds[b]).mean(axis=1)-np.abs(score.returns-preds[a]).mean(axis=1)
            comparisons[a+'_vs_'+b]={'mean_gain_bp':float(diff.mean()),'ci95_date_blocks':intervals(score.times,diff)}
        results[name]={'choices':choices,'score_metrics':{k:all_metrics(score.returns,v) for k,v in preds.items()},'comparisons':comparisons}
        print('FINISHED',name,flush=True)
    if any((score_masks[i]&score_masks[j]).any() for i,j in ((0,1),(0,2),(1,2))):raise ValueError('score support overlap')
    (out/'audit.json').write_text(json.dumps({'cleaning':cleaning,'folds':audits,'cross_split_and_score_support_overlap':0},indent=2)+'\n')
    (out/'metrics.json').write_text(json.dumps({'folds':results,'runtime_seconds':time.time()-t},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prices',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
