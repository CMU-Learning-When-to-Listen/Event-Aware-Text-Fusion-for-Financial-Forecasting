#!/usr/bin/env python3
"""Replay a frozen training-only CalendarMedian on exposed DEC event predictions.

Only trusted, hash-pinned project pickle is accepted. Reads no validation/test data.
Writes a new aggregate directory; raw forecasts and event rows remain private.
"""
import argparse, hashlib, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd

CACHE_SHA='310c742bf6cc2857d8f45fadb5273644362f5854afe8dd6de875c7bc225ad5dd'
WEIGHTS_SHA='0f2d99438559978014ec811cbdf06a7aae3cef00b5fc59ebe4607cbccd0b787b'
SCORE_SHA='75899c8d18f5a8c5daef3e52c2799a49be95f886b0b5704c27e35b031c099449'
DEV_SHA='3b255e197f1c2fd32d684358debc67f8237ccbadbed0689ec47528099cb24254'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
class CalendarState: pass
class TrustedUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='scripts.run_calendar_price_features' and name=='CalendarMedian': return CalendarState
        return super().find_class(module,name)
def calendar_predict(state, anchors):
    decision=pd.DatetimeIndex(np.asarray(anchors,dtype='datetime64[ns]'))+pd.Timedelta(minutes=5)
    assert not decision.hasnans and np.all((decision.dayofweek<5)&(decision.hour*60+decision.minute>=570)&(decision.hour*60+decision.minute<=960))
    return np.array([state.weekday_time_medians_.get((int(t.dayofweek),int((t.hour*60+t.minute)//30)),state.time_medians_.get(int((t.hour*60+t.minute)//30),state.global_median_)) for t in decision])
def main():
    p=argparse.ArgumentParser();
    for n in ('cache','event-predictions','states','calendar-weights','dense-predictions','manifest','out'): p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    assert sha(a.cache)==CACHE_SHA and sha(a.calendar_weights)==WEIGHTS_SHA and sha(a.dense_predictions)==SCORE_SHA
    with np.load(a.cache,allow_pickle=False) as z:
        ids=z['event_ids'].astype(str); anchors=z['anchor_times'].copy(); market=z['market_et'].astype(str); returns=z['returns'].copy(); offsets=z['past_minutes'].copy()
    with np.load(a.event_predictions,allow_pickle=False) as z: pred=z['predictions'].copy(); truth=z['truth'].copy(); weights=z['weights'].copy(); dev=z['event_ids'].astype(str)
    with np.load(a.states,allow_pickle=False) as z: base=z['base'].copy()
    assert len(set(ids))==171 and len(set(dev))==57 and hashlib.sha256('\n'.join(dev).encode()).hexdigest()==DEV_SHA
    index={v:i for i,v in enumerate(ids)}; idx=np.array([index[v] for v in dev]);
    assert np.all(offsets[:,-1]==0) and np.allclose(returns[idx][:,[3,5]],truth,atol=4e-6,rtol=0)
    expected=np.array([1/sum(market[idx]==s) for s in market[idx]],np.float32); assert np.array_equal(expected,weights)
    with a.calendar_weights.open('rb') as f: model=TrustedUnpickler(f).load()
    state=model['CalendarMedian']; assert state.fit_samples_==144244 and state.min_samples==50
    manifest=json.loads(a.manifest.read_text()); med=np.asarray(manifest['scales']['median']); assert np.allclose(state.global_median_,med,atol=1e-10,rtol=0)
    cal=calendar_predict(state,anchors[idx]); assert cal.shape==(57,6) and np.isfinite(cal).all()
    # Dense score contains only already-exposed original-training prices. Load only
    # timestamps and pre-existing forecasts, never its target array.
    with np.load(a.dense_predictions,allow_pickle=False) as z:
        dense_times=z['anchor_times'].astype('datetime64[ns]'); dense_cal=z['CalendarMedian'].copy()
    lookup={t:i for i,t in enumerate(dense_times)}; matched=[(i,lookup[t]) for i,t in enumerate(anchors[idx].astype('datetime64[ns]')) if t in lookup]
    assert len(matched)>0
    delta=max(float(np.max(np.abs(cal[i]-dense_cal[j]))) for i,j in matched); assert delta<1e-12
    def metrics(x):
        e=x.astype(float)-truth.astype(float); return {'mae_bp':float(np.average(np.abs(e).mean(axis=1),weights=weights)),'signed_residual_bp':float(np.average(e.mean(axis=1),weights=weights))}
    forecasts={'CalendarMedian':cal[:,[3,5]],'PriceOnly':pred,'FrozenPrice':base[idx][:,[3,5]],'Persistence':np.zeros_like(truth),'DenseTrainMedian':np.broadcast_to(med[[3,5]],truth.shape)}
    out={'run_id':'fed-dec-calendar-diagnostic-v1','cohort_id':'FED-PX6TX-ALL-CAL-REL5-DEC-train-v1','status':'exploratory_exposed_development','documents':len(dev),'dates':len(set(market[idx].astype('U10'))),'release_instants':len(set(market[idx])),'event_weight':'inverse documents per release instant','endpoint':'equal mean 20 and 30 minute cumulative-return MAE in basis points','calendar_reference':'frozen existing dense fit-only weekday x 30-minute median; fallback time then global; minimum cell count 50; no refit','calendar_fit_windows':state.fit_samples_,'calendar_dense_replay_matched_events':len(matched),'calendar_dense_replay_max_abs_bp':delta,'metrics':{k:metrics(v) for k,v in forecasts.items()},'input_sha256':{k:sha(getattr(a,k)) for k in ('cache','event_predictions','states','calendar_weights','dense_predictions','manifest')},'limitations':['Original-training development outcomes were previously exposed and selected PriceOnly stopping; this is not independent confirmation.','Calendar and frozen price are trained on dense 2008-2015 windows, and price checkpoint was selected in 2016-2017; reader fitting uses documents before 2018, with later documents used for selection.','Historical text availability and supplier bar-start convention remain unverified.','Small event sample and multiple exploratory comparisons prevent subgroup or success claims.']}
    a.out.mkdir(parents=True,exist_ok=False); (a.out/'metrics.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
