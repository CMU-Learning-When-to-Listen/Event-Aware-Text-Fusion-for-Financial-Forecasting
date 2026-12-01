#!/usr/bin/env python3
"""Descriptive A04 audit on already exposed original-training DEC predictions only."""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter
import numpy as np

parser=argparse.ArgumentParser()
for name in ('cache','price','states','audit','manifest','out'):
    parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
cache,price,states,audit,manifest,out=(getattr(args,k) for k in ('cache','price','states','audit','manifest','out'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads(audit.read_text()); m=json.loads(manifest.read_text())
assert sha(cache)==a['input_sha256']['train_price']
with np.load(cache, allow_pickle=False) as z: d={k:z[k].copy() for k in z.files}
with np.load(price, allow_pickle=False) as z: p={k:z[k].copy() for k in z.files}
with np.load(states,allow_pickle=False) as z: base=z['base'].copy()
ids=d['event_ids'].astype(str); pid=p['event_ids'].astype(str)
assert len(ids)==len(set(ids))==171 and len(pid)==len(set(pid))==57
assert hashlib.sha256('\n'.join(pid).encode()).hexdigest()==a['chronology']['dev_ids_sha256']
idx=np.array([{v:i for i,v in enumerate(ids)}[v] for v in pid]); fit=np.array([i for i,v in enumerate(ids) if v not in set(pid)])
assert len(fit)==114 and np.allclose(d['returns'][idx][:,[3,5]],p['truth'],rtol=0,atol=4e-6)
assert np.all(d['past_minutes'][:,-1]==0)
# Trailing 60 minutes: 12 close-to-close log returns in basis points, available at decision.
# Require all 12 observed intervals to be consecutive 5-minute bars; exclude overnight gaps.
h=d['history'][:,3,-13:].astype(float); dt=d['past_minutes'][:,-13:]
vol=np.sqrt(np.sum(np.diff(h,axis=1)**2,axis=1)); valid=np.all(np.diff(dt,axis=1)==5,axis=1)
inst=d['market_et'].astype(str); uniq={}
for i in fit:
    if valid[i]:
        if inst[i] in uniq: assert np.isclose(vol[i],uniq[inst[i]],atol=1e-5)
        uniq[inst[i]]=vol[i]
threshold=float(np.median(list(uniq.values())))
assert np.array_equal(p['weights'],np.array([1/Counter(inst[idx])[v] for v in inst[idx]],dtype=np.float32))
med=np.array(m['scales']['median'])[[3,5]]
forecasts={'PriceOnly':p['predictions'], 'FrozenPrice':base[idx][:,[3,5]], 'Persistence':np.zeros_like(p['truth']), 'DenseTrainMedian':np.broadcast_to(med,p['truth'].shape)}
truth=p['truth'].astype(float); weights=p['weights'].astype(float)
def metrics(mask):
    ii=np.flatnonzero(mask); w=weights[ii]; ts=truth[ii];
    if not len(ii): return {'documents':0,'dates':0,'instants':0}
    ans={'documents':len(ii),'dates':len(set(inst[idx][ii].astype('U10'))),'instants':len(set(inst[idx][ii])),'weight_sum':float(w.sum())}
    for name,pred in forecasts.items():
        residual=(pred[ii].astype(float)-ts).mean(axis=1); err=np.abs(pred[ii].astype(float)-ts).mean(axis=1)
        ans[name]={'mae_bp':float(np.average(err,weights=w)),'signed_residual_bp':float(np.average(residual,weights=w))}
    return ans
x=inst[idx]; years=np.array([s[:4] for s in x]); hours=np.array([int(s[11:13])*60+int(s[14:16]) for s in x]); types=np.array([s.split('_')[0] for s in pid])
groups={'year':years, 'release_time_et':np.where(hours<720,'before_noon','noon_or_later'), 'event_type':types,
'lagged_volatility':np.where(~valid[idx],'unavailable_gap',np.where(vol[idx]<=threshold,'at_or_below_fit_median','above_fit_median'))}
result={'cohort':'FED-PX6TX-ALL-CAL-REL5-DEC-train-v1','analysis':'selected reader development; exposed, selection-biased and descriptive','documents':len(idx),'dates':len(set(x.astype('U10'))),'instants':len(set(x)), 'fit_volatility_reference':{'unique_instants':len(uniq),'threshold_bp':threshold,'measure':'sqrt(sum of 12 squared 5-minute close log returns in bp), only consecutive observations; unique fit instant median','excluded_fit_documents':int((~valid[fit]).sum())}, 'overall':metrics(np.ones(len(idx),dtype=bool)), 'groups':{k:{g:metrics(v==g) for g in sorted(set(v))} for k,v in groups.items()},'inputs_sha256':{str(v.name):sha(v) for v in (cache,price,states,audit,manifest)},'limitations':['Previously exposed original-training development outcomes selected the PriceOnly checkpoint; no independent evaluation.','Grouped results are descriptive with small, overlapping and multiple groups; do not select a subgroup.','Decision clocks and historical text availability are inferred and not verified.','No calendar-only forecast is assessed here; no inferential or confirmation claim.']}
assert not out.exists(); out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n'); print(json.dumps({'out':str(out),'overall':result['overall'],'fit_volatility_reference':result['fit_volatility_reference'],'groups':result['groups']},indent=2))
