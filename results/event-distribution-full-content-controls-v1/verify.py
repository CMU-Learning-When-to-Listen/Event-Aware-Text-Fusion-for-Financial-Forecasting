"""Independently verify aggregate contrasts against private frozen inputs."""
import argparse, json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);a=p.parse_args()
    published=json.loads((Path(__file__).parent/'metrics.json').read_text())['contrasts']
    with np.load(a.predictions,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(a.labels,allow_pickle=False) as z:
        if not np.array_equal(z['event_ids'].astype(str),d['event_ids'].astype(str)):raise ValueError('identity mismatch')
        y=z['truth'].astype(float)
    for condition,mask in [('semantic-zero',np.ones(len(y),bool)),('past-only-donor',d['matched'])]:
        yy=y[mask][:,[3,5]];real=d['joint-Text_real'][mask][:,[3,5]].astype(float);changed=d['joint-Text_'+condition][mask][:,[3,5]].astype(float)
        w=d['weights'][mask].astype(float);dates=d['release_instants'][mask].astype(str).astype('U10');ordered=np.unique(dates)
        er=np.abs(yy-real).mean(1);ec=np.abs(yy-changed).mean(1);gain=ec-er;record=published[condition]
        for got,key in [(np.average(er,weights=w),'real_weighted_mae_bp'),(np.average(ec,weights=w),'intervention_weighted_mae_bp')]:
            if not np.isclose(got,record[key],rtol=0,atol=1e-10):raise ValueError('weighted MAE mismatch')
        for block in (5,10):
            rng=np.random.default_rng(20261128);samples=[]
            for _ in range(2000):
                starts=rng.integers(0,len(ordered),size=int(np.ceil(len(ordered)/block)))
                indices=((starts[:,None]+np.arange(block))%len(ordered)).ravel()[:len(ordered)]
                num=sum(np.sum(w[dates==ordered[j]]*gain[dates==ordered[j]]) for j in indices)
                den=sum(np.sum(w[dates==ordered[j]]) for j in indices);samples.append(num/den)
            entry=record[f'date_block_{block}']
            if not np.isclose(np.average(gain,weights=w),entry['gain_bp'],rtol=0,atol=1e-10) or not np.allclose(np.quantile(samples,[.025,.975]),entry['ci95_bp'],rtol=0,atol=1e-10):raise ValueError('paired bootstrap mismatch')
        print(condition,'verified:',int(mask.sum()),'documents;',len(ordered),'dates')
if __name__=='__main__':main()
