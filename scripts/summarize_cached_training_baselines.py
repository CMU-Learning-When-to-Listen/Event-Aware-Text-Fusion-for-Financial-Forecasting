"""Fixed zero/fit-median diagnostics on an existing fit/select cache; no fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha(a.cache/'manifest.json') != a.manifest_sha256:
        raise ValueError('Cache manifest differs from pinned input')
    m=json.loads((a.cache/'manifest.json').read_text())
    med=np.asarray(m['scales']['median'])
    scale=np.asarray(m['scales']['targets'])
    out={'kind':'fixed-constant-baseline-diagnostic','cache_sha256':a.manifest_sha256,
         'analysis_source_sha256':sha(Path(__file__)),'units':'basis points',
         'horizons_minutes':[5,10,15,20,25,30],'folds':{}}
    for fold in ('fit','select'):
        f=a.cache/(fold+'-returns.npy')
        if sha(f) != m['arrays'][fold]['returns']['sha256']:
            raise ValueError('Return array does not match manifest')
        y=np.load(f,allow_pickle=False)
        if y.ndim!=2 or y.shape[1]!=6 or not np.isfinite(y).all():
            raise ValueError('Invalid six-target array')
        out['folds'][fold]={}
        for name,pred in [('Persistence',np.zeros(6)),('TrainMedian',med)]:
            e=np.abs(y-pred); n=e/scale
            row={'mean_mae_bp':float(e.mean()),'horizon_mae_bp':e.mean(0).tolist(),
                 'normalized_smooth_l1':float(np.where(n<1,.5*n*n,n-.5).mean()),
                 'windows':len(y)}
            out['folds'][fold][name]=row
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as stream: json.dump(out,stream,indent=2); stream.write('\n')
    for fold,rows in out['folds'].items():
        for name,row in rows.items(): print(fold,name,row['mean_mae_bp'],flush=True)


if __name__=='__main__': main()
