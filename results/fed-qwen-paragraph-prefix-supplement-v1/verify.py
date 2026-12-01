#!/usr/bin/env python3
"""Independently verify saved OOF aggregation and original fold/scaler parity."""
import argparse,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--private',type=Path,required=True);parser.add_argument('--original-private',type=Path,required=True);a=parser.parse_args()
    m=json.loads((P/'metrics.json').read_text());largest=0.;certmax=0.;folds=[];allids=set();total=0
    with np.load(a.private/'oof.npz',allow_pickle=False) as z,np.load(a.private/'scalers-and-fold-ids.npz',allow_pickle=False) as s, np.load(a.original_private/'oof.npz',allow_pickle=False) as old,np.load(a.original_private/'scalers-and-fold-ids.npz',allow_pickle=False) as os:
        for entry in m['alphas']:
            alpha=int(entry['alpha']);errors=[];weights=[]
            for n,f in enumerate(entry['folds'],1):
                key=f'SinglePassFirst2048_a{alpha}_fold{n}';base=f'FullParagraph_a{alpha}_fold{n}'
                y=z[key+'_truth'];pred=z[key+'_prediction'];w=z[key+'_weights'];ids=z[key+'_event_ids']
                assert np.array_equal(ids,old[base+'_event_ids']) and np.array_equal(y,old[base+'_truth']) and np.array_equal(w,old[base+'_weights']) and np.array_equal(z[key+'_instants'],old[base+'_instants'])
                assert y.shape==pred.shape==(len(ids),2) and w.shape==(len(ids),) and np.isfinite(pred).all()
                sk=f'SinglePassFirst2048_fold{n}';prior=f'FullParagraph_fold{n}'
                for suffix in ('fit_event_ids','dev_event_ids'):assert np.array_equal(s[sk+'_'+suffix],os[prior+'_'+suffix])
                for suffix in ('mean','scale','variance'):assert np.array_equal(s[sk+'_'+suffix][:-1024],os[prior+'_'+suffix][:-1024])
                if alpha==1:
                    assert not allids.intersection(ids.astype(str));allids.update(ids.astype(str));folds.append([len(s[sk+'_fit_event_ids']),len(ids)])
                error=np.abs(y-pred);h=np.sum(error*w[:,None],axis=0)/w.sum();e=f['mae']
                largest=max(largest,abs(h[0]-e['mae_by_horizon_bp']['20']),abs(h[1]-e['mae_by_horizon_bp']['30']),abs(h.mean()-e['mean_mae_bp']))
                c=f['solver'];assert np.isfinite(c['normal_equation_relative_residual']) and np.isfinite(c['intercept_abs_residual']) and all(0<i<=10000 for i in c['iterations'])
                certmax=max(certmax,c['normal_equation_relative_residual']);errors.append(error);weights.append(w);total+=1
            error=np.concatenate(errors);w=np.concatenate(weights);pooled=float(np.sum(error.mean(axis=1)*w)/w.sum());largest=max(largest,abs(pooled-entry['pooled_mae_bp']))
    assert folds==[[42,42],[84,45],[129,41]] and len(allids)==128 and total==9 and largest<1e-10
    result={'scope':'independent saved OOF aggregation; no refit','fold_fit_development_counts':folds,'unique_oof_documents':len(allids),'solver_certificates':total,'max_normal_equation_relative_residual':certmax,'max_abs_metric_difference_bp':largest,'original_ids_truth_instant_weights_and_common_scalers_exact':True}
    (P/'verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
