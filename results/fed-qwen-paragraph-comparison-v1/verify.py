#!/usr/bin/env python3
"""Independently aggregate saved training-fold predictions and inspect scaler/ID receipts."""
import argparse, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=('PriceMetadata','ContinuousFull','FullParagraph','ParagraphPrefix2048')
ALPHAS=(1,100,10000)
UNKNOWN='testimony_quarles20181114a'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--private-dir',required=True,type=Path);a=p.parse_args()
    metrics=json.loads((HERE/'metrics.json').read_text())
    largest=0.;count=0;all_ids=set();fold_sizes=[]
    with np.load(a.private_dir/'oof.npz',allow_pickle=False) as data, np.load(a.private_dir/'scalers-and-fold-ids.npz',allow_pickle=False) as scales:
        for arm in ARMS:
            for alpha,row in zip(ALPHAS,metrics['arms'][arm]):
                assert row['alpha']==alpha
                errors=[];weights=[]
                for fold,f in enumerate(row['folds'],1):
                    key=f'{arm}_a{alpha}_fold{fold}'
                    y=data[key+'_truth'];pred=data[key+'_prediction'];w=data[key+'_weights'];ids=data[key+'_event_ids'].astype(str)
                    assert y.shape==pred.shape==(len(ids),2) and w.shape==(len(ids),) and (w>0).all()
                    assert np.isfinite(y).all() and np.isfinite(pred).all() and len(set(ids))==len(ids) and UNKNOWN not in ids
                    reference=f'PriceMetadata_a1_fold{fold}'
                    assert np.array_equal(ids,data[reference+'_event_ids']) and np.array_equal(y,data[reference+'_truth']) and np.array_equal(w,data[reference+'_weights'])
                    sk=f'{arm}_fold{fold}';fitids=scales[sk+'_fit_event_ids'].astype(str);devids=scales[sk+'_dev_event_ids'].astype(str)
                    assert np.array_equal(ids,devids) and not set(fitids)&set(devids) and UNKNOWN not in fitids
                    mean=scales[sk+'_mean'];scale=scales[sk+'_scale'];var=scales[sk+'_variance']
                    assert mean.shape==scale.shape==var.shape and np.isfinite(mean).all() and np.isfinite(scale).all() and np.isfinite(var).all() and (scale>0).all() and (var>=0).all()
                    if arm=='PriceMetadata' and alpha==1:
                        assert not all_ids.intersection(ids);all_ids.update(ids);fold_sizes.append([len(fitids),len(ids)])
                    baseline=f'PriceMetadata_fold{fold}'
                    assert np.array_equal(fitids,scales[baseline+'_fit_event_ids']) and np.array_equal(devids,scales[baseline+'_dev_event_ids'])
                    err=np.abs(y-pred);horizon=np.sum(err*w[:,None],axis=0)/w.sum()
                    expected=f['mae']['mae_by_horizon_bp'];largest=max(largest,abs(horizon[0]-expected['20']),abs(horizon[1]-expected['30']),abs(horizon.mean()-f['mae']['mean_mae_bp']))
                    errors.append(err);weights.append(w);count+=1
                    cert=f['solver'];assert np.isfinite(cert['normal_equation_relative_residual']) and np.isfinite(cert['intercept_abs_residual']) and all(0<n<=10000 for n in cert['iterations'])
                errors=np.concatenate(errors);weights=np.concatenate(weights)
                independently_pooled=float(np.sum(errors.mean(axis=1)*weights)/weights.sum())
                largest=max(largest,abs(independently_pooled-row['pooled_mae_bp']))
        assert count==36 and len(all_ids)==metrics['oof_unique_documents']==128 and largest<1e-10
    result={'scope':'independent aggregation of saved private OOF predictions; no refits',
            'fold_alpha_arm_certificates':count,'out_of_fold_unique_documents':len(all_ids),'fold_fit_and_development_counts':fold_sizes,
            'max_abs_metric_difference_bp':largest,'scaler_and_fold_id_checks':'passed',
            'certificates':'finite normal-equation/intercept residuals and valid LSQR iteration counts'}
    (HERE/'verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
