"""Verify the shared prefix and summarize the fixed epoch-25 comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    modes=('prefix','cosine','reduced');states={};curves={};configs={};steps={}
    for mode in modes:
        d=a.private_root/mode
        states[mode]=json.loads((d/'status.json').read_text())
        configs[mode]=json.loads((d/'config.json').read_text())
        curves[mode]=json.loads((d/'learning-curves.json').read_text())
        steps[mode]=list(csv.DictReader((d/'optimizer-steps.csv').open()))
        assert states[mode]['status']=='complete' and states[mode]['score_evaluations']==0
        assert sha(d/'epoch-last.pt')==states[mode]['checkpoint_sha256']
        assert len(curves[mode])==(15 if mode=='prefix' else 25)
        assert len(steps[mode])==(1065 if mode=='prefix' else 710)
        for row in steps[mode]:
            assert all(np.isfinite(float(row[k])) for k in ('objective','gradient_norm_before_clip','learning_rate','step_seconds'))
        for name in ['status.json','config.json','learning-curves.json','optimizer-steps.csv']:
            target=a.out/(mode+'-'+name)
            if name.endswith('.csv'):
                target.write_text((d/name).read_text())  # Canonical LF, same CSV values.
            else:
                target.write_bytes((d/name).read_bytes())
    for mode in ('cosine','reduced'):
        assert curves[mode][:15]==curves['prefix']
        assert configs[mode]['identity']==configs['prefix']['identity']
        assert configs[mode]['prefix_sha256']==states['prefix']['checkpoint_sha256']
        assert states[mode]['runtime']==states['prefix']['runtime']
        assert curves[mode][-1]['updates']==1775 and curves[mode][-1]['examples_seen']==3606100
        assert int(steps[mode][0]['update'])==1066
    for key in ('objective','gradient_norm_before_clip','epoch','examples_seen','batch_size'):
        assert float(steps['cosine'][0][key])==float(steps['reduced'][0][key])
    assert all(float(s['learning_rate'])==3e-5 for s in steps['reduced'])
    baseline=json.loads((a.private_root/'baselines.json').read_text())
    assert baseline['cache_sha256']==configs['prefix']['identity']['cache_manifest_sha256']
    (a.out/'baselines.json').write_bytes((a.private_root/'baselines.json').read_bytes())
    result={'verified_shared_prefix':True,'verified_identical_first_update_loss_and_gradient':True,
            'same_updates_per_branch':710,'score_evaluations':0,'arms':{},
            'baseline':baseline['folds'],'limits':['Fit/select diagnostic only; not independent forecasting evidence.',
                'Continued movement does not certify convergence.']}
    for mode in modes:
        rows=curves[mode];best=min(rows,key=lambda x:(x['select_mean_mae_bp'],x['epoch']))
        assert best['epoch']==states[mode]['best_epoch']
        gradient=np.array([float(x['gradient_norm_before_clip']) for x in steps[mode]])
        item={'last_epoch':rows[-1]['epoch'],'best_select_epoch':best['epoch'],
              'best_select_mae_bp':best['select_mean_mae_bp'],
              'final_train_mae_bp':rows[-1]['train_mean_mae_bp'],
              'final_select_mae_bp':rows[-1]['select_mean_mae_bp'],
              'clipping_fraction':float(np.mean(gradient>1)),
              'gradient_median':float(np.median(gradient)),
              'first_lr':float(steps[mode][0]['learning_rate']),
              'last_lr':float(steps[mode][-1]['learning_rate']),
              'checkpoint_sha256':states[mode]['checkpoint_sha256']}
        if mode!='prefix':
            for name in ('train','select'):
                field=name+'_mean_mae_bp'
                item[name+'_gain_epoch15_to25_bp']=rows[14][field]-rows[24][field]
                item[name+'_gain_epoch20_to25_bp']=rows[19][field]-rows[24][field]
        result['arms'][mode]=item
    result['final_cosine_gain_over_reduced_select_bp']=result['arms']['reduced']['final_select_mae_bp']-result['arms']['cosine']['final_select_mae_bp']
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result['arms'],indent=2))


if __name__=='__main__':main()
