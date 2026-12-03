#!/usr/bin/env python3
"""Verify a completed parsed-policy run and export aggregate diagnostics only."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.encode_fed_qwen_chunks import sha
from scripts.run_fed_text_information import instant_weights, weighted_metrics, block_gain
from scripts.run_fed_parsed_policy_return import ARMS, ALPHAS, ID, id_hash, designs


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def certificate_check(cert):
    if (not cert.get('certified') or not cert.get('success') or cert.get('message')!='Solved' or
        not all(np.isfinite(cert[k]) for k in ('primal','dual','gap','equality_violation','bound_violation')) or
        not -1e-10 <= cert['gap'] <= 1e-5 or cert['equality_violation']>1e-8 or cert['bound_violation']>1e-8 or
        not np.isclose(cert['primal']-cert['dual'],cert['gap'],rtol=1e-8,atol=1e-10)):
        raise ValueError('Invalid numerical certificate')


def close_recursive(x,y):
    if isinstance(x,dict) and isinstance(y,dict):
        return set(x)==set(y) and all(close_recursive(x[k],y[k]) for k in x)
    if isinstance(x,list) and isinstance(y,list):
        return len(x)==len(y) and all(close_recursive(a,b) for a,b in zip(x,y))
    if isinstance(x,(int,float)) and isinstance(y,(int,float)):
        return bool(np.isclose(x,y,rtol=1e-10,atol=1e-10))
    return x==y


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','selection-dir','evaluation-dir','late-target','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): raise FileExistsError('Output must be new')
    manifest=json.loads(args.manifest.read_text())
    receipt_path=args.selection_dir/'selection.json'
    receipt=json.loads(receipt_path.read_text())
    eval_path=args.evaluation_dir/'metrics.json'
    ev=json.loads(eval_path.read_text())
    features_path=args.manifest.parent/'features.npz'
    model_path=args.selection_dir/'private-frozen-model.npz'
    predictions_path=args.evaluation_dir/'private-paired-predictions.npz'
    if (manifest['id']!=ID or receipt['id']!=ID or ev['id']!=ID or
        sha(args.manifest)!=receipt['manifest_sha256'] or
        sha(features_path)!=manifest['files']['features.npz'] or
        sha(args.late_target)!=manifest['files']['late-targets.npz'] or
        sha(model_path)!=receipt['model_sha256'] or
        sha(receipt_path)!=ev['frozen_receipt_sha256'] or receipt['late_labels_opened'] or
        receipt['script_sha256']!=manifest['source_sha256']['scripts/run_fed_parsed_policy_return.py'] or
        set(receipt['selected_alpha'])!=set(ARMS) or receipt['candidate_alphas']!=[0.,*ALPHAS] or
        ev['selected_alpha']!=receipt['selected_alpha'] or ev['late_documents']!=57 or
        ev['validation_or_test_opened'] is not False):
        raise ValueError('Manifest, receipt, model or evaluation mismatch')
    if (any(sha(ROOT/name)!=digest for name,digest in manifest['source_sha256'].items()) or
            sha(ROOT/'results/fed-numeric-content-probe-v1/run.py')!=manifest['extractor_sha256']):
        raise ValueError('Frozen source or extractor changed')
    candidate_names=['zero',*[str(a) for a in ALPHAS]]
    all_certificates=[]
    for arm in ARMS:
        candidates=receipt['selection'][arm]
        if set(candidates)!=set(candidate_names): raise ValueError('Candidate grid changed')
        values=[]
        for key in candidate_names:
            item=candidates[key]; score=item['metrics']['mean_mae_bp']
            if not np.isfinite(score): raise ValueError('Invalid selection score')
            certs=item['certificates']; n=0 if key=='zero' else 2
            if len(certs)!=n: raise ValueError('Missing selection certificates')
            for cert in certs:
                certificate_check(cert); all_certificates.append(cert)
            alpha=0. if key=='zero' else float(key)
            values.append((score,alpha))
        selected=min(values,key=lambda v:(v[0],0 if v[1]==0 else 1,-v[1]))[1]
        if receipt['selected_alpha'][arm]!=selected: raise ValueError('Selection minimum/tie mismatch')
        refit=receipt['refit_certificates'][arm]
        if len(refit)!=(0 if selected==0 else 2): raise ValueError('Missing refit certificate')
        for cert in refit:
            certificate_check(cert); all_certificates.append(cert)
    f=load(features_path); late=np.flatnonzero(np.array([str(x)[:10]>='2018-01-01' for x in f['market_et']]))
    if (len(f['event_ids'])!=171 or id_hash(f['event_ids'])!=manifest['ids_sha256'] or
        len(late)!=57 or id_hash(f['event_ids'][late])!=receipt['split_ids_sha256']['late']):
        raise ValueError('Late event cohort differs')
    truth=load(args.late_target); saved=load(predictions_path); model=load(model_path)
    ids=f['event_ids'][late].astype(str); y=truth['returns']; instants=f['market_et'][late].astype(str)
    w=instant_weights(instants)
    if (y.shape!=(57,2) or not np.isfinite(y).all() or
        not np.array_equal(ids,truth['event_ids'].astype(str)) or
        not np.array_equal(ids,saved['event_ids'].astype(str)) or
        not np.array_equal(y,saved['truth']) or not np.allclose(w,saved['weights'],rtol=0,atol=1e-12)):
        raise ValueError('Late targets, weights or order mismatch')
    preds={'FrozenPrice':f['base'][late][:,[3,5]].astype(float), 'Persistence':np.zeros((len(late),2))}
    for arm in ARMS:
        pred=preds['FrozenPrice'].copy()
        if receipt['selected_alpha'][arm]!=0:
            for j,x in enumerate(designs(f,arm)):
                k=arm+'_'+str(j)+'_'
                pred[:,j]+=receipt['correction_scale_bp']*((x[late]-model[k+'mean'])/model[k+'scale']@model[k+'beta']+model[k+'intercept'])
        if not np.isfinite(pred).all() or not np.allclose(pred,saved[arm],rtol=1e-10,atol=1e-10):
            raise ValueError('Selected forecast replay mismatch')
        preds[arm]=pred
    metrics={name:weighted_metrics(y,pred,w) for name,pred in preds.items()}
    gain={str(n):block_gain(y,preds['metadata'],preds['parsed'],instants,block=n) for n in (5,10)}
    if (not close_recursive({arm:metrics[arm] for arm in ARMS},ev['metrics']) or
        not close_recursive(gain,ev['paired_parsed_gain'])):
        raise ValueError('Saved evaluation metrics or paired gains disagree')
    report={'id':ID,'status':'completed_original_training_development','documents':57,
        'dates':len(set(instants.astype('U10'))),'release_instants':len(set(instants)),
        'selected_alpha':receipt['selected_alpha'],'late_metrics':metrics,'parsed_vs_metadata_gain':gain,
        'metric':'equal mean of inverse-release-instant-weighted 20/30-minute MAEs, basis points',
        'gain_definition':'metadata MAE minus parsed MAE; positive favors parsed arm',
        'limitations':['Late original-training dates were previously exposed in project work, so this is not independent confirmation.',
         'The 2016–2017 selection outcomes were also used in price-checkpoint selection.',
         'Small temporally correlated release sample; date-block intervals condition on the frozen selection and have no multiplicity correction.',
         'The parsed fields measure explicit available text; target-rate changes are not market surprises.',
         'This matched comparison does not isolate package changes relative to earlier neural readers.']}
    provenance={'id':ID,'manifest_sha256':sha(args.manifest),'selection_sha256':sha(receipt_path),
        'frozen_model_sha256':sha(model_path),'evaluation_metrics_sha256':sha(eval_path),
        'private_prediction_sha256':sha(predictions_path),'analysis_script_sha256':sha(Path(__file__)),
        'runner_source_sha256':receipt['script_sha256'],'source_sha256':manifest['source_sha256'],
        'late_target_sha256':sha(args.late_target),'fit_counts':receipt['split_counts'],
        'certificates':{'count':len(all_certificates), 'max_gap':max((c['gap'] for c in all_certificates),default=None)},
        'bootstrap':{'date_block_lengths':[5,10],'draws':2000,'seed':20261128},
        'private_event_rows_exported':False}
    args.out.mkdir(parents=True,exist_ok=False)
    for name,obj in [('metrics.json',report),('provenance.json',provenance)]:
        (args.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for arm in ARMS:
        entries=receipt['selection'][arm]
        ax[0].plot(candidate_names,[entries[k]['metrics']['mean_mae_bp'] for k in candidate_names],marker='o',label=arm)
    ax[0].set_title('Penalty selection: 2016–17'); ax[0].set_xlabel('Penalty (zero = no correction)')
    ax[0].set_ylabel('Weighted 20/30-minute MAE (bp)'); ax[0].legend()
    names=['Persistence','FrozenPrice','metadata','parsed']
    ax[1].bar(names,[metrics[name]['mean_mae_bp'] for name in names])
    ax[1].set_title('Previously exposed 2018–19 development'); ax[1].tick_params(axis='x',rotation=25)
    ax[1].set_ylabel('Weighted 20/30-minute MAE (bp)')
    fig.tight_layout(); fig.savefig(args.out/'comparison.png',dpi=160); plt.close(fig)
    print(json.dumps({'status':report['status'],'documents':57}))


if __name__=='__main__': main()
