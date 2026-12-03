#!/usr/bin/env python3
"""Target-free, fixed-weight content interventions on exposed development inputs.

No labels, forecast scores, or outcome metrics are accepted or opened.
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts.prepare_calendar_optimization_inputs import sha
from scripts.run_event_distribution_adaptation import batch_chunks,tensor_state_digest
from scripts.run_event_distribution_score import checked_freeze,source_hashes

CONDITIONS=('real','all-zero','current-zero','past-zero','valid-chunk-order-reversed')
ARMS=('joint-Text','detached-Text')
FIELDS={'history','minutes','metadata','weights','chunk_embeddings','doc_offsets','donor_indices','current_age','past_age','event_ids','release_instants','eval_indices'}

def intervene(current,cmask,past,pmask,condition):
    """Change only valid semantic vectors; masks, positions, ages and inputs are untouched."""
    if condition not in CONDITIONS:raise ValueError('unknown condition')
    c=current.clone();p=past.clone()
    if condition in ('all-zero','current-zero'):c[~cmask]=0
    if condition in ('all-zero','past-zero'):p[~pmask]=0
    if condition=='valid-chunk-order-reversed':
        for values,mask in ((c,cmask),(p,pmask)):
            for row in range(len(values)):
                ix=torch.nonzero(~mask[row],as_tuple=False).flatten()
                values[row,ix]=values[row,ix].flip(0)
    return c,p

def forward_condition(model,d,indices,device,input_scale,condition):
    (cur,cmask,cage),(past,pmask,page)=batch_chunks(d,indices,device)
    cur,past=intervene(cur,cmask,past,pmask,condition)
    def x(key):return torch.as_tensor(d[key][indices],device=device,dtype=torch.float32)
    return model(x('history')/input_scale,x('minutes'),x('metadata'),cur,cmask,past,pmask,cage,page,metadata_only=False)

def summarize(real,alternative,real_q,alternative_q):
    # Observation is the per-document mean absolute change across the 20/30 horizons.
    d=np.abs(alternative[:,[3,5]].astype(float)-real[:,[3,5]].astype(float)).mean(axis=1)
    width=lambda q:q[:,[3,5],2].astype(float)-q[:,[3,5],0].astype(float)
    width_delta=width(alternative_q)-width(real_q);dw=width_delta.mean(axis=1);abs_width_delta=np.abs(width_delta).mean(axis=1)
    return {'documents':len(d),'mean_absolute_prediction_change_bp':float(d.mean()),
            'p95_absolute_prediction_change_bp':float(np.quantile(d,.95)),
            'fraction_documents_over_0_01bp':float(np.mean(d>.01)),
            'mean_signed_80pct_width_change_bp':float(dw.mean()),
            'mean_absolute_80pct_width_change_bp':float(abs_width_delta.mean()),
            'p95_absolute_80pct_width_change_bp':float(np.quantile(abs_width_delta,.95))}

def run(a):
    start=time.monotonic();deadline=start+a.budget_seconds
    if not 1<=a.budget_seconds<=300:raise ValueError('budget must be 1–300 seconds')
    if not re.fullmatch(r'[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit:
        raise ValueError('source commit mismatch')
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported() or 'H200' not in torch.cuda.get_device_name(0).upper():raise RuntimeError('exactly one native-BF16 H200 GPU required')
    fr=checked_freeze(a.freeze,a.freeze_sha256)
    if sha(a.audit)!=a.audit_sha256 or sha(a.training_audit)!=fr['event_audit_sha256']:raise ValueError('input audit mismatch')
    audit=json.loads(a.audit.read_text());training=json.loads(a.training_audit.read_text())
    if audit.get('schema')!='event-distribution-development-inputs-v1' or audit['freeze_sha256']!=a.freeze_sha256 or sha(a.features)!=a.features_sha256 or audit['features_sha256']!=a.features_sha256:
        raise ValueError('feature audit mismatch')
    if audit['preparer_source_sha256']!=sha(ROOT/'scripts/prepare_event_distribution_development.py'):raise ValueError('preparer source mismatch')
    for path,digest in audit['dependency_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('development dependency mismatch: '+path)
    if sha(a.reference_receipt)!=a.reference_receipt_sha256:raise ValueError('reference receipt hash mismatch')
    receipt=json.loads(a.reference_receipt.read_text())
    if (receipt.get('schema')!='event-distribution-frozen-predictions-v1' or receipt.get('status')!='frozen'
        or receipt['freeze_sha256']!=a.freeze_sha256 or receipt['development_audit_sha256']!=a.audit_sha256
        or receipt['source_sha256']!=source_hashes() or receipt['development_labels_opened'] is not False
        or sha(a.reference)!=a.reference_sha256 or receipt['predictions_sha256']!=a.reference_sha256):raise ValueError('reference prediction receipt mismatch')
    with np.load(a.features,allow_pickle=False) as z:
        if set(z.files)!=FIELDS:raise ValueError('feature-only schema mismatch')
        d={k:z[k].copy() for k in z.files}
    with np.load(a.reference,allow_pickle=False) as z:
        # Do not load outcome arrays, even if an invalid reference contains one.
        if any('truth' in k or 'target' in k for k in z.files):raise ValueError('reference contains outcomes')
        required={'event_ids','release_instants','weights'}|set(ARMS)|{k+'_quantiles' for k in ARMS}
        if not required.issubset(set(z.files)):raise ValueError('reference arrays missing')
        reference={k:z[k].copy() for k in required}
    ix=d['eval_indices']
    if (d['history'].shape!=(320,4,35) or d['minutes'].shape!=(320,35) or d['metadata'].shape!=(320,15)
        or not np.array_equal(ix,np.arange(171,320)) or len(set(d['event_ids'].astype(str)))!=320
        or not np.array_equal(d['event_ids'][ix].astype(str),reference['event_ids'].astype(str))
        or not np.array_equal(d['release_instants'][ix].astype(str),reference['release_instants'].astype(str))
        or not np.array_equal(d['weights'][ix],reference['weights'])):raise ValueError('development identity mismatch')
    if time.monotonic()>=deadline:raise TimeoutError('deadline before inference')
    a.out.mkdir(parents=True,exist_ok=False);device=torch.device('cuda');scale=float(training['dense_scales']['input']);targets=training['dense_scales']['targets']
    summary={'status':'running','scope':'target-free sensitivity on reused development features; no labels opened','arms':{},'conditions':list(CONDITIONS),
             'input_sha256':{'freeze':a.freeze_sha256,'features':a.features_sha256,'development_audit':a.audit_sha256,'training_audit':fr['event_audit_sha256'],'reference':a.reference_sha256,'reference_receipt':a.reference_receipt_sha256},
             'source_commit':a.code_commit,'probe_sha256':sha(Path(__file__)),'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)},
             'aggregation':'Unweighted documents; each magnitude is the mean absolute change over the 20- and 30-minute horizons; p95 and threshold use these per-document magnitudes.',
             'interpretation':'Sensitivity is not semantic correctness, economic value, predictive gain, or independent confirmation.'}
    try:
        arrays={'event_ids':d['event_ids'][ix]}
        for name in ARMS:
            state=torch.load(a.freeze.parent/fr['arms'][name]['checkpoint_path'],map_location='cpu',weights_only=False)
            model=JointEarlyFusion(targets,foundation=DistributionPriceTransformer(targets));model.load_state_dict(state['model'])
            if (tensor_state_digest(model.state_dict())!=fr['arms'][name]['final_tensor_sha256']
                or tensor_state_digest(model.price.state_dict())!=fr['arms'][name]['frozen_base_tensor_sha256']):raise ValueError('model/immutable base mismatch: '+name)
            model=model.to(device).eval();outputs={};qoutputs={}
            with torch.no_grad():
                for condition in CONDITIONS:
                    points=[];quantiles=[]
                    for start_ix in range(0,len(ix),32):
                        if time.monotonic()>=deadline:raise TimeoutError('inference deadline reached')
                        batch=ix[start_ix:start_ix+32]
                        with torch.autocast('cuda',dtype=torch.bfloat16):result=forward_condition(model,d,batch,device,scale,condition)
                        points.append(result['median'].float().cpu().numpy());quantiles.append(result['quantiles'].float().cpu().numpy())
                    outputs[condition]=np.concatenate(points);qoutputs[condition]=np.concatenate(quantiles)
                    if outputs[condition].shape!=(149,6) or qoutputs[condition].shape!=(149,6,3) or not np.isfinite(outputs[condition]).all() or not np.isfinite(qoutputs[condition]).all():raise ValueError('invalid inference output')
            maxdelta=float(np.max(np.abs(outputs['real']-reference[name])))
            qdelta=float(np.max(np.abs(qoutputs['real']-reference[name+'_quantiles'])))
            if not np.array_equal(outputs['real'],reference[name]) or not np.array_equal(qoutputs['real'],reference[name+'_quantiles']):raise ValueError('real-content original prediction replay differs: '+name)
            if tensor_state_digest(model.price.state_dict())!=fr['arms'][name]['frozen_base_tensor_sha256']:raise ValueError('immutable base changed')
            summary['arms'][name]={'real_replay_max_delta_bp':maxdelta,'real_quantile_replay_max_delta_bp':qdelta,
                'sensitivity':{condition:summarize(outputs['real'],outputs[condition],qoutputs['real'],qoutputs[condition]) for condition in CONDITIONS if condition!='real'}}
            for condition in CONDITIONS:
                arrays[name+'_'+condition]=outputs[condition];arrays[name+'_'+condition+'_quantiles']=qoutputs[condition]
            del model
        if time.monotonic()>=deadline:raise TimeoutError('deadline before output')
        np.savez_compressed(a.out/'private-predictions.npz',**arrays)
        summary.update(status='complete',elapsed_seconds=time.monotonic()-start,private_predictions_sha256=sha(a.out/'private-predictions.npz'))
        (a.out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
        print(json.dumps({'status':'complete','elapsed_seconds':summary['elapsed_seconds'],'real_replay_exact':True}))
    except BaseException as e:
        summary.update(status='failed',failure_type=type(e).__name__,failure_message=str(e),elapsed_seconds=time.monotonic()-start)
        (a.out/'failure.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n');raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('freeze','features','audit','training-audit','reference','reference-receipt','out'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('freeze-sha256','features-sha256','audit-sha256','reference-sha256','reference-receipt-sha256','code-commit'):p.add_argument('--'+name,required=True)
    p.add_argument('--budget-seconds',type=int,default=300);run(p.parse_args())
if __name__=='__main__':main()
