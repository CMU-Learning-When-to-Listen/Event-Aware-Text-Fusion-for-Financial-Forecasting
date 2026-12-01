#!/usr/bin/env python3
"""Selected-state extraction or fit-only fixed paragraph intervention inference.

Extraction uses torch.load on the complete audited checkpoints and consequently
materializes their saved development predictions, optimizer, and curves; it never
uses those values for selection. Inference opens only exported model states and
non-target event input fields; NPZ decompression still materializes all original
training input rows. No new outcomes or prediction files are read.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts.audit_event_paragraph_interventions import (sha,PACK_SHA,FIT_SHA,EVENT_FIELD,make_batches)
from scripts.prepare_event_distribution_paragraph import digest_ids
from scripts.run_event_distribution_paragraph import tensor_state_digest

ARMS={'metadata':('acd17f6a0607b773fc02505a0e89820ebf0725434c773706b9562ed819977bf3',10,1,True),
      'text-native':('8b4f2b6ba52905fd84b50f3314732b7084e0ba25cb1b14a02b764e2993d85c63',10,1,False),
      'text-std32':('06d501059b8550358c4d874573dbe8d67465af2600086bcd05acefe8331868da',0,32,False)}

TENSORS={'metadata':'0d1587987a9acd15ef2bafc0da7c15b64260f8f6196a5bf131d18b2a190458d8','text-native':'2c421f0eb8b93debcfb0b162d495c8b8f93a959407bbee48d1a1dd5f575d0d16','text-std32':'a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c'}

def write(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')

def extract(arms,out):
    out.mkdir(exist_ok=False)
    receipt={}
    for arm,(pin,epoch,scale,_) in ARMS.items():
        checkpoint=arms/arm/'epoch-last.pt';status=arms/arm/'status.json'
        if sha(checkpoint)!=pin:raise ValueError('checkpoint pin mismatch')
        s=json.loads(status.read_text())
        if s['status']!='complete' or s['checkpoint_sha256']!=pin or s['best_epoch']!=epoch:raise ValueError('status mismatch')
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if ck['best_epoch']!=epoch or ck['epoch']!=200:raise ValueError('selected epoch mismatch')
        state=ck['best_model'];fingerprint=tensor_state_digest(state);path=out/(arm+'.pt')
        if fingerprint!=TENSORS[arm]:raise ValueError('selected tensor pin mismatch')
        torch.save(state,path)
        check=torch.load(path,map_location='cpu',weights_only=True)
        if tensor_state_digest(check)!=fingerprint:raise ValueError('state roundtrip mismatch')
        receipt[arm]={'checkpoint_sha256':pin,'status_sha256':sha(status),'selected_epoch':epoch,'state_sha256':sha(path),'tensor_sha256':fingerprint,'semantic_scale':scale}
        del state,check,ck
    write(out/'receipt.json',{'schema':'event-paragraph-selected-states-v1','arms':receipt,'scope':'Ordinary checkpoint loading materializes saved development predictions/curves/optimizer; they are not inspected or used for selection.'})

def infer(pack,audit,mapfile,map_sha256,states,states_receipt_sha256,code_commit,out):
    if subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=code_commit:raise ValueError('code commit mismatch')
    sources=('scripts/run_event_paragraph_interventions.py','scripts/audit_event_paragraph_interventions.py','scripts/prepare_event_distribution_inputs.py','scripts/prepare_event_distribution_paragraph.py','scripts/run_event_distribution_paragraph.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')
    source_hashes={}
    for name in sources:
        data=subprocess.check_output(['git','-C',str(ROOT),'show',code_commit+':'+name])
        h=hashlib.sha256(data).hexdigest()
        if h!=sha(ROOT/name):raise ValueError('source differs from commit: '+name)
        source_hashes[name]=h
    if source_hashes['model/event_distribution_fusion.py']!='3b9ef777cdb3312f0e48ada0b6486dda121c1b1f6d2678a9729b864641548af0' or source_hashes['model/prediction_token_transformer.py']!='4ca79cfc25c7f09564906fae230b9cd39a182676eef16082aebb918eee95c032':raise ValueError('model differs from original training source')
    if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one BF16 H200 required')
    if sha(pack)!=PACK_SHA:raise ValueError('pack mismatch')
    if sha(audit)!='285eb1c0b0a4e26eaa1f86d8df3ef7fb76dcb1a8443738415bab2b11a5c6ec14':raise ValueError('audit hash mismatch')
    if sha(states/'receipt.json')!=states_receipt_sha256:raise ValueError('reviewed state receipt hash mismatch')
    auditdata=json.loads(audit.read_text())
    if auditdata['prepared_npz_sha256']!=PACK_SHA:raise ValueError('audit mismatch')
    if sha(mapfile)!=map_sha256:raise ValueError('reviewed mapping digest mismatch')
    m=json.loads(mapfile.read_text());rows=m['records']
    if m['schema']!='event-paragraph-intervention-map-v1' or len(rows)!=60 or sum(r['matched_10pct'] for r in rows)!=13 or m['source_sha256']['event_pack']!=PACK_SHA:raise ValueError('mapping mismatch')
    with np.load(pack,allow_pickle=False) as z:d={k:z[k] for k in EVENT_FIELD}
    if digest_ids(d['event_ids'][d['fit_indices']])!=FIT_SHA:raise ValueError('fit mismatch')
    ids=d['event_ids'].astype(str);fit=set(d['fit_indices'].tolist())
    if len({r['fit_index'] for r in rows})!=60 or any(r['fit_index'] not in fit or ids[r['fit_index']]!=r['event_id'] for r in rows):raise ValueError('map membership mismatch')
    receipt=json.loads((states/'receipt.json').read_text());device=torch.device('cuda');scales=auditdata['dense_scales'];outs={}
    if receipt['schema']!='event-paragraph-selected-states-v1':raise ValueError('state receipt mismatch')
    def run(model,subset,mode,semantic_scale,meta):
        ix=np.array([r['fit_index'] for r in subset]);ps=np.array([r['policy_slot'] for r in subset]);cs=np.array([r['control_slot'] if r['control_slot'] is not None else -1 for r in subset])
        (curr,cm,ca),(past,pm,pa)=make_batches(d,ix,ps,cs,mode)
        def t(x):return torch.as_tensor(x,device=device)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            o=model(t(d['history'][ix]/scales['input']),t(d['minutes'][ix]),t(d['metadata'][ix]),t(curr*semantic_scale),t(cm),t(past*semantic_scale),t(pm),t(ca),t(pa),metadata_only=meta)
        med=o['median'].float().cpu().numpy();q=o['quantiles'].float().cpu().numpy()
        if not np.isfinite(med).all() or not np.isfinite(q).all() or (np.diff(q,axis=-1)<0).any():raise ValueError('nonfinite or unordered output')
        return med,q
    matched=[r for r in rows if r['matched_10pct']]
    out.mkdir(exist_ok=False)
    for arm,(pin,epoch,scale,meta) in ARMS.items():
        rr=receipt['arms'][arm];path=states/(arm+'.pt')
        if rr['checkpoint_sha256']!=pin or rr['selected_epoch']!=epoch or rr['semantic_scale']!=scale or sha(path)!=rr['state_sha256']:raise ValueError('state provenance mismatch')
        state=torch.load(path,map_location='cpu',weights_only=True)
        if tensor_state_digest(state)!=TENSORS[arm] or rr['tensor_sha256']!=TENSORS[arm]:raise ValueError('selected tensor digest mismatch')
        model=JointEarlyFusion(scales['targets'],foundation=DistributionPriceTransformer(scales['targets'])).to(device);model.load_state_dict(state,strict=True);model.eval()
        baseline=run(model,rows,'baseline',scale,meta);policy=run(model,rows,'policy_zero',scale,meta)
        base13=run(model,matched,'baseline',scale,meta);pol13=run(model,matched,'policy_zero',scale,meta);control=run(model,matched,'control_zero',scale,meta);swap=run(model,matched,'swap',scale,meta)
        if meta or arm=='text-std32':
            if not all(np.array_equal(a,b) for pair in ((baseline,policy),(base13,pol13),(base13,control),(base13,swap)) for a,b in zip(*pair)):raise ValueError('exact invariance gate failed for '+arm)
        outs[arm]={}
        for name,pair in [('baseline60',baseline),('policy_zero60',policy),('baseline13',base13),('policy_zero13',pol13),('control_zero13',control),('swap13',swap)]:
            outs[arm][name+'_median']=pair[0];outs[arm][name+'_quantiles']=pair[1]
        np.savez_compressed(out/(arm+'-private.npz'),event_ids=np.array([r['event_id'] for r in rows]),matched_event_ids=np.array([r['event_id'] for r in matched]),**outs[arm])
        del model,state
    summary={}
    for arm,values in outs.items():
        summary[arm]={}
        for name,base in [('policy_zero60','baseline60'),('policy_zero13','baseline13'),('control_zero13','baseline13'),('swap13','baseline13')]:
            dm=np.abs(values[name+'_median'][:,[3,5]]-values[base+'_median'][:,[3,5]]).mean(axis=1)
            q=values[name+'_quantiles'][:,[3,5]]; b=values[base+'_quantiles'][:,[3,5]]
            dw=((q[:,:,2]-q[:,:,0])-(b[:,:,2]-b[:,:,0])).mean(axis=1)
            summary[arm][name]={'count':len(dm),'mean_absolute_median_delta_bp':float(dm.mean()),'mean_signed_interval_width_delta_bp':float(dw.mean()),'absolute_median_delta_bp_quantiles':np.quantile(dm,[0,.25,.5,.75,1]).tolist(),'signed_interval_width_delta_bp_quantiles':np.quantile(dw,[0,.25,.5,.75,1]).tolist()}
    write(out/'summary.json',{'conditions':summary,'scope':'Descriptive fit intervention sensitivity, not forecast quality or market direction.'})
    write(out/'receipt.json',{'schema':'event-paragraph-intervention-inference-v1','status':'complete','code_commit':code_commit,'source_sha256':source_hashes,'audit_sha256':sha(audit),'map_sha256':sha(mapfile),'event_pack_sha256':PACK_SHA,'states_receipt_sha256':sha(states/'receipt.json'),'arms':{arm:sha(out/(arm+'-private.npz')) for arm in ARMS},'policy_count':60,'matched_count':13,'exact_invariance':'passed Metadata and TextStd32 for median and quantiles','runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32 parameters; H200 BF16 autocast'},'scope':'Fit-only intervention; no outcomes or dev predictions loaded by inference.'})

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('extract');a.add_argument('--arms',required=True,type=Path);a.add_argument('--out',required=True,type=Path)
    a=sub.add_parser('infer')
    for k in ('pack','audit','map','states','out'):a.add_argument('--'+k,required=True,type=Path)
    a.add_argument('--map-sha256',required=True);a.add_argument('--states-receipt-sha256',required=True);a.add_argument('--code-commit',required=True)
    a=p.parse_args()
    if a.command=='extract':extract(a.arms,a.out)
    else:infer(a.pack,a.audit,a.map,a.map_sha256,a.states,a.states_receipt_sha256,a.code_commit,a.out)
if __name__=='__main__':main()
