#!/usr/bin/env python3
"""Bounded synthetic pair learnability using real fit inputs and Qwen unit vectors.

No market targets, development-index arrays, downstream-task optimization, or
candidate selection. NPZ materializes original-training input fields for all
171 rows and the full 170-document paragraph bank, including prefix partials.
Only 16 fit rows and vectors from the 114 fit documents enter selection, gradients
and evaluation; non-fit and prefix-partial vectors are excluded from choice.
Synthetic weights are never saved as a training initialization.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

START=time.monotonic();ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts.run_event_distribution_adaptation import (tensor_state_digest,lr_factor,weighted_parts,RECIPE)
from scripts.prepare_calendar_optimization_inputs import sha

PACK='b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b'
AUDIT='242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8'
MANIFEST='5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
INITIAL_FILE='ee42da3bb8b454cec598cbd561f9c7df7dbfa95c7bedf11df9910e86c69a32d2'
INITIAL_TENSOR='a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c'
FIT_IDS='25a5296dbe20a436e219fc3ffa1f4eae0a1ed06bc2cf1ee9c0831135fdfa9b39'
PARA_SHA='fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'
PARA_AUDIT_SHA='b4182be9590dc452d60026e2545a2235eab6f962cbf4b6196037c78580fc7b51'
UNKNOWN='testimony_quarles20181114a'
SAFE_FIELDS=('history','minutes','metadata','fit_indices','event_ids','current_age')
PARAGRAPH_FIELDS=('event_ids','chunk_embeddings','doc_offsets','paragraph_chunk_offsets','paragraph_counts')
CONDITIONS=(('Metadata',1.,True),('TextNative',1.,False),('TextStd32',32.,False))


def load_fit_fields(z):
    """Materialize full original-training input fields; never target or dev-index fields."""
    return {k:z[k] for k in SAFE_FIELDS}


def choose_vectors(bank,offsets,fit):
    """First fit document's first vector; farthest cosine among other fit chunks."""
    fit=np.asarray(fit,dtype=np.int64);offsets=np.asarray(offsets,dtype=np.int64)
    if not len(fit) or np.any(fit<0) or np.any(fit+1>=len(offsets)) or len(np.unique(fit))!=len(fit):raise ValueError('invalid fit indices')
    indices=np.concatenate([np.arange(offsets[i],offsets[i+1],dtype=np.int64) for i in fit])
    if len(indices)<2 or np.any(indices<0) or indices.max()>=len(bank) or len(np.unique(indices))!=len(indices):raise ValueError('invalid fit chunk support')
    vectors=np.asarray(bank[indices],dtype=np.float32)
    if vectors.ndim!=2 or vectors.shape[1]!=1024 or not np.isfinite(vectors).all():raise ValueError('invalid embeddings')
    norms=np.linalg.norm(vectors.astype(np.float64),axis=1)
    if not np.allclose(norms,1,atol=2e-5,rtol=2e-5):raise ValueError('non-unit fit vectors')
    # Compare normalized vectors in float64; np.argmin breaks ties by original index.
    reference=vectors[0].astype(np.float64)/norms[0]
    cosine=(vectors.astype(np.float64)/norms[:,None])@reference
    cosine[0]=np.inf
    k=int(np.argmin(cosine))
    if cosine[k]>=1.-1e-7:raise ValueError('no distinct fit vector')
    return indices[[0,k]],vectors[[0,k]],float(cosine[k])


def make_targets(base,width):
    """Adjacent +/- pair; immutable base is an offset, not a market outcome."""
    if base.ndim!=2 or base.shape[1]!=6 or width.shape!=(*base.shape,2):raise ValueError('invalid foundation output')
    delta=torch.minimum(torch.full_like(base,2.),width.mean(-1)*.25)
    if not torch.isfinite(delta).all() or (delta<1e-3).any():raise ValueError('nonpositive or numerically too small synthetic delta')
    repeated=base.repeat_interleave(2,dim=0);d=delta.repeat_interleave(2,dim=0)
    signs=torch.tensor([-1.,1.],device=base.device).repeat(len(base))[:,None]
    return repeated+signs*d,d


def normalized_mae(pred,target,delta):
    return ((pred[:,[3,5]].float()-target[:,[3,5]].float()).abs()/delta[:,[3,5]].float()).mean()


def vector_hash(v):return hashlib.sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()

def write(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');temp.replace(path)


def validate_inputs(a):
    for path,pin in ((a.event_pack,PACK),(a.event_audit,AUDIT),(a.manifest,MANIFEST),(a.initial,INITIAL_FILE),
                     (a.paragraph_cache/'train.npz',PARA_SHA),(a.paragraph_cache/'aggregate.json',PARA_AUDIT_SHA)):
        if sha(path)!=pin:raise ValueError('input hash mismatch')
    audit=json.loads(a.event_audit.read_text());manifest=json.loads(a.manifest.read_text())
    if audit['prepared_npz_sha256']!=PACK or audit['source_sha256']['dense_manifest']!=MANIFEST or audit['chronology']['fit_ids_sha256']!=FIT_IDS:
        raise ValueError('event provenance mismatch')
    if manifest['contract']['clock']!='decision' or manifest['contract']['fit_end']!='2016-01-01' or manifest['contract']['select_end']!='2018-01-01':raise ValueError('native fit manifest mismatch')
    with np.load(a.event_pack,allow_pickle=False) as z:d=load_fit_fields(z)
    fit=d['fit_indices'];ids=d['event_ids'].astype(str)
    if len(fit)!=114 or hashlib.sha256('\n'.join(ids[fit]).encode()).hexdigest()!=FIT_IDS:raise ValueError('fit IDs mismatch')
    if d['history'].shape!=(171,4,35) or d['minutes'].shape!=(171,35) or d['metadata'].shape!=(171,15):raise ValueError('input shape mismatch')
    first=fit[:16]
    if any(not np.isfinite(d[k][first]).all() for k in ('history','minutes','metadata','current_age')):raise ValueError('nonfinite fit input')
    paragraph_audit=json.loads((a.paragraph_cache/'aggregate.json').read_text())
    if (paragraph_audit['train_npz_sha256']!=PARA_SHA or paragraph_audit['documents']!=170
        or paragraph_audit['paragraphs']!=5359 or paragraph_audit['full_chunks']!=5359
        or paragraph_audit['excluded_unknown_id']!=UNKNOWN or paragraph_audit['validation_or_test_opened'] is not False):
        raise ValueError('paragraph source mismatch')
    with np.load(a.paragraph_cache/'train.npz',allow_pickle=False) as z:
        paragraphs={k:z[k] for k in PARAGRAPH_FIELDS}
    pids=paragraphs['event_ids'].astype(str);offs=paragraphs['doc_offsets'];para_offsets=paragraphs['paragraph_chunk_offsets']
    if (len(pids)!=170 or len(set(pids))!=170 or set(ids)-set(pids)!={UNKNOWN} or set(pids)-set(ids)
        or len(offs)!=171 or offs[0]!=0 or offs[-1]!=5359 or len(para_offsets)!=5360
        or np.any(np.diff(para_offsets)!=1) or para_offsets[-1]!=5359
        or not np.array_equal(np.diff(offs),paragraphs['paragraph_counts'])):
        raise ValueError('full paragraph layout or membership mismatch')
    lookup={name:i for i,name in enumerate(pids)}
    if not all(ids[i] in lookup for i in fit):raise ValueError('fit contains unknown paragraph document')
    fit_paragraph_rows=np.asarray([lookup[ids[i]] for i in fit],dtype=np.int64)
    indices,vectors,cosine=choose_vectors(paragraphs['chunk_embeddings'],offs,fit_paragraph_rows)
    initial=torch.load(a.initial,map_location='cpu',weights_only=True)['model']
    if tensor_state_digest(initial)!=INITIAL_TENSOR:raise ValueError('joint initial state mismatch')
    return d,first,indices,vectors,cosine,initial,manifest


def model_inputs(d,fit16,vectors,input_scale,device,scale):
    def repeat(x):return torch.as_tensor(np.repeat(np.asarray(x),2,axis=0),device=device,dtype=torch.float32)
    x=repeat(d['history'][fit16]/input_scale);t=repeat(d['minutes'][fit16]);meta=repeat(d['metadata'][fit16])
    age=repeat(d['current_age'][fit16,None]);text=torch.tensor(np.tile(vectors,(16,1)),device=device,dtype=torch.float32).unsqueeze(1)*scale
    current_mask=torch.zeros((32,1),device=device,dtype=torch.bool)
    empty=torch.empty((32,0,1024),device=device);empty_mask=torch.empty((32,0),device=device,dtype=torch.bool);empty_age=torch.empty((32,0),device=device)
    return x,t,meta,text,current_mask,empty,empty_mask,age,empty_age


def worker(a):
    a.out.mkdir(parents=True,exist_ok=False);write(a.out/'status.json',{'status':'running'})
    try:
        if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise RuntimeError('one native BF16 H200 required')
        commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        if not re.fullmatch(r'[0-9a-f]{40}',a.code_commit) or commit!=a.code_commit:raise ValueError('checkout commit mismatch')
        d,fit16,indices,vectors,cosine,initial,manifest=validate_inputs(a)
        scales=np.asarray(manifest['scales']['targets'],dtype=np.float32);input_scale=float(manifest['scales']['input']);global_scale=float(scales.mean())
        device=torch.device('cuda');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        # One immutable base forecast and width per input; all arms share these targets.
        base_model=DistributionPriceTransformer(scales);model=JointEarlyFusion(scales,foundation=base_model).to(device);model.load_state_dict(initial,strict=True);model.eval()
        args=model_inputs(d,fit16,vectors,input_scale,device,1.)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            p=model.price_only(args[0][::2],args[1][::2]);width=torch.stack((p['median']-p['quantiles'][...,0],p['quantiles'][...,2]-p['median']),dim=-1)
            target,delta=make_targets(p['median'].float(),width.float())
        del model,base_model
        config={'schema':'event-semantic-trainability-v1','code_commit':commit,'event_pack_sha256':PACK,'event_audit_sha256':AUDIT,
                'native_manifest_sha256':MANIFEST,'paragraph_cache_sha256':PARA_SHA,'paragraph_audit_sha256':PARA_AUDIT_SHA,'initial_checkpoint_sha256':INITIAL_FILE,'initial_tensor_sha256':INITIAL_TENSOR,
                'vector_selection':'first fit document first full paragraph; farthest cosine among other fit full paragraphs, first tie; prefix partials excluded',
                'vector_indices':indices.tolist(),'vector_sha256':[vector_hash(x) for x in vectors],'vector_cosine':cosine,
                'pair_rule':'16 fixed fit histories repeated twice, identical metadata/masks/ages; base median +/- min(2 bp, .25 mean width)',
                'synthetic_delta_min_bp':float(delta.min()),'synthetic_delta_max_bp':float(delta.max()),
                'conditions':[{'name':n,'semantic_scale':s,'metadata_only':m} for n,s,m in CONDITIONS],
                'recipe':{'updates':800,'batch':32,'check_every_updates':25,'tail_lr':RECIPE['tail_lr'],'new_lr':RECIPE['new_lr'],
                    'weight_decay':RECIPE['weight_decay'],'warmup_updates':RECIPE['warmup_updates'],'gradient_clip':RECIPE['gradient_clip'],
                    'objective':'original event loss (raw 20/30 MAE + .25 outer pinball)/mean native target RMS; equal pair weights',
                    'schedule':'original 200-epoch x 4-update horizon; no dense replay'},
                'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32 params; CUDA BF16 autocast'},
                'input_materialization':'Original-training input fields for all 171 rows and full 170-document paragraph bank (including partials) are materialized; targets and dev-index arrays are not. Selection, gradients and evaluation use only 16 fit rows and vectors from the 114 fit documents; non-fit vectors and prefix partials are excluded from choice.',
                'limitations':'Synthetic real-unit-vector learnability only; no market outcomes, semantic understanding, downstream generalization or cause of market failure.'}
        write(a.out/'config.json',config);results={}
        for name,scale,metadata_only in CONDITIONS:
            torch.manual_seed(0);torch.cuda.manual_seed_all(0)
            base_model=DistributionPriceTransformer(scales);model=JointEarlyFusion(scales,foundation=base_model).to(device);model.load_state_dict(initial,strict=True)
            if tensor_state_digest(model.state_dict())!=INITIAL_TENSOR:raise ValueError('initial state differs')
            args=model_inputs(d,fit16,vectors,input_scale,device,scale)
            tail=list(model.event_tail.parameters());tail_ids={id(x) for x in tail};new=[x for x in model.parameters() if x.requires_grad and id(x) not in tail_ids]
            optimizer=torch.optim.AdamW([{'params':tail,'lr':RECIPE['tail_lr']},{'params':new,'lr':RECIPE['new_lr']}],weight_decay=RECIPE['weight_decay'],fused=True)
            # Reset after constructors so every condition receives the same dropout RNG stream.
            torch.manual_seed(0);torch.cuda.manual_seed_all(0)
            trace=[];last_loss=None;last_grad=None
            for step in range(801):
                if step%25==0:
                    model.eval()
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):out=model(*args,metadata_only=metadata_only)
                    metric=float(normalized_mae(out['median'],target,delta))
                    if not np.isfinite(metric):raise ValueError('nonfinite evaluation')
                    trace.append({'update':step,'fit_normalized_mae_20_30':metric,'last_training_loss':last_loss,'last_gradient_norm_preclip':last_grad})
                if step==800:break
                model.train();optimizer.zero_grad(set_to_none=True);factor=lr_factor(step+1,800)
                optimizer.param_groups[0]['lr']=RECIPE['tail_lr']*factor;optimizer.param_groups[1]['lr']=RECIPE['new_lr']*factor
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=model(*args,metadata_only=metadata_only)
                    loss,_,_=weighted_parts(out,target,torch.ones(32,device=device),[3,5],global_scale)
                if not torch.isfinite(loss):raise ValueError('nonfinite synthetic loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],RECIPE['gradient_clip'],error_if_nonfinite=True)
                if not torch.isfinite(norm):raise ValueError('nonfinite gradients')
                last_loss=float(loss.detach());last_grad=float(norm.detach());optimizer.step()
            if tensor_state_digest(model.price.state_dict())!=tensor_state_digest({k[6:]:v for k,v in initial.items() if k.startswith('price.')}):raise ValueError('foundation changed')
            results[name]={'initial_normalized_mae':trace[0]['fit_normalized_mae_20_30'],
                           'final_normalized_mae':trace[-1]['fit_normalized_mae_20_30'],
                           'best_normalized_mae':min(x['fit_normalized_mae_20_30'] for x in trace),'trace':trace}
            del model,optimizer,base_model
        floor=min(row['fit_normalized_mae_20_30'] for row in results['Metadata']['trace'])
        functional=floor>=1.-1e-4 and results['TextStd32']['best_normalized_mae']<=.25
        write(a.out/'summary.json',{'conditions':results,'metadata_floor_min':floor,'functional_gate_pass':functional,
            'gate':'Metadata every deterministic evaluation >= .9999; TextStd32 best deterministic evaluation <= .25',
            'interpretation':'Fit-only synthetic functional test, not a market forecast or causal diagnosis.'})
        write(a.out/'status.json',{'status':'complete','functional_gate_pass':functional,'elapsed_seconds':time.monotonic()-START})
    except Exception as e:
        write(a.out/'status.json',{'status':'failed','error_type':type(e).__name__,'error':str(e)})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('event-pack','event-audit','paragraph-cache','manifest','initial','out'):p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--code-commit',required=True);p.add_argument('--wall-seconds',type=int,default=900);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 60<=a.wall_seconds<=1800:p.error('wall limit must be 60–1800 seconds')
    if a.worker:worker(a);return
    if a.out.exists():raise FileExistsError(a.out)
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],start_new_session=True)
    try:code=child.wait(timeout=max(0,a.wall_seconds-(time.monotonic()-START)-5))
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=2)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        if a.out.is_dir():write(a.out/'status.json',{'status':'wall_limit_incomplete'})
        raise SystemExit(124)
    if code:raise SystemExit(code)

if __name__=='__main__':main()
