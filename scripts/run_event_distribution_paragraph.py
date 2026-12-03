#!/usr/bin/env python3
"""Fixed paragraph event arms on original-training events only; no validation/test."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts import prepare_calendar_optimization_inputs as cache
from scripts.run_event_distribution_training import PIN,atomic_json,atomic_torch,pinball,RECIPE as FOUNDATION_RECIPE
from scripts.prepare_event_distribution_inputs import build_chunk_batch
from scripts.prepare_event_distribution_paragraph import EVENT_SHA,AUDIT_SHA,PARA_SHA,PARA_AUDIT_SHA,UNKNOWN,digest_ids

RECIPE={'epochs':200,'event_batch':32,'replay_batch':2048,'tail_lr':1e-4,'new_lr':1e-3,'weight_decay':.01,'warmup_updates':20,'gradient_clip':1.,'replay_weight':1.,'quantile_weight':.25,'seed':0,'check_every_epochs':10,'selection':'earliest minimum event development 20/30 weighted median MAE including zero'}
SOURCES=('scripts/run_event_distribution_paragraph.py','scripts/prepare_event_distribution_paragraph.py','scripts/run_event_distribution_adaptation.py','scripts/run_event_distribution_training.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/prepare_calendar_optimization_inputs.py','scripts/prepare_event_distribution_inputs.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')
FIELDS=('history','minutes','targets_bp','metadata','fit_indices','dev_indices','weights','chunk_embeddings','doc_offsets','donor_indices','current_age','past_age','event_ids','release_instants')

def arm_spec(arm,scale):
    arms={('Metadata',1):('Metadata','ep170met'),('Text',1):('TextNative','ep170tn1'),('Text',32):('TextStd32','ep170ts2')}
    if (arm,scale) not in arms:raise ValueError('arm/scale is outside the fixed three-arm protocol')
    return arms[(arm,scale)]

def tensor_state_digest(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        value=value.detach().cpu().contiguous()
        digest.update(name.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def lr_factor(update,total):
    if update<=RECIPE['warmup_updates']: return update/RECIPE['warmup_updates']
    return .01+.99*.5*(1+math.cos(math.pi*(update-RECIPE['warmup_updates'])/(total-RECIPE['warmup_updates'])))

def weighted_parts(out,y,w,horizons,scale):
    y=y[:,horizons].float();med=out['median'][:,horizons].float();q=out['quantiles'][:,horizons].float();w=w.float();w=w/w.sum()
    point=((med-y).abs().mean(dim=1)*w).sum();tail=(((pinball(q[:,:,0],y,.1)+pinball(q[:,:,2],y,.9))/2).mean(dim=1)*w).sum()
    return (point+.25*tail)/scale,point,tail

def load_events(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(FIELDS):raise ValueError('event pack fields mismatch')
        d={k:z[k].copy() for k in FIELDS}
    n=170;idx=d['fit_indices'];dev=d['dev_indices'];ids=d['event_ids'].astype(str);instants=d['release_instants'].astype(str)
    if d['history'].shape!=(n,4,35) or d['minutes'].shape!=(n,35) or d['targets_bp'].shape!=(n,6) or d['metadata'].shape!=(n,15):raise ValueError('event dimensions mismatch')
    if len(set(ids))!=n or d['weights'].shape!=(n,) or (d['weights']<=0).any():raise ValueError('event identities/weights invalid')
    if len(idx)!=114 or len(dev)!=56 or sorted(np.r_[idx,dev].tolist())!=list(range(n)):raise ValueError('event split mismatch')
    if max(instants[idx].astype('U10'))>=min(instants[dev].astype('U10')):raise ValueError('event chronological mismatch')
    _,inv,counts=np.unique(instants,return_inverse=True,return_counts=True)
    if not np.allclose(d['weights'],1/counts[inv],atol=1e-7,rtol=1e-6):raise ValueError('instant weights mismatch')
    offsets=d['doc_offsets'];donor=d['donor_indices'];chunk=d['chunk_embeddings']
    if offsets.shape!=(n+1,) or offsets[0]!=0 or offsets[-1]!=len(chunk) or (np.diff(offsets)<=0).any() or chunk.ndim!=2 or chunk.shape[1]!=1024:raise ValueError('chunk layout mismatch')
    if donor.shape!=(n,) or (donor< -1).any() or (donor>=n).any():raise ValueError('donor mismatch')
    if any(j>=0 and instants[j]>=instants[i] for i,j in enumerate(donor)):raise ValueError('donor not strictly earlier')
    for k in ('history','minutes','targets_bp','metadata','weights','chunk_embeddings','current_age','past_age'):
        if not np.isfinite(d[k]).all():raise ValueError('nonfinite '+k)
    if d['current_age'].shape!=(n,) or d['past_age'].shape!=(n,) or (d['current_age']<0).any() or (d['past_age']<0).any():raise ValueError('age mismatch')
    return d

def batch_chunks(d,indices,device):
    paired=build_chunk_batch(d['chunk_embeddings'],d['doc_offsets'],d['donor_indices'],d['current_age'],d['past_age'],indices)
    return tuple(tuple(torch.as_tensor(v,device=device) for v in group) for group in paired)

def forward_event(model,d,indices,device,input_scale,metadata_only,semantic_scale=1):
    (current,cmask,cage),(past,pmask,page)=batch_chunks(d,indices,device)
    if semantic_scale not in (1,32):raise ValueError('unsupported semantic input scale')
    if semantic_scale!=1:
        current=current.float()*semantic_scale;past=past.float()*semantic_scale
    def arr(k):return torch.as_tensor(d[k][indices],device=device,dtype=torch.float32)
    return model(arr('history')/input_scale,arr('minutes'),arr('metadata'),current,cmask,past,pmask,cage,page,metadata_only=metadata_only)

def replay(model,x,t):
    b=len(x);dev=x.device;z=torch.empty((b,0,1024),device=dev);mask=torch.empty((b,0),device=dev,dtype=torch.bool);age=torch.empty((b,0),device=dev)
    return model.dense_replay(x,t,torch.zeros((b,15),device=dev),z,mask,z,mask,age,age)

@torch.no_grad()
def evaluate(model,d,indices,device,input_scale,scale,metadata_only,return_quantiles=False,semantic_scale=1):
    model.eval();pred=[];truth=[];weights=[];quantiles=[]
    for i in range(0,len(indices),RECIPE['event_batch']):
        ix=indices[i:i+RECIPE['event_batch']]
        with torch.autocast('cuda',dtype=torch.bfloat16): out=forward_event(model,d,ix,device,input_scale,metadata_only,semantic_scale)
        pred.append(out['median'].float().cpu().numpy());truth.append(d['targets_bp'][ix]);weights.append(d['weights'][ix])
        if return_quantiles:quantiles.append(out['quantiles'].float().cpu().numpy())
    pred=np.concatenate(pred);truth=np.concatenate(truth);weights=np.concatenate(weights)
    result=(float(np.average(np.abs(pred[:,[3,5]]-truth[:,[3,5]]).mean(axis=1),weights=weights)),pred)
    return (*result,np.concatenate(quantiles)) if return_quantiles else result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('event-pack','event-audit','foundation','foundation-status','cache','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('event-pack-sha256','event-audit-sha256','foundation-sha256','code-commit'):p.add_argument('--'+k,required=True)
    p.add_argument('--arm',choices=('Metadata','Text'),required=True);p.add_argument('--budget-seconds',type=int,required=True)
    p.add_argument('--semantic-input-scale',type=int,choices=(1,32),default=1);a=p.parse_args()
    arm_name,run_id=arm_spec(a.arm,a.semantic_input_scale)
    if not 60<=a.budget_seconds<=3600:raise ValueError('budget must be 60–3600 seconds')
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('exactly one BF16 CUDA GPU required')
    if subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit or not re.fullmatch(r'[0-9a-f]{40}',a.code_commit):raise ValueError('source commit mismatch')
    if a.foundation_sha256!='e10b4b7f4dea5eba6c45d085c7abb65907ad25851bb094930aa417d26f7e99d7':raise ValueError('joint foundation pin mismatch')
    for file,pin in ((a.event_pack,a.event_pack_sha256),(a.event_audit,a.event_audit_sha256),(a.foundation,a.foundation_sha256)):
        if cache.sha(file)!=pin:raise ValueError('source hash mismatch')
    m=cache.validate(a.cache,PIN,cache.contract());audit=json.loads(a.event_audit.read_text());d=load_events(a.event_pack)
    if (audit['schema']!='event-distribution-paragraph-inputs-v1' or audit['prepared_npz_sha256']!=a.event_pack_sha256
        or audit['input_sha256']!={'original_pack':EVENT_SHA,'original_audit':AUDIT_SHA,'paragraph_pack':PARA_SHA,'paragraph_audit':PARA_AUDIT_SHA,'dense_manifest':PIN}
        or audit['preparer_source_sha256']!=cache.sha(ROOT/'scripts/prepare_event_distribution_paragraph.py')
        or audit['original_cross_shared_bar_endpoints']!=0 or audit['proof']['donor_ids_unchanged'] is not True
        or audit['proof']['excluded_id']!=UNKNOWN or audit['proof']['partial_chunks_excluded']!=61
        or audit['dense_scales']!={'input':m['scales']['input'],'targets':m['scales']['targets']}
        or audit['validation_or_test_opened'] is not False):raise ValueError('event paragraph audit mismatch')
    for key,field in (('fit_indices','fit_ids_sha256'),('dev_indices','dev_ids_sha256')):
        if digest_ids(d['event_ids'][d[key]])!=audit['proof'][field]:raise ValueError('event split digest mismatch')
    if (len(d['chunk_embeddings'])!=5359 or UNKNOWN in d['event_ids'].astype(str)
        or not np.allclose(np.linalg.norm(d['chunk_embeddings'],axis=1),1,atol=1e-5,rtol=1e-5)):
        raise ValueError('paragraph cohort or unit embedding mismatch')
    foundation_status=json.loads(a.foundation_status.read_text())
    if (foundation_status['status']!='complete' or foundation_status['completed_epoch']!=60
        or foundation_status['checkpoint_sha256']!=a.foundation_sha256):raise ValueError('foundation incomplete or status mismatch')
    foundation=torch.load(a.foundation,map_location='cpu',weights_only=False)
    if foundation['identity']['manifest_sha256']!=PIN or foundation['identity']['recipe']!=FOUNDATION_RECIPE or foundation['identity']['auxiliary_representation']!='joint' or foundation['epoch']!=60 or foundation['best_model'] is None or foundation['best_epoch']!=9 or foundation['best_epoch']!=foundation_status['best_epoch']:raise ValueError('foundation identity/status mismatch')
    for source in ('model/event_distribution_fusion.py','model/prediction_token_transformer.py'):
        if foundation['identity']['source_sha256'][source]!=cache.sha(ROOT/source):raise ValueError('foundation source differs')
    scale=float(np.asarray(m['scales']['targets'],dtype=np.float32).mean());input_scale=float(m['scales']['input']);ts=m['scales']['targets']
    if not np.isclose(foundation['global_scale_bp'],scale,rtol=1e-6):raise ValueError('scale mismatch')
    ident={'arm':a.arm,'arm_name':arm_name,'semantic_input_scale':a.semantic_input_scale,'foundation_mode':'joint','foundation_status_sha256':cache.sha(a.foundation_status),'code_commit':a.code_commit,'event_pack_sha256':a.event_pack_sha256,'event_audit_sha256':a.event_audit_sha256,'foundation_sha256':a.foundation_sha256,'dense_manifest_sha256':PIN,'recipe':RECIPE,'source_sha256':{x:cache.sha(ROOT/x) for x in SOURCES},'validation_or_test_opened':False}
    a.out.mkdir(parents=True,exist_ok=False);atomic_json(a.out/'identity.json',ident);status={'status':'starting','validation_or_test_opened':False};atomic_json(a.out/'status.json',status)
    os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(a.out.resolve()),WANDB_DISABLE_CODE='true')
    started=time.monotonic();deadline=started+a.budget_seconds;run=None
    try:
        import wandb
        device=torch.device('cuda');torch.manual_seed(0);torch.cuda.manual_seed_all(0);rng=torch.Generator().manual_seed(0)
        status['runtime']={'python':sys.version.split()[0],'torch':torch.__version__,'cuda':torch.version.cuda,
                           'gpu':torch.cuda.get_device_name(0),'device_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
                           'precision':'FP32 parameters; CUDA BF16 autocast'}
        base=DistributionPriceTransformer(ts);base.load_state_dict(foundation['best_model']);model=JointEarlyFusion(ts,foundation=base).to(device)
        initial_tensor_sha=tensor_state_digest(model.state_dict())
        frozen_base_sha=tensor_state_digest(model.price.state_dict())
        if initial_tensor_sha!='a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c':raise ValueError('initial model fingerprint differs from joint pair')
        atomic_torch(a.out/'initial-state.pt',{'model':model.state_dict()})
        status.update(initial_tensor_sha256=initial_tensor_sha,initial_checkpoint_sha256=cache.sha(a.out/'initial-state.pt'),frozen_base_tensor_sha256=frozen_base_sha)
        atomic_json(a.out/'status.json',status)
        tail=list(model.event_tail.parameters());tail_ids={id(x) for x in tail};new=[x for x in model.parameters() if x.requires_grad and id(x) not in tail_ids]
        opt=torch.optim.AdamW([{'params':tail,'lr':RECIPE['tail_lr']},{'params':new,'lr':RECIPE['new_lr']}],weight_decay=RECIPE['weight_decay'],fused=True)
        hx=torch.as_tensor(np.asarray(np.load(a.cache/'fit-history.npy',mmap_mode='r'),dtype=np.float32)/input_scale,device=device);tm=torch.as_tensor(np.asarray(np.load(a.cache/'fit-past_minutes.npy',mmap_mode='r'),dtype=np.float32),device=device);ty=torch.as_tensor(np.asarray(np.load(a.cache/'fit-returns.npy',mmap_mode='r'),dtype=np.float32),device=device)
        fit=d['fit_indices'];dev=d['dev_indices'];metadata_only=a.arm=='Metadata';total=RECIPE['epochs']*math.ceil(len(fit)/RECIPE['event_batch']);curves=[];updates=0;events_seen=0;replay_seen=0
        pre_wandb_cpu_rng=torch.get_rng_state();pre_wandb_cuda_rng=torch.cuda.get_rng_state_all()
        if wandb.__version__!='0.28.1':raise ValueError('tracking overlay must use wandb 0.28.1')
        run=wandb.init(project='gs-fuse-research-reset',id=run_id,name='event-distribution-paragraph-train-v1-'+arm_name,mode='offline',dir=str(a.out.resolve()),config=ident,reinit=True)
        torch.set_rng_state(pre_wandb_cpu_rng);torch.cuda.set_rng_state_all(pre_wandb_cuda_rng)
        zero,initial,initial_quantiles=evaluate(model,d,dev,device,input_scale,scale,metadata_only,return_quantiles=True,semantic_scale=a.semantic_input_scale)
        # The immutable price path is the exact update-zero prediction.
        with torch.no_grad():
            base_parts=[];base_quantile_parts=[]
            for start in range(0,len(dev),RECIPE['event_batch']):
                ix=dev[start:start+RECIPE['event_batch']];x=torch.as_tensor(d['history'][ix]/input_scale,device=device,dtype=torch.float32);t=torch.as_tensor(d['minutes'][ix],device=device,dtype=torch.float32)
                with torch.autocast('cuda',dtype=torch.bfloat16):base_output=model.price_only(x,t)
                base_parts.append(base_output['median'].float().cpu().numpy());base_quantile_parts.append(base_output['quantiles'].float().cpu().numpy())
            base_pred=np.concatenate(base_parts);base_quantiles=np.concatenate(base_quantile_parts)
        if not np.array_equal(initial,base_pred) or not np.array_equal(initial_quantiles,base_quantiles):raise ValueError('update-zero price distribution equality failed')
        best=zero;best_epoch=0;best_predictions=initial.copy();best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};curves.append({'epoch':0,'updates':0,'dev_mae_bp':zero});run.log(curves[-1],step=0)
        for epoch in range(1,RECIPE['epochs']+1):
            model.train();order=torch.randperm(len(fit),generator=rng).numpy();norms=[];clip=0;event_losses=[];replay_losses=[]
            for start in range(0,len(fit),RECIPE['event_batch']):
                if time.monotonic()>=deadline:
                    status.update(status='incomplete_budget',completed_epoch=epoch-1,updates=updates);atomic_json(a.out/'status.json',status);return 75
                ids=fit[order[start:start+RECIPE['event_batch']]];replay_ids=torch.randint(len(hx),(RECIPE['replay_batch'],),generator=rng).to(device);updates+=1;factor=lr_factor(updates,total)
                opt.param_groups[0]['lr']=RECIPE['tail_lr']*factor;opt.param_groups[1]['lr']=RECIPE['new_lr']*factor
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=forward_event(model,d,ids,device,input_scale,metadata_only,a.semantic_input_scale);target=torch.as_tensor(d['targets_bp'][ids],device=device);w=torch.as_tensor(d['weights'][ids],device=device)
                    event_loss,_,_=weighted_parts(pred,target,w,[3,5],scale);rep=replay(model,hx[replay_ids],tm[replay_ids]);replay_loss,_,_=weighted_parts(rep,ty[replay_ids],torch.ones(len(replay_ids),device=device),list(range(6)),scale);loss=event_loss+replay_loss
                if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                event_losses.append(float(event_loss.detach()));replay_losses.append(float(replay_loss.detach()))
                loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True);norms.append(float(norm));clip+=float(norm)>1;opt.step();events_seen+=len(ids);replay_seen+=len(replay_ids)
            row={'epoch':epoch,'updates':updates,'events_seen':events_seen,'replay_seen':replay_seen,
                 'event_batch_objective_mean':float(np.mean(event_losses)),'replay_batch_objective_mean':float(np.mean(replay_losses)),
                 'clipped_fraction':clip/len(norms),'mean_gradient_norm':float(np.mean(norms)),
                 'tail_lr':opt.param_groups[0]['lr'],'new_lr':opt.param_groups[1]['lr']}
            if epoch%RECIPE['check_every_epochs']==0:
                dev_mae,dev_predictions=evaluate(model,d,dev,device,input_scale,scale,metadata_only,semantic_scale=a.semantic_input_scale);train_mae,_=evaluate(model,d,fit,device,input_scale,scale,metadata_only,semantic_scale=a.semantic_input_scale)
                row.update(train_mae_bp=train_mae,dev_mae_bp=dev_mae)
                if dev_mae<best:best=dev_mae;best_epoch=epoch;best_predictions=dev_predictions.copy();best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            curves.append(row);run.log(row,step=epoch)
            state={'identity':ident,'epoch':epoch,'updates':updates,'events_seen':events_seen,'replay_seen':replay_seen,'model':model.state_dict(),'optimizer':opt.state_dict(),'generator_state':rng.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all(),'best_model':best_model,'best_epoch':best_epoch,'best_dev_mae_bp':best,'best_dev_predictions':best_predictions,'curves':curves}
            atomic_torch(a.out/'epoch-last.pt',state);atomic_json(a.out/'learning-curves.json',curves);status.update(status='running',completed_epoch=epoch,best_epoch=best_epoch);atomic_json(a.out/'status.json',status)
        if tensor_state_digest(model.price.state_dict())!=frozen_base_sha:raise ValueError('immutable foundation changed during adaptation')
        reloaded=torch.load(a.out/'epoch-last.pt',map_location='cpu',weights_only=False)
        if reloaded['epoch']!=200 or reloaded['updates']!=800 or reloaded['best_epoch']!=best_epoch or tensor_state_digest(reloaded['best_model'])!=tensor_state_digest(best_model):raise ValueError('saved checkpoint mismatch')
        model.load_state_dict(reloaded['best_model']);chosen,replayed,quantiles=evaluate(model,d,dev,device,input_scale,scale,metadata_only,return_quantiles=True,semantic_scale=a.semantic_input_scale)
        max_delta=float(np.max(np.abs(replayed-best_predictions)))
        if not np.isclose(chosen,best,atol=1e-5,rtol=1e-6) or max_delta>1e-5:raise ValueError('selected state replay mismatch')
        np.savez_compressed(a.out/'private-dev-predictions.npz',event_ids=d['event_ids'][dev],release_instants=d['release_instants'][dev],truth=d['targets_bp'][dev],initial=initial,initial_quantiles=base_quantiles,selected=replayed,quantiles=quantiles,weights=d['weights'][dev])
        run.summary.update({'best_epoch':best_epoch,'best_dev_mae_bp':best,'initial_dev_mae_bp':zero,'selected_replay_max_delta_bp':max_delta})
        art=wandb.Artifact('event-distribution-paragraph-'+arm_name.lower(),'model')
        for name in ('epoch-last.pt','initial-state.pt','identity.json','learning-curves.json','private-dev-predictions.npz'):art.add_file(str(a.out/name))
        run.log_artifact(art);run.finish();run=None
        status.update(status='complete',completed_epoch=epoch,updates=updates,events_seen=events_seen,replay_seen=replay_seen,best_epoch=best_epoch,best_dev_mae_bp=best,selected_replay_mae_bp=chosen,selected_replay_max_delta_bp=max_delta,selected_checkpoint_reloaded=True,private_prediction_sha256=cache.sha(a.out/'private-dev-predictions.npz'),checkpoint_sha256=cache.sha(a.out/'epoch-last.pt'),elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),wandb_mode='offline',wandb_version=wandb.__version__,wandb_run_id=run_id);atomic_json(a.out/'status.json',status)
    except BaseException as e:
        status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e));atomic_json(a.out/'status.json',status)
        if run is not None:run.finish(exit_code=1);run=None
        raise
    finally:
        if run is not None:run.finish()
if __name__=='__main__':sys.exit(main())
