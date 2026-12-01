#!/usr/bin/env python3
"""Bounded, checkpointed dense distributional price foundation.

Only frozen native fit/select arrays are read; no event, validation, score or
test arrays are opened. The caller must provide a pinned cache and source commit.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, random, re, subprocess, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from model.event_distribution_fusion import DistributionPriceTransformer
from scripts import prepare_calendar_optimization_inputs as cache

PIN='5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
SOURCES=('scripts/run_event_distribution_training.py','model/event_distribution_fusion.py',
         'model/prediction_token_transformer.py','scripts/prepare_calendar_optimization_inputs.py',
         'data/decision_price_endpoints.py','data/dense_price_endpoints.py')
RECIPE={'epochs':60,'batch':2048,'lr':3e-4,'weight_decay':.01,'gradient_clip':1.,
        'seed':0,'quantile_weight':.25,'quantiles':[.1,.9],
        'schedule':'lr=3e-4*(.01+.99*.5*(1+cos(pi*examples/(60*n_fit))))',
        'model':'DistributionPriceTransformer(width128,depth4,heads4,ff512,dropout0.1)',
        'precision':'FP32 parameters/optimizer; CUDA BF16 autocast','optimizer':'AdamW fused',
        'selection':'earliest completed epoch with minimum select mean six-horizon median MAE',
        'loss':'(mean six-horizon absolute error + .25*mean q10/q90 pinball)/mean fit target scale'}

def pinball(pred, target, q):
    error=target-pred
    return torch.maximum(q*error,(q-1)*error)

def auxiliary_quantiles(model,output,mode):
    if mode=='joint': return output['quantiles']
    if mode!='detached': raise ValueError('unknown auxiliary representation mode')
    hidden=output['price_hidden'].detach(); median=output['median'].detach()
    widths=F.softplus(model.width_head(hidden))*model.target_scales[:,None]
    return torch.stack((median-widths[...,0],median,median+widths[...,1]),dim=-1)

def loss_parts(output, target, global_scale, aux_quantiles=None):
    point=(output['median'].float()-target.float()).abs().mean()
    qs=(output['quantiles'] if aux_quantiles is None else aux_quantiles).float(); target=target.float()
    tails=(pinball(qs[...,0],target,.1).mean()+pinball(qs[...,2],target,.9).mean())/2
    return (point+.25*tails)/global_scale,point,tails

def lr_at(examples,n_fit):
    return RECIPE['lr']*(.01+.99*.5*(1.+math.cos(math.pi*examples/(RECIPE['epochs']*n_fit))))

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)

def atomic_torch(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def git_head():
    return subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()

def identity(commit,pin,auxiliary_representation):
    return {'code_commit':commit,'manifest_sha256':pin,'recipe':RECIPE,
            'source_sha256':{p:cache.sha(ROOT/p) for p in SOURCES},
            'auxiliary_representation':auxiliary_representation,'cohort':'SPX-PX6-CAL-GRID5-DEC-v1','folds':['fit','select'],'score_arrays_opened':False}

def tensors(path,fold,scale,device):
    def read(field): return np.load(path/f'{fold}-{field}.npy',mmap_mode='r',allow_pickle=False)
    h=np.asarray(read('history'),dtype=np.float32)/scale
    t=np.asarray(read('past_minutes'),dtype=np.float32)
    y=np.asarray(read('returns'),dtype=np.float32)
    return tuple(torch.as_tensor(x,device=device) for x in (h,t,y))

class BudgetExpired(Exception): pass

@torch.no_grad()
def evaluate(model,data,batch,device,global_scale,deadline):
    model.eval(); x,t,y=data;n=len(x); point=tail=0.
    for i in range(0,n,batch):
        if time.monotonic()>=deadline: raise BudgetExpired('time budget reached during evaluation')
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x[i:i+batch],t[i:i+batch]); _,p,q=loss_parts(out,y[i:i+batch],global_scale)
        m=len(x[i:i+batch]);point+=float(p)*m;tail+=float(q)*m
    return {'median_mae_bp':point/n,'outer_pinball_bp':tail/n,'objective':(point+.25*tail)/(n*global_scale)}

def restore(state,model,optimizer,generator,ident,runtime,n):
    if state['identity']!=ident or state['runtime']!=runtime: raise ValueError('resume identity/runtime mismatch')
    if state['epoch']<1 or state['epoch']>=RECIPE['epochs'] or state['cursor']!=0: raise ValueError('invalid resume boundary')
    if state['examples']!=state['epoch']*n or state['updates']!=state['epoch']*math.ceil(n/RECIPE['batch']): raise ValueError('resume exposure mismatch')
    order=state['next_order']
    if order.shape!=(n,) or not torch.equal(torch.sort(order).values,torch.arange(n)): raise ValueError('invalid next permutation')
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);generator.set_state(state['generator_state']);torch.set_rng_state(state['torch_rng_state']);torch.cuda.set_rng_state_all(state['cuda_rng_states'])
    return order

def smoke(model,optimizer,fit,global_scale,mode,out,deadline):
    """Three fit-only updates + checkpoint reload, then restore initial trajectory."""
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    opt_before=copy.deepcopy(optimizer.state_dict());cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
    model.train();losses=[]
    for _ in range(3):
        if time.monotonic()>=deadline: raise BudgetExpired('time budget reached during smoke')
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(fit[0][:32],fit[1][:32]);loss,_,_=loss_parts(output,fit[2][:32],global_scale,auxiliary_quantiles(model,output,mode))
        if not torch.isfinite(loss):raise ValueError('nonfinite smoke loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):expected=model(fit[0][:32],fit[1][:32])['median'].float().clone()
    path=out/'smoke-checkpoint.pt';atomic_torch(path,{'model':model.state_dict(),'optimizer':optimizer.state_dict()})
    state=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):actual=model(fit[0][:32],fit[1][:32])['median'].float()
    delta=float((expected-actual).abs().max());
    if delta!=0:raise ValueError('smoke checkpoint replay mismatch')
    model.load_state_dict(before);optimizer.load_state_dict(opt_before);torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng)
    atomic_json(out/'smoke.json',{'status':'passed','fit_windows':32,'updates':3,'losses':losses,'reload_max_abs_delta_bp':delta,'checkpoint_sha256':cache.sha(path),'trajectory_restored':True,'select_used_for_smoke':False})


def foundation(a):
    started=time.monotonic();deadline=started+a.budget_seconds
    if not 60<=a.budget_seconds<=3600: raise ValueError('budget must be 60–3600 seconds')
    if a.manifest_sha256!=PIN: raise ValueError('unexpected frozen cache pin')
    if not re.fullmatch(r'[0-9a-f]{40}',a.code_commit) or git_head()!=a.code_commit: raise ValueError('code commit must match HEAD')
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported(): raise RuntimeError('exactly one native BF16 CUDA GPU required')
    ident=identity(a.code_commit,a.manifest_sha256,a.auxiliary_representation)
    if not a.resume:
        a.out.mkdir(parents=True,exist_ok=False);atomic_json(a.out/'identity.json',ident)
    else:
        if not (a.out/'identity.json').exists() or json.loads((a.out/'identity.json').read_text())!=ident: raise ValueError('resume identity mismatch')
        if not (a.out/'epoch-last.pt').exists(): raise ValueError('no completed epoch to resume')
    os.environ['WANDB_MODE']='offline';os.environ['WANDB_DIR']=str(a.out.resolve());os.environ['WANDB_DISABLE_CODE']='true'
    status={'status':'starting','score_arrays_opened':False,'wandb_mode':'offline','identity_sha256':cache.sha(a.out/'identity.json')}
    atomic_json(a.out/'status.json',status);run=None
    try:
        import wandb
        manifest=cache.validate(a.cache,a.manifest_sha256,cache.contract())
        if len(np.load(a.cache/'fit-returns.npy',mmap_mode='r'))!=144244 or len(np.load(a.cache/'select-returns.npy',mmap_mode='r'))!=36032: raise ValueError('unexpected fold sizes')
        input_scale=float(manifest['scales']['input']);target_scale=np.asarray(manifest['scales']['targets'],dtype=np.float32);global_scale=float(target_scale.mean())
        if not np.isfinite(input_scale) or input_scale<=0 or not np.isfinite(target_scale).all() or (target_scale<=0).any(): raise ValueError('invalid training scales')
        device=torch.device('cuda');runtime={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'numpy':np.__version__,'python':sys.version.split()[0]}
        torch.manual_seed(RECIPE['seed']);torch.cuda.manual_seed_all(RECIPE['seed']);np.random.seed(RECIPE['seed']);random.seed(RECIPE['seed'])
        model=DistributionPriceTransformer(target_scale).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=RECIPE['lr'],weight_decay=RECIPE['weight_decay'],fused=True)
        fit=tensors(a.cache,'fit',input_scale,device);select=tensors(a.cache,'select',input_scale,device);n=len(fit[0]);gen=torch.Generator().manual_seed(RECIPE['seed'])
        epoch=updates=examples=0;curves=[];best_model=None;best_epoch=None;best_value=math.inf
        if not a.resume:smoke(model,optimizer,fit,global_scale,a.auxiliary_representation,a.out,deadline)
        elif not (a.out/'smoke.json').exists() or json.loads((a.out/'smoke.json').read_text()).get('status')!='passed':raise ValueError('missing verified smoke')
        pre_wandb_cpu_rng=torch.get_rng_state();pre_wandb_cuda_rng=torch.cuda.get_rng_state_all()
        run=wandb.init(project='gs-fuse-research-reset',id='event-distribution-foundation-'+a.auxiliary_representation+'-v1',mode='offline',dir=str(a.out.resolve()),config={'identity':ident,'runtime':runtime,'global_scale_bp':global_scale},reinit=True)
        if a.resume:
            state=torch.load(a.out/'epoch-last.pt',map_location='cpu',weights_only=False);order=restore(state,model,optimizer,gen,ident,runtime,n)
            epoch=state['epoch'];updates=state['updates'];examples=state['examples'];curves=state['curves'];best_model=state['best_model'];best_epoch=state['best_epoch'];best_value=state['best_value']
        else:
            torch.set_rng_state(pre_wandb_cpu_rng);torch.cuda.set_rng_state_all(pre_wandb_cuda_rng)
            order=torch.randperm(n,generator=gen)
        status.update(status='running',runtime=runtime,resumed_from_epoch=epoch,wandb_run_id=run.id);atomic_json(a.out/'status.json',status)
        while epoch<RECIPE['epochs']:
            model.train();norms=[];clipped=0
            for cursor in range(0,n,RECIPE['batch']):
                if time.monotonic()>=deadline:
                    status.update(status='incomplete_budget',completed_epoch=epoch,discarded_partial_epoch=cursor>0,checkpoint_exists=(a.out/'epoch-last.pt').exists());atomic_json(a.out/'status.json',status);return
                ids=order[cursor:cursor+RECIPE['batch']].to(device);lr=lr_at(examples+len(ids),n)
                for group in optimizer.param_groups:group['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out=model(fit[0][ids],fit[1][ids]);loss,_,_=loss_parts(out,fit[2][ids],global_scale,auxiliary_quantiles(model,out,a.auxiliary_representation))
                if not torch.isfinite(loss):raise ValueError('nonfinite objective')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),RECIPE['gradient_clip'],error_if_nonfinite=True)
                norms.append(float(norm));clipped+=float(norm)>RECIPE['gradient_clip'];optimizer.step();examples+=len(ids);updates+=1
            epoch+=1
            train_metrics=evaluate(model,fit,RECIPE['batch'],device,global_scale,deadline);select_metrics=evaluate(model,select,RECIPE['batch'],device,global_scale,deadline)
            row={'epoch':epoch,'updates':updates,'examples':examples,'train':train_metrics,'select':select_metrics,'lr':lr,
                 'mean_gradient_norm_before_clip':float(np.mean(norms)),'max_gradient_norm_before_clip':float(np.max(norms)),'clipped_fraction':clipped/len(norms)}
            curves.append(row)
            if select_metrics['median_mae_bp']<best_value:
                best_value=select_metrics['median_mae_bp'];best_epoch=epoch;best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            next_order=torch.randperm(n,generator=gen)
            state={'identity':ident,'runtime':runtime,'epoch':epoch,'cursor':0,'examples':examples,'updates':updates,
                'model':model.state_dict(),'optimizer':optimizer.state_dict(),'next_order':next_order,'generator_state':gen.get_state(),
                'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all(),
                'best_model':best_model,'best_epoch':best_epoch,'best_value':best_value,'curves':curves,'global_scale_bp':global_scale}
            atomic_torch(a.out/'epoch-last.pt',state);atomic_json(a.out/'learning-curves.json',curves)
            run.log({'epoch':epoch,'examples':examples,'updates':updates,'train/median_mae_bp':train_metrics['median_mae_bp'],'train/outer_pinball_bp':train_metrics['outer_pinball_bp'],'select/median_mae_bp':select_metrics['median_mae_bp'],'select/outer_pinball_bp':select_metrics['outer_pinball_bp'],'clipped_fraction':row['clipped_fraction'],'lr':lr},step=epoch)
            status.update(completed_epoch=epoch,best_epoch=best_epoch,checkpoint_sha256=cache.sha(a.out/'epoch-last.pt'));atomic_json(a.out/'status.json',status)
            order=next_order
        artifact=wandb.Artifact('event-distribution-foundation','model');artifact.add_file(str(a.out/'epoch-last.pt'));run.log_artifact(artifact);run.finish();run=None
        status.update(status='complete',completed_epoch=epoch,best_epoch=best_epoch,best_select_mae_bp=best_value,checkpoint_sha256=cache.sha(a.out/'epoch-last.pt'),elapsed_seconds=time.monotonic()-started,wandb_artifact='logged_offline');atomic_json(a.out/'status.json',status)
    except BudgetExpired:
        completed=max(0,epoch-1) if 'epoch' in locals() else 0
        status.update(status='incomplete_budget',completed_epoch=completed,discarded_partial_epoch=True,checkpoint_exists=(a.out/'epoch-last.pt').exists(),elapsed_seconds=time.monotonic()-started);atomic_json(a.out/'status.json',status)
    except BaseException as e:
        status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e),elapsed_seconds=time.monotonic()-started);atomic_json(a.out/'status.json',status)
        if run is not None:run.finish(exit_code=1)
        raise
    finally:
        if run is not None:run.finish()

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True);q=sub.add_parser('foundation')
    q.add_argument('--auxiliary-representation',choices=('joint','detached'),default='joint');q.add_argument('--cache',type=Path,required=True);q.add_argument('--manifest-sha256',required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--code-commit',required=True);q.add_argument('--budget-seconds',type=int,required=True);q.add_argument('--resume',action='store_true')
    a=p.parse_args();foundation(a)
    status=json.loads((a.out/'status.json').read_text())
    if status['status']=='incomplete_budget': return 75
    return 0
if __name__=='__main__':sys.exit(main())
