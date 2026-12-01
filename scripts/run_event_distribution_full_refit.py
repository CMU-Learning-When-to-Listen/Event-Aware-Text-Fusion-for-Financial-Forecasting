#!/usr/bin/env python3
"""Fixed-budget all-original-training price + event refit; no development labels."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from data.dense_price_endpoints import TRAIN_END,PRICE_SHA256
from scripts.run_calendar_optimization import fit_scales
from types import SimpleNamespace
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts.prepare_calendar_optimization_inputs import sha
from scripts.run_event_distribution_training import (RECIPE as PRICE_RECIPE,auxiliary_quantiles,loss_parts,lr_at,smoke,atomic_json,atomic_torch,git_head,evaluate as evaluate_price)
from scripts.run_event_distribution_adaptation import (RECIPE as EVENT_RECIPE,load_events,forward_event,replay,weighted_parts,lr_factor,tensor_state_digest)

SCHEMA='event-distribution-full-refit-inputs-v1'
ARMS=('joint-Metadata','joint-Text','detached-Metadata','detached-Text')
FOUNDATION_PASSES={'joint':9,'detached':19}
EVENT_PASSES={'joint-Metadata':20,'joint-Text':20,'detached-Metadata':30,'detached-Text':40}
FULL_PRICE_RECIPE={**PRICE_RECIPE,'selection':'none; fixed prior 9/19 full-pass budgets'}
FULL_EVENT_RECIPE={**EVENT_RECIPE,'selection':'none; fixed prior 20/20/30/40 full-pass budgets'}
FIELDS=('history','past_minutes','returns','anchors','times')
SOURCE_FILES=('scripts/run_event_distribution_full_refit.py','scripts/run_event_distribution_training.py','scripts/run_event_distribution_adaptation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/prepare_calendar_optimization_inputs.py','scripts/prepare_event_distribution_inputs.py','scripts/prepare_event_distribution_full_refit.py','scripts/run_calendar_optimization.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')

def read(path):return json.loads(Path(path).read_text())
def write_new(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def hashes():return {p:sha(ROOT/p) for p in SOURCE_FILES}
def relative_inside(path,root):
    target=Path(path).resolve();base=Path(root).resolve()
    if not target.is_relative_to(base):raise ValueError('frozen file outside campaign root')
    return os.path.relpath(target,base)
def verify_commit(commit):
    if not re.fullmatch(r'[0-9a-f]{40}',commit) or git_head()!=commit:raise ValueError('code commit must match HEAD')
def verify_device():
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('one native-BF16 GPU required')
def check_budget(seconds):
    if not 60<=seconds<=3000:raise ValueError('budget must be 60–3000 seconds')
def info():return {'python':sys.version.split()[0],'numpy':np.__version__,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}

def validate_cache(path,pin):
    if sha(path/'manifest.json')!=pin:raise ValueError('full cache manifest hash mismatch')
    m=read(path/'manifest.json')
    if (m.get('schema')!=SCHEMA or m.get('cohort_id')!='SPX-PX6-CAL-GRID5-DEC-v1' or m.get('retained_windows')!=205201
        or m.get('fixed_budget')!={'foundation_passes':FOUNDATION_PASSES,'event_passes':EVENT_PASSES,'selection':'none; fixed before full refit'}
        or m['source_sha256']['prices']!=PRICE_SHA256 or m['source_sha256']['native_manifest']!='5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
        or m['source_sha256']['event_pack']!='b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b'
        or m['source_sha256']['event_audit']!='242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8'
        or m['source_sha256']['event_price_train']!='310c742bf6cc2857d8f45fadb5273644362f5854afe8dd6de875c7bc225ad5dd'):
        raise ValueError('full cache schema/contract mismatch')
    for source,digest in m['code_sha256'].items():
        if sha(ROOT/source)!=digest:raise ValueError('full cache preparer source changed: '+source)
    fold=m['native_three_fold_audit']
    if (fold['fold_counts']!={'fit':144244,'select':36032,'score':24855} or fold['safe_union_windows']!=205131
        or fold['full_only_windows']!=70 or fold['union_is_disjoint_subset'] is not True or fold['full_only_all_cross_internal_boundaries'] is not True
        or sha(path/fold['full_only_anchor_times_file'])!=fold['full_only_anchor_times_file_sha256']):raise ValueError('full population audit mismatch')
    if m['calendar_audit']['native_train_upper_bar_end_inclusive']!=str(TRAIN_END):raise ValueError('training upper boundary changed')
    arrays={}
    for name in FIELDS:
        meta=m['arrays'][name];expected_name='full-'+name+'.npy'
        if meta['file']!=expected_name:raise ValueError('unexpected full array filename')
        file=path/expected_name
        if sha(file)!=meta['sha256']:raise ValueError('full array hash mismatch: '+name)
        x=np.load(file,mmap_mode='r',allow_pickle=False)
        if list(x.shape)!=meta['shape'] or str(x.dtype)!=meta['dtype']:raise ValueError('full array schema mismatch: '+name)
        arrays[name]=x
    n=205201
    if (arrays['history'].shape!=(n,4,35) or arrays['past_minutes'].shape!=(n,35)
        or arrays['returns'].shape!=(n,6) or arrays['anchors'].shape!=(n,) or arrays['times'].shape!=(n,)
        or arrays['anchors'].dtype.kind not in 'iu' or arrays['times'].dtype.kind!='M'
        or np.any(np.diff(arrays['anchors'])<=0) or np.any(np.diff(arrays['times'])<=np.timedelta64(0,'ns'))
        or arrays['times'][0]<np.datetime64('2008-01-01') or not np.all(arrays['past_minutes'][:,-1]==0)
        or np.any(np.diff(arrays['past_minutes'],axis=1)<=0)
        or arrays['times'][-1]+np.timedelta64(35,'m')>np.datetime64(TRAIN_END)
        or not all(np.isfinite(arrays[k]).all() for k in ('history','past_minutes','returns'))):raise ValueError('full price population/chronology mismatch')
    scales=m['scales'];target=np.asarray(scales['targets'],dtype=np.float64)
    if target.shape!=(6,) or not np.isfinite(target).all() or (target<=0).any() or not np.isfinite(scales['input']) or scales['input']<=0:raise ValueError('invalid full-training scales')
    calculated_input,calculated_target=fit_scales(SimpleNamespace(history=arrays['history'],returns=arrays['returns']))
    if not np.isclose(calculated_input,scales['input'],rtol=1e-12,atol=1e-12) or not np.allclose(calculated_target,target,rtol=1e-12,atol=1e-12):raise ValueError('full-training scales not reproducible')
    event=m['event'];event_path=path/event['file']
    if event['file']!='events.npz' or sha(event_path)!=event['sha256']:raise ValueError('event file mismatch')
    d=load_events(event_path)
    if len(d['event_ids'])!=171:raise ValueError('event count mismatch')
    for key,pin in (('fit_indices','25a5296dbe20a436e219fc3ffa1f4eae0a1ed06bc2cf1ee9c0831135fdfa9b39'),('dev_indices','3b255e197f1c2fd32d684358debc67f8237ccbadbed0689ec47528099cb24254')):
        digest=hashlib.sha256('\n'.join(d['event_ids'][d[key]].astype(str)).encode()).hexdigest()
        if digest!=pin:raise ValueError('event identity mismatch')
    scaler=event['scaler']
    if not scaler['weighted_all_training'] or len(scaler['mean'])!=15 or len(scaler['scale'])!=15 or not np.isfinite(scaler['mean']).all() or not np.isfinite(scaler['scale']).all() or np.any(np.asarray(scaler['scale'])<=0):raise ValueError('event scaler mismatch')
    return m,arrays,d

def private_full_arrays(a,device,scale):
    x=torch.as_tensor(np.asarray(a['history'],dtype=np.float32)/scale,device=device)
    t=torch.as_tensor(np.asarray(a['past_minutes'],dtype=np.float32),device=device)
    y=torch.as_tensor(np.asarray(a['returns'],dtype=np.float32),device=device)
    return x,t,y

def log_offline(out,run_id,ident):
    os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(out.resolve()),WANDB_DISABLE_CODE='true')
    import wandb
    return wandb,wandb.init(project='gs-fuse-research-reset',id=run_id,mode='offline',dir=str(out.resolve()),config=ident,reinit=True)

def preserve_eval_rng(model,callback):
    """Restore training mode and RNG so diagnostic inference cannot perturb training."""
    was_training=model.training;cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:return callback()
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)
        model.train(was_training)

@torch.no_grad()
def evaluate_event_train(model,d,device,input_scale,global_scale,metadata_only,deadline):
    """Weighted training-only 20/30 median MAE and outer pinball in physical bp."""
    model.eval();n=len(d['history']);point=tail=total=0.
    for start in range(0,n,EVENT_RECIPE['event_batch']):
        if time.monotonic()>=deadline:raise TimeoutError('event training evaluation exceeded budget')
        ix=np.arange(start,min(start+EVENT_RECIPE['event_batch'],n))
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            out=forward_event(model,d,ix,device,input_scale,metadata_only)
            y=torch.as_tensor(d['targets_bp'][ix],device=device);w=torch.as_tensor(d['weights'][ix],device=device)
            _,p,q=weighted_parts(out,y,w,[3,5],global_scale)
        batch_weight=float(w.sum());point+=float(p)*batch_weight;tail+=float(q)*batch_weight;total+=batch_weight
    if total<=0:raise ValueError('empty event evaluation weights')
    return {'median_mae_bp':point/total,'outer_pinball_bp':tail/total,'objective':(point+.25*tail)/(total*global_scale)}

def foundation(a):
    start=time.monotonic();deadline=start+a.budget_seconds;check_budget(a.budget_seconds);verify_commit(a.code_commit);verify_device()
    m,data,_=validate_cache(a.cache,a.manifest_sha256);passes=FOUNDATION_PASSES[a.mode];n=len(data['history'])
    a.out.mkdir(parents=True,exist_ok=False);ident={'schema':'event-distribution-full-foundation-v1','code_commit':a.code_commit,'cache_manifest_sha256':a.manifest_sha256,'mode':a.mode,'full_passes':passes,'schedule_horizon_passes':60,'recipe':FULL_PRICE_RECIPE,'source_sha256':hashes(),'validation_or_test_opened':False}
    atomic_json(a.out/'identity.json',ident);status={'status':'starting','mode':a.mode,'runtime':info(),'validation_or_test_opened':False};atomic_json(a.out/'status.json',status);run=None
    try:
        torch.manual_seed(0);torch.cuda.manual_seed_all(0);dev=torch.device('cuda');target=np.asarray(m['scales']['targets'],np.float32);scale=float(target.mean());input_scale=float(m['scales']['input'])
        model=DistributionPriceTransformer(target).to(dev);initial_sha=tensor_state_digest(model.state_dict());opt=torch.optim.AdamW(model.parameters(),lr=PRICE_RECIPE['lr'],weight_decay=.01,fused=True)
        fit=private_full_arrays(data,dev,input_scale);generator=torch.Generator().manual_seed(0);smoke(model,opt,fit,scale,a.mode,a.out,deadline)
        pre_cpu=torch.get_rng_state();pre_cuda=torch.cuda.get_rng_state_all();wandb,run=log_offline(a.out,'event-distribution-full-foundation-'+a.mode+'-v1',ident);torch.set_rng_state(pre_cpu);torch.cuda.set_rng_state_all(pre_cuda)
        updates=examples=0;curves=[]
        for epoch in range(1,passes+1):
            model.train();order=torch.randperm(n,generator=generator);norms=[];losses=[]
            for start_ix in range(0,n,PRICE_RECIPE['batch']):
                if time.monotonic()>=deadline:raise TimeoutError('foundation budget expired')
                ids=order[start_ix:start_ix+PRICE_RECIPE['batch']].to(dev);lr=lr_at(examples+len(ids),n);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=model(fit[0][ids],fit[1][ids]);loss,point,tail=loss_parts(out,fit[2][ids],scale,auxiliary_quantiles(model,out,a.mode))
                if not torch.isfinite(loss):raise ValueError('nonfinite foundation loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();updates+=1;examples+=len(ids);norms.append(float(norm));losses.append(float(loss.detach()))
            train_eval=preserve_eval_rng(model,lambda:evaluate_price(model,fit,PRICE_RECIPE['batch'],dev,scale,deadline))
            row={'epoch':epoch,'updates':updates,'examples_seen':examples,'mean_batch_objective':float(np.mean(losses)),'mean_gradient_norm':float(np.mean(norms)),'clipped_fraction':float(np.mean(np.asarray(norms)>1)),'lr':lr,'train_eval':train_eval};curves.append(row)
            run.log({**{k:v for k,v in row.items() if k!='train_eval'},**{'train/'+k:v for k,v in train_eval.items()}},step=epoch);status.update(status='running',completed_passes=epoch,updates=updates);atomic_json(a.out/'status.json',status)
        if updates!=passes*math.ceil(n/2048) or examples!=passes*n:raise ValueError('foundation exposure mismatch')
        if time.monotonic()>=deadline:raise TimeoutError('foundation deadline before checkpoint')
        state={'identity':ident,'model':model.state_dict(),'optimizer':opt.state_dict(),'completed_passes':passes,'updates':updates,'examples_seen':examples,'initial_tensor_sha256':initial_sha,'final_tensor_sha256':tensor_state_digest(model.state_dict()),'input_scale':input_scale,'target_scales':target.tolist(),'global_scale_bp':scale,'curves':curves,'generator_state':generator.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all()}
        atomic_torch(a.out/'foundation.pt',state);reload=torch.load(a.out/'foundation.pt',map_location='cpu',weights_only=False)
        if tensor_state_digest(reload['model'])!=state['final_tensor_sha256']:raise ValueError('foundation checkpoint replay mismatch')
        artifact=wandb.Artifact('event-distribution-full-foundation-'+a.mode,'model');artifact.add_file(str(a.out/'foundation.pt'));run.log_artifact(artifact);run.finish();run=None
        if time.monotonic()>=deadline:raise TimeoutError('foundation deadline during finalization')
        status.update(status='complete',completed_passes=passes,updates=updates,examples_seen=examples,initial_tensor_sha256=initial_sha,final_tensor_sha256=state['final_tensor_sha256'],checkpoint_sha256=sha(a.out/'foundation.pt'),elapsed_seconds=time.monotonic()-start,wandb_mode='offline');atomic_json(a.out/'status.json',status)
    except BaseException as e:
        status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e),elapsed_seconds=time.monotonic()-start);atomic_json(a.out/'status.json',status)
        if run is not None:run.finish(exit_code=1);run=None
        raise
    finally:
        if run is not None:run.finish()

def check_foundation(cp,status_path,pin,mode,manifest_pin):
    st=read(status_path)
    if sha(cp)!=pin or st['status']!='complete' or st['checkpoint_sha256']!=pin or st['completed_passes']!=FOUNDATION_PASSES[mode] or st['mode']!=mode:raise ValueError('foundation completion mismatch')
    state=torch.load(cp,map_location='cpu',weights_only=False);ident=state['identity'];n=205201;epochs=FOUNDATION_PASSES[mode]
    if (ident['schema']!='event-distribution-full-foundation-v1' or ident['cache_manifest_sha256']!=manifest_pin or ident['mode']!=mode or ident['recipe']!=FULL_PRICE_RECIPE
        or ident['validation_or_test_opened'] is not False or ident['full_passes']!=epochs or ident['schedule_horizon_passes']!=60
        or state['completed_passes']!=epochs or state['examples_seen']!=n*epochs or state['updates']!=epochs*math.ceil(n/2048)
        or st['examples_seen']!=state['examples_seen'] or st['updates']!=state['updates']
        or tensor_state_digest(state['model'])!=st['final_tensor_sha256'] or state['initial_tensor_sha256']!=st['initial_tensor_sha256']):raise ValueError('foundation identity/exposure mismatch')
    for k,v in ident['source_sha256'].items():
        if sha(ROOT/k)!=v:raise ValueError('foundation source changed: '+k)
    return state,st

def event(a):
    start=time.monotonic();deadline=start+a.budget_seconds;check_budget(a.budget_seconds);verify_commit(a.code_commit);verify_device()
    m,data,d=validate_cache(a.cache,a.manifest_sha256);foundation_state,fstatus=check_foundation(a.foundation,a.foundation_status,a.foundation_sha256,a.mode,a.manifest_sha256)
    if foundation_state['target_scales']!=np.asarray(m['scales']['targets'],np.float32).tolist() or foundation_state['input_scale']!=float(m['scales']['input']):raise ValueError('foundation/manifest scale mismatch')
    key=a.mode+'-'+a.arm;passes=EVENT_PASSES[key];n=len(data['history']);a.out.mkdir(parents=True,exist_ok=False)
    ident={'schema':'event-distribution-full-event-v1','code_commit':a.code_commit,'cache_manifest_sha256':a.manifest_sha256,'foundation_sha256':a.foundation_sha256,'foundation_status_sha256':sha(a.foundation_status),'arm':key,'full_passes':passes,'schedule_horizon_passes':200,'recipe':FULL_EVENT_RECIPE,'source_sha256':hashes(),'validation_or_test_opened':False}
    atomic_json(a.out/'identity.json',ident);status={'status':'starting','arm':key,'runtime':info(),'validation_or_test_opened':False};atomic_json(a.out/'status.json',status);run=None
    try:
        torch.manual_seed(0);torch.cuda.manual_seed_all(0);dev=torch.device('cuda');target=np.asarray(m['scales']['targets'],np.float32);input_scale=float(m['scales']['input']);scale=float(target.mean())
        base=DistributionPriceTransformer(target);base.load_state_dict(foundation_state['model']);model=JointEarlyFusion(target,foundation=base).to(dev);initial_sha=tensor_state_digest(model.state_dict());base_sha=tensor_state_digest(model.price.state_dict())
        if base_sha!=fstatus['final_tensor_sha256']:raise ValueError('event base mismatch')
        tail=list(model.event_tail.parameters());tailids={id(p) for p in tail};new=[p for p in model.parameters() if p.requires_grad and id(p) not in tailids];opt=torch.optim.AdamW([{'params':tail,'lr':EVENT_RECIPE['tail_lr']},{'params':new,'lr':EVENT_RECIPE['new_lr']}],weight_decay=.01,fused=True)
        full=private_full_arrays(data,dev,input_scale);generator=torch.Generator().manual_seed(0);before_cpu=torch.get_rng_state();before_cuda=torch.cuda.get_rng_state_all();wandb,run=log_offline(a.out,'event-distribution-full-event-'+key.lower()+'-v1',ident);torch.set_rng_state(before_cpu);torch.cuda.set_rng_state_all(before_cuda)
        model.eval();idx=np.arange(171);maxdelta=0.
        with torch.no_grad():
            for start_ix in range(0,171,32):
                ix=idx[start_ix:start_ix+32]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=forward_event(model,d,ix,dev,input_scale,a.arm=='Metadata');x=torch.as_tensor(d['history'][ix],device=dev,dtype=torch.float32)/input_scale;t=torch.as_tensor(d['minutes'][ix],device=dev,dtype=torch.float32);original=model.price_only(x,t)
                maxdelta=max(maxdelta,float((out['median']-original['median']).abs().max()))
        if maxdelta!=0:raise ValueError('event zero-start differs from full foundation')
        updates=examples=replay_seen=0;total=200*math.ceil(171/32)
        baseline_eval=preserve_eval_rng(model,lambda:evaluate_event_train(model,d,dev,input_scale,scale,a.arm=='Metadata',deadline))
        curves=[{'epoch':0,'updates':0,'examples_seen':0,'replay_seen':0,'train_eval':baseline_eval}]
        run.log({'epoch':0,**{'train/'+k:v for k,v in baseline_eval.items()}},step=0)
        for epoch in range(1,passes+1):
            model.train();order=torch.randperm(171,generator=generator).numpy();losses=[];replays=[];norms=[]
            for i in range(0,171,32):
                if time.monotonic()>=deadline:raise TimeoutError('event budget expired')
                ix=order[i:i+32];rids=torch.randint(n,(2048,),generator=generator).to(dev);updates+=1;factor=lr_factor(updates,total);opt.param_groups[0]['lr']=1e-4*factor;opt.param_groups[1]['lr']=1e-3*factor;opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=forward_event(model,d,ix,dev,input_scale,a.arm=='Metadata');y=torch.as_tensor(d['targets_bp'][ix],device=dev);w=torch.as_tensor(d['weights'][ix],device=dev);ev,_,_=weighted_parts(pred,y,w,[3,5],scale)
                    rp,_,_=weighted_parts(replay(model,full[0][rids],full[1][rids]),full[2][rids],torch.ones(len(rids),device=dev),list(range(6)),scale);loss=ev+rp
                if not torch.isfinite(loss):raise ValueError('nonfinite event loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step();examples+=len(ix);replay_seen+=len(rids);losses.append(float(ev.detach()));replays.append(float(rp.detach()));norms.append(float(norm))
            row={'epoch':epoch,'updates':updates,'examples_seen':examples,'replay_seen':replay_seen,'event_batch_objective_mean':float(np.mean(losses)),'replay_batch_objective_mean':float(np.mean(replays)),'clipped_fraction':float(np.mean(np.asarray(norms)>1)),'tail_lr':opt.param_groups[0]['lr'],'new_lr':opt.param_groups[1]['lr']}
            if epoch%5==0 or epoch==passes:
                row['train_eval']=preserve_eval_rng(model,lambda:evaluate_event_train(model,d,dev,input_scale,scale,a.arm=='Metadata',deadline))
            curves.append(row);logged={k:v for k,v in row.items() if k!='train_eval'}
            if 'train_eval' in row:logged.update({'train/'+k:v for k,v in row['train_eval'].items()})
            run.log(logged,step=epoch);status.update(status='running',completed_passes=epoch,updates=updates);atomic_json(a.out/'status.json',status)
        if (updates!=passes*6 or examples!=passes*171 or replay_seen!=passes*6*2048 or tensor_state_digest(model.price.state_dict())!=base_sha):raise ValueError('event exposure or immutable foundation mismatch')
        if time.monotonic()>=deadline:raise TimeoutError('event deadline before checkpoint')
        payload={'identity':ident,'model':model.state_dict(),'optimizer':opt.state_dict(),'metadata_scaler':m['event']['scaler'],'completed_passes':passes,'updates':updates,'examples_seen':examples,'replay_seen':replay_seen,'initial_tensor_sha256':initial_sha,'final_tensor_sha256':tensor_state_digest(model.state_dict()),'frozen_base_tensor_sha256':base_sha,'zero_start_max_delta_bp':maxdelta,'curves':curves,'generator_state':generator.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all()}
        atomic_torch(a.out/'refit.pt',payload);again=torch.load(a.out/'refit.pt',map_location='cpu',weights_only=False)
        if tensor_state_digest(again['model'])!=payload['final_tensor_sha256']:raise ValueError('event checkpoint replay mismatch')
        artifact=wandb.Artifact('event-distribution-full-event-'+key.lower(),'model');artifact.add_file(str(a.out/'refit.pt'));run.log_artifact(artifact);run.finish();run=None
        if time.monotonic()>=deadline:raise TimeoutError('event deadline during finalization')
        status.update(status='complete',completed_passes=passes,updates=updates,examples_seen=examples,replay_seen=replay_seen,initial_tensor_sha256=initial_sha,final_tensor_sha256=payload['final_tensor_sha256'],frozen_base_tensor_sha256=base_sha,checkpoint_sha256=sha(a.out/'refit.pt'),elapsed_seconds=time.monotonic()-start,wandb_mode='offline');atomic_json(a.out/'status.json',status)
    except BaseException as e:
        status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e),elapsed_seconds=time.monotonic()-start);atomic_json(a.out/'status.json',status)
        if run is not None:run.finish(exit_code=1);run=None
        raise
    finally:
        if run is not None:run.finish()

def freeze(a):
    verify_commit(a.code_commit);m,_,_=validate_cache(a.cache,a.manifest_sha256);paths=read(a.inputs);foundation_paths=read(a.foundations)
    if set(paths)!=set(ARMS) or set(foundation_paths)!={'joint','detached'}:raise ValueError('freeze requires all four arms and two foundations')
    bases={};foundations={}
    for mode in ('joint','detached'):
        cp=Path(foundation_paths[mode]['checkpoint']);status_path=Path(foundation_paths[mode]['status']);st=read(status_path)
        state,st=check_foundation(cp,status_path,st['checkpoint_sha256'],mode,a.manifest_sha256)
        if state['identity']['code_commit']!=a.code_commit or state['identity']['source_sha256']!=hashes():raise ValueError('foundation source/commit mismatch')
        bases[mode]=st;foundations[mode]={'checkpoint_path':relative_inside(cp,a.out.parent),'checkpoint_sha256':st['checkpoint_sha256'],'status_path':relative_inside(status_path,a.out.parent),'status_sha256':sha(status_path),'initial_tensor_sha256':st['initial_tensor_sha256'],'final_tensor_sha256':st['final_tensor_sha256'],'completed_passes':st['completed_passes'],'updates':st['updates'],'examples_seen':st['examples_seen']}
    if bases['joint']['initial_tensor_sha256']!=bases['detached']['initial_tensor_sha256']:raise ValueError('foundation initial parameters differ')
    result={};initials={}
    for key in ARMS:
        directory=Path(paths[key]);cp=directory/'refit.pt';st=read(directory/'status.json');mode=key.split('-')[0];passes=EVENT_PASSES[key]
        if st['status']!='complete' or st['arm']!=key or st['completed_passes']!=passes or st['updates']!=passes*6 or st['examples_seen']!=passes*171 or st['replay_seen']!=passes*6*2048 or sha(cp)!=st['checkpoint_sha256']:raise ValueError('event status/exposure mismatch '+key)
        payload=torch.load(cp,map_location='cpu',weights_only=False);ident=payload['identity']
        if (ident['schema']!='event-distribution-full-event-v1' or ident['arm']!=key or ident['cache_manifest_sha256']!=a.manifest_sha256 or ident['code_commit']!=a.code_commit or ident['source_sha256']!=hashes()
            or ident['foundation_sha256']!=bases[mode]['checkpoint_sha256'] or ident['validation_or_test_opened'] is not False or ident['recipe']!=FULL_EVENT_RECIPE or ident['schedule_horizon_passes']!=200 or ident['full_passes']!=passes or payload['metadata_scaler']!=m['event']['scaler'] or payload['completed_passes']!=passes
            or payload['initial_tensor_sha256']!=st['initial_tensor_sha256'] or payload['zero_start_max_delta_bp']!=0
            or payload['updates']!=passes*6 or payload['examples_seen']!=passes*171 or payload['replay_seen']!=passes*6*2048
            or tensor_state_digest(payload['model'])!=st['final_tensor_sha256'] or payload['final_tensor_sha256']!=st['final_tensor_sha256']
            or tensor_state_digest({k[6:]:v for k,v in payload['model'].items() if k.startswith('price.')})!=bases[mode]['final_tensor_sha256']
            or st['frozen_base_tensor_sha256']!=bases[mode]['final_tensor_sha256']):raise ValueError('event payload mismatch '+key)
        if mode in initials and initials[mode]!=st['initial_tensor_sha256']:raise ValueError('paired event initialization mismatch')
        initials[mode]=st['initial_tensor_sha256']
        result[key]={'checkpoint_path':relative_inside(cp,a.out.parent),'checkpoint_sha256':sha(cp),'status_path':relative_inside(directory/'status.json',a.out.parent),'status_sha256':sha(directory/'status.json'),'foundation_sha256':ident['foundation_sha256'],'initial_tensor_sha256':st['initial_tensor_sha256'],'final_tensor_sha256':st['final_tensor_sha256'],'frozen_base_tensor_sha256':st['frozen_base_tensor_sha256'],'completed_passes':passes,'selected_passes':passes,'pass_budget_origin':'fixed prior training-only selected passes; no new selection','optimizer_updates':st['updates'],'examples_seen':st['examples_seen'],'replay_seen':st['replay_seen']}
    write_new(a.out,{'schema':'event-distribution-refit-freeze-v1','campaign_id':'event-distribution-full-refit-v1','status':'complete','source_commit':a.code_commit,'source_sha256':hashes(),'cache_manifest_sha256':a.manifest_sha256,'dense_manifest_sha256':a.manifest_sha256,'event_pack_sha256':m['event']['sha256'],'event_audit_sha256':a.manifest_sha256,'cohort_id':m['cohort_id'],'scales':m['scales'],'dense_scales':m['scales'],'metadata_scaler':m['event']['scaler'],'foundation_passes':FOUNDATION_PASSES,'event_passes':EVENT_PASSES,'foundations':foundations,'arms':result,'validation_or_test_opened':False,'interpretation':'full original-training refit; any reused 149-event comparison remains exploratory development, not independent confirmation'})

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True)
    for stage in ('foundation','event','freeze'):
        q=sub.add_parser(stage);q.add_argument('--cache',type=Path,required=True);q.add_argument('--manifest-sha256',required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--code-commit',required=True)
        if stage!='freeze':q.add_argument('--mode',choices=('joint','detached'),required=True);q.add_argument('--budget-seconds',type=int,required=True)
        if stage=='event':q.add_argument('--foundation',type=Path,required=True);q.add_argument('--foundation-status',type=Path,required=True);q.add_argument('--foundation-sha256',required=True);q.add_argument('--arm',choices=('Metadata','Text'),required=True)
        if stage=='freeze':q.add_argument('--inputs',type=Path,required=True);q.add_argument('--foundations',type=Path,required=True)
    a=p.parse_args();globals()[a.stage](a)
if __name__=='__main__':main()
