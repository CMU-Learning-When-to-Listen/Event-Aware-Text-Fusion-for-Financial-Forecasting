#!/usr/bin/env python3
"""Select four completed original-training arms, refit, then freeze without validation inputs."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts import prepare_calendar_optimization_inputs as cache
from scripts.prepare_event_distribution_inputs import fit_metadata,PRICE_SHA,QWEN_SHA,TEXT_SHA,FIT_IDS,DEV_IDS
from scripts.run_event_distribution_training import PIN,atomic_json,atomic_torch,RECIPE as FOUNDATION_RECIPE
from scripts.run_event_distribution_adaptation import RECIPE as EVENT_RECIPE,load_events,forward_event,replay,weighted_parts,lr_factor,tensor_state_digest

ARMS=('joint-Metadata','joint-Text','detached-Metadata','detached-Text')
SOURCES=('scripts/run_event_distribution_refit.py','scripts/run_event_distribution_adaptation.py','scripts/run_event_distribution_training.py','scripts/prepare_event_distribution_inputs.py','scripts/prepare_calendar_optimization_inputs.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')

def read(path):return json.loads(Path(path).read_text())
def write_exclusive(path,data):
    with Path(path).open('x') as f:json.dump(data,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def digest_ids(ids):return hashlib.sha256('\n'.join(map(str,ids)).encode()).hexdigest()
def verify_source_hashes(hashes):
    for name,value in hashes.items():
        if cache.sha(ROOT/name)!=value:raise ValueError('source hash changed: '+name)
def validate_pack(pack,audit_path,pack_sha,audit_sha,manifest):
    if cache.sha(pack)!=pack_sha or cache.sha(audit_path)!=audit_sha:raise ValueError('event pack/audit hash mismatch')
    audit=read(audit_path);d=load_events(pack)
    if (audit['schema']!='event-distribution-inputs-v1' or audit['prepared_npz_sha256']!=pack_sha
        or audit['source_sha256']!={'price_train':PRICE_SHA,'qwen_train':QWEN_SHA,'train_jsonl':TEXT_SHA,'dense_manifest':PIN}
        or audit['preparer_source_sha256']!=cache.sha(ROOT/'scripts/prepare_event_distribution_inputs.py')
        or audit['chronology']['fit_ids_sha256']!=FIT_IDS or audit['chronology']['dev_ids_sha256']!=DEV_IDS
        or audit['chronology']['cross_shared_bar_endpoints']!=0
        or audit['dense_scales']!={'input':manifest['scales']['input'],'targets':manifest['scales']['targets']}):raise ValueError('event audit mismatch')
    verify_source_hashes(audit['dependency_sha256'])
    for k,pin in (('fit_indices',FIT_IDS),('dev_indices',DEV_IDS)):
        if digest_ids(d['event_ids'][d[k]])!=pin:raise ValueError('event split digest mismatch')
    return d,audit

def refit_metadata(d,audit):
    old=audit['metadata_scaler'];mean=np.asarray(old['mean'],np.float64);scale=np.asarray(old['scale'],np.float64)
    if not old['weighted_fit_only'] or mean.shape!=(15,) or scale.shape!=(15,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('old scaler invalid')
    # Reconstruct the raw features from the stored float32 standardized values.
    # The reconstruction retains float32 rounding; do not claim exact original bytes.
    raw=d['metadata'].astype(np.float64)*scale+mean
    normalized,newmean,newscale=fit_metadata(raw,np.arange(171),d['weights'])
    if not np.isfinite(normalized).all():raise ValueError('refit scaler nonfinite')
    return normalized,{'mean':newmean.tolist(),'scale':newscale.tolist(),'weighted_all_training':True,'source':'inverse of stored float32 fit-standardized metadata; float32 reconstruction rounding'}

def inspect_selection_arm(key,run_dir,foundation_path,foundation_status_path):
    mode,arm=key.split('-',1);status=read(run_dir/'status.json');ident=read(run_dir/'identity.json')
    cp=run_dir/'epoch-last.pt';initial=run_dir/'initial-state.pt';pred=run_dir/'private-dev-predictions.npz'
    if (status['status']!='complete' or status['completed_epoch']!=200 or ident['arm']!=arm or ident['foundation_mode']!=mode
        or ident['recipe']!=EVENT_RECIPE or ident['dense_manifest_sha256']!=PIN or ident['validation_or_test_opened'] is not False
        or cache.sha(cp)!=status['checkpoint_sha256'] or cache.sha(initial)!=status['initial_checkpoint_sha256'] or cache.sha(pred)!=status['private_prediction_sha256']
        or not np.isfinite(status['selected_replay_max_delta_bp']) or status['selected_replay_max_delta_bp']>1e-5):raise ValueError('completed event source mismatch: '+key)
    if cache.sha(foundation_path)!=ident['foundation_sha256'] or cache.sha(foundation_status_path)!=ident['foundation_status_sha256']:raise ValueError('foundation source mismatch')
    fstatus=read(foundation_status_path);foundation=torch.load(foundation_path,map_location='cpu',weights_only=False)
    if (fstatus['status']!='complete' or fstatus['completed_epoch']!=60 or fstatus['checkpoint_sha256']!=ident['foundation_sha256']
        or foundation['identity']['recipe']!=FOUNDATION_RECIPE or foundation['identity']['auxiliary_representation']!=mode
        or foundation['identity']['manifest_sha256']!=PIN or foundation['epoch']!=60 or foundation['best_epoch']!=fstatus['best_epoch']):raise ValueError('foundation status/identity mismatch')
    for name in ('model/event_distribution_fusion.py','model/prediction_token_transformer.py'):
        if foundation['identity']['source_sha256'][name]!=cache.sha(ROOT/name):raise ValueError('foundation model source changed')
    state=torch.load(cp,map_location='cpu',weights_only=False);init=torch.load(initial,map_location='cpu',weights_only=False)['model']
    if (state['identity']!=ident or state['epoch']!=200 or state['updates']!=800 or state['events_seen']!=22800 or state['replay_seen']!=800*2048
        or tensor_state_digest(init)!=status['initial_tensor_sha256']):raise ValueError('event state/exposure/initial mismatch')
    original_base={k[6:]:v for k,v in init.items() if k.startswith('price.')}
    if (tensor_state_digest(original_base)!=status['frozen_base_tensor_sha256']
        or tensor_state_digest(original_base)!=tensor_state_digest(foundation['best_model'])
        or tensor_state_digest({k[6:]:v for k,v in state['model'].items() if k.startswith('price.')})!=status['frozen_base_tensor_sha256']
        or tensor_state_digest({k[6:]:v for k,v in state['best_model'].items() if k.startswith('price.')})!=status['frozen_base_tensor_sha256']):raise ValueError('frozen foundation changed')
    curves=state['curves'];selected=[x for x in curves if 'dev_mae_bp' in x]
    if [x['epoch'] for x in selected]!=list(range(0,201,10)) or not all(np.isfinite(x['dev_mae_bp']) for x in selected):raise ValueError('selection curve incomplete')
    winner=min(selected,key=lambda x:(x['dev_mae_bp'],x['epoch']))
    if winner['epoch']!=state['best_epoch'] or winner['epoch']!=status['best_epoch'] or not np.isclose(winner['dev_mae_bp'],state['best_dev_mae_bp'],rtol=1e-12,atol=1e-12):raise ValueError('selected checkpoint mismatch')
    verify_source_hashes(ident['source_sha256'])
    return {'run_dir':str(run_dir.resolve()),'checkpoint_sha256':cache.sha(cp),'status_sha256':cache.sha(run_dir/'status.json'),
        'initial_checkpoint_sha256':cache.sha(initial),'initial_tensor_sha256':status['initial_tensor_sha256'],'frozen_base_tensor_sha256':status['frozen_base_tensor_sha256'],
        'foundation_path':str(foundation_path.resolve()),'foundation_status_path':str(foundation_status_path.resolve()),
        'foundation_sha256':ident['foundation_sha256'],'selected_passes':int(winner['epoch']),'selection_mae_bp':float(winner['dev_mae_bp']),
        'identity':ident}

def select(a):
    config=read(a.inputs)
    if set(config)!=set(ARMS):raise ValueError('exactly four arms required')
    arms={k:inspect_selection_arm(k,Path(config[k]['run_dir']),Path(config[k]['foundation']),Path(config[k]['foundation_status'])) for k in ARMS}
    ids=[v['identity'] for v in arms.values()];first=ids[0]
    for ident in ids[1:]:
        for k in ('code_commit','event_pack_sha256','event_audit_sha256','dense_manifest_sha256','source_sha256','recipe'):
            if ident[k]!=first[k]:raise ValueError('paired event input/source mismatch: '+k)
    for mode in ('joint','detached'):
        x,y=arms[mode+'-Metadata'],arms[mode+'-Text']
        if x['foundation_sha256']!=y['foundation_sha256'] or x['initial_tensor_sha256']!=y['initial_tensor_sha256']:raise ValueError('paired initialization mismatch')
    write_exclusive(a.out,{'schema':'event-distribution-selection-v1','arms':arms,'event_pack_sha256':first['event_pack_sha256'],
        'event_audit_sha256':first['event_audit_sha256'],'dense_manifest_sha256':PIN,'source_commit':first['code_commit'],
        'source_sha256':first['source_sha256'],'selection_rule':'earliest minimum among epochs 0,10,...,200',
        'refit_exposure':'selected full passes over 171 documents; batch32; six updates/pass; replay2048/update; zero remains zero',
        'validation_inputs_opened':False})

def build_model(initial,targets,device):
    base=DistributionPriceTransformer(targets);model=JointEarlyFusion(targets,foundation=base).to(device);model.load_state_dict(initial);return model

def exact_zero_replay(model,d,device,input_scale):
    model.eval();max_delta=0.
    with torch.no_grad():
        for start in range(0,171,32):
            ix=np.arange(start,min(start+32,171));ctx=torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda')
            with ctx:
                y=forward_event(model,d,ix,device,input_scale,False)['median'];x=torch.as_tensor(d['history'][ix],device=device,dtype=torch.float32)/input_scale;t=torch.as_tensor(d['minutes'][ix],device=device,dtype=torch.float32);base=model.price_only(x,t)['median']
            max_delta=max(max_delta,float((y-base).abs().max()))
    if max_delta!=0:raise ValueError('zero-pass baseline equality failed')
    return max_delta

def refit(a):
    start=time.monotonic();deadline=start+a.budget_seconds
    if not 60<=a.budget_seconds<=3000:raise ValueError('budget must be 60–3000 seconds')
    if cache.sha(a.selection)!=a.selection_sha256:raise ValueError('selection hash mismatch')
    selection=read(a.selection);key=a.foundation_mode+'-'+a.arm
    if selection['schema']!='event-distribution-selection-v1' or set(selection['arms'])!=set(ARMS):raise ValueError('selection manifest mismatch')
    if not re.fullmatch('[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit:raise ValueError('code commit mismatch')
    if cache.sha(a.pack)!=selection['event_pack_sha256'] or cache.sha(a.audit)!=selection['event_audit_sha256']:raise ValueError('pack pin mismatch')
    m=cache.validate(a.cache,PIN,cache.contract());d,audit=validate_pack(a.pack,a.audit,selection['event_pack_sha256'],selection['event_audit_sha256'],m)
    src=selection['arms'][key];run_dir=Path(src['run_dir']);actual=inspect_selection_arm(key,run_dir,Path(src['foundation_path']),Path(src['foundation_status_path']))
    if actual!=src:raise ValueError('source run changed after selection')
    normalized,scaler=refit_metadata(d,audit);d['metadata']=normalized;passes=src['selected_passes'];device=torch.device('cpu' if passes==0 else 'cuda')
    if passes and (torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()):raise RuntimeError('nonzero refit requires exactly one native-BF16 GPU')
    a.out.mkdir(parents=True,exist_ok=False);runtime={'python':sys.version.split()[0],'numpy':np.__version__,'torch':torch.__version__,'cuda':torch.version.cuda,'device':str(device),'gpu':torch.cuda.get_device_name(0) if passes else None};ident={'schema':'event-distribution-refit-v1','arm':key,'source_commit':a.code_commit,'selection_sha256':a.selection_sha256,'event_pack_sha256':selection['event_pack_sha256'],'event_audit_sha256':selection['event_audit_sha256'],'dense_manifest_sha256':PIN,'selected_passes':passes,'foundation_sha256':src['foundation_sha256'],'source_sha256':{p:cache.sha(ROOT/p) for p in SOURCES},'validation_inputs_opened':False}
    atomic_json(a.out/'identity.json',ident);status={'status':'starting','arm':key,'selected_passes':passes,'validation_inputs_opened':False,'runtime':runtime};atomic_json(a.out/'status.json',status)
    run=None
    try:
        os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(a.out.resolve()),WANDB_DISABLE_CODE='true');import wandb
        torch.manual_seed(0)
        if device.type=='cuda':torch.cuda.manual_seed_all(0)
        init=torch.load(run_dir/'initial-state.pt',map_location='cpu',weights_only=False)['model'];model=build_model(init,m['scales']['targets'],device)
        if tensor_state_digest(model.state_dict())!=src['initial_tensor_sha256']:raise ValueError('initial state mismatch')
        base_sha=tensor_state_digest(model.price.state_dict());input_scale=float(m['scales']['input']);global_scale=float(np.asarray(m['scales']['targets'],np.float32).mean())
        optimizer=None;updates=events_seen=replay_seen=0;curves=[];gen=torch.Generator().manual_seed(0)
        before_cpu=torch.get_rng_state();before_cuda=torch.cuda.get_rng_state_all() if passes else []
        run=wandb.init(project='gs-fuse-research-reset',id='event-distribution-refit-'+key.lower()+'-v1',mode='offline',dir=str(a.out.resolve()),config=ident,reinit=True)
        torch.set_rng_state(before_cpu)
        if passes:torch.cuda.set_rng_state_all(before_cuda)
        zero_delta=exact_zero_replay(model,d,device,input_scale)
        if passes:
            tail=list(model.event_tail.parameters());tailids={id(x) for x in tail};new=[x for x in model.parameters() if x.requires_grad and id(x) not in tailids]
            optimizer=torch.optim.AdamW([{'params':tail,'lr':EVENT_RECIPE['tail_lr']},{'params':new,'lr':EVENT_RECIPE['new_lr']}],weight_decay=EVENT_RECIPE['weight_decay'],fused=True)
            hx=torch.as_tensor(np.asarray(np.load(a.cache/'fit-history.npy',mmap_mode='r'),dtype=np.float32)/input_scale,device=device);tm=torch.as_tensor(np.asarray(np.load(a.cache/'fit-past_minutes.npy',mmap_mode='r'),dtype=np.float32),device=device);ty=torch.as_tensor(np.asarray(np.load(a.cache/'fit-returns.npy',mmap_mode='r'),dtype=np.float32),device=device)
            total=EVENT_RECIPE['epochs']*math.ceil(171/EVENT_RECIPE['event_batch'])
            for epoch in range(1,passes+1):
                model.train();order=torch.randperm(171,generator=gen).numpy();event_losses=[];replay_losses=[];norms=[]
                for start_ix in range(0,171,EVENT_RECIPE['event_batch']):
                    if time.monotonic()>=deadline:raise TimeoutError('refit budget expired; incomplete')
                    ix=order[start_ix:start_ix+EVENT_RECIPE['event_batch']];rids=torch.randint(len(hx),(EVENT_RECIPE['replay_batch'],),generator=gen).to(device);updates+=1;factor=lr_factor(updates,total)
                    optimizer.param_groups[0]['lr']=EVENT_RECIPE['tail_lr']*factor;optimizer.param_groups[1]['lr']=EVENT_RECIPE['new_lr']*factor;optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred=forward_event(model,d,ix,device,input_scale,a.arm=='Metadata');y=torch.as_tensor(d['targets_bp'][ix],device=device);w=torch.as_tensor(d['weights'][ix],device=device)
                        ev,_,_=weighted_parts(pred,y,w,[3,5],global_scale);rep=replay(model,hx[rids],tm[rids]);rp,_,_=weighted_parts(rep,ty[rids],torch.ones(len(rids),device=device),list(range(6)),global_scale);loss=ev+rp
                    if not torch.isfinite(loss):raise ValueError('nonfinite refit loss')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],EVENT_RECIPE['gradient_clip'],error_if_nonfinite=True);optimizer.step()
                    event_losses.append(float(ev.detach()));replay_losses.append(float(rp.detach()));norms.append(float(norm));events_seen+=len(ix);replay_seen+=len(rids)
                row={'epoch':epoch,'updates':updates,'examples_seen':events_seen,'replay_seen':replay_seen,'event_batch_objective_mean':float(np.mean(event_losses)), 'replay_batch_objective_mean':float(np.mean(replay_losses)),'clipped_fraction':float(np.mean(np.asarray(norms)>1)),'tail_lr':optimizer.param_groups[0]['lr'],'new_lr':optimizer.param_groups[1]['lr']};curves.append(row);run.log(row,step=epoch)
                status.update(status='running',completed_passes=epoch,updates=updates);atomic_json(a.out/'status.json',status)
        if time.monotonic()>=deadline:raise TimeoutError('refit budget expired; incomplete')
        if updates!=passes*6 or events_seen!=passes*171 or replay_seen!=passes*6*2048:raise ValueError('refit exposure mismatch')
        if tensor_state_digest(model.price.state_dict())!=base_sha:raise ValueError('frozen foundation changed')
        payload={'identity':ident,'model':model.state_dict(),'metadata_scaler':scaler,'optimizer':None if optimizer is None else optimizer.state_dict(),'selected_passes':passes,'updates':updates,'examples_seen':events_seen,'replay_seen':replay_seen,'initial_tensor_sha256':src['initial_tensor_sha256'],'final_tensor_sha256':tensor_state_digest(model.state_dict()),'frozen_base_tensor_sha256':base_sha,'zero_start_max_delta_bp':zero_delta,'runtime':runtime,'curves':curves,'generator_state':gen.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all() if passes else []}
        atomic_torch(a.out/'refit.pt',payload);again=torch.load(a.out/'refit.pt',map_location='cpu',weights_only=False)
        if tensor_state_digest(again['model'])!=payload['final_tensor_sha256'] or again['metadata_scaler']!=scaler:raise ValueError('refit save/reload mismatch')
        if passes==0 and payload['final_tensor_sha256']!=src['initial_tensor_sha256']:raise ValueError('zero refit differs from initial state')
        atomic_json(a.out/'metadata-scaler.json',scaler);atomic_json(a.out/'learning-curves.json',curves)
        artifact=wandb.Artifact('event-distribution-refit-'+key.lower(),'model');artifact.add_file(str(a.out/'refit.pt'));artifact.add_file(str(a.out/'metadata-scaler.json'));run.log_artifact(artifact);run.finish();run=None
        if time.monotonic()>=deadline:raise TimeoutError('refit budget expired during artifact finalization')
        status.update(status='complete',completed_passes=passes,updates=updates,examples_seen=events_seen,replay_seen=replay_seen,checkpoint_sha256=cache.sha(a.out/'refit.pt'),scaler_sha256=cache.sha(a.out/'metadata-scaler.json'),initial_tensor_sha256=src['initial_tensor_sha256'],final_tensor_sha256=payload['final_tensor_sha256'],zero_start_max_delta_bp=zero_delta,elapsed_seconds=time.monotonic()-start,device=str(device),wandb_mode='offline');atomic_json(a.out/'status.json',status)
    except BaseException as e:
        status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e));atomic_json(a.out/'status.json',status)
        if run is not None:run.finish(exit_code=1);run=None
        raise
    finally:
        if run is not None:run.finish()

def freeze(a):
    if cache.sha(a.selection)!=a.selection_sha256:raise ValueError('selection hash mismatch')
    selection=read(a.selection);dirs=read(a.outputs)
    if selection['schema']!='event-distribution-selection-v1' or set(dirs)!=set(ARMS):raise ValueError('expected four-arm selection/refit set')
    result={};shared_scaler=None;source_commit=None;source_hashes=None
    for key in ARMS:
        directory=Path(dirs[key]).resolve();status=read(directory/'status.json');cp=directory/'refit.pt';scaler_path=directory/'metadata-scaler.json';scaler=read(scaler_path)
        if (status['status']!='complete' or status['arm']!=key or status['selected_passes']!=selection['arms'][key]['selected_passes']
            or status['completed_passes']!=status['selected_passes'] or status['updates']!=status['selected_passes']*6
            or status['examples_seen']!=status['selected_passes']*171 or status['replay_seen']!=status['selected_passes']*6*2048
            or cache.sha(cp)!=status['checkpoint_sha256'] or cache.sha(scaler_path)!=status['scaler_sha256']):raise ValueError('incomplete or inconsistent refit '+key)
        payload=torch.load(cp,map_location='cpu',weights_only=False);ident=payload['identity']
        if (ident['arm']!=key or ident['selection_sha256']!=a.selection_sha256 or ident['event_pack_sha256']!=selection['event_pack_sha256']
            or ident['event_audit_sha256']!=selection['event_audit_sha256'] or ident['dense_manifest_sha256']!=PIN
            or ident['validation_inputs_opened'] is not False or ident['foundation_sha256']!=selection['arms'][key]['foundation_sha256']
            or payload['selected_passes']!=status['selected_passes'] or payload['updates']!=status['updates']
            or payload['examples_seen']!=status['examples_seen'] or payload['replay_seen']!=status['replay_seen']
            or payload['metadata_scaler']!=scaler or tensor_state_digest(payload['model'])!=status['final_tensor_sha256']
            or payload['initial_tensor_sha256']!=selection['arms'][key]['initial_tensor_sha256']
            or status['initial_tensor_sha256']!=payload['initial_tensor_sha256']
            or payload['frozen_base_tensor_sha256']!=selection['arms'][key]['frozen_base_tensor_sha256']
            or tensor_state_digest({k[6:]:v for k,v in payload['model'].items() if k.startswith('price.')})!=payload['frozen_base_tensor_sha256']
            or (status['selected_passes']==0 and status['final_tensor_sha256']!=status['initial_tensor_sha256'])):raise ValueError('refit payload mismatch '+key)
        if shared_scaler is None:shared_scaler=scaler;source_commit=ident['source_commit'];source_hashes=ident['source_sha256']
        elif scaler!=shared_scaler or ident['source_commit']!=source_commit or ident['source_sha256']!=source_hashes:raise ValueError('refit source/scaler mismatch')
        result[key]={'checkpoint_path':os.path.relpath(cp,a.out.parent.resolve()),'checkpoint_sha256':status['checkpoint_sha256'],
            'status_path':os.path.relpath(directory/'status.json',a.out.parent.resolve()),'status_sha256':cache.sha(directory/'status.json'),
            'selected_passes':status['selected_passes'],'foundation_sha256':ident['foundation_sha256'],'frozen_base_tensor_sha256':payload['frozen_base_tensor_sha256'],'initial_tensor_sha256':status['initial_tensor_sha256'],
            'final_tensor_sha256':status['final_tensor_sha256'],'optimizer_updates':status['updates'],'examples_seen':status['examples_seen'],'replay_seen':status['replay_seen']}
    write_exclusive(a.out,{'schema':'event-distribution-refit-freeze-v1','selection_sha256':a.selection_sha256,'event_pack_sha256':selection['event_pack_sha256'],
        'event_audit_sha256':selection['event_audit_sha256'],'dense_manifest_sha256':PIN,'source_commit':source_commit,'source_sha256':source_hashes,'status':'complete',
        'metadata_scaler':shared_scaler,'arms':result,'validation_inputs_opened':False,'interpretation':'frozen refits; reused validation is development, not independent confirmation'})

def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='stage',required=True)
    q=subs.add_parser('select');q.add_argument('--inputs',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q=subs.add_parser('refit')
    for name in ('selection','pack','audit','cache','out'):q.add_argument('--'+name,type=Path,required=True)
    for name in ('selection-sha256','code-commit'):q.add_argument('--'+name,required=True)
    q.add_argument('--foundation-mode',choices=('joint','detached'),required=True);q.add_argument('--arm',choices=('Metadata','Text'),required=True);q.add_argument('--budget-seconds',type=int,required=True)
    q=subs.add_parser('freeze');q.add_argument('--selection',type=Path,required=True);q.add_argument('--selection-sha256',required=True);q.add_argument('--outputs',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    a=p.parse_args();globals()[a.stage](a)
if __name__=='__main__':main()
