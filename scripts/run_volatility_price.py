#!/usr/bin/env python3
"""Pinned raw-bp price calibration and bounded volatility-aware training.

Native preparation reads only original fit/selection fields, never score. Full
preparation and refit use the original full-training population, with no selection.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch

NATIVE_SHA='5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
FULL_SHA='e4a7467c073062107af1b18f5222b2768f302eba0c5c139d7f981d907840a4dc'
FIELDS=('history','past_minutes','returns')
RUN_IDS={('native','global'):'vsipglob',('native','local'):'vsiplocl',('full','global'):'vsifpg01',('full','local'):'vsifpl01'}
SOURCES=('scripts/run_volatility_price.py','model/volatility_innovation.py','model/prediction_token_transformer.py','model/event_distribution_fusion.py')

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def atomic(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def save_torch(path,value):
 tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path)
def digest_state(state):
 h=hashlib.sha256()
 for name,x in sorted(state.items()):
  x=x.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def params_digest(model):return digest_state(dict(model.named_parameters()))
def pinball(pred,target,q):
 error=target-pred;return torch.maximum(q*error,(q-1)*error)
def loss_parts(out,y,scale):
 m=out['median'].float();q=out['quantiles'].float();y=y.float()
 q=q-m.unsqueeze(-1)+m.detach().unsqueeze(-1)
 point=(m-y).abs().mean();tail=(pinball(q[...,0],y,.1).mean()+pinball(q[...,2],y,.9).mean())/2
 return (point+.25*tail)/scale,point,tail
def lr_at(examples,n):return 3e-4*(.01+.99*.5*(1.+math.cos(math.pi*examples/(60*n))))
def finite_deadline(deadline):
 if time.monotonic()>=deadline:raise TimeoutError('finite run budget reached')

def validate_cache(path,scope):
 manifest_path=path/'manifest.json';expected=NATIVE_SHA if scope=='native' else FULL_SHA
 if sha(manifest_path)!=expected:raise ValueError('cache manifest digest mismatch')
 m=json.loads(manifest_path.read_text());groups=('fit','select') if scope=='native' else ('full',);arrays={}
 if scope=='native':
  c=m['contract']
  if c['clock']!='decision' or c['fit_end']!='2016-01-01' or c['select_end']!='2018-01-01' or m['audit']['cross_fold_shared_bars']!={'fit_select':0}:raise ValueError('native split contract mismatch')
 else:
  if m['schema']!='event-distribution-full-refit-inputs-v1' or m['retained_windows']!=205201 or m['cohort_id']!='SPX-PX6-CAL-GRID5-DEC-v1':raise ValueError('full training contract mismatch')
 for group in groups:
  arrays[group]={}
  for field in FIELDS:
   meta=m['arrays'][group][field] if scope=='native' else m['arrays'][field]
   name=f'{group}-{field}.npy' if scope=='native' else meta['file'];p=path/name
   if sha(p)!=meta['sha256']:raise ValueError(f'{group} {field} digest mismatch')
   a=np.load(p,mmap_mode='r',allow_pickle=False)
   if list(a.shape)!=meta['shape'] or str(a.dtype)!=meta['dtype']:raise ValueError('array descriptor mismatch')
   arrays[group][field]=a
  x=arrays[group];n=144244 if group=='fit' else 36032 if group=='select' else 205201
  if x['history'].shape!=(n,4,35) or x['past_minutes'].shape!=(n,35) or x['returns'].shape!=(n,6):raise ValueError('population size mismatch')
  for field in FIELDS:
   if not np.isfinite(x[field]).all():raise ValueError('nonfinite data')
 return m,arrays

def prepare(cache,scope,out):
 from model.volatility_innovation import fit_volatility_calibration
 m,data=validate_cache(cache,scope);group='fit' if scope=='native' else 'full';d=data[group]
 calibration=fit_volatility_calibration(d['history'],d['past_minutes'],d['returns'],m['scales']['input'],m['scales']['targets'])
 out.mkdir(parents=True,exist_ok=False)
 atomic(out/'calibration.json',calibration)
 atomic(out/'preparation.json',{'schema':'volatility-price-preparation-v1','scope':scope,'cache_manifest_sha256':NATIVE_SHA if scope=='native' else FULL_SHA,'calibration_sha256':sha(out/'calibration.json'),'population':len(d['history']),'fit_only_calibration':True,'selection_used_for_calibration':False,'score_arrays_opened':False,'source_sha256':{s:sha(ROOT/s) for s in SOURCES}})

def load_data(path,device):
 return tuple(torch.as_tensor(np.asarray(path[k]),device=device,dtype=torch.float32) for k in FIELDS)
@torch.no_grad()
def evaluate(model,data,batch,deadline):
 model.eval();n=len(data[0]);abs_sum=torch.zeros(6,device=data[0].device,dtype=torch.float64);tail_sum=torch.zeros(6,device=data[0].device,dtype=torch.float64)
 for i in range(0,n,batch):
  finite_deadline(deadline);x,t,y=(v[i:i+batch] for v in data)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x,t)
  pred=out['median'].float();q=out['quantiles'].float()
  if not torch.isfinite(pred).all() or not torch.isfinite(q).all() or (q[:,:,1:]<q[:,:,:-1]).any():raise ValueError('invalid prediction')
  abs_sum+=(pred-y).abs().double().sum(0);tail_sum+=((pinball(q[:,:,0],y,.1)+pinball(q[:,:,2],y,.9))/2).double().sum(0)
 mae=(abs_sum/n).cpu().tolist();tail=(tail_sum/n).cpu().tolist()
 return {'median_mae_bp':float(np.mean(mae)),'median_mae_bp_by_horizon':mae,'outer_pinball_bp':float(np.mean(tail)),'outer_pinball_bp_by_horizon':tail}

def train(cache,prepared,scope,mode,epochs,out,commit,budget,selection_status=None,selection_sha256=None):
 from model.volatility_innovation import VolatilityPriceTransformer
 if not 60<=budget<=3600:raise ValueError('budget must be between 60 and 3600 seconds')
 if scope=='full':
  if selection_status is None or not selection_sha256 or sha(selection_status)!=selection_sha256:raise ValueError('reviewed native selection status required')
  selected=json.loads(selection_status.read_text())
  if selected['status']!='complete' or selected['scope']!='native' or selected['mode']!=mode or selected['best_epoch']!=epochs:raise ValueError('full budget differs from frozen native selection')
 elif selection_status is not None or selection_sha256 is not None:raise ValueError('selection status only applies to full refit')
 if (scope=='native' and epochs!=60) or (scope=='full' and not 0<=epochs<=60):raise ValueError('invalid pass budget')
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 if not re.fullmatch(r'[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('source commit mismatch')
 source={}
 for name in SOURCES:
  raw=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name]);source[name]=hashlib.sha256(raw).hexdigest()
  if source[name]!=sha(ROOT/name):raise ValueError('working source differs from commit')
 m,arrays=validate_cache(cache,scope);prep=json.loads((prepared/'preparation.json').read_text());cal=json.loads((prepared/'calibration.json').read_text())
 if prep['scope']!=scope or prep['cache_manifest_sha256']!=(NATIVE_SHA if scope=='native' else FULL_SHA) or prep['calibration_sha256']!=sha(prepared/'calibration.json') or prep['source_sha256']!=source:raise ValueError('preparation mismatch')
 if cal['input_scale']!=m['scales']['input'] or cal['target_scales']!=m['scales']['targets']:raise ValueError('calibration scale mismatch')
 os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(out.resolve()),WANDB_DISABLE_CODE='true');out.mkdir(parents=True,exist_ok=False)
 start=time.monotonic();deadline=start+budget;atomic(out/'status.json',{'status':'starting'});run=None
 try:
  import wandb
  if wandb.__version__!='0.28.1':raise ValueError('tracking version mismatch')
  torch.manual_seed(0);torch.cuda.manual_seed_all(0);device=torch.device('cuda');model=VolatilityPriceTransformer(cal,mode=mode).to(device);initial=params_digest(model)
  save_torch(out/'initial-state.pt',{'model':model.state_dict(),'initial_parameter_sha256':initial,'calibration':cal})
  identity={'schema':'volatility-price-run-v1','code_commit':commit,'source_sha256':source,'scope':scope,'mode':mode,'cache_manifest_sha256':prep['cache_manifest_sha256'],'preparation_sha256':sha(prepared/'preparation.json'),'calibration_sha256':sha(prepared/'calibration.json'),'initial_parameter_sha256':initial,'epochs':epochs,'selection_status_sha256':selection_sha256,'schedule_epochs':60,'batch_size':2048,'seed':0,'wandb_run_id':RUN_IDS[(scope,mode)],'score_arrays_opened':False}
  atomic(out/'identity.json',identity);atomic(out/'calibration.json',cal)
  data=load_data(arrays['fit' if scope=='native' else 'full'],device);selection=load_data(arrays['select'],device) if scope=='native' else None;n=len(data[0]);global_scale=float(np.mean(m['scales']['targets']));opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,fused=True);gen=torch.Generator().manual_seed(0)
  cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all();run=wandb.init(project='gs-fuse-research-reset',id=RUN_IDS[(scope,mode)],name='volatility-price-'+scope+'-'+mode,mode='offline',dir=str(out.resolve()),config=identity,reinit=True);torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(cuda_rng)
  initial_metrics=evaluate(model,data,2048,deadline);select_zero=evaluate(model,selection,2048,deadline) if selection else None
  # Zero median is a mandatory candidate; no near-zero assumption.
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):zero=model(data[0][:32],data[1][:32])['median']
  if torch.count_nonzero(zero).item()!=0:raise ValueError('initial median not exactly zero')
  best=select_zero['median_mae_bp'] if selection else None;best_epoch=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};curves=[{'epoch':0,'updates':0,'fit':initial_metrics,'select':select_zero}];updates=0;seen=0
  atomic(out/'learning-curves.json',curves)
  for epoch in range(1,epochs+1):
   model.train();permutation=torch.randperm(n,generator=gen);norms=[];clipped=0
   for i in range(0,n,2048):
    finite_deadline(deadline);idx=permutation[i:i+2048].to(device);x,t,y=(v[idx] for v in data);opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=lr_at(seen,n)
    with torch.autocast('cuda',dtype=torch.bfloat16):outp=model(x,t);loss,_,_=loss_parts(outp,y,global_scale)
    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);norms.append(float(norm));clipped+=float(norm)>1.;opt.step();updates+=1;seen+=len(idx)
   row={'epoch':epoch,'updates':updates,'examples_seen':seen,'fit':evaluate(model,data,2048,deadline),'select':evaluate(model,selection,2048,deadline) if selection else None,'mean_gradient_norm_before_clip':float(np.mean(norms)),'max_gradient_norm_before_clip':float(np.max(norms)),'clipped_fraction':clipped/len(norms),'lr':opt.param_groups[0]['lr']};curves.append(row)
   if selection and row['select']['median_mae_bp']<best:
    best=row['select']['median_mae_bp'];best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   if not selection:best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   atomic(out/'learning-curves.json',curves);run.log({'epoch':epoch,'fit_mae_bp':row['fit']['median_mae_bp'],'select_mae_bp':row['select']['median_mae_bp'] if selection else None,'gradient_norm':row['mean_gradient_norm_before_clip'],'clipped_fraction':row['clipped_fraction']},step=epoch)
  selected_digest=digest_state(best_state)
  save_torch(out/'epoch-last.pt',{'identity':identity,'calibration':cal,'epoch':epochs,'updates':updates,'examples_seen':seen,'model':model.state_dict(),'best_model':best_state,'best_epoch':best_epoch,'curves':curves,'initial_parameter_sha256':initial})
  state=torch.load(out/'epoch-last.pt',map_location='cpu',weights_only=False)
  if state['best_epoch']!=best_epoch or digest_state(state['best_model'])!=selected_digest:raise ValueError('checkpoint reload mismatch')
  model.load_state_dict(state['best_model'],strict=True);replay=evaluate(model,selection if selection else data,2048,deadline)
  target=curves[best_epoch]['select'] if selection else curves[-1]['fit']
  if not np.allclose(replay['median_mae_bp_by_horizon'],target['median_mae_bp_by_horizon'],rtol=1e-6,atol=1e-5):raise ValueError('selected checkpoint replay mismatch')
  run.finish();run=None
  atomic(out/'status.json',{'status':'complete','scope':scope,'mode':mode,'completed_epoch':epochs,'updates':updates,'examples_seen':seen,'best_epoch':best_epoch,'initial_parameter_sha256':initial,'selected_tensor_sha256':selected_digest,'checkpoint_sha256':sha(out/'epoch-last.pt'),'selected_checkpoint_reloaded':True,'replayed_metrics':replay,'elapsed_seconds':time.monotonic()-start,'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32 parameters, CUDA BF16 autocast'},'wandb_run_id':RUN_IDS[(scope,mode)]})
 except BaseException as e:
  if run is not None:run.finish(exit_code=1)
  atomic(out/'status.json',{'status':'failed','error_type':type(e).__name__,'error':str(e),'elapsed_seconds':time.monotonic()-start});raise

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 a=sub.add_parser('prepare');a.add_argument('--cache',type=Path,required=True);a.add_argument('--scope',choices=('native','full'),required=True);a.add_argument('--out',type=Path,required=True)
 a=sub.add_parser('train');a.add_argument('--cache',type=Path,required=True);a.add_argument('--prepared',type=Path,required=True);a.add_argument('--scope',choices=('native','full'),required=True);a.add_argument('--mode',choices=('global','local'),required=True);a.add_argument('--epochs',type=int,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--code-commit',required=True);a.add_argument('--budget-seconds',type=int,default=3500);a.add_argument('--selection-status',type=Path);a.add_argument('--selection-sha256')
 a=p.parse_args()
 if a.action=='prepare':prepare(a.cache,a.scope,a.out)
 else:train(a.cache,a.prepared,a.scope,a.mode,a.epochs,a.out,a.code_commit,a.budget_seconds,a.selection_status,a.selection_sha256)
if __name__=='__main__':main()
