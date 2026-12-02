#!/usr/bin/env python3
"""Train frozen-price metadata then semantic-innovation event heads; train-era only."""
from __future__ import annotations
import argparse,hashlib,json,math,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_event_distribution_training import atomic_json,atomic_torch
from scripts.run_event_distribution_paragraph import load_events,tensor_state_digest
from scripts.prepare_event_distribution_inputs import build_chunk_batch

EVENT_SHA='f7fcc81875ed31bc7ce5e0b4c8711b120cd06db0b1557de789297c6a8a13e6c0'
AUDIT_SHA='285eb1c0b0a4e26eaa1f86d8df3ef7fb76dcb1a8443738415bab2b11a5c6ec14'
DENSE_SHA='5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
RECIPE={'epochs':200,'batch_size':32,'lr':.001,'weight_decay':.01,'clip':1.,'warmup_updates':20,'quantile_weight':.25,
        'seed':0,'select_every_passes':10,'selection':'earliest minimum weighted raw-bp median MAE at 20/30, including zero','loss':'weighted all-six median MAE plus .25 mean outer pinball / global target scale'}
SOURCES=('scripts/run_semantic_innovation.py','scripts/run_volatility_price.py','model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/run_event_distribution_training.py','scripts/run_event_distribution_paragraph.py','scripts/prepare_event_distribution_inputs.py','scripts/prepare_event_distribution_paragraph.py','scripts/run_event_distribution_adaptation.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','scripts/prepare_calendar_optimization_inputs.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def lr_factor(step,total):
 if step<=20:return step/20
 return .01+.99*.5*(1+math.cos(math.pi*(step-20)/(total-20)))

def weighted_parts(out,y,w,horizons,scale):
 y=y[:,horizons].float();med=out['median'][:,horizons].float();q=out['quantiles'][:,horizons].float();w=w.float();w=w/w.sum()
 # Outer pinball calibrates widths only: cancel its gradient through the median.
 q=q-med.unsqueeze(-1)+med.detach().unsqueeze(-1)
 point=((med-y).abs().mean(dim=1)*w).sum()
 def pin(pred,target,tau):
  error=target-pred;return torch.maximum(tau*error,(tau-1)*error)
 tail=(((pin(q[:,:,0],y,.1)+pin(q[:,:,2],y,.9))/2).mean(dim=1)*w).sum()
 return (point+.25*tail)/scale,point,tail

def batch(d,indices,device):
 indices=np.asarray(indices,dtype=np.int64)
 chunks=build_chunk_batch(d['chunk_embeddings'],d['doc_offsets'],d['donor_indices'],d['current_age'],d['past_age'],indices)
 (cur,cmask,cage),(past,pmask,page)=tuple(tuple(torch.as_tensor(v,device=device) for v in group) for group in chunks)
 def arr(k):return torch.as_tensor(d[k][indices],device=device,dtype=torch.float32)
 return {'history':arr('history'),'minutes':arr('minutes'),'metadata':arr('metadata'),'target':arr('targets_bp'),'weight':arr('weights'),
         'current':cur,'cmask':cmask,'cage':cage,'past':past,'pmask':pmask,'page':page}

def forward(price,metadata,text,b):
 with torch.no_grad():pr=price(b['history'],b['minutes'])
 if text is None:return metadata(pr,b['metadata'])
 with torch.no_grad():reference=metadata(pr,b['metadata'])
 return text(reference,b['metadata'],b['current'],b['cmask'],b['past'],b['pmask'],b['cage'],b['page'],metadata_only=False)

def null_check(price,metadata,text,b):
 with torch.no_grad():
  pr=price(b['history'],b['minutes']);reference=metadata(pr,b['metadata'])
  null=text(reference,b['metadata'],b['current'],b['cmask'],b['past'],b['pmask'],b['cage'],b['page'],metadata_only=True)
  for key in ('median','quantiles'):
   if not torch.equal(reference[key],null[key]):raise ValueError('null semantic baseline differs: '+key)

@torch.no_grad()
def evaluate(price,metadata,text,d,ids,device,scale):
 price.eval();metadata.eval()
 if text is not None:text.eval()
 predictions=[];quantiles=[];truth=[];weights=[]
 for start in range(0,len(ids),RECIPE['batch_size']):
  b=batch(d,ids[start:start+RECIPE['batch_size']],device)
  with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
   out=forward(price,metadata,text,b)
  predictions.append(out['median'].float().cpu().numpy());quantiles.append(out['quantiles'].float().cpu().numpy())
  truth.append(b['target'].cpu().numpy());weights.append(b['weight'].cpu().numpy())
 pred=np.concatenate(predictions);quant=np.concatenate(quantiles);y=np.concatenate(truth);w=np.concatenate(weights)
 err=np.abs(pred-y);gain=np.average(err,axis=0,weights=w)
 residual=y[:,:,None]-quant;pin=np.maximum(np.asarray([.1,.5,.9])*residual,(np.asarray([.1,.5,.9])-1)*residual)
 metrics={'mae_20_30_bp':float(gain[[3,5]].mean()),'mae_all6_bp':float(gain.mean()),
          'pinball_mean_all6_bp':float(np.average(pin.mean(axis=(1,2)),weights=w)),
          'pinball_mean_20_30_bp':float(np.average(pin[:,[3,5],:].mean(axis=(1,2)),weights=w))}
 if not np.isfinite(pred).all() or not np.isfinite(quant).all() or not all(np.isfinite(x) for x in metrics.values()):raise ValueError('nonfinite evaluation')
 if not np.all(quant[:,:,0]<=quant[:,:,1]) or not np.all(quant[:,:,1]<=quant[:,:,2]) or not np.array_equal(quant[:,:,1],pred):raise ValueError('invalid quantiles')
 return metrics,pred,quant

def validate_event_pack(event_path,audit_path):
 if sha(event_path)!=EVENT_SHA or sha(audit_path)!=AUDIT_SHA:raise ValueError('event inputs mismatch')
 audit=json.loads(audit_path.read_text());d=load_events(event_path)
 if (audit['schema']!='event-distribution-paragraph-inputs-v1' or audit['prepared_npz_sha256']!=EVENT_SHA
     or audit['input_sha256']['dense_manifest']!=DENSE_SHA or audit['validation_or_test_opened'] is not False
     or audit['original_cross_shared_bar_endpoints']!=0 or audit['proof']['donor_ids_unchanged'] is not True
     or len(d['fit_indices'])!=114 or len(d['dev_indices'])!=56):raise ValueError('event audit mismatch')
 for split in ('fit','dev'):
  ids=d['event_ids'][d[split+'_indices']].astype(str)
  if hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=audit['proof'][split+'_ids_sha256']:raise ValueError('split identity mismatch')
 if len(d['chunk_embeddings'])!=5359 or not np.allclose(np.linalg.norm(d['chunk_embeddings'],axis=1),1,atol=1e-5,rtol=1e-5):raise ValueError('paragraph bank mismatch')
 return d,audit

def validate_price(price_path,status_path,pin):
 if not re.fullmatch('[0-9a-f]{64}',pin) or sha(price_path)!=pin:raise ValueError('price checkpoint pin mismatch')
 status=json.loads(status_path.read_text())
 if status.get('status')!='complete' or status.get('completed_epoch')!=60 or status.get('checkpoint_sha256')!=pin or status.get('selected_checkpoint_reloaded') is not True:raise ValueError('incomplete price source')
 state=torch.load(price_path,map_location='cpu',weights_only=False)
 if (state['identity'].get('mode')!='local' or state['identity'].get('scope')!='native' or state['identity'].get('cache_manifest_sha256')!=DENSE_SHA
     or state['identity'].get('score_arrays_opened') is not False or state['identity'].get('initial_parameter_sha256')!=status['initial_parameter_sha256']
     or state['epoch']!=60 or state['best_model'] is None or state['best_epoch']!=status['best_epoch']):
  raise ValueError('price identity/status mismatch')
 for source in ('model/volatility_innovation.py','model/prediction_token_transformer.py'):
  if state['identity']['source_sha256'][source]!=sha(ROOT/source):raise ValueError('price model source differs: '+source)
 if tensor_state_digest(state['best_model'])!=status['selected_tensor_sha256']:raise ValueError('selected price tensor mismatch')
 return state,status

def validate_metadata(path,status_path,pin,price_pin):
 if not re.fullmatch('[0-9a-f]{64}',pin) or sha(path)!=pin:raise ValueError('metadata checkpoint pin mismatch')
 status=json.loads(status_path.read_text());state=torch.load(path,map_location='cpu',weights_only=False)
 if (status.get('status')!='complete' or status.get('checkpoint_sha256')!=pin or status.get('selected_checkpoint_reloaded') is not True
     or state['identity']['stage']!='metadata' or state['identity']['price_checkpoint_sha256']!=price_pin or state['identity']['event_pack_sha256']!=EVENT_SHA
     or state['epoch']!=200 or state['updates']!=800 or state['best_epoch']!=status['best_epoch']
     or tensor_state_digest(state['best_model'])!=status['selected_tensor_sha256']):raise ValueError('metadata source mismatch')
 return state,status

def synthetic_event_data(path,audit_path,price,metadata,device):
 """Construct paired synthetic examples using fit histories, never load market targets."""
 if sha(path)!=EVENT_SHA or sha(audit_path)!=AUDIT_SHA:raise ValueError('synthetic event input mismatch')
 audit=json.loads(audit_path.read_text())
 if audit['prepared_npz_sha256']!=EVENT_SHA or audit['validation_or_test_opened'] is not False:raise ValueError('synthetic audit mismatch')
 with np.load(path,allow_pickle=False) as z:
  fit=z['fit_indices'].copy();event_ids=z['event_ids'].astype(str)
  if len(fit)!=114 or hashlib.sha256('\n'.join(event_ids[fit]).encode()).hexdigest()!=audit['proof']['fit_ids_sha256']:raise ValueError('synthetic fit identity mismatch')
  chosen=fit[:16];history=np.repeat(z['history'][chosen],2,axis=0);minutes=np.repeat(z['minutes'][chosen],2,axis=0);meta=np.repeat(z['metadata'][chosen],2,axis=0)
 d={'history':history,'minutes':minutes,'metadata':meta,'weights':np.ones(32,dtype=np.float32),
    'chunk_embeddings':np.zeros((32,1024),dtype=np.float32),'doc_offsets':np.arange(33,dtype=np.int64),
    'donor_indices':np.full(32,-1,dtype=np.int64),'current_age':np.zeros(32,dtype=np.float32),'past_age':np.zeros(32,dtype=np.float32),
    'targets_bp':np.zeros((32,6),dtype=np.float32)}
 d['chunk_embeddings'][:,0]=np.tile([1.,-1.],16)
 with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
  b=batch(d,np.arange(32),device);reference=metadata(price(b['history'],b['minutes']),b['metadata'])
  target=reference['median'].float()+torch.tensor(np.tile([1.,-1.],16),device=device)[:,None]*reference['unit_scale'].float()
  scale=reference['unit_scale'].float()
 d['targets_bp']=target.cpu().numpy()
 return d,scale

def synthetic_metric(price,metadata,text,d,unit,device):
 price.eval();metadata.eval();text.eval();b=batch(d,np.arange(32),device)
 with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
  ref=metadata(price(b['history'],b['minutes']),b['metadata']);pred=forward(price,metadata,text,b)
  zero=((ref['median'].float()-b['target']).abs()/unit)[:,[3,5]].mean();model=((pred['median'].float()-b['target']).abs()/unit)[:,[3,5]].mean()
  null_check(price,metadata,text,b)
 return float(zero),float(model)

def synthetic_gate(price,metadata,text,d,unit,device,deadline,run):
 metadata.eval();price.eval()
 for p in price.parameters():p.requires_grad_(False)
 for p in metadata.parameters():p.requires_grad_(False)
 optimizer=torch.optim.AdamW(text.parameters(),lr=.001,weight_decay=.01,fused=device.type=='cuda')
 curves=[];best=float('inf');b=batch(d,np.arange(32),device)
 for step in range(801):
  if time.monotonic()>=deadline:raise TimeoutError('synthetic budget expired')
  if step%25==0:
   control,value=synthetic_metric(price,metadata,text,d,unit,device);best=min(best,value)
   curves.append({'step':step,'control_normalized_mae':control,'text_normalized_mae':value});run.log(curves[-1],step=step)
  if step==800:break
  text.train();optimizer.zero_grad(set_to_none=True);optimizer.param_groups[0]['lr']=RECIPE['lr']*lr_factor(step+1,800)
  with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
   out=forward(price,metadata,text,b);loss,_,_=weighted_parts(out,b['target'],b['weight'],list(range(6)),float(unit.mean()))
  if not torch.isfinite(loss):raise ValueError('nonfinite synthetic loss')
  loss.backward();torch.nn.utils.clip_grad_norm_(text.parameters(),1.,error_if_nonfinite=True);optimizer.step()
 if any(row['control_normalized_mae']<.9999 for row in curves) or best>.25:raise ValueError('synthetic semantic positive-control gate failed')
 return curves,best

def fit_stage(stage,price,metadata,text,d,scale,device,deadline,run,out,identity,status):
 for p in price.parameters():p.requires_grad_(False)
 if stage=='text':
  for p in metadata.parameters():p.requires_grad_(False)
 trainable=metadata if stage=='metadata' else text
 optimizer=torch.optim.AdamW([p for p in trainable.parameters() if p.requires_grad],lr=RECIPE['lr'],weight_decay=RECIPE['weight_decay'],fused=device.type=='cuda')
 generator=torch.Generator().manual_seed(0);fit=d['fit_indices'];dev=d['dev_indices'];updates=0;seen=0;curves=[]
 price_hash=tensor_state_digest(price.state_dict());meta_initial_hash=tensor_state_digest(metadata.state_dict())
 b=batch(d,fit[:min(4,len(fit))],device);price.eval();metadata.eval()
 if text is not None:text.eval()
 with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
  original=price(b['history'],b['minutes']);reference=metadata(original,b['metadata'])
  if stage=='metadata':
   for key in ('median','quantiles'):
    if not torch.equal(original[key],reference[key]):raise ValueError('initial metadata reference differs from price')
  else:
   null_check(price,metadata,text,b);initial_text=forward(price,metadata,text,b)
   for key in ('median','quantiles'):
    if not torch.equal(initial_text[key],reference[key]):raise ValueError('initial text prediction differs from metadata')
 fit_initial,_,_=evaluate(price,metadata,text,d,fit,device,scale);dev_initial,initial_pred,initial_q=evaluate(price,metadata,text,d,dev,device,scale)
 best=dev_initial['mae_20_30_bp'];best_epoch=0;best_model={k:v.detach().cpu().clone() for k,v in trainable.state_dict().items()};best_predictions=initial_pred.copy()
 curves.append({'epoch':0,'updates':0,'fit':fit_initial,'dev':dev_initial});run.log({'epoch':0,'fit_mae_20_30_bp':fit_initial['mae_20_30_bp'],'dev_mae_20_30_bp':best},step=0)
 for epoch in range(1,201):
  trainable.train();price.eval()
  if stage=='text':metadata.eval()
  order=torch.randperm(len(fit),generator=generator).numpy();norms=[];clipped=0;losses=[]
  for start in range(0,len(fit),32):
   if time.monotonic()>=deadline:
    status.update(status='incomplete_budget',completed_epoch=epoch-1,updates=updates);atomic_json(out/'status.json',status);return 75
   ids=fit[order[start:start+32]];b=batch(d,ids,device);updates+=1;optimizer.param_groups[0]['lr']=RECIPE['lr']*lr_factor(updates,800);optimizer.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
    outp=forward(price,metadata,text,b);loss,_,_=weighted_parts(outp,b['target'],b['weight'],list(range(6)),scale)
   if not torch.isfinite(loss):raise ValueError('nonfinite event loss')
   losses.append(float(loss.detach()));loss.backward();norm=torch.nn.utils.clip_grad_norm_(trainable.parameters(),1.,error_if_nonfinite=True);norms.append(float(norm));clipped+=float(norm)>1;optimizer.step();seen+=len(ids)
  row={'epoch':epoch,'updates':updates,'events_seen':seen,'mean_objective':float(np.mean(losses)),'mean_gradient_norm':float(np.mean(norms)),
       'clipped_fraction':clipped/len(norms),'lr':optimizer.param_groups[0]['lr']}
  if epoch%10==0:
   fit_metrics,_,_=evaluate(price,metadata,text,d,fit,device,scale);dev_metrics,pred,_=evaluate(price,metadata,text,d,dev,device,scale)
   row.update(fit=fit_metrics,dev=dev_metrics)
   if dev_metrics['mae_20_30_bp']<best:
    best=dev_metrics['mae_20_30_bp'];best_epoch=epoch;best_predictions=pred.copy();best_model={k:v.detach().cpu().clone() for k,v in trainable.state_dict().items()}
  curves.append(row);run.log({'epoch':epoch,'mean_objective':row['mean_objective'],'mean_gradient_norm':row['mean_gradient_norm'],
                            **({'fit_mae_20_30_bp':row['fit']['mae_20_30_bp'],'dev_mae_20_30_bp':row['dev']['mae_20_30_bp']} if 'dev' in row else {})},step=epoch)
  state={'identity':identity,'epoch':epoch,'updates':updates,'events_seen':seen,'model':trainable.state_dict(),
         'optimizer':optimizer.state_dict(),'generator_state':generator.get_state(),'torch_rng_state':torch.get_rng_state(),
         'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],'best_model':best_model,'best_epoch':best_epoch,
         'best_dev_mae_bp':best,'best_dev_predictions':best_predictions,'curves':curves}
  atomic_torch(out/'epoch-last.pt',state);atomic_json(out/'learning-curves.json',curves)
  status.update(status='running',completed_epoch=epoch,updates=updates,best_epoch=best_epoch);atomic_json(out/'status.json',status)
 if updates!=800 or seen!=22800 or tensor_state_digest(price.state_dict())!=price_hash:raise ValueError('exposure or frozen price changed')
 if stage=='text' and tensor_state_digest(metadata.state_dict())!=meta_initial_hash:raise ValueError('frozen metadata changed')
 reloaded=torch.load(out/'epoch-last.pt',map_location='cpu',weights_only=False)
 if reloaded['best_epoch']!=best_epoch or tensor_state_digest(reloaded['best_model'])!=tensor_state_digest(best_model):raise ValueError('selected checkpoint reload mismatch')
 trainable.load_state_dict(reloaded['best_model']);metrics,replayed,quant=evaluate(price,metadata,text,d,dev,device,scale)
 if not np.allclose(replayed,best_predictions,rtol=1e-6,atol=1e-5) or not np.isclose(metrics['mae_20_30_bp'],best,rtol=1e-6,atol=1e-5):raise ValueError('selected prediction replay mismatch')
 if text is not None:
  b=batch(d,dev[:4],device)
  with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):null_check(price,metadata,text,b)
 np.savez_compressed(out/'private-dev-predictions.npz',event_ids=d['event_ids'][dev],release_instants=d['release_instants'][dev],truth=d['targets_bp'][dev],weights=d['weights'][dev],initial=initial_pred,initial_quantiles=initial_q,selected=replayed,quantiles=quant)
 status.update(status='complete',completed_epoch=200,updates=updates,events_seen=seen,best_epoch=best_epoch,best_dev_mae_bp=best,
               selected_tensor_sha256=tensor_state_digest(reloaded['best_model']),price_tensor_sha256=price_hash,metadata_initial_tensor_sha256=meta_initial_hash,
               metadata_frozen_unchanged=(tensor_state_digest(metadata.state_dict())==meta_initial_hash) if stage=='text' else None,
               selected_checkpoint_reloaded=True,selected_replay_max_delta_bp=float(np.max(np.abs(replayed-best_predictions))),
               checkpoint_sha256=sha(out/'epoch-last.pt'),prediction_sha256=sha(out/'private-dev-predictions.npz'))
 atomic_json(out/'status.json',status)
 return 0

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=('synthetic','metadata','text'),required=True)
 for key in ('price-checkpoint','price-status','event-pack','event-audit','out'):p.add_argument('--'+key,type=Path,required=True)
 for key in ('price-sha256','code-commit'):p.add_argument('--'+key,required=True)
 for key in ('metadata-checkpoint','metadata-status','synthetic-status'):p.add_argument('--'+key,type=Path)
 for key in ('metadata-sha256','synthetic-status-sha256'):p.add_argument('--'+key)
 p.add_argument('--budget-seconds',type=int,required=True)
 a=p.parse_args(argv)
 if not 60<=a.budget_seconds<=3600:raise ValueError('budget must be 60–3600 seconds')
 if a.stage=='text' and not all((a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.synthetic_status,a.synthetic_status_sha256)):
  raise ValueError('text requires frozen metadata checkpoint and passed synthetic receipt')
 if a.stage!='text' and any((a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.synthetic_status,a.synthetic_status_sha256)):
  raise ValueError('metadata/synthetic inputs are text-stage only')
 if not re.fullmatch('[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit:raise ValueError('source commit mismatch')
 if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('exactly one BF16 CUDA GPU required')
 if a.out.exists():raise FileExistsError('output must be new')
 source={x:sha(ROOT/x) for x in SOURCES};price_state,price_status=validate_price(a.price_checkpoint,a.price_status,a.price_sha256)
 if a.stage=='synthetic':
  if sha(a.event_pack)!=EVENT_SHA or sha(a.event_audit)!=AUDIT_SHA:raise ValueError('event inputs mismatch')
  d=None;audit=json.loads(a.event_audit.read_text())
 else:d,audit=validate_event_pack(a.event_pack,a.event_audit)
 cal=price_state['calibration'];expected=audit['dense_scales']
 if cal['input_scale']!=expected['input'] or cal['target_scales']!=expected['targets']:raise ValueError('price/event scale mismatch')
 global_scale=float(np.asarray(cal['target_scales'],dtype=np.float64).mean())
 meta_state=None;synthetic=None
 if a.stage=='text':
  meta_state,_=validate_metadata(a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.price_sha256)
  if meta_state['identity']['source_sha256']!=source or meta_state['identity']['recipe']!=RECIPE:raise ValueError('metadata source or recipe mismatch')
  if not re.fullmatch('[0-9a-f]{64}',a.synthetic_status_sha256) or sha(a.synthetic_status)!=a.synthetic_status_sha256:raise ValueError('synthetic receipt SHA mismatch')
  synthetic=json.loads(a.synthetic_status.read_text())
  if (synthetic.get('status')!='complete' or synthetic.get('gate_pass') is not True or synthetic.get('updates')!=800
      or synthetic.get('price_checkpoint_sha256')!=a.price_sha256 or synthetic.get('code_commit')!=a.code_commit
      or synthetic.get('source_sha256')!=source or synthetic.get('market_targets_opened') is not False):raise ValueError('synthetic receipt mismatch')
 identity={'schema':'semantic-innovation-event-selection-v1','stage':a.stage,'code_commit':a.code_commit,'source_sha256':source,
   'price_checkpoint_sha256':a.price_sha256,'price_status_sha256':sha(a.price_status),'price_selected_epoch':price_state['best_epoch'],
   'price_selected_tensor_sha256':price_status['selected_tensor_sha256'],'event_pack_sha256':EVENT_SHA,'event_audit_sha256':AUDIT_SHA,
   'metadata_checkpoint_sha256':a.metadata_sha256,'synthetic_status_sha256':a.synthetic_status_sha256,
   'recipe':RECIPE,'global_scale_bp':global_scale,'validation_or_test_opened':False}
 a.out.mkdir(parents=True,exist_ok=False);atomic_json(a.out/'identity.json',identity)
 for name in ('wandb-cache','wandb-config','wandb-data'):(a.out/name).mkdir()
 os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(a.out.resolve()),WANDB_CACHE_DIR=str((a.out/'wandb-cache').resolve()),
                   WANDB_CONFIG_DIR=str((a.out/'wandb-config').resolve()),WANDB_DATA_DIR=str((a.out/'wandb-data').resolve()),WANDB_DISABLE_CODE='true')
 started=time.monotonic();deadline=started+a.budget_seconds;status={'status':'starting','validation_or_test_opened':False};atomic_json(a.out/'status.json',status);run=None
 try:
  import wandb
  from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
  if wandb.__version__!='0.28.1':raise ValueError('tracking overlay must use wandb 0.28.1')
  torch.manual_seed(0);torch.cuda.manual_seed_all(0);device=torch.device('cuda')
  price=VolatilityPriceTransformer(cal,mode='local');price.load_state_dict(price_state['best_model'],strict=True);price=price.to(device).eval()
  if tensor_state_digest(price.state_dict())!=price_status['selected_tensor_sha256']:raise ValueError('loaded price tensor mismatch')
  metadata=EventMetadataResidual().to(device)
  if meta_state is not None:metadata.load_state_dict(meta_state['best_model'],strict=True)
  text=SemanticInnovationResidual().to(device) if a.stage in ('synthetic','text') else None
  initial={'price_tensor_sha256':tensor_state_digest(price.state_dict()),'metadata_tensor_sha256':tensor_state_digest(metadata.state_dict()),
           'text_tensor_sha256':tensor_state_digest(text.state_dict()) if text is not None else None}
  atomic_torch(a.out/'initial-state.pt',{'metadata':metadata.state_dict(),'text':text.state_dict() if text is not None else None})
  status.update(**initial,initial_checkpoint_sha256=sha(a.out/'initial-state.pt'));atomic_json(a.out/'status.json',status)
  run_id={'synthetic':'vsisyn01','metadata':'vsimeta1','text':'vsitext1'}[a.stage]
  pre_cpu=torch.get_rng_state();pre_cuda=torch.cuda.get_rng_state_all()
  run=wandb.init(project='gs-fuse-research-reset',id=run_id,name='volatility-semantic-innovation-v1-'+a.stage,mode='offline',dir=str(a.out.resolve()),config=identity,reinit=True)
  torch.set_rng_state(pre_cpu);torch.cuda.set_rng_state_all(pre_cuda)
  if a.stage=='synthetic':
   d,unit=synthetic_event_data(a.event_pack,a.event_audit,price,metadata,device)
   price_digest=tensor_state_digest(price.state_dict());meta_digest=tensor_state_digest(metadata.state_dict())
   curves,best=synthetic_gate(price,metadata,text,d,unit,device,deadline,run)
   if tensor_state_digest(price.state_dict())!=price_digest or tensor_state_digest(metadata.state_dict())!=meta_digest:raise ValueError('synthetic frozen reference changed')
   atomic_json(a.out/'learning-curves.json',curves)
   atomic_torch(a.out/'synthetic-final.pt',{'model':text.state_dict(),'identity':identity})
   check=torch.load(a.out/'synthetic-final.pt',map_location='cpu',weights_only=False)
   if tensor_state_digest(check['model'])!=tensor_state_digest(text.state_dict()):raise ValueError('synthetic checkpoint reload mismatch')
   status.update(status='complete',gate_pass=True,updates=800,best_normalized_mae=best,control_floor=min(x['control_normalized_mae'] for x in curves),
     price_checkpoint_sha256=a.price_sha256,code_commit=a.code_commit,source_sha256=source,market_targets_opened=False,
     final_checkpoint_sha256=sha(a.out/'synthetic-final.pt'),elapsed_seconds=time.monotonic()-started,wandb_run_id=run_id)
   atomic_json(a.out/'status.json',status);code=0
  else:
   code=fit_stage(a.stage,price,metadata,text,d,global_scale,device,deadline,run,a.out,identity,status)
   if code==0:
    status.update(elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  runtime={'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32 parameters, CUDA BF16 autocast'},wandb_run_id=run_id)
    atomic_json(a.out/'status.json',status)
  if code==0:
   artifact=wandb.Artifact('volatility-semantic-innovation-'+a.stage,'model')
   for name in ('identity.json','initial-state.pt','learning-curves.json','status.json',('synthetic-final.pt' if a.stage=='synthetic' else 'epoch-last.pt')):artifact.add_file(str(a.out/name))
   if a.stage!='synthetic':artifact.add_file(str(a.out/'private-dev-predictions.npz'))
   run.log_artifact(artifact)
  return code
 except BaseException as e:
  status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e));atomic_json(a.out/'status.json',status)
  if run is not None:run.finish(exit_code=1);run=None
  raise
 finally:
  if run is not None:run.finish()
if __name__=='__main__':sys.exit(main())
