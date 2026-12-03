#!/usr/bin/env python3
"""Fixed-pass all-170 event refit and freeze; no later development/test."""
from __future__ import annotations
import argparse,hashlib,json,math,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_semantic_innovation import batch,forward,evaluate,null_check,weighted_parts,sha,tensor_state_digest,EVENT_SHA,AUDIT_SHA
from scripts.run_event_distribution_training import atomic_json,atomic_torch
from scripts.run_volatility_price import FULL_SHA,NATIVE_SHA

SOURCES=('scripts/run_semantic_innovation_full.py','scripts/run_semantic_innovation.py','scripts/run_volatility_price.py','scripts/prepare_volatility_full_events.py','model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')
RECIPE={'passes_horizon':200,'updates_per_pass':6,'warmup_passes':5,'warmup_updates':30,'total_updates':1200,'batch_size':32,
        'lr':.001,'weight_decay':.01,'clip':1.,'quantile_weight':.25,'seed':0,'selection':'none; native selected full passes fixed before refit'}
RUN_IDS={'metadata':'vsifmet1','text':'vsiftxt1'}

def lr_factor(step):
 if not 1<=step<=1200:raise ValueError('update outside fixed 200-pass horizon')
 if step<=30:return step/30
 return .01+.99*.5*(1+math.cos(math.pi*(step-30)/(1200-30)))

def committed_sources(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('source commit mismatch')
 result={}
 for name in SOURCES:
  data=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name]);result[name]=hashlib.sha256(data).hexdigest()
  if sha(ROOT/name)!=result[name]:raise ValueError('working source differs from commit: '+name)
 return result

def load_full_events(pack,audit_file,pack_sha,audit_sha,source):
 if sha(pack)!=pack_sha or sha(audit_file)!=audit_sha:raise ValueError('full event input hash mismatch')
 a=json.loads(audit_file.read_text())
 if (a['schema']!='volatility-full-event-inputs-v1' or a['status']!='complete' or a['documents']!=170 or a['full_indices_count']!=170
     or a['event_pack_sha256']!=pack_sha or a['source_pack_sha256']!=EVENT_SHA or a['source_audit_sha256']!=AUDIT_SHA
     or a['later_development_or_test_opened'] is not False or a['raw_bp_history_and_targets_preserved'] is not True
     or a['paragraph_slots_donors_ages_preserved'] is not True or a['metadata_scaler']['weighted_all_training'] is not True
     or a['preparer_sha256']!=source['scripts/prepare_volatility_full_events.py']):raise ValueError('full event audit mismatch')
 for name,digest in a['source_sha256'].items():
  if sha(ROOT/name)!=digest:raise ValueError('event preparation dependency mismatch')
 with np.load(pack,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
 if not np.array_equal(d['all_indices'],np.arange(170)) or d['history'].shape!=(170,4,35) or d['minutes'].shape!=(170,35) or d['targets_bp'].shape!=(170,6) or d['metadata'].shape!=(170,15):raise ValueError('full event dimensions')
 ids=d['event_ids'].astype(str)
 if len(set(ids))!=170 or hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=a['all_ids_sha256'] or len(d['chunk_embeddings'])!=5359:raise ValueError('full event identities')
 for key in ('history','minutes','targets_bp','metadata','weights','chunk_embeddings','current_age','past_age'):
  if not np.isfinite(d[key]).all():raise ValueError('nonfinite event field '+key)
 if not np.allclose(np.linalg.norm(d['chunk_embeddings'],axis=1),1,atol=1e-5,rtol=1e-5):raise ValueError('invalid unit paragraph vectors')
 return d,a

def load_price(checkpoint,status_path,checkpoint_sha,native_status,native_status_sha,mode):
 if sha(checkpoint)!=checkpoint_sha or sha(native_status)!=native_status_sha:raise ValueError('price source hash mismatch')
 st=json.loads(status_path.read_text());native=json.loads(native_status.read_text());state=torch.load(checkpoint,map_location='cpu',weights_only=False)
 if (st['status']!='complete' or st['scope']!='full' or st['mode']!=mode or st['checkpoint_sha256']!=checkpoint_sha
     or st['selected_checkpoint_reloaded'] is not True or native['status']!='complete' or native['scope']!='native' or native['mode']!=mode
     or state['identity']['scope']!='full' or state['identity']['mode']!=mode or state['identity']['cache_manifest_sha256']!=FULL_SHA
     or state['identity']['selection_status_sha256']!=native_status_sha or state['identity']['score_arrays_opened'] is not False
     or state['epoch']!=native['best_epoch'] or st['completed_epoch']!=native['best_epoch'] or st['best_epoch']!=state['epoch']):raise ValueError('full price identity/selection mismatch')
 if tensor_state_digest(state['best_model'])!=st['selected_tensor_sha256'] or tensor_state_digest(state['model'])!=st['selected_tensor_sha256']:raise ValueError('full price tensor mismatch')
 for name in ('model/volatility_innovation.py','model/prediction_token_transformer.py','model/event_distribution_fusion.py'):
  if state['identity']['source_sha256'][name]!=sha(ROOT/name):raise ValueError('price model dependency differs')
 return state,st,native

def load_native_selection(checkpoint,status_path,checkpoint_sha,stage,native_price):
 if sha(checkpoint)!=checkpoint_sha:raise ValueError('native selection checkpoint hash mismatch')
 st=json.loads(status_path.read_text());state=torch.load(checkpoint,map_location='cpu',weights_only=False);ident=state['identity']
 if (st['status']!='complete' or st['checkpoint_sha256']!=checkpoint_sha or st['selected_checkpoint_reloaded'] is not True
     or st['completed_epoch']!=200 or st['updates']!=800 or state['epoch']!=200 or state['updates']!=800
     or ident['stage']!=stage or ident['event_pack_sha256']!=EVENT_SHA or ident['event_audit_sha256']!=AUDIT_SHA
     or ident['price_checkpoint_sha256']!=native_price['checkpoint_sha256'] or ident['validation_or_test_opened'] is not False
     or state['best_epoch']!=st['best_epoch'] or not 0<=st['best_epoch']<=200
     or tensor_state_digest(state['best_model'])!=st['selected_tensor_sha256']):raise ValueError('native selection contract mismatch')
 for name in ('model/volatility_innovation.py','model/prediction_token_transformer.py','scripts/run_semantic_innovation.py'):
  if ident['source_sha256'][name]!=sha(ROOT/name):raise ValueError('native head source differs: '+name)
 return state,st

def metadata_source(checkpoint,status_path,checkpoint_sha,price_sha,pack_sha):
 if sha(checkpoint)!=checkpoint_sha:raise ValueError('full metadata checkpoint SHA mismatch')
 st=json.loads(status_path.read_text());state=torch.load(checkpoint,map_location='cpu',weights_only=False)
 if (st['status']!='complete' or st['stage']!='metadata' or st['checkpoint_sha256']!=checkpoint_sha
     or st['selected_checkpoint_reloaded'] is not True or state['identity']['stage']!='metadata'
     or state['identity']['price_checkpoint_sha256']!=price_sha or state['identity']['event_pack_sha256']!=pack_sha
     or state['epoch']!=st['completed_epoch'] or tensor_state_digest(state['model'])!=st['final_tensor_sha256']):raise ValueError('full metadata status mismatch')
 return state,st

def train(a):
 from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
 if not 60<=a.budget_seconds<=3600:raise ValueError('budget must be 60–3600 seconds')
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 source=committed_sources(a.code_commit);d,audit=load_full_events(a.event_pack,a.event_audit,a.event_pack_sha256,a.event_audit_sha256,source)
 price_state,price_status,native_price=load_price(a.price_checkpoint,a.price_status,a.price_sha256,a.native_price_status,a.native_price_status_sha256,'local')
 selected,selection_status=load_native_selection(a.selection_checkpoint,a.selection_status,a.selection_checkpoint_sha256,a.stage,native_price)
 passes=int(selection_status['best_epoch']);scale=float(np.asarray(price_state['calibration']['target_scales'],dtype=np.float64).mean())
 meta_state=None
 if a.stage=='text':
  if not all((a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.synthetic_status,a.synthetic_status_sha256)):raise ValueError('text requires full metadata and native synthetic receipt')
  meta_state,_=metadata_source(a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.price_sha256,a.event_pack_sha256)
  if selected['identity']['metadata_checkpoint_sha256']!=meta_state['identity']['native_selection_checkpoint_sha256']:raise ValueError('text native metadata selection mismatch')
  if sha(a.synthetic_status)!=a.synthetic_status_sha256 or selected['identity']['synthetic_status_sha256']!=a.synthetic_status_sha256:raise ValueError('synthetic receipt identity mismatch')
  syn=json.loads(a.synthetic_status.read_text())
  if syn.get('status')!='complete' or syn.get('gate_pass') is not True or syn.get('market_targets_opened') is not False:raise ValueError('synthetic gate not complete')
 elif any((a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.synthetic_status,a.synthetic_status_sha256)):raise ValueError('text-only inputs not allowed')
 if a.out.exists():raise FileExistsError('output already exists')
 a.out.mkdir(parents=True);os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(a.out.resolve()),WANDB_DISABLE_CODE='true')
 identity={'schema':'semantic-innovation-full-event-run-v1','stage':a.stage,'code_commit':a.code_commit,'source_sha256':source,
   'event_pack_sha256':a.event_pack_sha256,'event_audit_sha256':a.event_audit_sha256,'price_checkpoint_sha256':a.price_sha256,'price_status_sha256':sha(a.price_status),
   'native_price_status_sha256':a.native_price_status_sha256,'native_selection_checkpoint_sha256':a.selection_checkpoint_sha256,
   'native_selection_status_sha256':sha(a.selection_status),'metadata_checkpoint_sha256':a.metadata_sha256,'synthetic_status_sha256':a.synthetic_status_sha256,
   'selected_passes':passes,'recipe':RECIPE,'calibration':price_state['calibration'],'metadata_scaler':audit['metadata_scaler'],
   'no_development_selection':True,'later_development_or_test_opened':False}
 atomic_json(a.out/'identity.json',identity);status={'status':'starting','stage':a.stage,'later_development_or_test_opened':False};atomic_json(a.out/'status.json',status)
 started=time.monotonic();deadline=started+a.budget_seconds;run=None
 try:
  import wandb
  if wandb.__version__!='0.28.1':raise ValueError('tracking version mismatch')
  torch.manual_seed(0);torch.cuda.manual_seed_all(0);device=torch.device('cuda')
  price=VolatilityPriceTransformer(price_state['calibration'],mode='local');price.load_state_dict(price_state['model']);price=price.to(device).eval();price.requires_grad_(False)
  meta=EventMetadataResidual().to(device)
  if meta_state is not None:meta.load_state_dict(meta_state['model']);meta.eval();meta.requires_grad_(False)
  text=SemanticInnovationResidual().to(device) if a.stage=='text' else None;model=meta if a.stage=='metadata' else text
  price_hash=tensor_state_digest(price.state_dict());meta_hash=tensor_state_digest(meta.state_dict());initial_hash=tensor_state_digest(model.state_dict())
  atomic_torch(a.out/'initial-state.pt',{'model':model.state_dict()});optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
  g=torch.Generator().manual_seed(0);ids=d['all_indices'];updates=0;seen=0
  rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all();run=wandb.init(project='gs-fuse-research-reset',id=RUN_IDS[a.stage],name='volatility-semantic-innovation-full-'+a.stage,mode='offline',dir=str(a.out.resolve()),config=identity,reinit=True);torch.set_rng_state(rng);torch.cuda.set_rng_state_all(crng)
  first=batch(d,ids[:4],device);price.eval();meta.eval()
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   base=price(first['history'],first['minutes']);reference=meta(base,first['metadata'])
   if text is not None:null_check(price,meta,text,first);initial=forward(price,meta,text,first)
   else:initial=reference;reference=base
   if not all(torch.equal(initial[k],reference[k]) for k in ('median','quantiles')):raise ValueError('zero-initialized event head mismatch')
  initial_metric,initial_pred,initial_q=evaluate(price,meta,text,d,ids,device,scale);curves=[{'epoch':0,'updates':0,'train':initial_metric}]
  for epoch in range(1,passes+1):
   model.train();price.eval()
   if text is not None:meta.eval()
   order=torch.randperm(170,generator=g).numpy();norms=[];clips=0;losses=[]
   for start in range(0,170,32):
    if time.monotonic()>=deadline:raise TimeoutError('full event budget expired')
    b=batch(d,ids[order[start:start+32]],device);updates+=1;optimizer.param_groups[0]['lr']=.001*lr_factor(updates);optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):pred=forward(price,meta,text,b);loss,_,_=weighted_parts(pred,b['target'],b['weight'],list(range(6)),scale)
    if not torch.isfinite(loss):raise ValueError('nonfinite full event loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();seen+=len(b['target']);norms.append(float(norm));clips+=float(norm)>1;losses.append(float(loss.detach()))
   row={'epoch':epoch,'updates':updates,'events_seen':seen,'mean_gradient_norm':float(np.mean(norms)),'clipped_fraction':clips/len(norms),'mean_objective':float(np.mean(losses)),'lr':optimizer.param_groups[0]['lr']}
   if epoch%10==0 or epoch==passes:row['train']=evaluate(price,meta,text,d,ids,device,scale)[0]
   curves.append(row);run.log({'epoch':epoch,'objective':row['mean_objective'],'gradient_norm':row['mean_gradient_norm'],**({'fit_mae_20_30_bp':row['train']['mae_20_30_bp']} if 'train' in row else {})},step=epoch)
  if updates!=passes*6 or seen!=passes*170 or tensor_state_digest(price.state_dict())!=price_hash or (text is not None and tensor_state_digest(meta.state_dict())!=meta_hash):raise ValueError('frozen parameters or exposure mismatch')
  if text is not None:
   with torch.autocast('cuda',dtype=torch.bfloat16):null_check(price,meta,text,first)
  final_metrics,final_pred,final_q=evaluate(price,meta,text,d,ids,device,scale)
  if passes==0 and (not np.array_equal(initial_pred,final_pred) or not np.array_equal(initial_q,final_q)):raise ValueError('zero-pass output changed')
  state={'identity':identity,'epoch':passes,'updates':updates,'events_seen':seen,'model':model.state_dict(),'curves':curves,'optimizer':optimizer.state_dict(),'generator_state':g.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all()}
  atomic_torch(a.out/'final.pt',state);saved=torch.load(a.out/'final.pt',map_location='cpu',weights_only=False);model.load_state_dict(saved['model'])
  replay_metrics,replay_pred,replay_q=evaluate(price,meta,text,d,ids,device,scale)
  if not np.allclose(replay_pred,final_pred,atol=1e-5,rtol=1e-6) or not np.allclose(replay_q,final_q,atol=1e-5,rtol=1e-6):raise ValueError('full event reload mismatch')
  np.savez_compressed(a.out/'private-fit-predictions.npz',event_ids=d['event_ids'],release_instants=d['release_instants'],truth=d['targets_bp'],weights=d['weights'],initial=initial_pred,initial_quantiles=initial_q,final=replay_pred,quantiles=replay_q)
  atomic_json(a.out/'learning-curves.json',curves)
  status.update(status='complete',completed_epoch=passes,updates=updates,events_seen=seen,zero_selected_passes=(passes==0),initial_tensor_sha256=initial_hash,
    final_tensor_sha256=tensor_state_digest(saved['model']),price_tensor_sha256=price_hash,metadata_tensor_sha256=meta_hash,selected_checkpoint_reloaded=True,
    replay_max_delta_bp=float(np.max(np.abs(replay_pred-final_pred))),checkpoint_sha256=sha(a.out/'final.pt'),prediction_sha256=sha(a.out/'private-fit-predictions.npz'),
    elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),wandb_run_id=RUN_IDS[a.stage]);atomic_json(a.out/'status.json',status)
  artifact=wandb.Artifact('volatility-semantic-innovation-full-'+a.stage,'model')
  for name in ('identity.json','initial-state.pt','learning-curves.json','status.json','final.pt','private-fit-predictions.npz'):artifact.add_file(str(a.out/name))
  run.log_artifact(artifact)
 except BaseException as e:
  status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e));atomic_json(a.out/'status.json',status)
  if run is not None:run.finish(exit_code=1);run=None
  raise
 finally:
  if run is not None:run.finish()

def inside(root,path):
 root=root.resolve();resolved=path.resolve()
 try:return resolved.relative_to(root).as_posix()
 except ValueError:raise ValueError('freeze component must be inside campaign root')

def freeze(a):
 root=a.campaign_root.resolve();out=a.out.resolve()
 if out.parent!=root or out.exists():raise ValueError('freeze must be new file at campaign root')
 event,audit=load_full_events(a.event_pack,a.event_audit,a.event_pack_sha256,a.event_audit_sha256,committed_sources(a.code_commit))
 specs=(('GlobalPrice',a.global_checkpoint,a.global_status),('LocalPrice',a.local_checkpoint,a.local_status),('Metadata',a.metadata_checkpoint,a.metadata_status),('Text',a.text_checkpoint,a.text_status))
 components={};states={};statuses={}
 for name,path,sp in specs:
  cp_rel=inside(root,path);st_rel=inside(root,sp);status=json.loads(sp.read_text());state=torch.load(path,map_location='cpu',weights_only=False)
  if status['status']!='complete' or status['checkpoint_sha256']!=sha(path) or status['selected_checkpoint_reloaded'] is not True:raise ValueError('incomplete component '+name)
  if name in ('GlobalPrice','LocalPrice'):
   mode='global' if name=='GlobalPrice' else 'local'
   if status['scope']!='full' or status['mode']!=mode or state['identity']['scope']!='full' or state['identity']['mode']!=mode or state['identity']['cache_manifest_sha256']!=FULL_SHA or status['completed_epoch']!=state['epoch'] or status['best_epoch']!=state['epoch'] or tensor_state_digest(state['model'])!=status['selected_tensor_sha256']:raise ValueError('invalid price component '+name)
   if tensor_state_digest(state['best_model'])!=status['selected_tensor_sha256']:raise ValueError('price best/final mismatch')
   for source in ('model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py'):
    if state['identity']['source_sha256'][source]!=sha(ROOT/source):raise ValueError('frozen price source mismatch')
   digest=status['selected_tensor_sha256'];selected=state['epoch']
  else:
   stage='metadata' if name=='Metadata' else 'text';ident=state['identity'];selected=ident['selected_passes']
   if (status['stage']!=stage or ident['stage']!=stage or ident['event_pack_sha256']!=a.event_pack_sha256 or ident['event_audit_sha256']!=a.event_audit_sha256
       or ident['no_development_selection'] is not True or ident['later_development_or_test_opened'] is not False or ident['recipe']!=RECIPE
       or status['completed_epoch']!=selected or state['epoch']!=selected or state['updates']!=selected*6 or status['updates']!=selected*6
       or tensor_state_digest(state['model'])!=status['final_tensor_sha256']):raise ValueError('invalid event component '+name)
   digest=status['final_tensor_sha256']
  components[name]={'checkpoint_path':cp_rel,'checkpoint_sha256':sha(path),'status_path':st_rel,'status_sha256':sha(sp),'selected_epoch':selected,'selected_tensor_sha256':digest}
  states[name]=state;statuses[name]=status
 if states['GlobalPrice']['calibration']!=states['LocalPrice']['calibration'] or states['GlobalPrice']['identity']['initial_parameter_sha256']!=states['LocalPrice']['identity']['initial_parameter_sha256']:
  raise ValueError('full price pair calibration or initialization mismatch')
 for name in ('Metadata','Text'):
  if states[name]['identity']['price_checkpoint_sha256']!=components['LocalPrice']['checkpoint_sha256'] or states[name]['identity']['calibration']!=states['LocalPrice']['calibration'] or states[name]['identity']['metadata_scaler']!=audit['metadata_scaler']:
   raise ValueError('event price/calibration/scaler mismatch '+name)
 if states['Text']['identity']['metadata_checkpoint_sha256']!=components['Metadata']['checkpoint_sha256']:
  raise ValueError('full text/metadata linkage mismatch')
 if states['Metadata']['identity']['source_sha256']!=states['Text']['identity']['source_sha256'] or states['Metadata']['identity']['code_commit']!=states['Text']['identity']['code_commit']:
  raise ValueError('full event source differs across stages')
 if states['Metadata']['identity']['code_commit']!=a.code_commit or states['Metadata']['identity']['source_sha256']!=committed_sources(a.code_commit):
  raise ValueError('freeze source differs from full event stages')
 payload={'schema':'semantic-innovation-full-freeze-v1','status':'complete','campaign_id':'volatility-semantic-innovation-v1','code_commit':a.code_commit,
   'source_sha256':committed_sources(a.code_commit),'event_pack_sha256':a.event_pack_sha256,'event_audit_sha256':a.event_audit_sha256,
   'full_price_cache_manifest_sha256':FULL_SHA,'metadata_scaler':audit['metadata_scaler'],'calibration':states['LocalPrice']['calibration'],
   'components':components,'no_development_selection':True,'later_development_or_test_opened':False,
   'scope':'full original-training price and 170 paragraph events; four frozen models, no later outcomes'}
 with out.open('x') as f:json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
 print(json.dumps({'status':'complete','freeze_sha256':sha(out),'components':{k:v['checkpoint_sha256'] for k,v in components.items()}}))

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 t=sub.add_parser('train');t.add_argument('--stage',choices=('metadata','text'),required=True)
 for key in ('price-checkpoint','price-status','native-price-status','selection-checkpoint','selection-status','event-pack','event-audit','out'):t.add_argument('--'+key,type=Path,required=True)
 for key in ('price-sha256','native-price-status-sha256','selection-checkpoint-sha256','event-pack-sha256','event-audit-sha256','code-commit'):t.add_argument('--'+key,required=True)
 for key in ('metadata-checkpoint','metadata-status','synthetic-status'):t.add_argument('--'+key,type=Path)
 for key in ('metadata-sha256','synthetic-status-sha256'):t.add_argument('--'+key)
 t.add_argument('--budget-seconds',type=int,required=True)
 f=sub.add_parser('freeze')
 for key in ('campaign-root','global-checkpoint','global-status','local-checkpoint','local-status','metadata-checkpoint','metadata-status','text-checkpoint','text-status','event-pack','event-audit','out'):f.add_argument('--'+key,type=Path,required=True)
 for key in ('event-pack-sha256','event-audit-sha256','code-commit'):f.add_argument('--'+key,required=True)
 a=p.parse_args();train(a) if a.action=='train' else freeze(a)
if __name__=='__main__':main()
