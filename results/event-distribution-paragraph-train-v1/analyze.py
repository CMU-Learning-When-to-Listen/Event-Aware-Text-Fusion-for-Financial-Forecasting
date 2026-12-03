#!/usr/bin/env python3
"""Aggregate frozen training-era paragraph runs; no model inference or fitting."""
from __future__ import annotations
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
SOURCE='988d87f09f289dfb6959afa3c71aec433971691c'
FOUNDATION='e10b4b7f4dea5eba6c45d085c7abb65907ad25851bb094930aa417d26f7e99d7'
INITIAL='a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c'
INPUT_PINS={'original_pack':'b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b','original_audit':'242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8','paragraph_pack':'fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd','paragraph_audit':'b4182be9590dc452d60026e2545a2235eab6f962cbf4b6196037c78580fc7b51','dense_manifest':'5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'}
SOURCES=('scripts/run_event_distribution_paragraph.py','scripts/prepare_event_distribution_paragraph.py','scripts/run_event_distribution_adaptation.py','scripts/run_event_distribution_training.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/prepare_calendar_optimization_inputs.py','scripts/prepare_event_distribution_inputs.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py')
ARMS={'Metadata':('metadata',1,'ep170met'),'TextStd32':('text-std32',32,'ep170ts2'),'TextNative':('text-native',1,'ep170tn1')}
PAIRS=(('TextStd32','Metadata'),('TextNative','Metadata'),('TextStd32','TextNative'),('Metadata','Price'),('TextStd32','Price'),('TextNative','Price'))
QUANTILES=np.array([.1,.5,.9])

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def tensor_digest(state):
 h=hashlib.sha256()
 for name,v in sorted(state.items()):
  v=v.detach().cpu().contiguous();h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def group_digest(state,prefix):return tensor_digest({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})

def weighted(values,weights):return float(np.average(np.asarray(values,dtype=np.float64),weights=np.asarray(weights,dtype=np.float64)))

def validate_curves(curves):
 if len(curves)!=201:raise ValueError('expected complete 200-pass curve')
 for epoch,row in enumerate(curves):
  for value in row.values():
   if isinstance(value,(int,float,np.number)) and not isinstance(value,bool) and not np.isfinite(value):raise ValueError('nonfinite curve value')
  if row.get('epoch')!=epoch or row.get('updates')!=epoch*4:raise ValueError('curve epoch/update mismatch')
  check=(epoch%10==0)
  if ('dev_mae_bp' in row)!=check or ('train_mae_bp' in row)!=(check and epoch>0):raise ValueError('fit/dev evaluation schedule mismatch')
  if epoch:
   if row.get('events_seen')!=epoch*114 or row.get('replay_seen')!=epoch*4*2048:raise ValueError('curve exposure mismatch')
   if not isinstance(row.get('mean_gradient_norm'),(int,float)) or not np.isfinite(row['mean_gradient_norm']) or row['mean_gradient_norm']<=0:raise ValueError('invalid gradient norm')
   if not 0<=row['clipped_fraction']<=1:raise ValueError('invalid clipping fraction')

def block_gain(delta,weights,instants,block):
 dates,inv=np.unique(np.asarray(instants).astype(str).astype('U10'),return_inverse=True)
 if len(dates)<block:raise ValueError('too few date clusters')
 num=np.bincount(inv,weights=weights*delta);den=np.bincount(inv,weights=weights)
 if (den<=0).any():raise ValueError('empty date cluster')
 rng=np.random.default_rng(20261128);starts=rng.integers(0,len(dates),size=(2000,int(np.ceil(len(dates)/block))))
 ix=((starts[:,:,None]+np.arange(block))%len(dates)).reshape(2000,-1)[:,:len(dates)]
 draws=num[ix].sum(axis=1)/den[ix].sum(axis=1)
 return {'gain_bp':float(num.sum()/den.sum()),'block_dates':block,'resamples':2000,'ci95_bp':np.quantile(draws,[.025,.975]).tolist()}

def scoring_arrays(truth,median,quantiles,horizons):
 y=np.asarray(truth,dtype=np.float64)[:,horizons];med=np.asarray(median,dtype=np.float64)[:,horizons];q=np.asarray(quantiles,dtype=np.float64)[:,horizons,:]
 if q.shape!=(*y.shape,3) or med.shape!=y.shape or not all(np.isfinite(x).all() for x in (y,med,q)):
  raise ValueError('invalid forecast dimensions or nonfinite values')
 if not np.all(q[:,:,0]<=q[:,:,1]) or not np.all(q[:,:,1]<=q[:,:,2]) or not np.allclose(q[:,:,1],med,rtol=0,atol=0):raise ValueError('unordered quantiles or median mismatch')
 error=y[:,:,None]-q;pin=np.maximum(QUANTILES*error,(QUANTILES-1)*error)
 return {'mae':np.abs(y-med).mean(axis=1),'pinball_mean':pin.mean(axis=(1,2)),
         'pinball_q10':pin[:,:,0].mean(axis=1),'pinball_q50':pin[:,:,1].mean(axis=1),'pinball_q90':pin[:,:,2].mean(axis=1),
         'coverage_80':((y>=q[:,:,0])&(y<=q[:,:,2])).mean(axis=1),'width_80_bp':(q[:,:,2]-q[:,:,0]).mean(axis=1)}

def aggregate_predictions(truth,weights,instants,predictions):
 if len(truth)!=len(weights) or len(weights)!=len(instants) or not np.isfinite(weights).all() or (weights<=0).any():raise ValueError('invalid event weights')
 result={};arrays={}
 for arm,(median,quantile) in predictions.items():
  result[arm]={};arrays[arm]={}
  for group,ix in (('20_30',[3,5]),('all6',list(range(6)))):
   a=scoring_arrays(truth,median,quantile,ix);arrays[arm][group]=a;result[arm][group]={k:weighted(v,weights) for k,v in a.items()}
 comparisons={}
 for candidate,baseline in PAIRS:
  comparisons[candidate+'_vs_'+baseline]={}
  for group in ('20_30','all6'):
   comparisons[candidate+'_vs_'+baseline][group]={}
   for metric in ('mae','pinball_mean'):
    diff=arrays[baseline][group][metric]-arrays[candidate][group][metric]
    comparisons[candidate+'_vs_'+baseline][group][metric]={str(block):block_gain(diff,weights,instants,block) for block in (5,10)}
 return result,comparisons

def source_hashes():
 return {name:hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',SOURCE+':'+name])).hexdigest() for name in SOURCES}

def analyze(mirror,event_pack,event_audit):
 collector=read(mirror/'verification.json')
 if (collector.get('source_commit')!=SOURCE or collector.get('verified_file_sha_count')!=26
     or collector.get('all_remote_local_sha_match') is not True or collector.get('process_exits_all_zero') is not True
     or collector.get('all_paired_fields_exact') is not True or collector.get('matches_original_prepared_dev_fields') is not True):
  raise ValueError('independent collection audit incomplete')
 audit=read(event_audit)
 if audit.get('schema')!='event-distribution-paragraph-inputs-v1' or sha(event_pack)!=audit.get('prepared_npz_sha256') or audit.get('input_sha256')!=INPUT_PINS or audit.get('validation_or_test_opened') is not False or audit.get('original_cross_shared_bar_endpoints')!=0 or audit['proof']['donor_ids_unchanged'] is not True:raise ValueError('prepared input audit mismatch')
 with np.load(event_pack,allow_pickle=False) as z:
  idx=z['dev_indices'];fit=z['fit_indices'];all_ids=z['event_ids'].astype(str);ids=all_ids[idx];instants=z['release_instants'][idx].astype(str);truth=z['targets_bp'][idx].copy();weights=z['weights'][idx].copy()
 if len(fit)!=114 or len(idx)!=56 or len(set(ids))!=56:raise ValueError('input population mismatch')
 for group,index in (('fit',fit),('dev',idx)):
  if hashlib.sha256('\n'.join(all_ids[index]).encode()).hexdigest()!=audit['proof'][group+'_ids_sha256']:raise ValueError('input split ID hash mismatch')
 expected_sources=source_hashes();reference=None;predictions={};runs={};curves_out={};common_ident=None
 for arm,(folder,scale,run_id) in ARMS.items():
  path=mirror/folder;status=read(path/'status.json');ident=read(path/'identity.json');curves=read(path/'learning-curves.json')
  if (status['status']!='complete' or status['completed_epoch']!=200 or status['updates']!=800 or status['events_seen']!=22800 or status['replay_seen']!=1638400
      or status['validation_or_test_opened'] is not False or status['wandb_run_id']!=run_id or status['wandb_version']!='0.28.1'
      or status['selected_checkpoint_reloaded'] is not True or status['selected_replay_max_delta_bp']>1e-5
      or ident['code_commit']!=SOURCE or ident['foundation_mode']!='joint' or ident['foundation_sha256']!=FOUNDATION
      or ident['arm_name']!=arm or ident['semantic_input_scale']!=scale or ident['validation_or_test_opened'] is not False
      or ident['source_sha256']!=expected_sources or ident['event_pack_sha256']!=sha(event_pack) or ident['event_audit_sha256']!=sha(event_audit)):
   raise ValueError('incomplete or mismatched run '+arm)
  for key in ('elapsed_seconds','peak_allocated_bytes','peak_reserved_bytes'):
   if not isinstance(status.get(key),(int,float)) or not np.isfinite(status[key]) or status[key]<=0:raise ValueError('invalid runtime or peak memory '+arm+'/'+key)
  collected=collector['arms'][folder]
  for key in ('completed_epoch','updates','events_seen','replay_seen','best_epoch','initial_tensor_sha256','frozen_base_tensor_sha256','selected_replay_max_delta_bp','elapsed_seconds','peak_allocated_bytes','peak_reserved_bytes'):
   if collected[key]!=status[key]:raise ValueError('independent collector differs from status '+arm+'/'+key)
  if not isinstance(collected.get('runtime'),dict) or not all(k in collected['runtime'] for k in ('gpu','device_memory_bytes','precision','python','torch','cuda')):raise ValueError('missing recorded runtime')
  validate_curves(curves)
  for fname,key in (('epoch-last.pt','checkpoint_sha256'),('initial-state.pt','initial_checkpoint_sha256'),('private-dev-predictions.npz','private_prediction_sha256')):
   if sha(path/fname)!=status[key]:raise ValueError('run file hash mismatch '+arm+'/'+fname)
  initial=torch.load(path/'initial-state.pt',map_location='cpu',weights_only=False)['model']
  state=torch.load(path/'epoch-last.pt',map_location='cpu',weights_only=False)
  if (tensor_digest(initial)!=INITIAL or status['initial_tensor_sha256']!=INITIAL or state['identity']!=ident or state['epoch']!=200
      or state['updates']!=800 or state['events_seen']!=22800 or state['replay_seen']!=1638400 or state['curves']!=curves
      ):raise ValueError('state/curve trajectory mismatch')
  basehash=group_digest(initial,'price.')
  if basehash!=status['frozen_base_tensor_sha256'] or group_digest(state['model'],'price.')!=basehash or group_digest(state['best_model'],'price.')!=basehash:raise ValueError('immutable foundation changed')
  winner=min((row for row in curves if 'dev_mae_bp' in row),key=lambda row:(row['dev_mae_bp'],row['epoch']))
  if winner['epoch']!=status['best_epoch'] or winner['epoch']!=state['best_epoch'] or not np.isclose(winner['dev_mae_bp'],status['best_dev_mae_bp'],rtol=1e-12):raise ValueError('checkpoint selection mismatch')
  with np.load(path/'private-dev-predictions.npz',allow_pickle=False) as z:
   for key,expected in (('event_ids',ids),('release_instants',instants),('truth',truth),('weights',weights)):
    if not np.array_equal(z[key],expected):raise ValueError('paired cohort mismatch '+arm+'/'+key)
   selected=z['selected'].copy();quantile=z['quantiles'].copy();base=(z['initial'].copy(),z['initial_quantiles'].copy())
  if not np.array_equal(selected,state['best_dev_predictions']):raise ValueError('selected prediction mismatch')
  if reference is None:reference=base
  elif not all(np.array_equal(a,b) for a,b in zip(reference,base)):raise ValueError('price baseline mismatch')
  if not np.isclose(weighted(scoring_arrays(truth,selected,quantile,[3,5])['mae'],weights),status['best_dev_mae_bp'],atol=1e-6,rtol=1e-7):raise ValueError('saved MAE mismatch')
  shared={k:ident[k] for k in ('foundation_sha256','foundation_status_sha256','event_pack_sha256','event_audit_sha256','dense_manifest_sha256','recipe','source_sha256')}
  if common_ident is None:common_ident=shared
  elif shared!=common_ident:raise ValueError('arm configuration differs beyond text/scale')
  predictions[arm]=(selected,quantile);curves_out[arm]=curves
  runs[arm]={'selected_pass':status['best_epoch'],'selected_dev_mae_bp':status['best_dev_mae_bp'],'updates':status['updates'],
    'initial_tensor_sha256':status['initial_tensor_sha256'],'foundation_tensor_sha256':basehash,'checkpoint_sha256':status['checkpoint_sha256'],
    'prediction_sha256':status['private_prediction_sha256'],'identity_sha256':sha(path/'identity.json'),'status_sha256':sha(path/'status.json'),
    'selected_replay_max_delta_bp':status['selected_replay_max_delta_bp'],'selected_replay_evidence':'source GPU run receipt; analyzer does not repeat inference',
    'elapsed_seconds':status['elapsed_seconds'],'peak_allocated_bytes':status['peak_allocated_bytes'],'peak_reserved_bytes':status['peak_reserved_bytes'],'runtime':collected['runtime'],'wandb_run_id':run_id}
 predictions['Price']=reference
 results,comparisons=aggregate_predictions(truth,weights.astype(np.float64),instants,predictions)
 return {'schema':'event-distribution-paragraph-train-v1-results','status':'completed_exploratory_inner_development','documents':56,'fit_documents':114,
  'release_dates':len(set(instants.astype('U10'))),'primary':'TextStd32_vs_Metadata / 20_30 / mae; positive gain favors TextStd32',
  'results':results,'paired':comparisons,'runs':runs,'curves':curves_out,
  'limitations':'Same 56 inner-development documents select checkpoints and are scored; repeated development, no independent confirmation or multiplicity adjustment. Risk is secondary; intervals and coverage alone do not establish primary signed-MAE benefit.'},common_ident

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ('mirror','event-pack','event-audit'):p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args();here=Path(__file__).resolve().parent
 for name in ('metrics.json','provenance.json'):
  if (here/name).exists():raise FileExistsError('preserve prior aggregate: '+name)
 result,common=analyze(a.mirror,a.event_pack,a.event_audit)
 (here/'metrics.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
 provenance={'source_commit':SOURCE,'event_pack_sha256':sha(a.event_pack),'event_audit_sha256':sha(a.event_audit),'collection_audit_sha256':sha(a.mirror/'verification.json'),'shared_identity':common,
             'analyzer_sha256':sha(Path(__file__)),'arms':result['runs'],'validation_or_test_opened':False}
 (here/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps({'selected_pass':{a:r['selected_pass'] for a,r in result['runs'].items()},'primary':result['paired']['TextStd32_vs_Metadata']['20_30']['mae']}))
if __name__=='__main__':main()
