#!/usr/bin/env python3
"""Freeze four volatility-semantic forecasts before scoring reused development.

This is a separate repeated-development sensitivity, not independent confirmation.
Prediction reads no outcome file; score checks the completed prediction receipt and
creates an exclusive campaign marker before its first access to isolated labels.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
import math
from scripts.prepare_volatility_development_paragraphs import freeze_gate
from scripts.run_semantic_innovation import tensor_state_digest,sha
from scripts.prepare_event_distribution_inputs import build_chunk_batch
from scripts.run_event_distribution_score import block_interval
from scripts.run_fed_text_information import weighted_median

CAMPAIGN='volatility-semantic-innovation-v1'
LABELS_SHA='18279c1f4a5ba88ab0849e371abaf39d9482ac7bff08cb299c9fbb1e949205c1'
FULL_MANIFEST_SHA='e4a7467c073062107af1b18f5222b2768f302eba0c5c139d7f981d907840a4dc'
FULL_EVENT_SHA='5efa151207eb876f0017e41814def904a89d5328da9f993a01956d13d8039083'
FULL_EVENT_AUDIT_SHA='3348cebae5bd3ea720a1214dac6e1aceafa19a08b08d8781868ef2895ac4aba5'
ARMS=('GlobalPrice','LocalPrice','Metadata','Text')
RISK_INITIALS=('GlobalInitial','LocalInitial')
SOURCES=('scripts/score_volatility_semantics.py','scripts/prepare_volatility_development_inputs.py','scripts/prepare_volatility_development_paragraphs.py','scripts/prepare_volatility_full_events.py',
         'scripts/run_semantic_innovation.py','scripts/run_semantic_innovation_full.py','scripts/run_volatility_price.py',
         'scripts/prepare_event_distribution_inputs.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','scripts/run_event_distribution_score.py','scripts/run_fed_text_information.py',
         'model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')

def pin(path,digest):
 if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest) or sha(path)!=digest:raise ValueError('file hash mismatch')
def dump_new(path,obj):
 with path.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def source_hashes(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('exact source commit required')
 hashes={}
 for name in SOURCES:
  digest=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])).hexdigest()
  if sha(ROOT/name)!=digest:raise ValueError('source differs from committed bytes: '+name)
  hashes[name]=digest
 return hashes

def checked_freeze(path,pin_value,event_audit):
 f=freeze_gate(path,pin_value,event_audit)
 if (f.get('campaign_id')!=CAMPAIGN or f.get('full_price_cache_manifest_sha256')!=FULL_MANIFEST_SHA
     or f.get('event_pack_sha256')!=FULL_EVENT_SHA or f.get('event_audit_sha256')!=FULL_EVENT_AUDIT_SHA
     or f.get('no_development_selection') is not True or f.get('later_development_or_test_opened') is not False):raise ValueError('freeze contract mismatch')
 states={}
 for name in ARMS:
  component=f['components'][name];state=torch.load(path.parent/component['checkpoint_path'],map_location='cpu',weights_only=False)
  if tensor_state_digest(state['model'])!=component['selected_tensor_sha256'] or state['epoch']!=component['selected_epoch']:raise ValueError('frozen component tensor mismatch '+name)
  states[name]=state
 for name,mode in (('GlobalPrice','global'),('LocalPrice','local')):
  ident=states[name]['identity']
  if ident.get('scope')!='full' or ident.get('mode')!=mode or ident.get('cache_manifest_sha256')!=FULL_MANIFEST_SHA or states[name]['calibration']!=f['calibration']:
   raise ValueError('frozen price identity mismatch')
 for name,stage in (('Metadata','metadata'),('Text','text')):
  ident=states[name]['identity']
  if (ident.get('stage')!=stage or ident.get('event_pack_sha256')!=FULL_EVENT_SHA or ident.get('event_audit_sha256')!=FULL_EVENT_AUDIT_SHA
      or ident.get('price_checkpoint_sha256')!=f['components']['LocalPrice']['checkpoint_sha256'] or ident.get('metadata_scaler')!=f['metadata_scaler']
      or ident.get('calibration')!=f['calibration'] or ident.get('no_development_selection') is not True):raise ValueError('frozen event identity mismatch')
 if states['Text']['identity'].get('metadata_checkpoint_sha256')!=f['components']['Metadata']['checkpoint_sha256']:raise ValueError('frozen metadata/text link mismatch')
 for name,digest in f['source_sha256'].items():
  if sha(ROOT/name)!=digest:raise ValueError('frozen source changed: '+name)
 return f,states

def check_prediction_arrays(d):
 ids=np.asarray(d['event_ids']).astype(str);instants=np.asarray(d['release_instants']).astype(str);w=np.asarray(d['weights'])
 if ids.shape!=(142,) or len(set(ids))!=142 or instants.shape!=(142,) or w.shape!=(142,) or not np.isfinite(w).all() or (w<=0).any():raise ValueError('invalid frozen prediction population')
 _,inverse,counts=np.unique(instants,return_inverse=True,return_counts=True)
 if not np.allclose(w,1/counts[inverse],rtol=1e-6,atol=1e-7):raise ValueError('weights differ from eligible instant counts')
 for name in (*ARMS,*RISK_INITIALS):
  p=np.asarray(d[name]);q=np.asarray(d[name+'_quantiles'])
  if p.shape!=(142,6) or q.shape!=(142,6,3) or not np.isfinite(p).all() or not np.isfinite(q).all() or (np.diff(q,axis=-1)<0).any() or not np.array_equal(q[...,1],p):raise ValueError('invalid prediction '+name)

def score_metrics(y,d,constants):
 y=np.asarray(y,dtype=np.float64);weights=np.asarray(d['weights'],dtype=np.float64);instants=d['release_instants']
 if y.shape!=(142,6) or not np.isfinite(y).all():raise ValueError('invalid six-horizon truth')
 metrics={};errors={};risk_errors={}
 for name in (*ARMS,*RISK_INITIALS,*constants):
  pred=np.asarray(d[name],dtype=np.float64) if name in (*ARMS,*RISK_INITIALS) else np.broadcast_to(np.asarray(constants[name],dtype=np.float64),y.shape)
  if pred.shape!=y.shape or not np.isfinite(pred).all():raise ValueError('invalid forecast '+name)
  err=np.abs(y-pred);errors[name]=err[:,[3,5]].mean(axis=1);h=np.average(err,axis=0,weights=weights)
  entry={'mae_20_30_bp':float(h[[3,5]].mean()),'mae_all6_bp':float(h.mean()),'mae_by_horizon_bp':{str(5*(i+1)):float(v) for i,v in enumerate(h)}}
  if name in (*ARMS,*RISK_INITIALS):
   q=np.asarray(d[name+'_quantiles'],dtype=np.float64);residual=y[:,:,None]-q;taus=np.array([.1,.5,.9]);loss=np.maximum(taus*residual,(taus-1)*residual)
   risk_errors[name]=loss.mean(axis=(1,2))
   entry['pinball_mean_all6_bp']=float(np.average(loss.mean(axis=(1,2)),weights=weights));entry['pinball_mean_20_30_bp']=float(np.average(loss[:,[3,5],:].mean(axis=(1,2)),weights=weights))
   entry['pinball_by_quantile_all6_bp']={str(t):float(np.average(loss[:,:,i].mean(axis=1),weights=weights)) for i,t in enumerate(taus)}
   for label,ix in (('all6',list(range(6))),('20_30',[3,5])):
    entry['coverage80_'+label]=float(np.average(((y[:,ix]>=q[:,ix,0])&(y[:,ix]<=q[:,ix,2])).mean(axis=1),weights=weights))
    entry['width80_'+label+'_bp']=float(np.average((q[:,ix,2]-q[:,ix,0]).mean(axis=1),weights=weights))
  metrics[name]=entry
 pairs=[('Text','Metadata'),('Text','LocalPrice'),('Metadata','LocalPrice'),('LocalPrice','GlobalPrice')]
 pairs += [(name,b) for name in ARMS for b in constants]
 paired={candidate+'_vs_'+base:{str(block):block_interval(errors[base]-errors[candidate],weights,instants,block) for block in (5,10)} for candidate,base in pairs}
 risk_pairs=(('LocalPrice','LocalInitial'),('LocalPrice','GlobalPrice'),('Text','Metadata'))
 risk_paired={candidate+'_vs_'+base:{str(block):block_interval(risk_errors[base]-risk_errors[candidate],weights,instants,block) for block in (5,10)} for candidate,base in risk_pairs}
 primary=paired['Text_vs_Metadata'];threshold=.05*metrics['Metadata']['mae_20_30_bp'];observed=primary['5']['gain_bp']
 decision={'required_relative_gain':.05,'required_absolute_gain_bp':threshold,'gain_bp':observed,
           'passes_5pct_and_both_ci_lower_above_zero':bool(observed>=threshold and all(primary[str(b)]['ci95_bp'][0]>0 for b in (5,10))),
           'text_metadata_predictions_exactly_equal':bool(np.array_equal(d['Text'],d['Metadata'])),
           'equality_interpretation':'When exact predictions agree, zero gain and a zero-width interval are algebraic consequences, not evidence that all text lacks information.',
           'interpretation':'engineering threshold on previously exposed development; never independent confirmation'}
 return metrics,paired,decision,risk_paired

def training_constants(manifest_path,returns_path,event_pack,freeze):
 pin(manifest_path,FULL_MANIFEST_SHA);m=json.loads(manifest_path.read_text())
 if m.get('schema')!='event-distribution-full-refit-inputs-v1' or m.get('retained_windows')!=205201:raise ValueError('full training price manifest mismatch')
 desc=m['arrays']['returns'];pin(returns_path,desc['sha256']);values=np.load(returns_path,mmap_mode='r',allow_pickle=False)
 if values.shape!=(205201,6) or not np.isfinite(values).all():raise ValueError('full training price target array mismatch')
 pin(event_pack,FULL_EVENT_SHA)
 with np.load(event_pack,allow_pickle=False) as z:
  y=z['targets_bp'].copy();weights=z['weights'].copy();indices=z['all_indices'].copy()
 if y.shape!=(170,6) or not np.array_equal(indices,np.arange(170)) or not np.isfinite(y).all() or (weights<=0).any():raise ValueError('full event train target mismatch')
 return {'Persistence':np.zeros(6),'FullPriceMedian':np.median(values,axis=0),'EventWeightedMedian':weighted_median(y,weights)}

def checked_features(features,audit_file,feature_sha,audit_sha,freeze_sha,event_audit_sha):
 from scripts.prepare_volatility_development_inputs import OLD_FEATURES,OLD_AUDIT,OLD_FREEZE,SUPPORT_SHA
 pin(features,feature_sha);pin(audit_file,audit_sha);audit=json.loads(audit_file.read_text())
 if (audit.get('schema')!='volatility-development-inputs-v1' or audit.get('status')!='complete' or audit.get('freeze_sha256')!=freeze_sha
     or audit.get('features_sha256')!=feature_sha or audit.get('full_event_audit_sha256')!=event_audit_sha
     or audit.get('full_price_manifest_sha256')!=FULL_MANIFEST_SHA or audit.get('full_price_support_guard_sha256')!=SUPPORT_SHA
     or audit.get('full_price_training_and_development_support_disjoint') is not True or audit.get('source_event_train_development_shared_support_endpoints')!=0
     or audit.get('old_features_sha256')!=OLD_FEATURES or audit.get('old_audit_sha256')!=OLD_AUDIT or audit.get('old_freeze_sha256')!=OLD_FREEZE
     or audit.get('train_count')!=170 or audit.get('development_count')!=142 or audit.get('excluded_development')!=7 or audit.get('later_labels_opened') is not False):raise ValueError('development feature audit mismatch')
 expected_sources={'scripts/prepare_volatility_development_inputs.py','scripts/prepare_volatility_development_paragraphs.py'}
 if set(audit.get('source_sha256',{}))!=expected_sources:raise ValueError('feature source set mismatch')
 for name,digest in audit['source_sha256'].items():
  if sha(ROOT/name)!=digest:raise ValueError('feature preparation source changed')
 with np.load(features,allow_pickle=False) as z:
  if any(any(word in k.lower() for word in ('target','truth','label')) for k in z.files):raise ValueError('outcome field in feature file')
  d={k:z[k].copy() for k in z.files}
 fields={'history','minutes','metadata','weights','chunk_embeddings','doc_offsets','donor_indices','current_age','past_age','event_ids','release_instants','eval_indices'}
 if set(d)!=fields or d['history'].shape!=(312,4,35) or d['minutes'].shape!=(312,35) or d['metadata'].shape!=(312,15) or not np.array_equal(d['eval_indices'],np.arange(170,312)):
  raise ValueError('feature population/schema mismatch')
 if len(set(d['event_ids'].astype(str)))!=312 or any(not np.isfinite(d[k]).all() for k in ('history','minutes','metadata','weights','chunk_embeddings','current_age','past_age')):raise ValueError('nonfinite or duplicate feature inputs')
 offsets=d['doc_offsets'];donors=d['donor_indices'];bank=d['chunk_embeddings']
 if offsets.shape!=(313,) or offsets[0]!=0 or offsets[-1]!=len(bank) or (np.diff(offsets)<=0).any() or bank.ndim!=2 or bank.shape[1]!=1024 or donors.shape!=(312,) or (donors< -1).any() or (donors>=312).any():raise ValueError('invalid ragged feature bank')
 if not np.allclose(np.linalg.norm(bank,axis=1),1,rtol=1e-5,atol=1e-5):raise ValueError('paragraph embeddings are not unit-normalized')
 if d['current_age'].shape!=(312,) or d['past_age'].shape!=(312,) or (d['current_age']<0).any() or (d['past_age']<0).any():raise ValueError('invalid paragraph ages')
 from pandas import to_datetime
 times=to_datetime(d['release_instants'].astype(str),utc=True).asi8
 if any(j>=0 and times[j]>=times[i] for i,j in enumerate(donors)):raise ValueError('donor is not strictly earlier')
 return d,audit

def batch_inputs(d,indices,device):
 groups=build_chunk_batch(d['chunk_embeddings'],d['doc_offsets'],d['donor_indices'],d['current_age'],d['past_age'],indices)
 (cur,cmask,cage),(past,pmask,page)=tuple(tuple(torch.as_tensor(v,device=device) for v in group) for group in groups)
 return (torch.as_tensor(d['history'][indices],device=device,dtype=torch.float32),torch.as_tensor(d['minutes'][indices],device=device,dtype=torch.float32),
         torch.as_tensor(d['metadata'][indices],device=device,dtype=torch.float32),cur,cmask,past,pmask,cage,page)

def initial_quantiles(calibration,mode,ratio):
 # Mirror the BF16 zero-head softplus/division before float32 calibrated scaling.
 factor=F.softplus(torch.zeros((),device=ratio.device,dtype=torch.bfloat16))/math.log(2.)
 width=factor*torch.as_tensor(calibration['width_scales'][mode],device=ratio.device,dtype=torch.float32)[None,:,:]*ratio.float()[:,None,None]
 zero=torch.zeros_like(width[...,0])
 return zero,torch.stack((-width[...,0],zero,width[...,1]),-1)

def predict(a):
 from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
 if not 1<=a.budget_seconds<=300:raise ValueError('prediction budget must be 1–300 seconds')
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 source=source_hashes(a.code_commit);freeze,states=checked_freeze(a.freeze,a.freeze_sha256,a.event_audit)
 d,audit=checked_features(a.features,a.audit,a.features_sha256,a.audit_sha256,a.freeze_sha256,sha(a.event_audit))
 if a.out.exists():raise FileExistsError('prediction output exists')
 if not a.out.resolve().is_relative_to(a.freeze.parent.resolve()):raise ValueError('prediction output outside frozen campaign')
 deadline=time.monotonic()+a.budget_seconds;device=torch.device('cuda');models={}
 for name,mode in (('GlobalPrice','global'),('LocalPrice','local')):
  model=VolatilityPriceTransformer(freeze['calibration'],mode=mode);model.load_state_dict(states[name]['model'],strict=True);models[name]=model.to(device).eval()
 meta=EventMetadataResidual();meta.load_state_dict(states['Metadata']['model'],strict=True);meta=meta.to(device).eval()
 text=SemanticInnovationResidual();text.load_state_dict(states['Text']['model'],strict=True);text=text.to(device).eval()
 for model in (*models.values(),meta,text):model.requires_grad_(False)
 points={k:[] for k in (*ARMS,*RISK_INITIALS)};quantiles={k:[] for k in (*ARMS,*RISK_INITIALS)};idx=d['eval_indices']
 with torch.inference_mode():
  for start in range(0,len(idx),32):
   if time.monotonic()>=deadline:raise TimeoutError('prediction budget expired')
   x,t,metadata,cur,cm,past,pm,ca,pa=batch_inputs(d,idx[start:start+32],device)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    global_result=models['GlobalPrice'](x,t);local_result=models['LocalPrice'](x,t);metadata_result=meta(local_result,metadata)
    text_result=text(metadata_result,metadata,cur,cm,past,pm,ca,pa,metadata_only=False)
    null=text(metadata_result,metadata,cur,cm,past,pm,ca,pa,metadata_only=True)
   for mode,name,result in (('global','GlobalInitial',global_result),('local','LocalInitial',local_result)):
    zero,initial_q=initial_quantiles(freeze['calibration'],mode,result['scale_ratio']);points[name].append(zero.cpu().numpy());quantiles[name].append(initial_q.cpu().numpy())
   if not all(torch.equal(null[k],metadata_result[k]) for k in ('median','quantiles')):raise ValueError('semantic null differs from metadata')
   for name,result in (('GlobalPrice',global_result),('LocalPrice',local_result),('Metadata',metadata_result),('Text',text_result)):
    points[name].append(result['median'].float().cpu().numpy());quantiles[name].append(result['quantiles'].float().cpu().numpy())
 if time.monotonic()>=deadline:raise TimeoutError('prediction budget expired before receipt')
 result={'event_ids':d['event_ids'][idx],'release_instants':d['release_instants'][idx],'weights':d['weights'][idx]}
 result.update({k:np.concatenate(v) for k,v in points.items()});result.update({k+'_quantiles':np.concatenate(v) for k,v in quantiles.items()})
 check_prediction_arrays(result);a.out.mkdir(parents=True,exist_ok=False);np.savez_compressed(a.out/'predictions.npz',**result)
 dump_new(a.out/'frozen-predictions.json',{'schema':'volatility-semantic-frozen-predictions-v1','campaign_id':CAMPAIGN,'status':'complete',
  'freeze_sha256':a.freeze_sha256,'event_audit_sha256':sha(a.event_audit),'features_sha256':a.features_sha256,'feature_audit_sha256':a.audit_sha256,
  'prediction_sha256':sha(a.out/'predictions.npz'),'labels_sha256':LABELS_SHA,'code_commit':a.code_commit,'source_sha256':source,
  'component_tensor_sha256':{k:freeze['components'][k]['selected_tensor_sha256'] for k in ARMS},'null_semantics_exact':True,'development_labels_opened':False,
  'documents':142,'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)},'scope':'previously exposed development, not independent confirmation'})

def checked_prediction_receipt(path,pin_value,freeze_sha,freeze,code_commit):
 pin(path,pin_value);receipt=json.loads(path.read_text());source=source_hashes(code_commit)
 if (receipt.get('schema')!='volatility-semantic-frozen-predictions-v1' or receipt.get('campaign_id')!=CAMPAIGN or receipt.get('status')!='complete'
     or receipt.get('freeze_sha256')!=freeze_sha or receipt.get('labels_sha256')!=LABELS_SHA or receipt.get('documents')!=142
     or receipt.get('code_commit')!=code_commit or receipt.get('source_sha256')!=source or receipt.get('null_semantics_exact') is not True
     or receipt.get('development_labels_opened') is not False or receipt.get('component_tensor_sha256')!={k:freeze['components'][k]['selected_tensor_sha256'] for k in ARMS}):
  raise ValueError('prediction receipt not frozen with matching source')
 return receipt

def score(a):
 freeze,_=checked_freeze(a.freeze,a.freeze_sha256,a.event_audit)
 receipt=checked_prediction_receipt(a.predictions/'frozen-predictions.json',a.predictions_receipt_sha256,a.freeze_sha256,freeze,a.code_commit)
 pin(a.predictions/'predictions.npz',receipt['prediction_sha256'])
 with np.load(a.predictions/'predictions.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
 check_prediction_arrays(d)
 if a.out.exists() or not a.out.resolve().is_relative_to(a.freeze.parent.resolve()):raise ValueError('score output exists or is outside campaign')
 constants=training_constants(a.price_manifest,a.full_returns,a.full_events,freeze)
 marker={'campaign_id':CAMPAIGN,'status':'started','freeze_sha256':a.freeze_sha256,'predictions_receipt_sha256':a.predictions_receipt_sha256}
 dump_new(a.freeze.parent/'development-scoring-started.json',marker)
 a.out.mkdir(parents=True,exist_ok=False);dump_new(a.out/'scoring-started.json',marker)
 # The scorer's first isolated-label access occurs only after all freeze/prediction checks and the exclusive marker.
 pin(a.labels,LABELS_SHA)
 with np.load(a.labels,allow_pickle=False) as z:all_ids=z['event_ids'].astype(str);all_y=z['truth'].copy()
 if len(all_ids)!=149 or len(set(all_ids))!=149 or all_y.shape!=(149,6) or not np.isfinite(all_y).all():raise ValueError('invalid 149-label source')
 lookup={key:i for i,key in enumerate(all_ids)};ids=d['event_ids'].astype(str)
 if len(set(ids))!=142 or not set(ids)<=set(lookup):raise ValueError('eligible outcome IDs mismatch')
 ix=np.asarray([lookup[key] for key in ids]);
 if not np.all(np.diff(ix)>0):raise ValueError('eligible 142 order differs from pinned 149 labels')
 y=all_y[ix];metrics,paired,decision,risk_paired=score_metrics(y,d,constants)
 np.savez_compressed(a.out/'private-scored-predictions.npz',truth=y,**d)
 dump_new(a.out/'metrics.json',{'schema':'volatility-semantic-development-metrics-v1','campaign_id':CAMPAIGN,'status':'completed_repeated_development',
   'documents':142,'release_instants':len(set(d['release_instants'].astype(str))),'dates':len(set(d['release_instants'].astype(str).astype('U10'))),
   'metrics':metrics,'paired_gain':paired,'secondary_all6_pinball_gain':risk_paired,'primary':'Text_vs_Metadata','engineering_decision':decision,
   'freeze_sha256':a.freeze_sha256,'predictions_receipt_sha256':a.predictions_receipt_sha256,'private_prediction_sha256':sha(a.out/'private-scored-predictions.npz'),
   'constants_train_only_bp':{k:v.tolist() for k,v in constants.items()},'uncertainty':'2000 circular date-block percentile resamples, 5/10-date blocks, fixed seed; no multiplicity adjustment',
   'limitations':'Repeatedly exposed development, not independent confirmation. Engineering threshold is not proof of generalization, information quality, or trading profit.'})

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True);pred=sub.add_parser('predict');sc=sub.add_parser('score')
 for parser in (pred,sc):
  for k in ('freeze','event-audit','out'):parser.add_argument('--'+k,type=Path,required=True)
  for k in ('freeze-sha256','code-commit'):parser.add_argument('--'+k,required=True)
 for k in ('features','audit'):pred.add_argument('--'+k,type=Path,required=True)
 for k in ('features-sha256','audit-sha256'):pred.add_argument('--'+k,required=True)
 pred.add_argument('--budget-seconds',type=int,default=300)
 for k in ('predictions','labels','price-manifest','full-returns','full-events'):sc.add_argument('--'+k,type=Path,required=True)
 sc.add_argument('--predictions-receipt-sha256',required=True)
 a=p.parse_args();return predict(a) if a.stage=='predict' else score(a)
if __name__=='__main__':main()
