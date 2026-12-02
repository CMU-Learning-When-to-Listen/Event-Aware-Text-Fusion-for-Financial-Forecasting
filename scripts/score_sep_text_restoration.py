#!/usr/bin/env python3
"""Freeze SEP-restored text predictions before reading existing development truth.

The independent campaign reuses the v1 142-event development cohort and
unchanged Global/Local/Metadata/initial predictions, not independent data.
The predict entrypoint never opens the previously scored file or any outcomes.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_sep_text_restoration_full import validate_freeze
from scripts.score_volatility_semantics import (check_prediction_arrays,score_metrics,batch_inputs,block_interval)
from scripts.run_semantic_innovation import tensor_state_digest
from scripts.encode_fed_qwen_chunks import sha
from scripts.encode_sep_text_patch import IDS as TRAIN_IDS
from scripts.prepare_sep_later_development import VAL_IDS, VAL_PATCH_SHA, MODEL_REV, MANIFEST_SHA, SOURCES as LATER_SOURCES

V1_FREEZE='a523b9108552e9136b3078caa8e60f1fd9419020d2e8ae7292fd682f940dc87e'
V1_PRED='8304d0b41046730c5dadab6f7ec6c174f485a2f18eca0284f1f5b46d840ad5d1'
V1_RECEIPT='ecacca47b7c902438192ce7b33de5061ad21ac21fc07083a5cebe93519ec171e'
V1_SCORED='800695d309ab5e37d4541a2ce9051b8dd13dcd39c94f93d0ff4c09e444db9b65'
V1_METRICS='c4e5b3fe93a873f89e33169af11d2a5e12e058ae06e6231f2badab2bc7c28bc6'
V1_FEATURE='642ec7e00a726580fe2bf68ccee743e06a762778da8833e02686f4cd5783543f'
V1_FEATURE_AUDIT='9e7b8d0b5698e447eda2907b03c11af19415591462d9e5dfd3904552a022bba9'
CAMPAIGN='fed-sep-text-restoration-v1'
SOURCES=('scripts/score_sep_text_restoration.py','scripts/score_volatility_semantics.py','scripts/prepare_sep_later_development.py','scripts/prepare_sep_text_bank.py','scripts/encode_sep_text_patch.py','scripts/run_sep_text_restoration_full.py','scripts/run_sep_text_restoration.py','scripts/run_semantic_innovation.py','scripts/run_semantic_innovation_full.py','scripts/prepare_volatility_development_paragraphs.py','scripts/prepare_volatility_development_inputs.py','scripts/run_event_distribution_score.py','scripts/prepare_event_distribution_inputs.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','scripts/run_fed_text_information.py','model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')

def pin(path,digest):
 if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest) or sha(path)!=digest:raise ValueError('file digest mismatch')
def write_new(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def sources(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('commit mismatch')
 result={}
 for name in SOURCES:
  h=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])).hexdigest()
  if sha(ROOT/name)!=h:raise ValueError('uncommitted dependency '+name)
  result[name]=h
 return result

def check_augmented(original,augmented,patched_ids):
 """Check every non-bank array and exact per-document semantic prefixes."""
 if set(original)!=set(augmented) or set(original)-{'chunk_embeddings','doc_offsets'}!=set(augmented)-{'chunk_embeddings','doc_offsets'}:raise ValueError('feature field mismatch')
 for key in original:
  if key not in ('chunk_embeddings','doc_offsets') and (original[key].dtype!=augmented[key].dtype or not np.array_equal(original[key],augmented[key])):raise ValueError('nonsemantic feature changed: '+key)
 ids=original['event_ids'].astype(str);oo=original['doc_offsets'];no=augmented['doc_offsets'];ob=original['chunk_embeddings'];nb=augmented['chunk_embeddings']
 if len(ids)!=312 or len(set(ids))!=312 or oo.shape!=(313,) or no.shape!=(313,) or oo[0]!=0 or no[0]!=0 or oo[-1]!=len(ob) or no[-1]!=len(nb) or (np.diff(oo)<=0).any() or (np.diff(no)<=0).any() or ob.ndim!=2 or nb.ndim!=2 or ob.shape[1:]!=(1024,) or nb.shape[1:]!=(1024,) or ob.dtype!=nb.dtype or not np.isfinite(nb).all() or not np.allclose(np.linalg.norm(nb,axis=1),1,rtol=1e-5,atol=1e-5):raise ValueError('invalid semantic bank')
 patched=set(patched_ids)
 if len(patched)!=20 or not patched<=set(ids):raise ValueError('fixed patched IDs missing')
 changed=[]
 for i,event in enumerate(ids):
  old=ob[oo[i]:oo[i+1]];new=nb[no[i]:no[i+1]]
  if len(new)<len(old) or not np.array_equal(new[:len(old)],old):raise ValueError('original document prefix changed')
  if len(new)>len(old):changed.append(event)
  if event not in patched and len(new)!=len(old):raise ValueError('nonpatched document changed')
 if set(changed)!=patched:raise ValueError('expected patch membership differs')
 return {'appended_documents':len(changed),'appended_chunks':len(nb)-len(ob),'original_prefixes_equal':True,'nonsemantic_fields_equal':True}

def check_expected_banks(features,train,val):
 """Verify 170 frozen train documents and each of the four added val tails."""
 ids=features['event_ids'].astype(str);fo=features['doc_offsets'];fb=features['chunk_embeddings'];to=train['doc_offsets'];tb=train['chunk_embeddings']
 if not np.array_equal(ids[:170],train['event_ids'].astype(str)) or to.shape!=(171,) or to[0]!=0 or to[-1]!=len(tb):raise ValueError('full training bank identity mismatch')
 for i in range(170):
  if not np.array_equal(fb[fo[i]:fo[i+1]],tb[to[i]:to[i+1]]):raise ValueError('full training bank differs')
 vids=val['event_ids'].astype(str);vo=val['doc_offsets'];vb=val['chunk_embeddings'];idx={x:i for i,x in enumerate(vids)}
 if tuple(vids)!=tuple(VAL_IDS) or vo.shape!=(5,) or vo[0]!=0 or vo[-1]!=len(vb):raise ValueError('encoded later bank invalid')
 return idx,vo,vb

def verify_val_tails(original,augmented,val):
 idx,vo,vb=check_expected_banks(augmented, val['train'], val['encoded'])
 ids=augmented['event_ids'].astype(str);oo=original['doc_offsets'];no=augmented['doc_offsets'];new=augmented['chunk_embeddings']
 for i in range(170,312):
  if ids[i] in idx:
   j=idx[ids[i]];start=no[i]+oo[i+1]-oo[i]
   if not np.array_equal(new[start:no[i+1]],vb[vo[j]:vo[j+1]]):raise ValueError('later encoded tail differs')

def v1_predictions(path,receipt_path,base):
 pin(path,V1_PRED);pin(receipt_path,V1_RECEIPT);r=json.loads(receipt_path.read_text())
 if r.get('schema')!='volatility-semantic-frozen-predictions-v1' or r.get('status')!='complete' or r.get('freeze_sha256')!=V1_FREEZE or r.get('prediction_sha256')!=V1_PRED or r.get('development_labels_opened') is not False or r.get('component_tensor_sha256')!={k:v['selected_tensor_sha256'] for k,v in base['components'].items()}:raise ValueError('v1 receipt mismatch')
 with np.load(path,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
 check_prediction_arrays(d);return d

def validate_new_receipt(path,digest,freeze_sha,commit):
 pin(path,digest);r=json.loads(path.read_text())
 if (r.get('schema')!='sep-restored-frozen-predictions-v1' or r.get('campaign_id')!=CAMPAIGN or r.get('status')!='complete' or r.get('freeze_sha256')!=freeze_sha or r.get('code_commit')!=commit or r.get('development_labels_opened') is not False or r.get('v1_prediction_sha256')!=V1_PRED or r.get('replay_price_metadata_exact') is not True or r.get('null_semantics_exact') is not True or r.get('documents')!=142):raise ValueError('new prediction receipt mismatch')
 return r

def score_from_existing_truth(receipt_path,receipt_sha,freeze_sha,commit,predictions,old_scored,old_metrics,out,marker):
 """All validation and exclusive marker precede first prior-outcome access."""
 receipt=validate_new_receipt(receipt_path,receipt_sha,freeze_sha,commit);pin(predictions,receipt['prediction_sha256'])
 with np.load(predictions,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
 check_prediction_arrays(d)
 if d['BodyText'].shape!=(142,6) or d['BodyText_quantiles'].shape!=(142,6,3):raise ValueError('old text predictions invalid')
 if out.exists():raise FileExistsError('score destination exists')
 write_new(marker,{'schema':'sep-restoration-score-marker-v1','status':'started','freeze_sha256':freeze_sha,'prediction_receipt_sha256':receipt_sha})
 # First access to historical scored file is strictly after the marker.
 pin(old_scored,V1_SCORED);pin(old_metrics,V1_METRICS)
 with np.load(old_scored,allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
 if set(old)!=(set(d)-{'BodyText','BodyText_quantiles'})|{'truth'}:raise ValueError('old scored fields mismatch')
 for k in old:
  if k not in ('truth','Text','Text_quantiles') and not np.array_equal(old[k],d[k]):raise ValueError('old and new fixed baseline mismatch: '+k)
 if not np.array_equal(old['Text'],d['BodyText']) or not np.array_equal(old['Text_quantiles'],d['BodyText_quantiles']):raise ValueError('old body forecast mismatch')
 original=json.loads(old_metrics.read_text());constants={k:np.asarray(v,dtype=float) for k,v in original['constants_train_only_bp'].items()}
 y=old['truth'].astype(np.float64);metrics,pairs,decision,risk=score_metrics(y,d,constants)
 err_old=np.abs(y-d['BodyText'])[:,[3,5]].mean(axis=1);err_new=np.abs(y-d['Text'])[:,[3,5]].mean(axis=1)
 pairs['Text_vs_BodyText']={str(k):block_interval(err_old-err_new,d['weights'],d['release_instants'],k) for k in (5,10)}
 def risk_values(q):
  tau=np.array([.1,.5,.9]);res=y[:,:,None]-q;return np.maximum(tau*res,(tau-1)*res).mean(axis=(1,2))
 risk['Text_vs_BodyText']={str(k):block_interval(risk_values(d['BodyText_quantiles'])-risk_values(d['Text_quantiles']),d['weights'],d['release_instants'],k) for k in (5,10)}
 body_result=dict(d,Text=d['BodyText'],Text_quantiles=d['BodyText_quantiles'])
 body_metrics,_,_,_=score_metrics(y,body_result,constants);metrics['BodyText']=body_metrics['Text']
 out.mkdir(parents=True,exist_ok=False);np.savez_compressed(out/'private-scored-predictions.npz',truth=y,**d)
 report={'schema':'sep-restoration-development-metrics-v1','campaign_id':CAMPAIGN,'status':'completed_repeated_development','documents':142,'release_instants':len(set(d['release_instants'].astype(str))),'dates':len(set(d['release_instants'].astype(str).astype('U10'))),'primary':'Text_vs_Metadata','secondary':'Text_vs_BodyText','metrics':metrics,'paired_gain':pairs,'secondary_all6_pinball_gain':risk,'engineering_decision':decision,'freeze_sha256':freeze_sha,'prediction_receipt_sha256':receipt_sha,'old_scored_sha256':V1_SCORED,'private_prediction_sha256':sha(out/'private-scored-predictions.npz'),'scope':'Previously exposed development; no independent confirmation or evidence text is universally uninformative.'}
 write_new(out/'metrics.json',report)

def predict(a):
 from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
 if not 1<=a.budget_seconds<=300 or torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one H200 and 1–300 second budget required')
 source=sources(a.code_commit);f,base,text_state=validate_freeze(a.freeze,a.freeze_sha256,a.event_audit)
 if f['original_v1_freeze_sha256']!=V1_FREEZE:raise ValueError('wrong baseline freeze')
 for name,h in f['source_sha256'].items():
  if sha(ROOT/name)!=h:raise ValueError('freeze source differs: '+name)
 pin(a.old_features,V1_FEATURE);pin(a.old_feature_audit,V1_FEATURE_AUDIT)
 orig_audit=json.loads(a.old_feature_audit.read_text())
 if orig_audit.get('features_sha256')!=V1_FEATURE or orig_audit.get('freeze_sha256')!=V1_FREEZE or orig_audit.get('later_labels_opened') is not False:raise ValueError('old feature audit mismatch')
 pin(a.features,a.features_sha256);pin(a.feature_audit,a.feature_audit_sha256)
 audit=json.loads(a.feature_audit.read_text())
 # The dedicated producer is required to bind additions to the same new freeze.
 if (audit.get('schema')!='sep-restored-development-inputs-v1' or audit.get('status')!='complete' or audit.get('freeze_sha256')!=a.freeze_sha256 or audit.get('features_sha256')!=a.features_sha256 or audit.get('later_labels_opened') is not False
     or audit.get('old_features_sha256')!=V1_FEATURE or audit.get('old_audit_sha256')!=V1_FEATURE_AUDIT or audit.get('original_v1_freeze_sha256')!=V1_FREEZE
     or audit.get('full_train_pack_sha256')!=f['full_event_pack_sha256'] or audit.get('full_train_audit_sha256')!=f['full_event_audit_sha256']
     or tuple(audit.get('train_patched_ids',()))!=tuple(TRAIN_IDS) or tuple(audit.get('development_patched_ids',()))!=tuple(VAL_IDS)
     or audit.get('all_original_prefixes_equal') is not True or audit.get('unpatched_training_equal') is not True or audit.get('unpatched_development_equal') is not True
     or audit.get('train_count')!=170 or audit.get('development_count')!=142 or audit.get('code_commit')!=a.code_commit or audit.get('source_sha256')!={k:source[k] for k in LATER_SOURCES}):raise ValueError('restored feature audit mismatch')
 pin(a.full_patched_pack,f['full_event_pack_sha256']);pin(a.full_patched_audit,f['full_event_audit_sha256']);pin(a.val_encoded,audit['later_encoded_sha256']);pin(a.val_encoded_audit,audit['later_encoded_audit_sha256'])
 val_audit=json.loads(a.val_encoded_audit.read_text())
 if val_audit.get('schema')!='sep-later-patch-encoding-v1' or val_audit.get('status')!='complete' or val_audit.get('freeze_sha256')!=a.freeze_sha256 or val_audit.get('encoded_npz_sha256')!=audit['later_encoded_sha256'] or tuple(val_audit.get('event_ids',()))!=tuple(VAL_IDS) or val_audit.get('later_labels_opened') is not False or val_audit.get('code_commit')!=a.code_commit or val_audit.get('source_sha256')!=audit['source_sha256'] or val_audit.get('source_patch_sha256')!=VAL_PATCH_SHA or val_audit.get('model_revision')!=MODEL_REV or val_audit.get('model_manifest_sha256')!=MANIFEST_SHA or val_audit.get('input_policy')!='model-default-v2':raise ValueError('later encoder audit mismatch')
 with np.load(a.old_features,allow_pickle=False) as z:
  if any(any(w in k.lower() for w in ('target','truth','label')) for k in z.files):raise ValueError('old features contain outcome fields')
  old={k:z[k].copy() for k in z.files}
 with np.load(a.features,allow_pickle=False) as z:
  if any(any(w in k.lower() for w in ('target','truth','label')) for k in z.files):raise ValueError('new features contain outcome fields')
  new={k:z[k].copy() for k in z.files}
 with np.load(a.full_patched_pack,allow_pickle=False) as z:train={k:z[k] for k in ('event_ids','doc_offsets','chunk_embeddings')}
 with np.load(a.val_encoded,allow_pickle=False) as z:val={k:z[k] for k in ('event_ids','doc_offsets','chunk_embeddings')}
 check=check_augmented(old,new,(*TRAIN_IDS,*VAL_IDS));verify_val_tails(old,new,{'train':train,'encoded':val});oldpred=v1_predictions(a.v1_predictions,a.v1_receipt,base);idx=new['eval_indices']
 if not np.array_equal(idx,np.arange(170,312)) or any(not np.array_equal(new[k][idx],oldpred[k]) for k in ('event_ids','release_instants','weights')):raise ValueError('baseline population mismatch')
 dev=torch.device('cuda');base_path=(a.freeze.parent/f['original_v1_freeze_path']).resolve();oldroot=base_path.parent
 ps=torch.load(oldroot/base['components']['LocalPrice']['checkpoint_path'],map_location='cpu',weights_only=False);ms=torch.load(oldroot/base['components']['Metadata']['checkpoint_path'],map_location='cpu',weights_only=False)
 if tensor_state_digest(ps['model'])!=base['components']['LocalPrice']['selected_tensor_sha256'] or tensor_state_digest(ms['model'])!=base['components']['Metadata']['selected_tensor_sha256']:raise ValueError('frozen reference tensor mismatch')
 price=VolatilityPriceTransformer(base['calibration'],'local');price.load_state_dict(ps['model']);price=price.to(dev).eval().requires_grad_(False)
 meta=EventMetadataResidual();meta.load_state_dict(ms['model']);meta=meta.to(dev).eval().requires_grad_(False)
 text=SemanticInnovationResidual();text.load_state_dict(text_state['model']);text=text.to(dev).eval().requires_grad_(False)
 outputs=[];quant=[];baseline=[];baseline_q=[];metadata=[];metadata_q=[];deadline=time.monotonic()+a.budget_seconds
 with torch.inference_mode():
  for start in range(0,len(idx),32):
   if time.monotonic()>=deadline:raise TimeoutError('prediction deadline')
   x,t,m,cur,cm,past,pm,ca,pa=batch_inputs(new,idx[start:start+32],dev)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pr=price(x,t);me=meta(pr,m);te=text(me,m,cur,cm,past,pm,ca,pa,metadata_only=False);null=text(me,m,cur,cm,past,pm,ca,pa,metadata_only=True)
   if not all(torch.equal(null[k],me[k]) for k in ('median','quantiles')):raise ValueError('null semantics not exact')
   for dest,val in ((baseline,pr['median']),(baseline_q,pr['quantiles']),(metadata,me['median']),(metadata_q,me['quantiles']),(outputs,te['median']),(quant,te['quantiles'])):dest.append(val.float().cpu().numpy())
 for name,actual in (('LocalPrice',np.concatenate(baseline)),('LocalPrice_quantiles',np.concatenate(baseline_q)),('Metadata',np.concatenate(metadata)),('Metadata_quantiles',np.concatenate(metadata_q))):
  if not np.array_equal(oldpred[name],actual):raise ValueError('v1 frozen reference replay differs: '+name)
 result=dict(oldpred);result['BodyText']=oldpred['Text'].copy();result['BodyText_quantiles']=oldpred['Text_quantiles'].copy();result['Text']=np.concatenate(outputs);result['Text_quantiles']=np.concatenate(quant);check_prediction_arrays(result)
 if a.out.exists() or not a.out.resolve().is_relative_to(a.freeze.parent.resolve()):raise ValueError('prediction output exists or outside campaign')
 a.out.mkdir(parents=True);np.savez_compressed(a.out/'predictions.npz',**result)
 write_new(a.out/'frozen-predictions.json',{'schema':'sep-restored-frozen-predictions-v1','campaign_id':CAMPAIGN,'status':'complete','code_commit':a.code_commit,'source_sha256':source,'freeze_sha256':a.freeze_sha256,'event_audit_sha256':sha(a.event_audit),'features_sha256':a.features_sha256,'feature_audit_sha256':a.feature_audit_sha256,'full_patched_pack_sha256':f['full_event_pack_sha256'],'val_encoded_sha256':audit['later_encoded_sha256'],'v1_prediction_sha256':V1_PRED,'v1_receipt_sha256':V1_RECEIPT,'prediction_sha256':sha(a.out/'predictions.npz'),'development_labels_opened':False,'replay_price_metadata_exact':True,'null_semantics_exact':True,'input_comparison':check,'documents':142,'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)},'scope':'Repeatedly exposed development; no independent confirmation.'})

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True)
 q=sub.add_parser('predict')
 for k in ('freeze','event-audit','features','feature-audit','old-features','old-feature-audit','full-patched-pack','full-patched-audit','val-encoded','val-encoded-audit','v1-predictions','v1-receipt','out'):q.add_argument('--'+k,type=Path,required=True)
 for k in ('freeze-sha256','features-sha256','feature-audit-sha256','code-commit'):q.add_argument('--'+k,required=True)
 q.add_argument('--budget-seconds',type=int,default=300)
 q=sub.add_parser('score')
 for k in ('freeze','event-audit','predictions','prediction-receipt','old-scored','old-metrics','out'):q.add_argument('--'+k,type=Path,required=True)
 for k in ('freeze-sha256','prediction-receipt-sha256','code-commit'):q.add_argument('--'+k,required=True)
 a=p.parse_args()
 if a.stage=='predict':predict(a);return
 source=sources(a.code_commit);freeze,_,_=validate_freeze(a.freeze,a.freeze_sha256,a.event_audit)
 receipt=validate_new_receipt(a.prediction_receipt,a.prediction_receipt_sha256,a.freeze_sha256,a.code_commit)
 if receipt['source_sha256']!=source:raise ValueError('receipt source changed')
 if not a.out.resolve().is_relative_to(a.freeze.parent.resolve()):raise ValueError('score output outside campaign')
 marker=a.freeze.parent/'sep-restoration-scoring-started.json'
 score_from_existing_truth(a.prediction_receipt,a.prediction_receipt_sha256,a.freeze_sha256,a.code_commit,a.predictions,a.old_scored,a.old_metrics,a.out,marker)
if __name__=='__main__':main()
