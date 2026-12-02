#!/usr/bin/env python3
"""Two-case fit-only joint policy-text intervention; no target or score access.

Original Qwen batch of eight, ordering and padding are reproduced before a fixed
identity gate. Original-training text for batch context and all input fields may
be materialized, including unused inner-development rows; market targets and
development indices/predictions are never loaded. No training is performed.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.encode_fed_qwen_chunks import chunks,sha,last_token_pool
from scripts.encode_fed_qwen_paragraphs import load_certified
from scripts.qwen_input_policy import MODEL_DEFAULT,frame_sequences,validate_tokenizer_policy
from scripts.audit_event_paragraph_interventions import PACK_SHA,FIT_SHA,EVENT_FIELD,make_batches
from scripts.prepare_event_distribution_paragraph import digest_ids
from scripts.run_event_paragraph_interventions import ARMS,TENSORS
from scripts.run_event_distribution_paragraph import tensor_state_digest
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion

REVIEW_SHA='4d591b1169b6d86bf519bf4c7649ba7e1f27def643c20a8040360f138b08e583'
CANDIDATE_SHA='92a2db47be89102bbd11bae430ea222fbf9db0d54a0d2258517060f9a6aeced4'
CANDIDATES=('stmt_20160127a','stmt_20160615a')
PARA_SHA='fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'
PARA_AUDIT_SHA='b4182be9590dc452d60026e2545a2235eab6f962cbf4b6196037c78580fc7b51'
EVENT_AUDIT_SHA='285eb1c0b0a4e26eaa1f86d8df3ef7fb76dcb1a8443738415bab2b11a5c6ec14'
MODEL_MANIFEST_SHA='91da61ede403d81b93eedb3727369bfefd7373e89ff33e99bc35f891433a9874'
ORIGINAL='maintain the target range for the federal funds rate at 1/4 to 1/2 percent'
EDIT='raise the target range for the federal funds rate to 1/2 to 3/4 percent'
CONTROL='keep the target range for the federal funds rate at 1/4 to 1/2 percent'
ATOL=1e-5;RTOL=1e-5;BATCH=8
SOURCES=('scripts/probe_joint_policy_sensitivity.py','scripts/encode_fed_qwen_paragraphs.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','scripts/audit_event_paragraph_interventions.py','scripts/run_event_paragraph_interventions.py','scripts/prepare_event_distribution_inputs.py','scripts/prepare_event_distribution_paragraph.py','scripts/run_event_distribution_paragraph.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')

def save_json(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
def verify_sources(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('commit mismatch')
 result={}
 for name in SOURCES:
  digest=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])).hexdigest()
  if sha(ROOT/name)!=digest:raise ValueError('source differs: '+name)
  result[name]=digest
 for name,pin in (('model/event_distribution_fusion.py','3b9ef777cdb3312f0e48ada0b6486dda121c1b1f6d2678a9729b864641548af0'),('model/prediction_token_transformer.py','4ca79cfc25c7f09564906fae230b9cd39a182676eef16082aebb918eee95c032')):
  if result[name]!=pin:raise ValueError('price/event model source mismatch')
 return result

def make_variants(paragraph,edited):
 if paragraph.count(ORIGINAL)!=1 or paragraph.replace(ORIGINAL,EDIT,1)!=edited:raise ValueError('joint edit differs from fixed grammar')
 return paragraph.replace(ORIGINAL,CONTROL,1)

def expected_batch(global_index,total,batch=BATCH):
 if global_index<0 or global_index>=total or batch!=8:raise ValueError('invalid original index')
 start=(global_index//batch)*batch;stop=min(start+batch,total)
 if stop-start!=8:raise ValueError('original batch contains prefix partial; unsupported candidate')
 return start,stop,global_index-start

def replace_current(current,mask,slots,replacements):
 out=np.array(current,copy=True);slots=np.asarray(slots);rep=np.asarray(replacements)
 if out.ndim!=3 or out.shape[-1]!=1024 or mask.shape!=out.shape[:2] or len(slots)!=len(out) or rep.shape!=(len(out),1024) or not np.isfinite(rep).all():raise ValueError('invalid replacement')
 for i,slot in enumerate(slots):
  if slot<0 or slot>=out.shape[1] or mask[i,slot]:raise ValueError('invalid semantic slot')
  out[i,slot]=rep[i]
 return out

def input_variants(current,mask,slots,encoded_original,joint,keep):
 return {'cached':np.array(current,copy=True),'original':replace_current(current,mask,slots,encoded_original),'joint':replace_current(current,mask,slots,joint),'keep':replace_current(current,mask,slots,keep)}

def token_check(tokenizer,original,edited,control):
 seq=[tokenizer(v,add_special_tokens=False,truncation=False)['input_ids'] for v in (original,edited,control)]
 if any(not x for x in seq):raise ValueError('empty candidate')
 framed=[tokenizer(v,add_special_tokens=True,truncation=False)['input_ids'] for v in (original,edited,control)]
 if any(w!=x+[151643] for x,w in zip(seq,framed)):raise ValueError('framing mismatch')
 return seq,{'content':[len(x) for x in seq],'framed':[len(x) for x in framed],'all_three_equal':len(set(map(len,seq)))==1 and len(set(map(len,framed)))==1}

def run(a):
 import transformers,tokenizers
 from transformers import AutoTokenizer,AutoModel
 import torch.nn.functional as F
 if torch.__version__.split('+')[0]!='2.8.0' or transformers.__version__!='4.56.1' or tokenizers.__version__!='0.22.2':raise ValueError('encoder runtime differs from original')
 start=time.monotonic();deadline=start+a.budget_seconds
 if not 60<=a.budget_seconds<=1800:raise ValueError('budget 60–1800 seconds')
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 source=verify_sources(a.code_commit)
 for path,pin in ((a.review,REVIEW_SHA),(a.candidates,CANDIDATE_SHA),(a.pack,PACK_SHA),(a.event_audit,EVENT_AUDIT_SHA),(a.paragraph_cache/'train.npz',PARA_SHA),(a.paragraph_cache/'aggregate.json',PARA_AUDIT_SHA),(ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json',MODEL_MANIFEST_SHA),(a.states/'receipt.json',a.states_receipt_sha256)):
  if sha(path)!=pin:raise ValueError('input pin mismatch')
 review=json.loads(a.review.read_text())
 if (review.get('schema')!='joint-policy-probe-root-review-v1' or review.get('manifest_sha256')!=CANDIDATE_SHA or tuple(review.get('approved_event_ids',()))!=CANDIDATES or review.get('identity_atol')!=ATOL or review.get('identity_rtol')!=RTOL or review.get('original_batch_size')!=BATCH or review.get('preserve_original_batch_position_and_padding') is not True or review.get('strict_three_way_token_count_equality_required') is not True or review.get('market_outcomes_allowed') is not False or review.get('selection_allowed') is not False or review.get('control')!='replace first maintain with keep; unchanged rate/preposition and all other text'):raise ValueError('root review mismatch')
 candidate=json.loads(a.candidates.read_text());records=candidate['records']
 if tuple(x['event_id'] for x in records)!=CANDIDATES:raise ValueError('fixed candidate mismatch')
 audit=json.loads(a.event_audit.read_text());para_audit=json.loads((a.paragraph_cache/'aggregate.json').read_text());state_audit=json.loads((a.states/'receipt.json').read_text())
 if audit['prepared_npz_sha256']!=PACK_SHA or para_audit['train_npz_sha256']!=PARA_SHA or para_audit['documents']!=170 or para_audit['validation_or_test_opened'] is not False or state_audit['schema']!='event-paragraph-selected-states-v1':raise ValueError('upstream audit mismatch')
 model_manifest=json.loads((ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json').read_text());files={f.relative_to(a.model_dir).as_posix():sha(f) for f in sorted(a.model_dir.rglob('*')) if f.is_file()}
 if model_manifest['revision']!='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3' or files!=model_manifest['model_files_sha256']:raise ValueError('Qwen model mismatch')
 selected=load_certified(a.text_dir,a.paragraph_map,a.map_manifest)
 with np.load(a.paragraph_cache/'train.npz',allow_pickle=False) as z:cache={k:z[k] for k in ('event_ids','chunk_embeddings','doc_offsets','chunk_content_token_counts','chunk_framed_token_counts','paragraph_chunk_offsets')}
 with np.load(a.pack,allow_pickle=False) as z:data={k:z[k] for k in EVENT_FIELD}
 ids=data['event_ids'].astype(str);fit=data['fit_indices']
 if len(fit)!=114 or digest_ids(ids[fit])!=FIT_SHA or not np.array_equal(cache['event_ids'].astype(str),np.array([r['event_id'] for r,_ in selected])):raise ValueError('fit/cache identity mismatch')
 doc_index={r['event_id']:i for i,(r,_) in enumerate(selected)};event_index={v:i for i,v in enumerate(ids)}
 tokenizer=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left');terminal=validate_tokenizer_policy(tokenizer,MODEL_DEFAULT)
 sequences=[];offsets=[0];paragraph_offsets=[0]
 for _,paragraphs in selected:
  for text in paragraphs:
   token=tokenizer(text,add_special_tokens=False,truncation=False)['input_ids'];parts=chunks(token,1024);sequences.extend(parts);paragraph_offsets.append(len(sequences))
  offsets.append(len(sequences))
 full=len(sequences);counts=np.array([len(x) for x in sequences]);cache_offsets=cache['doc_offsets']
 if (not np.array_equal(offsets,cache_offsets) or not np.array_equal(paragraph_offsets,cache['paragraph_chunk_offsets']) or not np.array_equal(counts,cache['chunk_content_token_counts'][:full]) or not np.array_equal(counts+1,cache['chunk_framed_token_counts'][:full])):raise ValueError('original tokenizer/cache alignment mismatch')
 if not np.array_equal(data['doc_offsets'],cache_offsets) or not np.array_equal(data['chunk_embeddings'],cache['chunk_embeddings'][:full]):raise ValueError('event/cache semantic slot alignment mismatch')
 # Candidate identity and fit-only donor contract; text from other original train
 # rows is used solely to reproduce original encoder batch contexts.
 candidates=[]
 for r in records:
  j=doc_index[r['event_id']];row,paragraphs=selected[j];idx=event_index[r['event_id']];slot=int(r['policy_slot']);donor=int(data['donor_indices'][idx])
  if idx not in fit or donor<0 or donor not in fit or ids[donor]!=r['prior_available_fit_statement'] or hashlib.sha256(row['model_text'].encode()).hexdigest()!=r['document_sha256']:raise ValueError('fit candidate identity/prior mismatch')
  if slot<0 or slot>=len(paragraphs) or paragraphs[slot]!=r['original_paragraph']:raise ValueError('candidate slot differs')
  control=make_variants(paragraphs[slot],r['edited_paragraph']);tokens,token_report=token_check(tokenizer,paragraphs[slot],r['edited_paragraph'],control)
  # One paragraph was one original chunk; replacement must preserve that boundary.
  base_offset=int(cache_offsets[j])+slot
  if not np.array_equal(sequences[base_offset],tokens[0]) or len(tokens[0])>1024:raise ValueError('candidate chunk identity mismatch')
  candidates.append({'event_index':idx,'slot':slot,'global_chunk':base_offset,'tokens':tokens,'token_report':token_report})
 # Separate gate before any predictor loading/inference.
 model=AutoModel.from_pretrained(a.model_dir,local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval()
 if model.config.model_type!='qwen3' or model.config.hidden_size!=1024:raise ValueError('Qwen architecture mismatch')
 a.out.mkdir(parents=True,exist_ok=False);save_json(a.out/'status.json',{'status':'identity_gate_running','predictions_computed':False})
 checks=[];replacements=[]
 with torch.inference_mode():
  for cand in candidates:
   if time.monotonic()>=deadline:raise TimeoutError('encoding budget')
   lo,hi,pos=expected_batch(cand['global_chunk'],full);base=[list(x) for x in sequences[lo:hi]]
   def encode(batch):
    framed=frame_sequences(batch,MODEL_DEFAULT,model.config.max_position_embeddings);inputs=tokenizer.pad({'input_ids':framed},padding=True,return_tensors='pt');inputs={k:v.cuda() for k,v in inputs.items()}
    hidden=model(**inputs,use_cache=False).last_hidden_state;v=F.normalize(last_token_pool(hidden,inputs['attention_mask']).float(),p=2,dim=1)
    if not torch.isfinite(v).all():raise ValueError('nonfinite embedding')
    return v[pos].cpu().numpy()
   original=encode(base);cached=cache['chunk_embeddings'][cand['global_chunk']];delta=np.abs(original-cached);ok=bool(np.allclose(original,cached,atol=ATOL,rtol=RTOL))
   check={'candidate_index':len(checks),'batch_start':lo,'batch_size':hi-lo,'batch_position':pos,'max_absolute_error':float(delta.max()),'identity_pass':ok,'tokens':cand['token_report']}
   checks.append(check)
   # Do not encode changed variants or call predictor if identity/token gate fails.
   replacements.append({'original':original,'cached':cached})
 save_json(a.out/'encoding-gate.json',{'candidate_count':len(candidates),'identity_atol':ATOL,'identity_rtol':RTOL,'all_identity_pass':all(c['identity_pass'] for c in checks),'checks':checks,'scope':'original full training text batch-context only; no target or prediction'})
 if not all(c['identity_pass'] for c in checks):save_json(a.out/'status.json',{'status':'identity_gate_failed','predictions_computed':False});return 2
 eligible=[i for i,c in enumerate(candidates) if c['token_report']['all_three_equal']]
 if not eligible:save_json(a.out/'status.json',{'status':'no_token_matched_cases','predictions_computed':False});return 0
 with torch.inference_mode():
  for i in eligible:
   cand=candidates[i];lo,hi,pos=expected_batch(cand['global_chunk'],full);base=[list(x) for x in sequences[lo:hi]]
   for label,tokens in (('joint',cand['tokens'][1]),('keep',cand['tokens'][2])):
    variant=[list(x) for x in base];variant[pos]=tokens;framed=frame_sequences(variant,MODEL_DEFAULT,model.config.max_position_embeddings);inputs=tokenizer.pad({'input_ids':framed},padding=True,return_tensors='pt');inputs={k:v.cuda() for k,v in inputs.items()}
    v=F.normalize(last_token_pool(model(**inputs,use_cache=False).last_hidden_state,inputs['attention_mask']).float(),p=2,dim=1)[pos].cpu().numpy()
    if not np.isfinite(v).all():raise ValueError('nonfinite changed embedding')
    replacements[i][label]=v
 del model;torch.cuda.empty_cache();dev=torch.device('cuda');indexes=np.array([candidates[i]['event_index'] for i in eligible]);slots=np.array([candidates[i]['slot'] for i in eligible]);controls=np.full(len(indexes),-1)
 (cur,cm,ca),(past,pm,pa)=make_batches(data,indexes,slots,controls,'baseline')
 variants=input_variants(cur,cm,slots,np.stack([replacements[i]['original'] for i in eligible]),np.stack([replacements[i]['joint'] for i in eligible]),np.stack([replacements[i]['keep'] for i in eligible]))
 scales=audit['dense_scales'];results={}
 for name,(file_pin,epoch,scale,metadata_only) in ARMS.items():
  item=state_audit['arms'][name];state_path=a.states/(name+'.pt')
  if item['checkpoint_sha256']!=file_pin or item['selected_epoch']!=epoch or item['semantic_scale']!=scale or sha(state_path)!=item['state_sha256']:raise ValueError('selected checkpoint mismatch')
  weights=torch.load(state_path,map_location='cpu',weights_only=True)
  if tensor_state_digest(weights)!=TENSORS[name] or item['tensor_sha256']!=TENSORS[name]:raise ValueError('selected tensor mismatch')
  predictor=JointEarlyFusion(scales['targets'],foundation=DistributionPriceTransformer(scales['targets'])).to(dev);predictor.load_state_dict(weights,strict=True);predictor.eval();results[name]={}
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   for condition,current in variants.items():
    def t(x):return torch.as_tensor(x,device=dev)
    o=predictor(t(data['history'][indexes]/scales['input']),t(data['minutes'][indexes]),t(data['metadata'][indexes]),t(current*scale),t(cm),t(past*scale),t(pm),t(ca),t(pa),metadata_only=metadata_only)
    med=o['median'].float().cpu().numpy();q=o['quantiles'].float().cpu().numpy()
    if not np.isfinite(med).all() or not np.isfinite(q).all() or (np.diff(q,axis=-1)<0).any():raise ValueError('invalid prediction')
    results[name][condition]=(med,q)
  if name in ('metadata','text-std32') and any(not np.array_equal(x,y) for condition in ('cached','joint','keep') for x,y in zip(results[name]['original'],results[name][condition])):raise ValueError('exact invariant failed')
  del predictor,weights
 distance={}
 for label in ('joint','keep'):
  dots=[];l2=[]
  for i in eligible:
   a0=replacements[i]['original'].astype(float);b=replacements[i][label].astype(float);dots.append(float(np.dot(a0,b)/(np.linalg.norm(a0)*np.linalg.norm(b))));l2.append(float(np.linalg.norm(a0-b)))
  distance[label]={'mean_cosine_distance':float(np.mean(1-np.asarray(dots))),'mean_l2':float(np.mean(l2))}
 metrics={}
 for name,condition in results.items():
  metrics[name]={}
  for label in ('cached','joint','keep'):
   dm=np.abs(condition[label][0][:,[3,5]]-condition['original'][0][:,[3,5]]).mean(axis=1);q=condition[label][1][:,[3,5]];q0=condition['original'][1][:,[3,5]];dw=((q[:,:,2]-q[:,:,0])-(q0[:,:,2]-q0[:,:,0])).mean(axis=1)
   metrics[name][label]={'mean_abs_median_delta_bp':float(dm.mean()),'max_abs_median_delta_bp':float(dm.max()),'mean_signed_interval_width_delta_bp':float(dw.mean())}
 private={'event_ids':ids[indexes]}
 for name,conditions in results.items():
  for label,(med,q) in conditions.items():private[name+'_'+label+'_median']=med;private[name+'_'+label+'_quantiles']=q
 np.savez_compressed(a.out/'private-predictions.npz',**private)
 summary={'schema':'joint-policy-sensitivity-v1','status':'complete','candidates':2,'token_matched':len(eligible),'identity_atol':ATOL,'identity_rtol':RTOL,'identity_max_abs':max(x['max_absolute_error'] for x in checks),'embedding_distance':distance,'conditions':metrics,'invariance':'Metadata and TextStd32 exact for median and quantiles','scope':'Exploratory same-fit sensitivity; joint action/target edit, no market outcomes, no expected return direction or forecasting claim.'}
 save_json(a.out/'summary.json',summary)
 receipt={'schema':'joint-policy-sensitivity-receipt-v1','status':'complete','code_commit':a.code_commit,'source_sha256':source,'candidate_manifest_sha256':CANDIDATE_SHA,'root_review_sha256':REVIEW_SHA,'event_pack_sha256':PACK_SHA,'event_audit_sha256':EVENT_AUDIT_SHA,'paragraph_cache_sha256':PARA_SHA,'paragraph_audit_sha256':PARA_AUDIT_SHA,'paragraph_map_sha256':sha(a.paragraph_map),'paragraph_map_manifest_sha256':sha(a.map_manifest),'states_receipt_sha256':a.states_receipt_sha256,'model_manifest_sha256':MODEL_MANIFEST_SHA,'tokenizer_policy':MODEL_DEFAULT,'terminal_token_id':terminal,'identity_atol':ATOL,'identity_rtol':RTOL,'predictions_sha256':sha(a.out/'private-predictions.npz'),'summary_sha256':sha(a.out/'summary.json'),'encoding_gate_sha256':sha(a.out/'encoding-gate.json'),'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'encoder_dtype':'bfloat16','predictor':'FP32 weights, BF16 autocast','transformers':transformers.__version__,'tokenizers':tokenizers.__version__},'training_performed':False,'market_targets_opened':False,'limitations':'Two source-reviewed cases; voting consistency is not economic plausibility or realized surprise. Identity replay uses original training text for batch context.'}
 receipt['wandb_offline_requested']=a.wandb_offline
 save_json(a.out/'receipt.json',receipt);save_json(a.out/'status.json',{'status':'predictions_frozen_tracking_pending' if a.wandb_offline else 'complete','predictions_computed':True,'elapsed_seconds':time.monotonic()-start})
 if a.wandb_offline:
  import wandb
  if wandb.__version__!='0.28.1':raise ValueError('wrong tracking version')
  tracking=wandb.init(project='gs-fuse-research-reset',id='e05joint',name='e05-joint-policy-fit-sensitivity',mode='offline',dir=str(a.out.resolve()),config={'run_type':'inference-only','candidate_count':2,'token_matched':len(eligible),'source_commit':a.code_commit},reinit=True)
  tracking.log({'matched_cases':len(eligible),'text_joint_abs_delta_bp':metrics['text-native']['joint']['mean_abs_median_delta_bp'],'text_keep_abs_delta_bp':metrics['text-native']['keep']['mean_abs_median_delta_bp']})
  artifact=wandb.Artifact('e05-joint-policy-sensitivity','analysis');artifact.add_file(str(a.out/'summary.json'));artifact.add_file(str(a.out/'receipt.json'));tracking.log_artifact(artifact);tracking.finish()
  save_json(a.out/'status.json',{'status':'complete','predictions_computed':True,'wandb_offline_complete':True,'elapsed_seconds':time.monotonic()-start})
 return 0

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('review','candidates','pack','event-audit','paragraph-cache','text-dir','paragraph-map','map-manifest','states','model-dir','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--states-receipt-sha256',required=True);p.add_argument('--code-commit',required=True);p.add_argument('--budget-seconds',type=int,default=900);p.add_argument('--wandb-offline',action='store_true');a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 return run(a)
if __name__=='__main__':sys.exit(main())
