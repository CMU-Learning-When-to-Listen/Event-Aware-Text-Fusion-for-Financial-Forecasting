#!/usr/bin/env python3
"""Freeze-gated SEP additions to the previously exposed 142 development inputs.

All file reads of later SEP text, development features and encoded additions
occur only after validation of the new full-text and original v1 freezes. No
outcome file is opened. This is repeated development, not confirmation.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
import torch
from scripts.encode_fed_qwen_chunks import sha,chunks,last_token_pool
from scripts.qwen_input_policy import MODEL_DEFAULT,frame_sequences,validate_tokenizer_policy
from scripts.run_sep_text_restoration_full import validate_freeze
from scripts.run_semantic_innovation import tensor_state_digest
from scripts.prepare_sep_text_bank import array_digest
from scripts.encode_sep_text_patch import IDS as TRAIN_IDS
ROOT=Path(__file__).resolve().parents[1]
VAL_PATCH_SHA='2bc75c4486a97902981d90d9f49f8861f3462b21d0539533459ed4be34928609'
VAL_IDS=('min_20190619','min_20190918','min_20191211','min_20200916')
V1_FREEZE_SHA='a523b9108552e9136b3078caa8e60f1fd9419020d2e8ae7292fd682f940dc87e'
V1_EVENT_AUDIT_SHA='3348cebae5bd3ea720a1214dac6e1aceafa19a08b08d8781868ef2895ac4aba5'
OLD_FEATURE_SHA='642ec7e00a726580fe2bf68ccee743e06a762778da8833e02686f4cd5783543f'
OLD_AUDIT_SHA='9e7b8d0b5698e447eda2907b03c11af19415591462d9e5dfd3904552a022bba9'
MODEL_REV='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
MANIFEST_SHA='91da61ede403d81b93eedb3727369bfefd7373e89ff33e99bc35f891433a9874'
SOURCES=('scripts/prepare_sep_later_development.py','scripts/prepare_sep_text_bank.py','scripts/encode_sep_text_patch.py','scripts/prepare_volatility_development_paragraphs.py','scripts/run_sep_text_restoration_full.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','scripts/run_semantic_innovation.py','model/volatility_innovation.py','model/prediction_token_transformer.py')

def pin(path,digest):
 if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest) or sha(path)!=digest:raise ValueError('hash mismatch')
def checked_freezes(path,digest,event_audit):
 """Validate both complete freezes before any later text or feature access."""
 pin(event_audit,V1_EVENT_AUDIT_SHA)
 f,v1,_=validate_freeze(path,digest,event_audit)
 if f.get('original_v1_freeze_sha256')!=V1_FREEZE_SHA or v1.get('campaign_id')!='volatility-semantic-innovation-v1' or v1.get('no_development_selection') is not True or v1.get('later_development_or_test_opened') is not False:raise ValueError('v1 freeze invalid')
 return f,v1

def committed(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('commit mismatch')
 hashes={}
 for name in SOURCES:
  h=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])).hexdigest()
  if sha(ROOT/name)!=h:raise ValueError('source differs from commit: '+name)
  hashes[name]=h
 return hashes

def val_patch(path):
 pin(path,VAL_PATCH_SHA);rows=[json.loads(x) for x in path.read_text().splitlines()]
 if tuple(r['event_id'] for r in rows)!=VAL_IDS:raise ValueError('later patch IDs mismatch')
 for r in rows:
  if r.get('schema')!='fed-sep-restoration-private-v1' or r.get('split')!='val' or r.get('append_only') is not True or not r.get('official_linked_sep_url','').startswith('https://www.federalreserve.gov/') or r.get('weighted_prose_pdf_5gram_recall',0)<.9:raise ValueError('later patch provenance mismatch')
  for s in r['segments']:
   if s['kind'] not in ('heading','paragraph','table_row') or hashlib.sha256(s['text'].encode()).hexdigest()!=s['sha256']:raise ValueError('segment mismatch')
   if s['kind']=='paragraph' and s['words']>=12 and s['pdf_5gram_recall']<.5:raise ValueError('paragraph consistency')
   if s['kind']=='table_row' and s['pdf_token_membership']<.85:raise ValueError('table consistency')
 return rows

def encode(a):
 checked_freezes(a.freeze,a.freeze_sha256,a.event_audit);sources=committed(a.code_commit)
 if a.out.exists():raise FileExistsError(a.out)
 rows=val_patch(a.patch)
 pin(a.val_text,'b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be')
 selected={}
 with a.val_text.open('rb') as inp:
  for line in inp:
   match=re.search(rb'"event_id"\s*:\s*"([^"\\]+)"',line)
   if not match:raise ValueError('text record missing ID')
   key=match.group(1).decode('ascii')
   if key in VAL_IDS:
    if key in selected:raise ValueError('duplicate val ID')
    selected[key]=json.loads(line)
 if set(selected)!=set(VAL_IDS):raise ValueError('val text membership')
 for row in rows:
  text=selected[row['event_id']]['model_text']
  if hashlib.sha256(text.encode()).hexdigest()!=row['original_model_text_sha256']:raise ValueError('original body mismatch')
 manifest=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json';pin(manifest,MANIFEST_SHA);m=json.loads(manifest.read_text());files={f.relative_to(a.model_dir).as_posix():sha(f) for f in sorted(a.model_dir.rglob('*')) if f.is_file()}
 if m['revision']!=MODEL_REV or files!=m['model_files_sha256']:raise ValueError('model mismatch')
 from transformers import AutoTokenizer,AutoModel
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left');terminal=validate_tokenizer_policy(tok,MODEL_DEFAULT)
 model=AutoModel.from_pretrained(a.model_dir,local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval()
 if model.config.model_type!='qwen3' or model.config.hidden_size!=1024:raise ValueError('model architecture')
 seq=[];offsets=[0];counts=[]
 for row in rows:
  for s in row['segments']:
   tokens=tok(s['text'],add_special_tokens=False,truncation=False)['input_ids']
   if not tokens:raise ValueError('empty segment')
   parts=chunks(tokens,1024);seq.extend(parts);counts.extend(map(len,parts))
  offsets.append(len(seq))
 framed=frame_sequences(seq,MODEL_DEFAULT,model.config.max_position_embeddings);vectors=[]
 with torch.inference_mode():
  for i in range(0,len(framed),8):
   batch=tok.pad({'input_ids':framed[i:i+8]},padding=True,return_tensors='pt');batch={k:v.cuda() for k,v in batch.items()}
   v=torch.nn.functional.normalize(last_token_pool(model(**batch,use_cache=False).last_hidden_state,batch['attention_mask']).float(),p=2,dim=1)
   if not torch.isfinite(v).all() or not torch.allclose(v.norm(dim=1),torch.ones(len(v),device=v.device),atol=1e-5,rtol=1e-5):raise ValueError('invalid vector')
   vectors.append(v.cpu().numpy())
 a.out.mkdir(parents=True,exist_ok=False);path=a.out/'val.npz';np.savez_compressed(path,event_ids=np.asarray(VAL_IDS),doc_offsets=np.asarray(offsets,dtype=np.int64),chunk_embeddings=np.concatenate(vectors),chunk_content_token_counts=np.asarray(counts,dtype=np.int64))
 report={'schema':'sep-later-patch-encoding-v1','status':'complete','scope':'reused-development-only','freeze_sha256':a.freeze_sha256,'source_patch_sha256':VAL_PATCH_SHA,'encoded_npz_sha256':sha(path),'code_commit':a.code_commit,'source_sha256':sources,'model_revision':MODEL_REV,'model_manifest_sha256':MANIFEST_SHA,'model_files_sha256':files,'input_policy':MODEL_DEFAULT,'terminal_token_id':terminal,'dtype':'bfloat16','chunk_tokens':1024,'documents':4,'event_ids':list(VAL_IDS),'later_labels_opened':False,'figures_transcribed':False}
 (a.out/'aggregate.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

def augment_later(old,train,add,ids=VAL_IDS):
 names=old['event_ids'].astype(str);tids=train['event_ids'].astype(str);pids=add['event_ids'].astype(str);off=old['doc_offsets'];toff=train['doc_offsets'];aoff=add['doc_offsets'];ob=old['chunk_embeddings'];tb=train['chunk_embeddings'];ab=add['chunk_embeddings']
 if len(names)!=312 or len(set(names))!=312 or len(tids)!=170 or not np.array_equal(names[:170],tids) or tuple(pids)!=tuple(ids) or not set(pids).issubset(set(names[170:])):raise ValueError('population mismatch')
 for offsets,count,bank in ((off,312,ob),(toff,170,tb),(aoff,4,ab)):
  if offsets.shape!=(count+1,) or offsets[0]!=0 or offsets[-1]!=len(bank) or (np.diff(offsets)<=0).any() or bank.ndim!=2 or bank.shape[1]!=1024:raise ValueError('invalid bank layout')
 if ob.dtype!=tb.dtype or ob.dtype!=ab.dtype or not np.isfinite(ab).all() or not np.allclose(np.linalg.norm(ab,axis=1),1,atol=1e-5,rtol=1e-5):raise ValueError('invalid additions')
 lookup={x:i for i,x in enumerate(pids)};pieces=[];offsets=[0]
 for i,name in enumerate(names):
  original=ob[off[i]:off[i+1]]
  if i<170:
   piece=tb[toff[i]:toff[i+1]]
   if not np.array_equal(piece[:len(original)],original):raise ValueError('old train prefix changed')
   if name not in TRAIN_IDS and not np.array_equal(piece,original):raise ValueError('unpatched train changed')
   if name in TRAIN_IDS and len(piece)<=len(original):raise ValueError('patched train missing addition')
  else:
   extra=ab[aoff[lookup[name]]:aoff[lookup[name]+1]] if name in lookup else ab[:0]
   piece=np.concatenate((original,extra))
  pieces.append(piece);offsets.append(offsets[-1]+len(piece))
 result={k:v.copy() for k,v in old.items()};result['chunk_embeddings']=np.concatenate(pieces);result['doc_offsets']=np.asarray(offsets,dtype=off.dtype)
 for k in old:
  if k not in ('chunk_embeddings','doc_offsets') and array_digest(result[k])!=array_digest(old[k]):raise ValueError('nonbank value changed')
 for i,name in enumerate(names):
  original=ob[off[i]:off[i+1]];value=result['chunk_embeddings'][result['doc_offsets'][i]:result['doc_offsets'][i+1]]
  if not np.array_equal(value[:len(original)],original):raise ValueError('original prefix mismatch')
  if i>=170 and name not in lookup and not np.array_equal(value,original):raise ValueError('unpatched dev changed')
 return result

def build(a):
 freeze,_=checked_freezes(a.freeze,a.freeze_sha256,a.event_audit);sources=committed(a.code_commit)
 if a.out.exists():raise FileExistsError(a.out)
 pin(a.old_features,OLD_FEATURE_SHA);pin(a.old_audit,OLD_AUDIT_SHA);oa=json.loads(a.old_audit.read_text())
 if (oa.get('schema')!='volatility-development-inputs-v1' or oa.get('status')!='complete' or oa.get('features_sha256')!=OLD_FEATURE_SHA or oa.get('freeze_sha256')!=V1_FREEZE_SHA or oa.get('train_count')!=170 or oa.get('development_count')!=142 or oa.get('later_labels_opened') is not False):raise ValueError('old feature audit mismatch')
 pin(a.full_pack,freeze['full_event_pack_sha256']);pin(a.full_audit,freeze['full_event_audit_sha256']);fa=json.loads(a.full_audit.read_text())
 if fa.get('schema')!='sep-restored-event-inputs-v1' or fa.get('scope')!='full-training-only' or fa.get('patched_pack_sha256')!=freeze['full_event_pack_sha256'] or fa.get('later_patch_opened') is not False or fa.get('patched_event_ids')!=list(TRAIN_IDS) or fa.get('all_original_prefixes_equal') is not True or fa.get('unpatched_vectors_equal') is not True:raise ValueError('full train source mismatch')
 pin(a.encoded,a.encoded_sha256);pin(a.encoded_audit,a.encoded_audit_sha256);ea=json.loads(a.encoded_audit.read_text())
 if (ea.get('schema')!='sep-later-patch-encoding-v1' or ea.get('status')!='complete' or ea.get('freeze_sha256')!=a.freeze_sha256 or ea.get('source_patch_sha256')!=VAL_PATCH_SHA or ea.get('encoded_npz_sha256')!=a.encoded_sha256 or ea.get('event_ids')!=list(VAL_IDS) or ea.get('input_policy')!=MODEL_DEFAULT or ea.get('model_revision')!=MODEL_REV or ea.get('later_labels_opened') is not False or ea.get('code_commit')!=a.code_commit or ea.get('source_sha256')!=sources or ea.get('model_manifest_sha256')!=MANIFEST_SHA):raise ValueError('late encoder audit mismatch')
 manifest=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json';pin(manifest,MANIFEST_SHA)
 if ea.get('model_files_sha256')!=json.loads(manifest.read_text())['model_files_sha256']:raise ValueError('late model identity mismatch')
 with np.load(a.old_features,allow_pickle=False) as z:
  if any(any(w in k.lower() for w in ('target','truth','label')) for k in z.files):raise ValueError('outcome field in original features')
  old={k:z[k].copy() for k in z.files}
 with np.load(a.full_pack,allow_pickle=False) as z:train={k:z[k].copy() for k in ('event_ids','doc_offsets','chunk_embeddings')}
 with np.load(a.encoded,allow_pickle=False) as z:add={k:z[k].copy() for k in ('event_ids','doc_offsets','chunk_embeddings')}
 if not np.array_equal(old['eval_indices'],np.arange(170,312)) or int(old['doc_offsets'][170])!=5359 or int(old['doc_offsets'][-1]-old['doc_offsets'][170])!=4032:raise ValueError('development index or paragraph count mismatch')
 result=augment_later(old,train,add);a.out.mkdir(parents=True,exist_ok=False);out=a.out/'features.npz';np.savez_compressed(out,**result)
 with np.load(out,allow_pickle=False) as z:
  if set(z.files)!=set(result) or any(array_digest(z[k])!=array_digest(result[k]) for k in result):raise ValueError('saved feature mismatch')
 audit={'schema':'sep-restored-development-inputs-v1','status':'complete','scope':'previously-exposed-development','freeze_sha256':a.freeze_sha256,'old_features_sha256':OLD_FEATURE_SHA,'old_audit_sha256':OLD_AUDIT_SHA,'original_v1_freeze_sha256':V1_FREEZE_SHA,'full_train_pack_sha256':freeze['full_event_pack_sha256'],'full_train_audit_sha256':freeze['full_event_audit_sha256'],'later_encoded_sha256':a.encoded_sha256,'later_encoded_audit_sha256':a.encoded_audit_sha256,'later_patch_sha256':VAL_PATCH_SHA,'features_sha256':sha(out),'train_count':170,'development_count':142,'train_patched_count':16,'train_patched_ids':list(TRAIN_IDS),'development_patched_ids':list(VAL_IDS),'development_patched_count':4,'all_nonbank_array_sha256':{k:array_digest(v) for k,v in old.items() if k not in ('chunk_embeddings','doc_offsets')},'all_original_prefixes_equal':True,'unpatched_training_equal':True,'unpatched_development_equal':True,'later_labels_opened':False,'code_commit':a.code_commit,'source_sha256':sources,'limitations':'Only previously exposed development; current SEP HTML/PDF text consistency is not original-byte time certification; figures are not transcribed.'}
 (a.out/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='stage',required=True)
 for stage in ('encode','build'):
  s=subs.add_parser(stage)
  for k in ('freeze','event-audit','out'):s.add_argument('--'+k,type=Path,required=True)
  for k in ('freeze-sha256','code-commit'):s.add_argument('--'+k,required=True)
  if stage=='encode':
   for k in ('patch','val-text','model-dir'):s.add_argument('--'+k,type=Path,required=True)
  else:
   for k in ('old-features','old-audit','full-pack','full-audit','encoded','encoded-audit'):s.add_argument('--'+k,type=Path,required=True)
   for k in ('encoded-sha256','encoded-audit-sha256'):s.add_argument('--'+k,required=True)
 a=p.parse_args();encode(a) if a.stage=='encode' else build(a)
if __name__=='__main__':main()
