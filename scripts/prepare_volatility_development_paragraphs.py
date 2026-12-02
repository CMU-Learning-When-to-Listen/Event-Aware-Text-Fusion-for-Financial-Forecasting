#!/usr/bin/env python3
"""Freeze-gated later-development paragraph map and encoder; no outcome files.

The only allowed source is the fixed 149-document development text JSONL.
Seven PDF-cleaned documents have uncertified boundaries and remain excluded.
No prices, targets, predictions, test data or selection metrics are opened.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.encode_fed_qwen_chunks import EXPECTED,chunks,last_token_pool,load_rows,sha
from scripts.encode_fed_qwen_paragraphs import recover_paragraphs
from scripts.qwen_input_policy import MODEL_DEFAULT,frame_sequences,validate_tokenizer_policy

MODEL_MANIFEST_SHA='91da61ede403d81b93eedb3727369bfefd7373e89ff33e99bc35f891433a9874'
ARMS={'GlobalPrice','LocalPrice','Metadata','Text'}

def hash64(x):return isinstance(x,str) and re.fullmatch(r'[0-9a-f]{64}',x) is not None

def freeze_gate(path,pin,event_audit):
 """Verify completed four-component freeze and its local checkpoint/status bytes."""
 if not hash64(pin) or sha(path)!=pin:raise ValueError('freeze digest mismatch')
 f=json.loads(path.read_text())
 if f.get('schema')!='semantic-innovation-full-freeze-v1' or f.get('status')!='complete' or set(f.get('components',{}))!=ARMS:raise ValueError('freeze incomplete')
 if not re.fullmatch(r'[0-9a-f]{40}',f.get('code_commit','')) or not all(hash64(f.get(k)) for k in ('event_pack_sha256','event_audit_sha256')):raise ValueError('freeze provenance invalid')
 scaler=f['metadata_scaler'];mean=np.asarray(scaler['mean'],dtype=float);scale=np.asarray(scaler['scale'],dtype=float)
 if mean.shape!=(15,) or scale.shape!=(15,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any() or scaler.get('weighted_all_training') is not True:raise ValueError('freeze scaler invalid')
 if not isinstance(f.get('calibration'),dict) or not f['calibration']:raise ValueError('freeze calibration absent')
 if sha(event_audit)!=f['event_audit_sha256']:raise ValueError('full event audit digest mismatch')
 audit=json.loads(event_audit.read_text())
 if audit.get('schema')!='volatility-full-event-inputs-v1' or audit.get('status')!='complete' or audit.get('documents')!=170 or audit.get('event_pack_sha256')!=f['event_pack_sha256'] or audit.get('metadata_scaler')!=scaler:raise ValueError('full event metadata audit mismatch')
 root=path.parent.resolve()
 for component in f['components'].values():
  if any(not hash64(component.get(k)) for k in ('checkpoint_sha256','status_sha256','selected_tensor_sha256')):raise ValueError('invalid component hash')
  if type(component.get('selected_epoch')) is not int or component['selected_epoch']<0:raise ValueError('invalid component pass')
  for field in ('checkpoint','status'):
   rel=Path(component[field+'_path']);file=(root/rel).resolve()
   if rel.is_absolute() or not file.is_relative_to(root) or sha(file)!=component[field+'_sha256']:raise ValueError('frozen component digest/path mismatch')
  status=json.loads((root/component['status_path']).read_text())
  if status.get('status')!='complete' or status.get('checkpoint_sha256')!=component['checkpoint_sha256']:raise ValueError('component incomplete')
 return f

def boundary_class(row):
 source=row['model_text_source']
 if source=='web page; every paragraph found in the released PDF':return 'normalized_web_paragraphs'
 if source=='same as text' and row['text_source'].startswith(('minutes statement body','release-day archive copy')):return 'normalized_source_paragraphs'
 if source=='released PDF, headers removed and hyphenation joined':return 'pdf_lines_unknown'
 raise ValueError('unknown source construction')

def build_records(rows):
 records=[]
 for row in rows:
  text=row['model_text'];digest=hashlib.sha256(text.encode()).hexdigest();kind=boundary_class(row)
  if digest!=row['model_text_sha256']:raise ValueError('text digest mismatch')
  spans=None
  if kind!='pdf_lines_unknown':
   parts=text.split('\n')
   if any(not p for p in parts) or '\r' in text:raise ValueError('invalid paragraph separators')
   pos=0;spans=[]
   for part in parts:spans.append([pos,pos+len(part)]);pos+=len(part)+1
   if '\n'.join(text[a:b] for a,b in spans)!=text:raise ValueError('nonreversible paragraph spans')
  rec={'event_id':row['event_id'],'model_text_sha256':digest,'model_text_chars':len(text),'boundary_class':kind,'paragraph_spans':spans,'paragraph_count':len(spans) if spans else None,'reassembly_sha256':digest if spans else None}
  if spans:recover_paragraphs(row,rec)
  records.append(rec)
 return records

def make_map(freeze,pin,event_audit,text_dir,out):
 freeze_gate(freeze,pin,event_audit)  # Must precede any text access.
 rows=load_rows(text_dir,'val');records=build_records(rows)
 if len(rows)!=149 or sum(r['paragraph_spans'] is not None for r in records)!=142:raise ValueError('fixed source-based eligibility changed')
 out.mkdir(parents=True,exist_ok=False);path=out/'paragraph-spans.jsonl'
 with path.open('x',encoding='utf-8') as f:
  for rec in records:f.write(json.dumps(rec,sort_keys=True)+'\n')
 path.chmod(0o600)
 report={'schema':'volatility-development-paragraph-map-v1','freeze_sha256':pin,'source_text_sha256':EXPECTED['val'],'map_sha256':sha(path),'documents':149,'eligible':142,'unknown_pdf_fallback':7,'exact_reassembly':142,'later_outcomes_opened':False,'script_sha256':sha(Path(__file__)),'limitations':'Builder-normalized paragraphs, not proof of original layout or historical release bytes.'}
 (out/'manifest.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

def encode(freeze,pin,event_audit,text_dir,map_dir,map_sha256,model_dir,out,commit):
 freeze_gate(freeze,pin,event_audit)  # Always before map/text/model reads.
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('source commit mismatch')
 if hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':scripts/prepare_volatility_development_paragraphs.py'])).hexdigest()!=sha(Path(__file__)):raise ValueError('encoder source differs from commit')
 mp=map_dir/'paragraph-spans.jsonl';manifest=json.loads((map_dir/'manifest.json').read_text())
 if not hash64(map_sha256) or sha(mp)!=map_sha256 or manifest.get('map_sha256')!=map_sha256 or manifest.get('freeze_sha256')!=pin or manifest.get('source_text_sha256')!=EXPECTED['val'] or manifest.get('eligible')!=142:raise ValueError('reviewed map mismatch')
 records=[json.loads(line) for line in mp.read_text().splitlines()];rows=load_rows(text_dir,'val');lookup={r['event_id']:r for r in records}
 if len(records)!=149 or len(lookup)!=149 or set(lookup)!={r['event_id'] for r in rows}:raise ValueError('map IDs mismatch')
 selected=[(r,recover_paragraphs(r,lookup[r['event_id']])) for r in rows if lookup[r['event_id']]['paragraph_spans'] is not None]
 if len(selected)!=142 or build_records(rows)!=records:raise ValueError('map/source membership mismatch')
 model_manifest=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json'
 if sha(model_manifest)!=MODEL_MANIFEST_SHA:raise ValueError('model manifest mismatch')
 mm=json.loads(model_manifest.read_text());files={p.relative_to(model_dir).as_posix():sha(p) for p in sorted(model_dir.rglob('*')) if p.is_file()}
 if files!=mm['model_files_sha256'] or mm['revision']!='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3':raise ValueError('model snapshot mismatch')
 import torch
 from transformers import AutoModel,AutoTokenizer
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0):raise ValueError('one H200 required')
 tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,padding_side='left');terminal=validate_tokenizer_policy(tokenizer,MODEL_DEFAULT)
 model=AutoModel.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval()
 if model.config.model_type!='qwen3' or model.config.hidden_size!=1024:raise ValueError('unexpected model architecture')
 sequences=[];offsets=[0];paragraph_offsets=[0];paragraph_counts=[]
 for _,paragraphs in selected:
  paragraph_counts.append(len(paragraphs))
  for paragraph in paragraphs:
   tokens=tokenizer(paragraph,add_special_tokens=False,truncation=False)['input_ids'];parts=chunks(tokens,1024)
   sequences.extend(parts);paragraph_offsets.append(paragraph_offsets[-1]+len(parts))
  offsets.append(len(sequences))
 framed=frame_sequences(sequences,MODEL_DEFAULT,model.config.max_position_embeddings);vectors=[]
 with torch.inference_mode():
  for i in range(0,len(framed),8):
   batch=tokenizer.pad({'input_ids':framed[i:i+8]},padding=True,return_tensors='pt');batch={k:v.cuda() for k,v in batch.items()}
   hidden=model(**batch,use_cache=False).last_hidden_state;vec=torch.nn.functional.normalize(last_token_pool(hidden,batch['attention_mask']).float(),p=2,dim=1)
   if not torch.isfinite(vec).all() or not torch.allclose(vec.norm(dim=1),torch.ones(len(vec),device=vec.device),atol=1e-5):raise ValueError('invalid embedding')
   vectors.append(vec.cpu().numpy())
 out.mkdir(parents=True,exist_ok=False);path=out/'val.npz'
 np.savez_compressed(path,event_ids=np.asarray([r['event_id'] for r,_ in selected]),chunk_embeddings=np.concatenate(vectors),doc_offsets=np.asarray(offsets,dtype=np.int64),paragraph_counts=np.asarray(paragraph_counts,dtype=np.int64),paragraph_chunk_offsets=np.asarray(paragraph_offsets,dtype=np.int64),chunk_content_token_counts=np.asarray([len(s) for s in sequences],dtype=np.int64),chunk_framed_token_counts=np.asarray([len(s) for s in framed],dtype=np.int64))
 report={'schema':'volatility-development-paragraph-encoding-v1','freeze_sha256':pin,'map_sha256':map_sha256,'source_text_sha256':EXPECTED['val'],'code_commit':commit,'source_sha256':{n:sha(ROOT/n) for n in ('scripts/prepare_volatility_development_paragraphs.py','scripts/encode_fed_qwen_paragraphs.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py')},'model_manifest_sha256':MODEL_MANIFEST_SHA,'model_revision':mm['revision'],'model_files_sha256':files,'documents':142,'chunks':len(sequences),'paragraphs':sum(paragraph_counts),'val_npz_sha256':sha(path),'input_policy':MODEL_DEFAULT,'terminal_token_id':terminal,'dtype':'bfloat16','later_outcomes_opened':False,'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}}
 (out/'aggregate.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 for name in ('map','encode'):
  a=sub.add_parser(name);a.add_argument('--freeze',type=Path,required=True);a.add_argument('--freeze-sha256',required=True);a.add_argument('--event-audit',type=Path,required=True);a.add_argument('--text-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
  if name=='encode':
   a.add_argument('--map-dir',type=Path,required=True);a.add_argument('--map-sha256',required=True);a.add_argument('--model-dir',type=Path,required=True);a.add_argument('--code-commit',required=True)
 a=p.parse_args()
 if a.action=='map':make_map(a.freeze,a.freeze_sha256,a.event_audit,a.text_dir,a.out)
 else:encode(a.freeze,a.freeze_sha256,a.event_audit,a.text_dir,a.map_dir,a.map_sha256,a.model_dir,a.out,a.code_commit)
if __name__=='__main__':main()
