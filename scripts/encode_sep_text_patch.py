#!/usr/bin/env python3
"""Encode fixed official-linked SEP training additions; never open later inputs.

Current HTML is checked against stored PDF-extraction text, not certified as
historical first-public bytes. Figure images are not transcribed.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
from scripts.encode_fed_qwen_chunks import sha,chunks,last_token_pool
from scripts.qwen_input_policy import MODEL_DEFAULT,frame_sequences,validate_tokenizer_policy
ROOT=Path(__file__).resolve().parents[1]
PATCH_SHA='eb7077424cc3870f87b65208719fb2e6cab815a0ffd62e259344cd4496e4ff87'
MODEL_REV='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
MODEL_MANIFEST=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json'
IDS=('min_20120620','min_20141217','min_20150617','min_20150917','min_20151216','min_20160316','min_20160615','min_20160921','min_20170315','min_20170614','min_20170920','min_20171213','min_20180321','min_20180613','min_20181219','min_20190320')

def verify_sources(commit,names):
 for name in names:
  version=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])
  if hashlib.sha256(version).hexdigest()!=sha(ROOT/name):raise ValueError('source differs from commit: '+name)


def load_patch(path,pin=PATCH_SHA):
 if sha(path)!=pin:raise ValueError('train patch hash mismatch')
 rows=[json.loads(x) for x in path.read_text().splitlines()];ids=[r['event_id'] for r in rows]
 if tuple(ids)!=IDS or any(r['schema']!='fed-sep-restoration-private-v1' or r['split']!='train' or r['append_only'] is not True for r in rows):raise ValueError('train patch identity mismatch')
 for r in rows:
  if not r['official_linked_sep_url'].startswith('https://www.federalreserve.gov/') or r['weighted_prose_pdf_5gram_recall']<.9:raise ValueError('publisher or PDF consistency failed')
  if not r['segments']:raise ValueError('empty segments')
  for s in r['segments']:
   if s['kind'] not in ('paragraph','heading','table_row') or hashlib.sha256(s['text'].encode()).hexdigest()!=s['sha256']:raise ValueError('segment identity mismatch')
   if s['kind']=='paragraph' and s['words']>=12 and s['pdf_5gram_recall']<.5:raise ValueError('prose PDF consistency failed')
   if s['kind']=='table_row' and s['pdf_token_membership']<.85:raise ValueError('table token consistency failed')
 return rows

def encode(a):
 if not re.fullmatch(r'[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit:raise ValueError('code commit mismatch')
 verify_sources(a.code_commit,('scripts/encode_sep_text_patch.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','experiments/fed-qwen-model-default-v2/train-cache.json'))
 if a.out.exists():raise FileExistsError(a.out)
 rows=load_patch(a.patch)
 manifest=json.loads(MODEL_MANIFEST.read_text());files={f.relative_to(a.model_dir).as_posix():sha(f) for f in sorted(a.model_dir.rglob('*')) if f.is_file()}
 if manifest['revision']!=MODEL_REV or files!=manifest['model_files_sha256']:raise ValueError('model snapshot mismatch')
 if a.preflight:print('Train patch and model snapshot verified; no GPU used.');return
 import torch
 from transformers import AutoTokenizer,AutoModel
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise RuntimeError('one native BF16 H200 required')
 tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left');terminal=validate_tokenizer_policy(tok,MODEL_DEFAULT)
 model=AutoModel.from_pretrained(a.model_dir,local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval()
 if model.config.model_type!='qwen3' or model.config.hidden_size!=1024:raise ValueError('model architecture mismatch')
 seq=[];offsets=[0];segment_counts=[];content_counts=[]
 for r in rows:
  segment_counts.append(len(r['segments']))
  for segment in r['segments']:
   tokens=tok(segment['text'],add_special_tokens=False,truncation=False)['input_ids']
   if not tokens:raise ValueError('empty segment tokens')
   parts=chunks(tokens,1024);seq.extend(parts);content_counts.extend(map(len,parts))
  offsets.append(len(seq))
 framed=frame_sequences(seq,MODEL_DEFAULT,model.config.max_position_embeddings);vectors=[]
 with torch.inference_mode():
  for i in range(0,len(framed),8):
   b=tok.pad({'input_ids':framed[i:i+8]},padding=True,return_tensors='pt');b={k:v.cuda() for k,v in b.items()}
   v=torch.nn.functional.normalize(last_token_pool(model(**b,use_cache=False).last_hidden_state,b['attention_mask']).float(),p=2,dim=1)
   if not torch.isfinite(v).all() or not torch.allclose(v.norm(dim=1),torch.ones(len(v),device=v.device),atol=1e-5,rtol=1e-5):raise ValueError('invalid embeddings')
   vectors.append(v.cpu().numpy())
 a.out.mkdir(parents=True);np.savez_compressed(a.out/'train.npz',event_ids=np.asarray(IDS),doc_offsets=np.asarray(offsets,dtype=np.int64),chunk_embeddings=np.concatenate(vectors),chunk_content_token_counts=np.asarray(content_counts,dtype=np.int64),segment_counts=np.asarray(segment_counts,dtype=np.int64))
 report={'schema':'sep-patch-encoding-v1','scope':'train-only','status':'complete','source_patch_sha256':PATCH_SHA,'encoded_npz_sha256':sha(a.out/'train.npz'),'code_commit':a.code_commit,'model_revision':MODEL_REV,'model_files_sha256':files,'model_manifest_sha256':sha(MODEL_MANIFEST),'source_sha256':{str(x):sha(ROOT/x) for x in ('scripts/encode_sep_text_patch.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py')},'input_policy':MODEL_DEFAULT,'terminal_token_id':terminal,'dtype':'bfloat16','batch_size':8,'chunk_tokens':1024,'pooling':'last nonpadding then float32 unit normalization','event_ids':list(IDS),'doc_offsets':offsets,'segments':sum(segment_counts),'chunks':len(seq),'later_patch_opened':False,'figures_transcribed':False,'limitations':'Publisher-linked current HTML consistent with extracted PDF text, not release-time HTML bytes; tables retain text rows without guaranteed cell coordinates; figures not transcribed.'}
 (a.out/'aggregate.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('patch','model-dir','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--code-commit',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();encode(a)
if __name__=='__main__':main()
