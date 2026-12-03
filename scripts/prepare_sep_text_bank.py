#!/usr/bin/env python3
"""Append pinned train-only SEP vectors to each existing paragraph bank.

All original arrays except the embedding bank and document offsets are copied
byte-for-byte; pre-existing vectors stay at the start of every document. This
prepares no later-development input and makes no causal or availability claim.
"""
from __future__ import annotations
import argparse,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
from scripts.encode_sep_text_patch import IDS,PATCH_SHA,verify_sources
from scripts.encode_fed_qwen_chunks import sha
ROOT=Path(__file__).resolve().parents[1]
AUDITS={'native':'285eb1c0b0a4e26eaa1f86d8df3ef7fb76dcb1a8443738415bab2b11a5c6ec14','full':'3348cebae5bd3ea720a1214dac6e1aceafa19a08b08d8781868ef2895ac4aba5'}
ORIGINAL={'native':'f7fcc81875ed31bc7ce5e0b4c8711b120cd06db0b1557de789297c6a8a13e6c0','full':'5efa151207eb876f0017e41814def904a89d5328da9f993a01956d13d8039083'}

def array_digest(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes());return h.hexdigest()

def augment(old,add,ids=IDS):
 """Pure array transformation, exposed for synthetic tests."""
 names=old['event_ids'].astype(str);pids=add['event_ids'].astype(str);n=len(names);off=old['doc_offsets'];new_off=add['doc_offsets'];bank=old['chunk_embeddings'];vec=add['chunk_embeddings']
 if n!=170 or len(set(names))!=n or tuple(pids)!=tuple(ids) or len(set(pids))!=len(pids) or not set(pids).issubset(set(names)):raise ValueError('event ID mismatch')
 if off.shape!=(n+1,) or off[0]!=0 or off[-1]!=len(bank) or np.any(np.diff(off)<=0) or bank.ndim!=2 or bank.shape[1]!=1024:raise ValueError('old bank layout')
 if new_off.shape!=(len(pids)+1,) or new_off[0]!=0 or new_off[-1]!=len(vec) or np.any(np.diff(new_off)<=0) or vec.ndim!=2 or vec.shape[1]!=1024:raise ValueError('new bank layout')
 if bank.dtype!=vec.dtype or not np.isfinite(vec).all() or not np.allclose(np.linalg.norm(vec,axis=1),1.,atol=1e-5,rtol=1e-5):raise ValueError('new embeddings invalid')
 lookup={k:i for i,k in enumerate(pids)};parts=[];offsets=[0]
 for i,name in enumerate(names):
  piece=bank[off[i]:off[i+1]];parts.append(piece)
  if name in lookup:
   j=lookup[name];parts.append(vec[new_off[j]:new_off[j+1]])
  offsets.append(offsets[-1]+len(piece)+(int(new_off[lookup[name]+1]-new_off[lookup[name]]) if name in lookup else 0))
 result={k:old[k].copy() for k in old};result['chunk_embeddings']=np.concatenate(parts);result['doc_offsets']=np.asarray(offsets,dtype=off.dtype)
 for i,name in enumerate(names):
  start,end=result['doc_offsets'][i:i+2];original=bank[off[i]:off[i+1]];r=result['chunk_embeddings'][start:end]
  if not np.array_equal(r[:len(original)],original):raise ValueError('old document prefix changed')
  if name not in lookup and not np.array_equal(r,original):raise ValueError('unpatched document changed')
 for k in old:
  if k not in ('chunk_embeddings','doc_offsets') and array_digest(result[k])!=array_digest(old[k]):raise ValueError('non-bank array changed')
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('original-pack','original-audit','encoded','encoded-audit','out'):p.add_argument('--'+k,type=Path,required=True)
 for k in ('encoded-sha256','encoded-audit-sha256','code-commit'):p.add_argument('--'+k,required=True)
 p.add_argument('--scope',choices=('native','full'),required=True);a=p.parse_args()
 if not re.fullmatch('[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit:raise ValueError('code commit mismatch')
 verify_sources(a.code_commit,('scripts/prepare_sep_text_bank.py','scripts/encode_sep_text_patch.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','experiments/fed-qwen-model-default-v2/train-cache.json'))
 if a.out.exists():raise FileExistsError(a.out)
 if sha(a.original_pack)!=ORIGINAL[a.scope] or sha(a.original_audit)!=AUDITS[a.scope] or sha(a.encoded)!=a.encoded_sha256 or sha(a.encoded_audit)!=a.encoded_audit_sha256:raise ValueError('input SHA mismatch')
 source_audit=json.loads(a.original_audit.read_text())
 if a.scope=='native':
  if source_audit['schema']!='event-distribution-paragraph-inputs-v1' or source_audit['prepared_npz_sha256']!=ORIGINAL['native']:raise ValueError('original audit mismatch')
 else:
  if source_audit['schema']!='volatility-full-event-inputs-v1' or source_audit['event_pack_sha256']!=ORIGINAL['full'] or source_audit['source_pack_sha256']!=ORIGINAL['native'] or source_audit['source_audit_sha256']!=AUDITS['native']:raise ValueError('original audit mismatch')
 info=json.loads(a.encoded_audit.read_text())
 if info['schema']!='sep-patch-encoding-v1' or info['status']!='complete' or info['scope']!='train-only' or info['source_patch_sha256']!=PATCH_SHA or info['encoded_npz_sha256']!=a.encoded_sha256 or info['event_ids']!=list(IDS) or info['later_patch_opened'] is not False or info['model_revision']!='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3' or info['input_policy']!='model-default-v2' or info['code_commit']!=a.code_commit:raise ValueError('encoder identity mismatch')
 manifest=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json'; expected=json.loads(manifest.read_text())
 if info['model_manifest_sha256']!=sha(manifest) or info['model_files_sha256']!=expected['model_files_sha256'] or any(info['source_sha256'][k]!=sha(ROOT/k) for k in ('scripts/encode_sep_text_patch.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py')):raise ValueError('encoder source or model mismatch')
 with np.load(a.original_pack,allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
 with np.load(a.encoded,allow_pickle=False) as z:add={k:z[k].copy() for k in z.files}
 result=augment(old,add);a.out.mkdir(parents=True);path=a.out/'events.npz';np.savez_compressed(path,**result)
 with np.load(path,allow_pickle=False) as z:
  if set(z.files)!=set(result) or any(array_digest(z[k])!=array_digest(result[k]) for k in result):raise ValueError('saved pack mismatch')
 other={k:array_digest(old[k]) for k in old if k not in ('chunk_embeddings','doc_offsets')}
 audit={'schema':'sep-restored-event-inputs-v1','status':'complete','scope':'train-only' if a.scope=='native' else 'full-training-only','original_pack_sha256':ORIGINAL[a.scope],'original_audit_sha256':AUDITS[a.scope],'patched_pack_sha256':sha(path),'encoded_npz_sha256':a.encoded_sha256,'encoded_audit_sha256':a.encoded_audit_sha256,'encoder_npz_sha256':a.encoded_sha256,'encoder_aggregate_sha256':a.encoded_audit_sha256,'source_patch_sha256':PATCH_SHA,'code_commit':a.code_commit,'source_sha256':{'scripts/prepare_sep_text_bank.py':sha(Path(__file__))},'patched_event_ids':list(IDS),'documents':170,'patched_documents':16,'unpatched_documents':154,'old_chunks':len(old['chunk_embeddings']),'new_chunks':len(add['chunk_embeddings']),'all_original_prefixes_equal':True,'unpatched_vectors_equal':True,'non_bank_array_sha256':other,'later_patch_opened':False,'publisher_pdf_parity_verified':True,'publisher_pdf_parity_scope':'Publisher-linked current HTML prose >=12 words each >=50% exact normalized 5-gram recall and per-document weighted >=90%, table-row PDF token membership >=85%; not exact byte equality, per-cell coordinate verification, historical timestamp certification or figure transcription.','figures_transcribed':False}
 (a.out/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
