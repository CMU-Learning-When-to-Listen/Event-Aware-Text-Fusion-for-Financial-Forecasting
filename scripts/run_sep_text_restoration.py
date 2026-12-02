#!/usr/bin/env python3
"""Train a restored-SEP semantic head using the frozen v1 native references."""
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_semantic_innovation import (EVENT_SHA,AUDIT_SHA,SOURCES,RECIPE,sha,validate_event_pack,validate_price,validate_metadata,tensor_state_digest,fit_stage)
from scripts.run_event_distribution_training import atomic_json,atomic_torch
from scripts.encode_sep_text_patch import IDS,PATCH_SHA,MODEL_REV,MODEL_MANIFEST
from scripts.qwen_input_policy import MODEL_DEFAULT

INIT='573df5f0d7e74ac2f5f47675f56fd2de188770759b1385ff3ba4401b0bdf42ec'

def patched_pack(original,patched,audit_file,patched_sha,audit_sha,scope="train-only",expected_ids=IDS):
 if sha(patched)!=patched_sha or sha(audit_file)!=audit_sha:raise ValueError('patched pack/audit hash mismatch')
 audit=json.loads(audit_file.read_text())
 if (audit.get('schema')!='sep-restored-event-inputs-v1' or audit.get('status')!='complete' or audit.get('scope')!=scope
     or audit.get('original_pack_sha256')!=sha(original) or audit.get('patched_pack_sha256')!=patched_sha
     or audit.get('later_patch_opened') is not False or audit.get('publisher_pdf_parity_verified') is not True):raise ValueError('patched event audit mismatch')
 with np.load(original,allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
 with np.load(patched,allow_pickle=False) as z:new={k:z[k].copy() for k in z.files}
 if set(old)!=set(new):raise ValueError('pack fields changed')
 for k in set(old)-{'chunk_embeddings','doc_offsets'}:
  if old[k].dtype!=new[k].dtype or old[k].shape!=new[k].shape or old[k].tobytes()!=new[k].tobytes():raise ValueError('nonsemantic field changed: '+k)
 ids=old['event_ids'].astype(str);changed=audit.get('patched_event_ids')
 if not isinstance(changed,list) or tuple(changed)!=tuple(expected_ids) or len(set(changed))!=len(changed) or not set(changed)<=set(ids):raise ValueError('invalid patched event ids')
 x=old['doc_offsets'];y=new['doc_offsets'];bank=new['chunk_embeddings']
 if x.shape!=(171,) or y.shape!=(171,) or y[0]!=0 or y[-1]!=len(bank) or (np.diff(y)<=0).any() or bank.ndim!=2 or bank.shape[1]!=1024 or not np.isfinite(bank).all() or not np.allclose(np.linalg.norm(bank,axis=1),1,atol=1e-5,rtol=1e-5):raise ValueError('invalid restored paragraph bank')
 for i,key in enumerate(ids):
  before=old['chunk_embeddings'][x[i]:x[i+1]];after=bank[y[i]:y[i+1]]
  if after.dtype!=before.dtype or len(after)<len(before) or after[:len(before)].tobytes()!=before.tobytes():raise ValueError('original paragraph slices changed')
  if (len(after)>len(before))!=(key in changed):raise ValueError('patch roster and actual chunks disagree')
 return new,audit

def check_encoder(audit,path,commit):
 if sha(path)!=audit.get('encoded_audit_sha256'):raise ValueError('encoder audit hash mismatch')
 info=json.loads(path.read_text());manifest=json.loads(MODEL_MANIFEST.read_text())
 if (info.get('schema')!='sep-patch-encoding-v1' or info.get('status')!='complete' or info.get('scope')!='train-only'
     or info.get('source_patch_sha256')!=PATCH_SHA or audit.get('source_patch_sha256')!=PATCH_SHA or info.get('encoded_npz_sha256')!=audit.get('encoded_npz_sha256')
     or info.get('event_ids')!=list(IDS) or info.get('later_patch_opened') is not False or info.get('model_revision')!=MODEL_REV
     or info.get('input_policy')!=MODEL_DEFAULT or info.get('model_manifest_sha256')!=sha(MODEL_MANIFEST) or info.get('model_files_sha256')!=manifest['model_files_sha256']
     or not re.fullmatch('[0-9a-f]{40}',info.get('code_commit','')) or any(info.get('source_sha256',{}).get(k)!=sha(ROOT/k) or hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',info['code_commit']+':'+k])).hexdigest()!=sha(ROOT/k) for k in ('scripts/encode_sep_text_patch.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py'))):raise ValueError('encoder provenance mismatch')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('original-pack','original-audit','patched-pack','patched-audit','price-checkpoint','price-status','metadata-checkpoint','metadata-status','synthetic-status','encoded-audit','out'):p.add_argument('--'+k,type=Path,required=True)
 for k in ('patched-sha256','patched-audit-sha256','price-sha256','metadata-sha256','synthetic-status-sha256','code-commit'):p.add_argument('--'+k,required=True)
 p.add_argument('--budget-seconds',type=int,required=True);a=p.parse_args()
 if not 60<=a.budget_seconds<=3600:raise ValueError('invalid budget')
 if not re.fullmatch('[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit:raise ValueError('source commit mismatch')
 own='scripts/run_sep_text_restoration.py';sources=(*SOURCES,own,'scripts/encode_sep_text_patch.py','scripts/prepare_sep_text_bank.py');source={}
 for name in sources:
  expected=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',a.code_commit+':'+name])).hexdigest()
  if sha(ROOT/name)!=expected:raise ValueError('source differs from committed version '+name)
  source[name]=expected
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 validate_event_pack(a.original_pack,a.original_audit)
 d,audit=patched_pack(a.original_pack,a.patched_pack,a.patched_audit,a.patched_sha256,a.patched_audit_sha256)
 check_encoder(audit,a.encoded_audit,a.code_commit)
 if (not re.fullmatch('[0-9a-f]{40}',audit.get('code_commit','')) or audit.get('source_sha256')!={'scripts/prepare_sep_text_bank.py':source['scripts/prepare_sep_text_bank.py']} or hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',audit['code_commit']+':scripts/prepare_sep_text_bank.py'])).hexdigest()!=source['scripts/prepare_sep_text_bank.py']):raise ValueError('patch preparer source mismatch')
 ps,pstat=validate_price(a.price_checkpoint,a.price_status,a.price_sha256);ms,_=validate_metadata(a.metadata_checkpoint,a.metadata_status,a.metadata_sha256,a.price_sha256)
 old_source={k:source[k] for k in SOURCES}
 if ms['identity']['source_sha256']!=old_source or ms['identity']['recipe']!=RECIPE:raise ValueError('v1 metadata source mismatch')
 if sha(a.synthetic_status)!=a.synthetic_status_sha256:raise ValueError('synthetic status hash mismatch')
 syn=json.loads(a.synthetic_status.read_text())
 if (syn.get('status')!='complete' or syn.get('gate_pass') is not True or syn.get('updates')!=800 or syn.get('price_checkpoint_sha256')!=a.price_sha256 or syn.get('source_sha256')!=old_source or syn.get('market_targets_opened') is not False):raise ValueError('synthetic control mismatch')
 if a.out.exists():raise FileExistsError('output exists')
 a.out.mkdir(parents=True);os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(a.out.resolve()),WANDB_DISABLE_CODE='true')
 identity={'schema':'sep-text-native-selection-v1','stage':'text','code_commit':a.code_commit,'source_sha256':source,'event_pack_sha256':a.patched_sha256,'event_audit_sha256':a.patched_audit_sha256,'original_pack_sha256':EVENT_SHA,'original_audit_sha256':AUDIT_SHA,'price_checkpoint_sha256':a.price_sha256,'metadata_checkpoint_sha256':a.metadata_sha256,'synthetic_status_sha256':a.synthetic_status_sha256,'recipe':RECIPE,'validation_or_test_opened':False}
 atomic_json(a.out/'identity.json',identity);status={'status':'starting','validation_or_test_opened':False};atomic_json(a.out/'status.json',status);run=None;exit_code=1;started=time.monotonic()
 try:
  import wandb
  from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
  if wandb.__version__!='0.28.1':raise ValueError('wrong tracking version')
  torch.manual_seed(0);torch.cuda.manual_seed_all(0);device=torch.device('cuda');cal=ps['calibration']
  price=VolatilityPriceTransformer(cal,mode='local');price.load_state_dict(ps['best_model']);price=price.to(device).eval()
  meta=EventMetadataResidual().to(device);meta.load_state_dict(ms['best_model']);text=SemanticInnovationResidual().to(device)
  if tensor_state_digest(text.state_dict())!=INIT:raise ValueError('initial text tensor differs from v1')
  atomic_torch(a.out/'initial-state.pt',{'metadata':meta.state_dict(),'text':text.state_dict()})
  status.update(text_tensor_sha256=INIT,initial_checkpoint_sha256=sha(a.out/'initial-state.pt'));atomic_json(a.out/'status.json',status)
  cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
  run=wandb.init(project='gs-fuse-research-reset',id='septext1',name='fed-sep-text-restoration-v1-native-text',mode='offline',dir=str(a.out.resolve()),config=identity,reinit=True)
  torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
  code=fit_stage('text',price,meta,text,d,float(np.mean(cal['target_scales'])),device,time.monotonic()+a.budget_seconds,run,a.out,identity,status)
  exit_code=code
  if code!=0:
   status.update(elapsed_seconds=time.monotonic()-started,wandb_run_id='septext1');atomic_json(a.out/'status.json',status)
  if code==0:
   status.update(wandb_run_id='septext1',initial_text_tensor_sha256=INIT,elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),runtime={'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32 parameters, CUDA BF16 autocast'});atomic_json(a.out/'status.json',status)
   artifact=wandb.Artifact('fed-sep-text-restoration-v1-native-text','model')
   for name in ('identity.json','initial-state.pt','learning-curves.json','status.json','epoch-last.pt','private-dev-predictions.npz'):artifact.add_file(str(a.out/name))
   run.log_artifact(artifact)
  return code
 except BaseException as e:
  exit_code=1;status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e),elapsed_seconds=time.monotonic()-started);atomic_json(a.out/'status.json',status);raise
 finally:
  if run is not None:run.finish(exit_code=exit_code)
if __name__=='__main__':sys.exit(main())
