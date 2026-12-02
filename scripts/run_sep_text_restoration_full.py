#!/usr/bin/env python3
"""Fixed-pass all-training SEP text head and separate campaign freeze."""
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_semantic_innovation import batch,forward,evaluate,null_check,weighted_parts,sha,tensor_state_digest,SOURCES as NATIVE_SOURCES
from scripts.run_semantic_innovation_full import lr_factor
from scripts.run_sep_text_restoration import patched_pack,check_encoder,INIT
from scripts.run_event_distribution_training import atomic_json,atomic_torch
from scripts.prepare_volatility_development_paragraphs import freeze_gate

FULL_EVENT_SHA='5efa151207eb876f0017e41814def904a89d5328da9f993a01956d13d8039083'
FULL_AUDIT_SHA='3348cebae5bd3ea720a1214dac6e1aceafa19a08b08d8781868ef2895ac4aba5'
SOURCES=tuple(dict.fromkeys((*NATIVE_SOURCES,'scripts/encode_sep_text_patch.py','scripts/prepare_sep_text_bank.py','scripts/run_sep_text_restoration_full.py','scripts/run_sep_text_restoration.py','scripts/run_semantic_innovation_full.py','scripts/prepare_volatility_development_paragraphs.py')))

def committed(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('commit mismatch')
 out={}
 for name in SOURCES:
  digest=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])).hexdigest()
  if sha(ROOT/name)!=digest:raise ValueError('uncommitted source '+name)
  out[name]=digest
 return out

def inputs(a):
 freeze=freeze_gate(a.v1_freeze,a.v1_freeze_sha256,a.original_audit)
 if freeze.get('event_pack_sha256')!=FULL_EVENT_SHA or sha(a.original_pack)!=FULL_EVENT_SHA or sha(a.original_audit)!=FULL_AUDIT_SHA:raise ValueError('v1 full inputs mismatch')
 d,audit=patched_pack(a.original_pack,a.patched_pack,a.patched_audit,a.patched_sha256,a.patched_audit_sha256,scope='full-training-only')
 if not np.array_equal(d['all_indices'],np.arange(170)):raise ValueError('full population mismatch')
 if sha(a.native_checkpoint)!=a.native_checkpoint_sha256:raise ValueError('native checkpoint hash mismatch')
 st=json.loads(a.native_status.read_text());native=torch.load(a.native_checkpoint,map_location='cpu',weights_only=False);ident=native['identity']
 if (st.get('status')!='complete' or st.get('checkpoint_sha256')!=a.native_checkpoint_sha256 or st.get('selected_checkpoint_reloaded') is not True
     or st.get('updates')!=800 or native['epoch']!=200 or native['best_epoch']!=st['best_epoch'] or tensor_state_digest(native['best_model'])!=st['selected_tensor_sha256']
     or ident.get('schema')!='sep-text-native-selection-v1' or ident.get('validation_or_test_opened') is not False):raise ValueError('native selection mismatch')
 if sha(a.native_patched_audit)!=ident['event_audit_sha256']:raise ValueError('native patched audit mismatch')
 native_audit=json.loads(a.native_patched_audit.read_text())
 if native_audit.get('patched_event_ids')!=audit.get('patched_event_ids') or native_audit.get('encoded_npz_sha256')!=audit.get('encoded_npz_sha256') or not audit.get('encoded_npz_sha256') or native_audit.get('encoded_audit_sha256')!=audit.get('encoded_audit_sha256') or not audit.get('encoded_audit_sha256'):raise ValueError('native/full encoded additions differ')
 if sha(a.native_patched_pack)!=ident['event_pack_sha256']:raise ValueError('native patched pack mismatch')
 with np.load(a.native_patched_pack,allow_pickle=False) as z:
  if not np.array_equal(z['doc_offsets'],d['doc_offsets']) or z['chunk_embeddings'].dtype!=d['chunk_embeddings'].dtype or z['chunk_embeddings'].shape!=d['chunk_embeddings'].shape or z['chunk_embeddings'].tobytes()!=d['chunk_embeddings'].tobytes():raise ValueError('native/full actual semantic banks differ')
 passes=st['best_epoch']
 if not isinstance(passes,int) or not 0<=passes<=200 or passes%10:raise ValueError('native selected pass invalid')
 # Full metadata was itself refit from the native metadata selected by this native text run.
 price=torch.load(a.v1_freeze.parent/freeze['components']['LocalPrice']['checkpoint_path'],map_location='cpu',weights_only=False)
 meta=torch.load(a.v1_freeze.parent/freeze['components']['Metadata']['checkpoint_path'],map_location='cpu',weights_only=False)
 if (tensor_state_digest(price['model'])!=freeze['components']['LocalPrice']['selected_tensor_sha256'] or tensor_state_digest(meta['model'])!=freeze['components']['Metadata']['selected_tensor_sha256']
     or meta['identity']['native_selection_checkpoint_sha256']!=ident['metadata_checkpoint_sha256']):raise ValueError('v1 full reference mismatch')
 return freeze,d,audit,native,passes,price,meta

def train(a):
 from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
 if not 60<=a.budget_seconds<=3600 or torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native H200 and budget 60–3600 required')
 source=committed(a.code_commit);freeze,d,audit,native,passes,ps,ms=inputs(a)
 check_encoder(audit,a.encoded_audit,a.code_commit)
 if (not re.fullmatch('[0-9a-f]{40}',audit.get('code_commit','')) or audit.get('source_sha256')!={'scripts/prepare_sep_text_bank.py':source['scripts/prepare_sep_text_bank.py']} or hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',audit['code_commit']+':scripts/prepare_sep_text_bank.py'])).hexdigest()!=source['scripts/prepare_sep_text_bank.py']):raise ValueError('patch preparer source mismatch')
 if a.out.exists():raise FileExistsError('output exists')
 a.out.mkdir(parents=True);os.environ.update(WANDB_MODE='offline',WANDB_DIR=str(a.out.resolve()),WANDB_DISABLE_CODE='true')
 ident={'schema':'sep-text-full-refit-v1','status':'running','code_commit':a.code_commit,'source_sha256':source,'v1_freeze_sha256':a.v1_freeze_sha256,'full_original_sha256':FULL_EVENT_SHA,'event_pack_sha256':a.patched_sha256,'event_audit_sha256':a.patched_audit_sha256,'native_selection_checkpoint_sha256':a.native_checkpoint_sha256,'native_selection_status_sha256':sha(a.native_status),'selected_passes':passes,'later_development_or_test_opened':False,'schedule':'six updates/pass; 30 warmup; cosine horizon 1200','calibration':freeze['calibration'],'metadata_scaler':freeze['metadata_scaler']}
 atomic_json(a.out/'identity.json',ident);status={'status':'starting'};atomic_json(a.out/'status.json',status);run=None;exit_code=1;started=time.monotonic()
 try:
  import wandb
  if wandb.__version__!='0.28.1':raise ValueError('wrong tracking version')
  torch.manual_seed(0);torch.cuda.manual_seed_all(0);dev=torch.device('cuda')
  price=VolatilityPriceTransformer(freeze['calibration'],mode='local');price.load_state_dict(ps['model']);price=price.to(dev).eval().requires_grad_(False)
  meta=EventMetadataResidual().to(dev);meta.load_state_dict(ms['model']);meta.eval().requires_grad_(False)
  text=SemanticInnovationResidual().to(dev);initial=tensor_state_digest(text.state_dict())
  if initial!=INIT:raise ValueError('initial text tensor differs from v1')
  ph=tensor_state_digest(price.state_dict());mh=tensor_state_digest(meta.state_dict());atomic_torch(a.out/'initial-state.pt',{'model':text.state_dict()})
  optimizer=torch.optim.AdamW(text.parameters(),lr=.001,weight_decay=.01,fused=True);g=torch.Generator().manual_seed(0)
  cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all();run=wandb.init(project='gs-fuse-research-reset',id='sepfxt01',name='fed-sep-text-restoration-v1-full-text',mode='offline',dir=str(a.out.resolve()),config=ident,reinit=True);torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
  ids=d['all_indices'];scale=float(np.mean(freeze['calibration']['target_scales']));updates=0;seen=0;curves=[]
  sample=batch(d,ids[:4],dev)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   base=price(sample['history'],sample['minutes']);ref=meta(base,sample['metadata']);out=forward(price,meta,text,sample);null_check(price,meta,text,sample)
   if not all(torch.equal(out[k],ref[k]) for k in ('median','quantiles')):raise ValueError('initial text differs from reference')
  initial_metrics,initial_pred,initial_q=evaluate(price,meta,text,d,ids,dev,scale);curves.append({'epoch':0,'updates':0,'train':initial_metrics})
  for epoch in range(1,passes+1):
   text.train();order=torch.randperm(170,generator=g).numpy();norms=[];losses=[]
   for start in range(0,170,32):
    if time.monotonic()-started>=a.budget_seconds:raise TimeoutError('full refit budget expired')
    b=batch(d,ids[order[start:start+32]],dev);updates+=1;optimizer.param_groups[0]['lr']=.001*lr_factor(updates);optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):out=forward(price,meta,text,b);loss,_,_=weighted_parts(out,b['target'],b['weight'],list(range(6)),scale)
    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(text.parameters(),1.,error_if_nonfinite=True);optimizer.step();norms.append(float(norm));losses.append(float(loss.detach()));seen+=len(b['target'])
   row={'epoch':epoch,'updates':updates,'events_seen':seen,'mean_gradient_norm':float(np.mean(norms)),'mean_objective':float(np.mean(losses)),'lr':optimizer.param_groups[0]['lr']}
   if epoch%10==0 or epoch==passes:row['train']=evaluate(price,meta,text,d,ids,dev,scale)[0]
   curves.append(row);run.log({'epoch':epoch,'mean_objective':row['mean_objective'],'mean_gradient_norm':row['mean_gradient_norm']},step=epoch)
  if updates!=passes*6 or seen!=passes*170 or tensor_state_digest(price.state_dict())!=ph or tensor_state_digest(meta.state_dict())!=mh:raise ValueError('exposure or frozen reference mismatch')
  with torch.autocast('cuda',dtype=torch.bfloat16):null_check(price,meta,text,sample)
  metrics,pred,q=evaluate(price,meta,text,d,ids,dev,scale)
  if passes==0 and (not np.array_equal(initial_pred,pred) or not np.array_equal(initial_q,q)):raise ValueError('zero-pass predictions changed')
  state={'identity':ident,'epoch':passes,'updates':updates,'events_seen':seen,'model':text.state_dict(),'optimizer':optimizer.state_dict(),'curves':curves};atomic_torch(a.out/'final.pt',state)
  saved=torch.load(a.out/'final.pt',map_location='cpu',weights_only=False);text.load_state_dict(saved['model']);_,replayed,rq=evaluate(price,meta,text,d,ids,dev,scale)
  if not np.allclose(replayed,pred,rtol=1e-6,atol=1e-5) or not np.allclose(rq,q,rtol=1e-6,atol=1e-5):raise ValueError('full refit reload mismatch')
  np.savez_compressed(a.out/'private-fit-predictions.npz',event_ids=d['event_ids'],initial=initial_pred,initial_quantiles=initial_q,final=replayed,quantiles=rq)
  atomic_json(a.out/'learning-curves.json',curves);status.update(status='complete',completed_epoch=passes,updates=updates,events_seen=seen,zero_selected_passes=passes==0,initial_tensor_sha256=initial,final_tensor_sha256=tensor_state_digest(saved['model']),price_tensor_sha256=ph,metadata_tensor_sha256=mh,selected_checkpoint_reloaded=True,checkpoint_sha256=sha(a.out/'final.pt'),prediction_sha256=sha(a.out/'private-fit-predictions.npz'),elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),runtime={'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32 parameters, CUDA BF16 autocast'},wandb_run_id='sepfxt01');atomic_json(a.out/'status.json',status)
  artifact=wandb.Artifact('fed-sep-text-restoration-v1-full-text','model')
  for name in ('identity.json','initial-state.pt','learning-curves.json','status.json','final.pt','private-fit-predictions.npz'):artifact.add_file(str(a.out/name))
  run.log_artifact(artifact);exit_code=0
 except BaseException as e:
  status.update(status='failed',failure_type=type(e).__name__,failure_message=str(e),elapsed_seconds=time.monotonic()-started);atomic_json(a.out/'status.json',status);raise
 finally:
  if run is not None:run.finish(exit_code=exit_code)

def freeze_output(a):
 source=committed(a.code_commit);v1,d,audit,native,passes,price,metadata=inputs(a)
 check_encoder(audit,a.encoded_audit,a.code_commit)
 cp=a.text_output/'final.pt';status_path=a.text_output/'status.json';status=json.loads(status_path.read_text());state=torch.load(cp,map_location='cpu',weights_only=False)
 if (status.get('status')!='complete' or status.get('checkpoint_sha256')!=sha(cp) or status.get('selected_checkpoint_reloaded') is not True
     or status.get('completed_epoch')!=passes or status.get('updates')!=passes*6 or state['epoch']!=passes or state['identity'].get('native_selection_checkpoint_sha256')!=a.native_checkpoint_sha256
     or state['identity'].get('event_pack_sha256')!=a.patched_sha256 or state['identity'].get('v1_freeze_sha256')!=a.v1_freeze_sha256
     or state['identity'].get('source_sha256')!=source or status.get('initial_tensor_sha256')!=INIT or tensor_state_digest(state['model'])!=status.get('final_tensor_sha256')):raise ValueError('full text not frozen complete')
 if a.out.exists():raise FileExistsError('freeze output exists')
 root=a.out.parent.resolve()
 def relative(path):
  path=path.resolve()
  if not path.is_relative_to(root):raise ValueError('freeze dependency outside campaign')
  return str(path.relative_to(root))
 payload={'schema':'sep-text-restoration-freeze-v1','status':'complete','campaign_id':'fed-sep-text-restoration-v1','source_sha256':source,'code_commit':a.code_commit,
  'native_selection_checkpoint_sha256':a.native_checkpoint_sha256,'native_selection_status_sha256':sha(a.native_status),'native_patched_audit_sha256':sha(a.native_patched_audit),
  'text_checkpoint_path':relative(cp),'text_checkpoint_sha256':sha(cp),'text_status_path':relative(status_path),'text_status_sha256':sha(status_path),
  'original_v1_freeze_path':relative(a.v1_freeze),'original_v1_freeze_sha256':a.v1_freeze_sha256,
  'full_event_pack_sha256':a.patched_sha256,'full_event_audit_sha256':a.patched_audit_sha256,'selected_passes':passes,
  'text_initial_tensor_sha256':INIT,'text_final_tensor_sha256':status['final_tensor_sha256'],'later_patch_opened':False,'later_development_or_test_opened':False}
 atomic_json(a.out,payload)


def verify_frozen_sources(commit,source):
 if not re.fullmatch('[0-9a-f]{40}',commit or '') or set(source)!=set(SOURCES):raise ValueError('SEP frozen source identity mismatch')
 for name,digest in source.items():
  if sha(ROOT/name)!=digest or hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])).hexdigest()!=digest:raise ValueError('SEP frozen source differs: '+name)

def validate_freeze(path,pin,event_audit):
 if not re.fullmatch('[0-9a-f]{64}',pin) or sha(path)!=pin:raise ValueError('SEP freeze hash mismatch')
 f=json.loads(path.read_text());root=path.parent.resolve()
 if (f.get('schema')!='sep-text-restoration-freeze-v1' or f.get('status')!='complete' or f.get('campaign_id')!='fed-sep-text-restoration-v1'
     or f.get('later_patch_opened') is not False or f.get('later_development_or_test_opened') is not False or f.get('text_initial_tensor_sha256')!=INIT
     or type(f.get('selected_passes')) is not int or not 0<=f['selected_passes']<=200 or f['selected_passes']%10):raise ValueError('SEP freeze contract mismatch')
 verify_frozen_sources(f.get('code_commit'),f.get('source_sha256',{}))
 for k in ('text_checkpoint_sha256','text_status_sha256','original_v1_freeze_sha256','native_selection_checkpoint_sha256','native_selection_status_sha256','full_event_pack_sha256','full_event_audit_sha256','text_final_tensor_sha256'):
  if not re.fullmatch('[0-9a-f]{64}',f.get(k,'')):raise ValueError('SEP freeze malformed hash')
 def safe(field):
  p=Path(f[field+'_path']);target=(root/p).resolve()
  if p.is_absolute() or not target.is_relative_to(root) or sha(target)!=f[field+'_sha256']:raise ValueError('SEP freeze path/hash mismatch')
  return target
 checkpoint=safe('text_checkpoint');status_path=safe('text_status');old=safe('original_v1_freeze')
 base=freeze_gate(old,f['original_v1_freeze_sha256'],event_audit)
 status=json.loads(status_path.read_text());state=torch.load(checkpoint,map_location='cpu',weights_only=False);ident=state['identity']
 if (status.get('status')!='complete' or status.get('checkpoint_sha256')!=f['text_checkpoint_sha256'] or status.get('selected_checkpoint_reloaded') is not True
     or status.get('completed_epoch')!=f['selected_passes'] or state.get('epoch')!=f['selected_passes'] or status.get('updates')!=f['selected_passes']*6
     or status.get('initial_tensor_sha256')!=INIT or status.get('final_tensor_sha256')!=f['text_final_tensor_sha256'] or tensor_state_digest(state['model'])!=f['text_final_tensor_sha256']
     or ident.get('source_sha256')!=f.get('source_sha256') or ident.get('code_commit')!=f.get('code_commit') or ident.get('event_pack_sha256')!=f['full_event_pack_sha256']
     or ident.get('event_audit_sha256')!=f['full_event_audit_sha256'] or ident.get('native_selection_checkpoint_sha256')!=f['native_selection_checkpoint_sha256']
     or ident.get('v1_freeze_sha256')!=f['original_v1_freeze_sha256'] or ident.get('later_development_or_test_opened') is not False):raise ValueError('SEP full text checkpoint/status mismatch')
 return f,base,state

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True)
 for stage in ('train','freeze'):
  q=sub.add_parser(stage)
  for k in ('v1-freeze','original-audit','original-pack','patched-pack','patched-audit','native-checkpoint','native-status','native-patched-audit','native-patched-pack','encoded-audit','out'):q.add_argument('--'+k,type=Path,required=True)
  for k in ('v1-freeze-sha256','patched-sha256','patched-audit-sha256','native-checkpoint-sha256','code-commit'):q.add_argument('--'+k,required=True)
  if stage=='train':q.add_argument('--budget-seconds',type=int,required=True)
  else:q.add_argument('--text-output',type=Path,required=True)
 a=p.parse_args();return train(a) if a.stage=='train' else freeze_output(a)
if __name__=='__main__':main()
