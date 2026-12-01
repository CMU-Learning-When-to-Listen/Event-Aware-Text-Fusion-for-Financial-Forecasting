#!/usr/bin/env python3
"""Verify saved CPU paragraph-reader evidence and publish aggregate-only results.

Uses original-training JSONL only to match release dates. No model inference,
additional fitting, original validation or test inputs are used.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.encode_fed_qwen_chunks import load_rows

AUDIT='5e7268d60e1ae0eb00fa09eeaf617f53e2473dcdd008f5a5ab543b599fa462e3'
COMMIT='43382b927e6bf1ffb323cf655354914004ddcd33'
ARMS=('PriceOnly','MLP-Metadata','MLP-Text','Attn-Metadata','Attn-Text')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def hash_remote(p):
 for line in p.read_text().splitlines():
  digest,name=line.split('  ',1)
  if sha(p.parent/name)!=digest:raise ValueError('remote/local file hash mismatch')
def block_gain(delta,w,dates,block):
 unique,inverse=np.unique(np.asarray(dates).astype(str).astype('U10'),return_inverse=True)
 num=np.bincount(inverse,weights=w*delta);den=np.bincount(inverse,weights=w);rng=np.random.default_rng(20261128);v=[]
 for _ in range(2000):
  start=rng.integers(0,len(unique),size=int(np.ceil(len(unique)/block)))
  idx=((start[:,None]+np.arange(block))%len(unique)).ravel()[:len(unique)]
  v.append(num[idx].sum()/den[idx].sum())
 return {'gain_bp':float(num.sum()/den.sum()),'ci95_bp':np.quantile(v,[.025,.975]).tolist(),'block_dates':block,'resamples':2000}

def verify(private,text_dir):
 for name in ('remote-sha256.txt','fit-remote-sha256.txt','replay-remote-sha256.txt'):hash_remote(private/name)
 out=private/'reader';audit=read(out/'audit.json');selection=read(out/'selection.json');replay=read(private/'verification/selected-replay.json')
 if (sha(out/'audit.json')!=AUDIT or audit['code_commit']!=COMMIT or selection['reviewed_audit_sha256']!=AUDIT
     or replay['audit_sha256']!=AUDIT or replay['status']!='complete' or replay['source_commit']!=COMMIT
     or not replay['pinned_original_initial_tensors_match'] or not replay['paired_metadata_mask_age_order_match']
     or audit['original_validation_or_test_opened'] is not False or (audit['fit_documents'],audit['development_documents'])!=(114,56)
     or audit['intersection_chronology']['cross_shared_bar_endpoints']!=0 or (private/'fit-process-exit-code.txt').read_text().strip()!='0'
     or (private/'replay-process-exit-code.txt').read_text().strip()!='0'):
  raise ValueError('execution or audit receipt mismatch')
 if sha(private/'replay.py')!=replay['entrypoint_sha256']:raise ValueError('replay source mismatch')
 inputrows={r['event_id']:r for r in load_rows(text_dir,'train')}; common=None;predictions={};runs={};fp={}
 for arm in ARMS:
  trace=read(out/(arm+'-inner.json')); selected=torch.load(out/(arm+'-inner-private-selected.pt'),map_location='cpu',weights_only=True)
  rp=replay['arms'][arm]
  if (trace['selected_updates']!=selected['selected_updates'] or trace['selected_updates']!=selection['selected_updates'][arm]
      or trace!=selection['inner'][arm] or rp['selected_updates']!=trace['selected_updates'] or rp['completed_updates']!=trace['completed_updates']
      or rp['max_abs_prediction_delta_bp']!=0 or rp['finite_recorded_gradient_checks']<=0 or rp['min_recorded_gradient_norm']<=0
      or trace['examples_seen']!=114*trace['completed_updates']):raise ValueError('trace/selection/replay mismatch')
  curve=trace['curve'];winner=min(curve,key=lambda x:(x['dev_mae_bp'],x['update']))
  if winner['update']!=trace['selected_updates'] or any(r['update']%25 for r in curve):raise ValueError('selection/check interval mismatch')
  for r in curve:
   if not np.isfinite(r['train_mae_bp']) or not np.isfinite(r['dev_mae_bp']) or (r['gradient_norm_preclip'] is not None and not np.isfinite(r['gradient_norm_preclip'])):
    raise ValueError('nonfinite trace')
  with np.load(out/(arm+'-inner-private-dev.npz'),allow_pickle=False) as z:
   ids=z['event_ids'].astype(str);truth=z['truth'].astype(float);pred=z['predictions'].astype(float);w=z['weights'].astype(float)
   if len(ids)!=56 or len(set(ids))!=56 or truth.shape!=(56,2) or pred.shape!=(56,2) or not np.isfinite(pred).all() or not np.isfinite(truth).all() or not np.isfinite(w).all() or np.any(w<=0):raise ValueError('invalid stored predictions')
   if hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=audit['intersection_chronology']['dev_ids_sha256']:raise ValueError('development event IDs mismatch')
   if common is None:common=(ids,truth,w)
   elif not all(np.array_equal(x,y) for x,y in zip(common,(ids,truth,w))):raise ValueError('paired outcomes/weights/IDs differ')
   if not all(x in inputrows for x in ids):raise ValueError('unknown training event ID')
   mae=float(np.average(np.abs(pred-truth).mean(1),weights=w))
   if not np.isclose(mae,winner['dev_mae_bp'],rtol=1e-6,atol=1e-6):raise ValueError('independent MAE mismatch')
   predictions[arm]=pred
  runs[arm]={'selected_updates':trace['selected_updates'],'completed_updates':trace['completed_updates'],'parameters':trace['parameters'],
    'selected_dev_mae_bp_fp32':winner['dev_mae_bp'],'recomputed_dev_mae_bp_float64':mae,
    'initial_train_mae_bp':curve[0]['train_mae_bp'],'final_train_mae_bp':curve[-1]['train_mae_bp'],
    'final_dev_mae_bp':curve[-1]['dev_mae_bp'],
    'curve':[{'update':r['update'],'train_mae_bp':r['train_mae_bp'],'dev_mae_bp':r['dev_mae_bp'],'gradient_norm_preclip':r['gradient_norm_preclip']} for r in curve]}
  fp[arm]={'trace_sha256':sha(out/(arm+'-inner.json')),'selected_weights_sha256':sha(out/(arm+'-inner-private-selected.pt')),
           'private_prediction_sha256':sha(out/(arm+'-inner-private-dev.npz')),'replay_max_abs_delta_bp':rp['max_abs_prediction_delta_bp']}
 ids,truth,w=common;instants=np.array([inputrows[k]['market_et'] for k in ids]); _,inverse,c=np.unique(instants,return_inverse=True,return_counts=True)
 if not np.allclose(w,1/c[inverse],rtol=1e-6,atol=1e-7):raise ValueError('instant weights mismatch')
 errors={k:np.abs(v-truth).mean(1) for k,v in predictions.items()}
 pairs=[('MLP-Text','MLP-Metadata'),('Attn-Text','Attn-Metadata'),('MLP-Text','PriceOnly'),('Attn-Text','PriceOnly')]
 comparisons={a+'_vs_'+b:{str(n):block_gain(errors[b]-errors[a],w,instants,n) for n in (5,10)} for a,b in pairs}
 metadata_equal=all(np.array_equal(predictions[k],predictions['MLP-Metadata']) for k in ('MLP-Text','Attn-Metadata','Attn-Text'))
 if not metadata_equal:raise ValueError('zero-head equivalence unexpectedly changed')
 result={'schema':'fed-paragraph-reader-train-v1','status':'completed_training_selection_only',
   'documents':170,'fit_documents':114,'development_documents':56,'fit_dates':audit['intersection_chronology']['fit_dates'],
   'development_dates':audit['intersection_chronology']['dev_dates'],'development_instants':len(np.unique(instants)),
   'cohort_id':audit['cohort_id'],'arms':runs,'paired_gain':comparisons,'all_four_zero_head_predictions_identical':metadata_equal,
   'interpretation':'All four selected heads are zero-correction; zero text/control gap is structural and does not prove text lacks information. Same events selected the checkpoints; uncertainty is exploratory without multiplicity correction.',
   'scope':'original training period only; no 149-document development, original test or final refit'}
 prov={'schema':'fed-paragraph-reader-train-provenance-v1','source_commit':COMMIT,'audit_sha256':AUDIT,
   'input_sha256':audit['input_sha256'],'source_sha256':audit['source_sha256'],'checkpoint_sha256':audit['selected_checkpoint_sha256'],
   'checkpoint_epoch':audit['selected_checkpoint_epoch'],'runtime':audit['runtime'],'chronology':audit['intersection_chronology'],
   'donor_changes':audit['donor_changes'],'arms':fp,'replay_sha256':sha(private/'verification/selected-replay.json'),
   'selected_replay':'independent CPU FP32 reload, all five exactly reproduced',
   'remote_hash_manifests_sha256':{n:sha(private/n) for n in ('remote-sha256.txt','fit-remote-sha256.txt','replay-remote-sha256.txt')},
   'limitations':audit['limitations']}
 return result,prov


def plot(data,path):
 colors={'PriceOnly':'#777777','MLP-Metadata':'#71a3b7','MLP-Text':'#28627c','Attn-Metadata':'#d5a17b','Attn-Text':'#a35829'}
 fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
 for name in ARMS:
  c=data['arms'][name]['curve'];ax.plot([r['update'] for r in c],[r['dev_mae_bp'] for r in c],label=name,color=colors[name])
 ax.set_xlabel('Full-batch updates');ax.set_ylabel('Inner development MAE (bp)');ax.set_title('Same 56 selection documents');ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
 values=[data['arms'][name]['recomputed_dev_mae_bp_float64'] for name in ARMS]; bars=bx.barh(ARMS,values,color=[colors[n] for n in ARMS]);bx.invert_yaxis();bx.set_xlim(0,max(values)*1.2);bx.set_xlabel('Selected 20/30 MAE (bp)');bx.set_title('Selected checkpoint')
 for bar,x in zip(bars,values):bx.text(x+.08,bar.get_y()+bar.get_height()/2,f'{x:.3f}',va='center',fontsize=8)
 fig.savefig(path,dpi=180);plt.close(fig)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--private',required=True,type=Path);p.add_argument('--train-text-dir',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 result,provenance=verify(a.private,a.train_text_dir);a.out.mkdir(parents=True,exist_ok=True)
 for name,obj in [('metrics.json',result),('provenance.json',provenance)]:(a.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
 plot(result,a.out/'figure.png')
 print(json.dumps({k:{'selected':v['selected_updates'],'completed':v['completed_updates'],'mae':v['recomputed_dev_mae_bp_float64']} for k,v in result['arms'].items()},indent=2))
if __name__=='__main__':main()
