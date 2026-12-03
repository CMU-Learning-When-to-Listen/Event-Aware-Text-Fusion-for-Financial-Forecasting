#!/usr/bin/env python3
"""Verify frozen-tail run and aggregate the preexisting paired internal predictions.

Usage: python analyze.py --frozen DIR --adapted DIR --foundation DIR --out DIR
No inference, training, outcome selection, or 149-document inputs are opened.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCE='1d5d16ae26fbdf0c5ce6026d20ecce9906b7ec4b'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from model.event_distribution_fusion import JointEarlyFusion

OLD_INPUT='b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b'
OLD_AUDIT='242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8'
FOUNDATION='e10b4b7f4dea5eba6c45d085c7abb65907ad25851bb094930aa417d26f7e99d7'
OLD_CHECKPOINTS={'Metadata':'efa72fab082d80bb8fd2d8123b2e4368bc30229e9c3fb296be439319b4f5281f',
                 'Text':'e5d3b86e80cb46dc33bb4ec260c347481bd114291c83605608f3a76ea0437e56'}
OLD_PREDICTIONS={'Metadata':'f945e261bb634e081b5efcad404331c43241abbf6dc5aaafa7d15cb341ab818b',
                 'Text':'07c5eb08a6c3dba8e217994ea63021ca950ff3c791b25dc8afb6379b70c12662'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def tensor_digest(state):
 h=hashlib.sha256()
 for name,value in sorted(state.items()):
  v=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def check_remote_manifest(path):
 root=path.parent
 for line in path.read_text().splitlines():
  digest,name=line.split('  ',1)
  if sha(root/name)!=digest:raise ValueError('local/remote hash mismatch: '+name)

def block_gain(delta,weights,instants,block):
 dates,inv=np.unique(np.asarray(instants).astype(str).astype('U10'),return_inverse=True)
 num=np.bincount(inv,weights=weights*delta);den=np.bincount(inv,weights=weights);rng=np.random.default_rng(20261128);sample=[]
 for _ in range(2000):
  starts=rng.integers(0,len(dates),size=int(np.ceil(len(dates)/block)))
  ix=((starts[:,None]+np.arange(block))%len(dates)).ravel()[:len(dates)]
  sample.append(num[ix].sum()/den[ix].sum())
 return {'gain_bp':float(num.sum()/den.sum()),'block_dates':block,'resamples':2000,'ci95_bp':np.quantile(sample,[.025,.975]).tolist()}

def run(frozen,adapted,foundation):
 check_remote_manifest(frozen/'remote-sha256.txt')
 if sha(ROOT/'model/event_distribution_fusion.py')!=sha(frozen/'repo/model/event_distribution_fusion.py'):
  raise ValueError('local model code differs from verified run')
 model=JointEarlyFusion([1.]*6)
 if sum(p.numel() for p in model.parameters() if p.requires_grad)!=453395 or sum(p.numel() for p in model.event_tail.parameters())!=396544:
  raise ValueError('model parameter count mismatch')
 model.event_tail.requires_grad_(False)
 if sum(p.numel() for p in model.parameters() if p.requires_grad)!=56851:raise ValueError('frozen-tail trainable count mismatch')
 if (frozen/'source-commit.txt').read_text().strip()!=SOURCE:raise ValueError('source commit mismatch')
 foundation_status=read(foundation/'status.json')
 if sha(foundation/'epoch-last.pt')!=FOUNDATION or foundation_status['checkpoint_sha256']!=FOUNDATION or foundation_status['status']!='complete':raise ValueError('foundation checkpoint mismatch')
 foundation_state=torch.load(foundation/'epoch-last.pt',map_location='cpu',weights_only=False)
 foundation_tensor=tensor_digest(foundation_state['best_model'])
 if sha(adapted/'inputs/prepared.npz')!=OLD_INPUT or sha(adapted/'inputs/prepared.json')!=OLD_AUDIT:raise ValueError('original event cache mismatch')
 with np.load(adapted/'inputs/prepared.npz',allow_pickle=False) as z:
  dev=z['dev_indices'];truth=z['targets_bp'][dev].copy();ids=z['event_ids'][dev].astype(str);instants=z['release_instants'][dev].astype(str);weights=z['weights'][dev].astype(float)
 if len(dev)!=57:raise ValueError('unexpected development count')
 rows={}; predictions={}; fingerprints={}
 for arm in ('Metadata','Text'):
  key='joint-'+arm.lower();new=frozen/key;old=adapted/key
  st,ident,curves=(read(new/name) for name in ('status.json','identity.json','learning-curves.json'))
  prior,prior_ident=(read(old/name) for name in ('status.json','identity.json'))
  state=torch.load(new/'epoch-last.pt',map_location='cpu',weights_only=False)
  initial=torch.load(new/'initial-state.pt',map_location='cpu',weights_only=False)['model']
  old_initial=torch.load(old/'initial-state.pt',map_location='cpu',weights_only=False)['model']
  if (st['status']!='complete' or st['completed_epoch']!=200 or st['validation_or_test_opened'] is not False
      or ident['code_commit']!=SOURCE or ident['arm']!=arm or ident['foundation_mode']!='joint'
      or ident['foundation_sha256']!=FOUNDATION or ident['event_pack_sha256']!=OLD_INPUT or ident['event_audit_sha256']!=OLD_AUDIT
      or ident['freeze_event_tail'] is not True or ident['trainable_parameter_count']!=56851 or ident['event_tail_parameter_count']!=396544):raise ValueError('frozen run identity mismatch')
  for k in ('foundation_sha256','foundation_status_sha256','event_pack_sha256','event_audit_sha256','dense_manifest_sha256','recipe'):
   if ident[k]!=prior_ident[k]:raise ValueError('original adapted settings mismatch: '+k)
  for name,digest in ident['source_sha256'].items():
   if sha(frozen/'repo'/name)!=digest:raise ValueError('frozen source mismatch')
  if (sha(new/'epoch-last.pt')!=st['checkpoint_sha256'] or sha(new/'initial-state.pt')!=st['initial_checkpoint_sha256']
      or sha(new/'private-dev-predictions.npz')!=st['private_prediction_sha256'] or sha(old/'epoch-last.pt')!=OLD_CHECKPOINTS[arm]
      or sha(old/'private-dev-predictions.npz')!=OLD_PREDICTIONS[arm] or prior['status']!='complete'):
   raise ValueError('checkpoint or prediction hash mismatch')
  if state['identity']!=ident or state['epoch']!=200 or state['updates']!=800 or state['events_seen']!=22800 or state['replay_seen']!=1638400 or curves!=state['curves'] or len(curves)!=201:
   raise ValueError('incomplete run or curves')
  if any(row['epoch']!=i or row['updates']!=i*4 for i,row in enumerate(curves)):
   raise ValueError('invalid epoch/update trace')
  initial_sha=tensor_digest(initial)
  if initial_sha!=tensor_digest(old_initial) or initial_sha!=st['initial_tensor_sha256'] or initial_sha!=prior['initial_tensor_sha256']:
   raise ValueError('paired initial tensor mismatch')
  for keyname,statusname in [('price.','frozen_base_tensor_sha256'),('event_tail.','event_tail_initial_tensor_sha256')]:
   def group(model):return tensor_digest({k[len(keyname):]:v for k,v in model.items() if k.startswith(keyname)})
   digests=[group(x) for x in (initial,state['model'],state['best_model'])]
   if len(set(digests))!=1 or digests[0]!=st[statusname]:raise ValueError('frozen tensor changed: '+keyname)
   if keyname=='price.' and digests[0]!=foundation_tensor:raise ValueError('frozen foundation weights differ from selected foundation')
  if not st['event_tail_unchanged'] or st['event_tail_final_tensor_sha256']!=st['event_tail_initial_tensor_sha256'] or st['selected_replay_max_delta_bp']!=0:
   raise ValueError('tail or CUDA selected replay mismatch')
  winner=min((x for x in curves if 'dev_mae_bp' in x),key=lambda x:(x['dev_mae_bp'],x['epoch']))
  if winner['epoch']!=st['best_epoch'] or winner['epoch']!=state['best_epoch'] or not np.isclose(winner['dev_mae_bp'],st['best_dev_mae_bp'],rtol=1e-12):raise ValueError('selection mismatch')
  for label,source,status in [('frozen',new,st),('adapted',old,prior)]:
   with np.load(source/'private-dev-predictions.npz',allow_pickle=False) as z:
    if not (np.array_equal(z['event_ids'].astype(str),ids) and np.array_equal(z['release_instants'].astype(str),instants)
         and np.array_equal(z['truth'],truth) and np.allclose(z['weights'],weights)):
     raise ValueError('prediction cohort alignment mismatch')
    selected=z['selected'].copy()
    if label=='frozen' and not np.array_equal(selected,state['best_dev_predictions']):raise ValueError('selected prediction state mismatch')
    mae=float(np.average(np.abs(truth[:,[3,5]]-selected[:,[3,5]]).mean(1),weights=weights))
    if not np.isclose(mae,status['best_dev_mae_bp'],rtol=1e-12,atol=1e-12):raise ValueError('selected MAE mismatch')
    predictions[label+'-'+arm]=selected;rows[label+'-'+arm]={'selected_pass':status['best_epoch'],'mae_20_30_bp':mae}
  fingerprints[arm]={'frozen_checkpoint_sha256':st['checkpoint_sha256'],'frozen_prediction_sha256':st['private_prediction_sha256'],
       'adapted_checkpoint_sha256':prior['checkpoint_sha256'],'adapted_prediction_sha256':prior['private_prediction_sha256'],
       'initial_tensor_sha256':initial_sha,'frozen_base_tensor_sha256':st['frozen_base_tensor_sha256'],
       'frozen_tail_tensor_sha256':st['event_tail_initial_tensor_sha256'],'selected_cuda_replay_max_delta_bp':st['selected_replay_max_delta_bp']}
  rows['frozen-'+arm]['curve']=[{'epoch':v['epoch'],'train_mae_bp':v.get('train_mae_bp'),'dev_mae_bp':v.get('dev_mae_bp')} for v in curves]
 errors={k:np.abs(truth[:,[3,5]]-v[:,[3,5]]).mean(1) for k,v in predictions.items()}
 pairs=[('frozen-Text','frozen-Metadata'),('adapted-Text','adapted-Metadata'),('frozen-Metadata','adapted-Metadata'),('frozen-Text','adapted-Text')]
 comparisons={a+'_vs_'+b:{str(k):block_gain(errors[b]-errors[a],weights,instants,k) for k in (5,10)} for a,b in pairs}
 return {'schema':'event-distribution-frozen-tail-inner-v1','status':'completed_exploratory','documents':len(ids),'release_dates':len(np.unique(instants.astype('U10'))),'arms':rows,'comparisons':comparisons,
 'metric':'equal-instant weighted mean 20/30-minute MAE; positive paired gain favors first item','limitations':'Same 57 inner-development documents selected each checkpoint; results are selection-biased, repeatedly exposed, exploratory and not an independent or causal validation. No 149-document cohort or test was opened.'},fingerprints


def plot(result,path):
 fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for arm,color in [('Metadata','#316d8c'),('Text','#bf7843')]:
  c=result['arms']['frozen-'+arm]['curve'];selected=result['arms']['frozen-'+arm]['selected_pass'];x=[r['epoch'] for r in c if r['dev_mae_bp'] is not None]
  y=[r['dev_mae_bp'] for r in c if r['dev_mae_bp'] is not None];ax.plot(x,y,label=arm,color=color);ax.axvline(selected,color=color,ls=':',alpha=.7)
 ax.set_xlabel('Pass');ax.set_ylabel('Inner development MAE (bp)');ax.set_title('Frozen-tail selection traces');ax.legend(frameon=False);ax.grid(alpha=.2)
 labels=['Frozen metadata','Frozen text','Adapted metadata','Adapted text'];keys=['frozen-Metadata','frozen-Text','adapted-Metadata','adapted-Text'];v=[result['arms'][k]['mae_20_30_bp'] for k in keys]
 bars=bx.barh(labels,v,color=['#729aab','#d8ac8c','#316d8c','#bf7843']);bx.invert_yaxis();bx.set_xlim(0,max(v)*1.2);bx.set_xlabel('Selected 20/30 MAE (bp)');bx.set_title('Same 57 selected examples')
 for bar,x in zip(bars,v):bx.text(x+.08,bar.get_y()+bar.get_height()/2,f'{x:.3f}',va='center',fontsize=9)
 fig.savefig(path,dpi=180);plt.close(fig)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('frozen','adapted','foundation','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();result,fp=run(a.frozen,a.adapted,a.foundation);a.out.mkdir(parents=True,exist_ok=True)
 (a.out/'metrics.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
 provenance={'source_commit':SOURCE,'event_pack_sha256':OLD_INPUT,'event_audit_sha256':OLD_AUDIT,'foundation_sha256':FOUNDATION,
   'arms':fp,'trainable_new_parameters':56851,'frozen_tail_parameters':396544,'complete_epochs':200,'updates':800,
   'selected_cuda_replay':'Run status reports zero maximum difference after CUDA reload; not rerun by this analyzer.',
   'source_sha256':read(a.frozen/'joint-metadata/identity.json')['source_sha256'],'remote_manifest_sha256':sha(a.frozen/'remote-sha256.txt')}
 (a.out/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True,allow_nan=False)+'\n');plot(result,a.out/'figure.png')
 print(json.dumps({'arms':{k:{x:y for x,y in v.items() if x!='curve'} for k,v in result['arms'].items()},'comparisons':result['comparisons']},indent=2))

if __name__=='__main__':main()
