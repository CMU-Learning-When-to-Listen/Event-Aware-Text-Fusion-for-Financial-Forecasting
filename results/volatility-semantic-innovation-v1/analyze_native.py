#!/usr/bin/env python3
"""Verify native training artifacts and summarize already-exposed selection data.

No training or later-development labels are loaded. Input directory is a private
mirror with an operator-captured remote SHA manifest; output is aggregate only.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from model.volatility_innovation import VolatilityPriceTransformer

PRICE_COMMIT='a09a8ac2710cbc2333eb59cebd7a0c86149347d9'
EVENT_COMMIT='0083bc4689cdc2f1438db06cafab1f052e92fd80'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(state):
 h=hashlib.sha256()
 for name,x in sorted(state.items()):
  x=x.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def require(ok,msg):
 if not ok:raise ValueError(msg)
def finite(x):
 if isinstance(x,dict):return all(finite(v) for v in x.values())
 if isinstance(x,list):return all(finite(v) for v in x)
 return not isinstance(x,float) or math.isfinite(x)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();root=a.input
 manifest=(root/'remote-sha256.txt').read_text().splitlines()
 for line in manifest:
  expected,relative=line.split('  ',1);require(sha(root/relative)==expected,'remote mirror mismatch: '+relative)
 require(len(manifest)==51,'unexpected manifest size')
 out={'scope':'Native train and selection only; no later development or test inputs. GPU replay values are reported by source jobs, not independently rerun.', 'mirror_files_verified':len(manifest),'price':{},'event':{}}
 init_params={};sts={};cps={};curves={}
 for mode in ('global','local'):
  q=root/mode;identity=read(q/'identity.json');status=read(q/'status.json');curve=read(q/'learning-curves.json');cal=read(q/'calibration.json')
  cp=torch.load(q/'epoch-last.pt',map_location='cpu',weights_only=False);initial=torch.load(q/'initial-state.pt',map_location='cpu',weights_only=False)
  require(identity['code_commit']==PRICE_COMMIT and identity['scope']=='native' and identity['mode']==mode and identity['score_arrays_opened'] is False,'price identity')
  require(identity['calibration_sha256']==sha(q/'calibration.json')==sha(root/'native-prepared/calibration.json') and identity['preparation_sha256']==sha(root/'native-prepared/preparation.json'),'calibration provenance')
  require((status['status'],status['completed_epoch'],status['updates'],status['examples_seen'])==('complete',60,4260,8654640),'price budget')
  require(sha(q/'epoch-last.pt')==status['checkpoint_sha256'] and cp['identity']==identity and cp['calibration']==cal and cp['curves']==curve,'price checkpoint')
  require(len(curve)==61 and [r['epoch'] for r in curve]==list(range(61)) and finite(curve),'price curves')
  best=min(range(61),key=lambda j:curve[j]['select']['median_mae_bp'])
  require(best==status['best_epoch']==cp['best_epoch'] and digest(cp['best_model'])==status['selected_tensor_sha256'],'price selection/tensor')
  require(status['selected_checkpoint_reloaded'] and all(np.isclose(status['replayed_metrics'][k],curve[best]['select'][k],rtol=1e-6,atol=1e-5) for k in ('median_mae_bp','outer_pinball_bp')),'price source replay')
  model=VolatilityPriceTransformer(cal,mode);keys=dict(model.named_parameters());init_params[mode]={k:initial['model'][k] for k in keys}
  require(digest(init_params[mode])==identity['initial_parameter_sha256']==status['initial_parameter_sha256'],'price initial tensor')
  out['price'][mode]={'selected_epoch':best,'initial_select_mae_bp':curve[0]['select']['median_mae_bp'],'selected_select_mae_bp':curve[best]['select']['median_mae_bp'],'final_select_mae_bp':curve[-1]['select']['median_mae_bp'],'initial_fit_mae_bp':curve[0]['fit']['median_mae_bp'],'final_fit_mae_bp':curve[-1]['fit']['median_mae_bp'],'source_replay':status['replayed_metrics'],'epochs':60,'updates':status['updates'],'examples_seen':status['examples_seen']}
  sts[mode]=status;cps[mode]=cp;curves[mode]=curve
 require(digest(init_params['global'])==digest(init_params['local']),'global/local initial parameters differ')
 pred={}
 for mode in ('metadata','text'):
  q=root/mode;identity=read(q/'identity.json');status=read(q/'status.json');curve=read(q/'learning-curves.json');cp=torch.load(q/'epoch-last.pt',map_location='cpu',weights_only=False);initial=torch.load(q/'initial-state.pt',map_location='cpu',weights_only=False)
  require(identity['code_commit']==EVENT_COMMIT and identity['stage']==mode and identity['validation_or_test_opened'] is False,'event identity')
  require(identity['price_checkpoint_sha256']==sts['local']['checkpoint_sha256'] and identity['price_selected_tensor_sha256']==sts['local']['selected_tensor_sha256'] and identity['price_selected_epoch']==sts['local']['best_epoch'],'event price dependency')
  if mode=='text':require(identity['metadata_checkpoint_sha256']==sts['metadata']['checkpoint_sha256'] and identity['synthetic_status_sha256']==sha(root/'synthetic/status.json') and status['metadata_frozen_unchanged'] is True,'text dependency')
  require((status['status'],status['completed_epoch'],status['updates'],status['events_seen'])==('complete',200,800,22800),'event budget')
  require(sha(q/'epoch-last.pt')==status['checkpoint_sha256'] and sha(q/'private-dev-predictions.npz')==status['prediction_sha256'] and sha(q/'initial-state.pt')==status['initial_checkpoint_sha256'] and cp['identity']==identity and cp['curves']==curve,'event checkpoint')
  require(len(curve)==201 and [r['epoch'] for r in curve]==list(range(201)) and finite(curve),'event curves')
  candidates=[r for r in curve if 'dev' in r]; require([r['epoch'] for r in candidates]==list(range(0,201,10)),'selection schedule')
  best=min(candidates,key=lambda r:r['dev']['mae_20_30_bp']);require(best['epoch']==status['best_epoch']==cp['best_epoch'] and digest(cp['best_model'])==status['selected_tensor_sha256'],'event selection/tensor')
  require(status['selected_checkpoint_reloaded'] and status['selected_replay_max_delta_bp']==0,'event source replay')
  require(status['price_tensor_sha256']==sts['local']['selected_tensor_sha256'] and digest(initial['metadata'])==status['metadata_initial_tensor_sha256'],'event frozen source')
  require(status['best_epoch']!=0 or digest(initial[mode])==digest(cp['best_model']),'zero selection initial tensor')
  with np.load(q/'private-dev-predictions.npz',allow_pickle=False) as z:pred[mode]={k:z[k].copy() for k in z.files}
  v=pred[mode];require(len(v['event_ids'])==56 and np.array_equal(v['selected'],cp['best_dev_predictions']) and np.array_equal(v['quantiles'][:,:,1],v['selected']) and (np.diff(v['quantiles'],axis=-1)>=0).all(),'event prediction identity')
  err=np.abs(v['selected']-v['truth']);mae=float(np.average(err[:,[3,5]].mean(1),weights=v['weights']));require(np.isclose(mae,status['best_dev_mae_bp'],atol=1e-5,rtol=1e-6),'event aggregate replay')
  out['event'][mode]={'selected_epoch':status['best_epoch'],'selected_dev_mae_bp':mae,'source_selected_replay_max_delta_bp':status['selected_replay_max_delta_bp'],'fit_at_zero_bp':curve[0]['fit']['mae_20_30_bp'],'fit_at_200_bp':curve[-1]['fit']['mae_20_30_bp'],'dev_at_200_bp':curve[-1]['dev']['mae_20_30_bp'],'epochs':200,'updates':800,'events_seen':22800}
  sts[mode]=status;curves[mode]=curve
 for key in ('event_ids','release_instants','truth','weights','initial','initial_quantiles','selected','quantiles'):
  require(np.array_equal(pred['metadata'][key],pred['text'][key]),'event paired mismatch '+key)
 require(sts['metadata']['best_epoch']==sts['text']['best_epoch']==0,'expected zero candidates')
 synth=read(root/'synthetic/status.json');sc=read(root/'synthetic/learning-curves.json')
 require(synth['code_commit']==EVENT_COMMIT and synth['status']=='complete' and synth['gate_pass'] and synth['market_targets_opened'] is False and synth['control_floor']==1 and synth['best_normalized_mae']==0 and finite(sc),'synthetic gate')
 require(synth['price_checkpoint_sha256']==sts['local']['checkpoint_sha256'] and synth['metadata_tensor_sha256']==sts['metadata']['selected_tensor_sha256'],'synthetic source dependency')
 require(sha(root/'synthetic/initial-state.pt')==synth['initial_checkpoint_sha256'] and sha(root/'synthetic/synthetic-final.pt')==synth['final_checkpoint_sha256'],'synthetic state file identity')
 require(all((root/(mode+'-exit-code.txt')).read_text().strip()=='0' for mode in ('global','local','metadata','text','synthetic')),'process exit')
 out['synthetic']={'gate_pass':True,'control_floor':synth['control_floor'],'best_normalized_mae':synth['best_normalized_mae'],'updates':synth['updates']}
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'native-aggregate.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for mode in ('global','local'):
  color={'global':'#28639c','local':'#1b8d57'}[mode]
  c=curves[mode];ax[0].plot([r['epoch'] for r in c],[r['select']['median_mae_bp'] for r in c],label=mode.title()+' selection',color=color);ax[0].plot([r['epoch'] for r in c],[r['fit']['median_mae_bp'] for r in c],linestyle='--',alpha=.55,label=mode.title()+' fit',color=color);ax[0].scatter([sts[mode]['best_epoch']],[c[sts[mode]['best_epoch']]['select']['median_mae_bp']],s=35,color=color)
 ax[0].set(title='Price: selection period',xlabel='Epoch',ylabel='Six-horizon MAE (bp)');ax[0].legend()
 for mode in ('metadata','text'):
  color={'metadata':'#28639c','text':'#1b8d57'}[mode]
  c=[r for r in curves[mode] if 'dev' in r];ax[1].plot([r['epoch'] for r in c],[r['dev']['mae_20_30_bp'] for r in c],label=mode.title()+' selection',color=color);ax[1].plot([r['epoch'] for r in c],[r['fit']['mae_20_30_bp'] for r in c],linestyle='--',alpha=.55,label=mode.title()+' fit',color=color)
 ax[1].scatter([0],[curves['metadata'][0]['dev']['mae_20_30_bp']],color='black',s=35,label='Selected: epoch 0');ax[1].set(title='Event: 56 inner-development documents',xlabel='Pass',ylabel='20/30-minute MAE (bp)');ax[1].legend();fig.tight_layout();fig.savefig(a.output/'native-selection-curves.png',dpi=160);plt.close(fig)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
