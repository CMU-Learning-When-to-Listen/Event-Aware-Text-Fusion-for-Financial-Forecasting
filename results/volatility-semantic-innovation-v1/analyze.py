#!/usr/bin/env python3
"""Independently recompute repeated-development aggregates from private outputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PREDICTORS=('GlobalPrice','LocalPrice','Metadata','Text','GlobalInitial','LocalInitial')
CONSTANTS=('Persistence','FullPriceMedian','EventWeightedMedian')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1048576),b''):h.update(c)
 return h.hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def blocks(values,w,instants,size):
 dates=np.asarray(instants).astype(str).astype('U10');_,inv=np.unique(dates,return_inverse=True);n=inv.max()+1
 num=np.bincount(inv,weights=w*values);den=np.bincount(inv,weights=w);rng=np.random.default_rng(20261128);out=[]
 for _ in range(2000):
  starts=rng.integers(0,n,size=int(np.ceil(n/size)));indices=((starts[:,None]+np.arange(size))%n).ravel()[:n];out.append(num[indices].sum()/den[indices].sum())
 return {'gain_bp':float(num.sum()/den.sum()),'date_block_length':size,'resamples':2000,'ci95_bp':np.quantile(out,[.025,.975]).tolist()}
def tensor_digest(state):
 h=hashlib.sha256()
 for name,tensor in sorted(state.items()):
  tensor=tensor.detach().cpu().contiguous();h.update(name.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def weighted_median(y,w):
 result=[]
 for col in y.T:
  idx=np.argsort(col,kind='stable');result.append(col[idx[np.searchsorted(np.cumsum(w[idx]),w.sum()/2,side='left')]])
 return np.asarray(result)
def main():
 p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--full-returns',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=a.private
 original=json.loads((r/'score-v2/metrics.json').read_text());receipt=json.loads((r/'predictions-v2/frozen-predictions.json').read_text());freeze=json.loads((r/'full-freeze.json').read_text());audit=json.loads((r/'development-v2/audit.json').read_text());fp=r/'score-v2/private-scored-predictions.npz';predfile=r/'predictions-v2/predictions.npz'
 assert original['status']=='completed_repeated_development' and receipt['status']=='complete' and freeze['status']=='complete' and original['documents']==142
 assert freeze['no_development_selection'] is True and freeze['later_development_or_test_opened'] is False and receipt['development_labels_opened'] is False and receipt['null_semantics_exact'] is True
 assert sha(r/'development-v2/audit.json')==receipt['feature_audit_sha256'] and audit['features_sha256']==receipt['features_sha256'] and audit['later_labels_opened'] is False
 assert sha(r/'full-freeze.json')==original['freeze_sha256']==receipt['freeze_sha256']==audit['freeze_sha256']
 assert sha(fp)==original['private_prediction_sha256'] and sha(predfile)==receipt['prediction_sha256'] and sha(r/'predictions-v2/frozen-predictions.json')==original['predictions_receipt_sha256']
 assert sha(r/'full-events/events.npz')=='5efa151207eb876f0017e41814def904a89d5328da9f993a01956d13d8039083' and sha(r/'full-events/audit.json')=='3348cebae5bd3ea720a1214dac6e1aceafa19a08b08d8781868ef2895ac4aba5'
 assert sha(a.full_returns)=='0427d67b0107d38de343c00840b1b68e84dedd2fad2fbc293d7b123ac0761198'
 with np.load(fp,allow_pickle=False) as z:d={k:z[k] for k in z.files}
 with np.load(predfile,allow_pickle=False) as z:
  assert set(z.files)==set(d)-{'truth'} and all(np.array_equal(z[k],d[k]) for k in z.files)
 with np.load(r/'full-events/events.npz',allow_pickle=False) as z:
  ev,ew,ix=z['targets_bp'],z['weights'],z['all_indices'];assert ev.shape==(170,6) and np.array_equal(ix,np.arange(170));eventmedian=weighted_median(ev,ew)
 y=d['truth'].astype(np.float64);w=d['weights'].astype(np.float64);inst=d['release_instants'];full=np.load(a.full_returns,mmap_mode='r',allow_pickle=False);assert full.shape==(205201,6) and np.isfinite(full).all()
 const={'Persistence':np.zeros(6),'FullPriceMedian':np.median(full,axis=0),'EventWeightedMedian':eventmedian}
 for name,x in const.items():assert np.allclose(x,original['constants_train_only_bp'][name],atol=1e-12,rtol=0)
 assert y.shape==(142,6) and len(set(d['event_ids'].astype(str)))==142 and np.isfinite(y).all()
 assert len(set(inst.astype(str)))==original['release_instants'] and len(set(inst.astype(str).astype('U10')))==original['dates']
 _,inv,cnt=np.unique(inst.astype(str),return_inverse=True,return_counts=True);assert np.allclose(w,1/cnt[inv],atol=1e-7,rtol=1e-6)
 out={};err={};risk={}
 for name in (*PREDICTORS,*CONSTANTS):
  pred=d[name].astype(np.float64) if name in PREDICTORS else np.broadcast_to(const[name],y.shape);e=np.abs(y-pred);h=np.average(e,axis=0,weights=w);err[name]=e[:,[3,5]].mean(axis=1)
  v={'mae_20_30_bp':float(h[[3,5]].mean()),'mae_all6_bp':float(h.mean()),'mae_by_horizon_bp':{str((i+1)*5):float(x) for i,x in enumerate(h)}}
  if name in PREDICTORS:
   q=d[name+'_quantiles'].astype(np.float64);assert q.shape==(142,6,3) and np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all() and np.array_equal(q[:,:,1],pred)
   residual=y[:,:,None]-q;tau=np.array([.1,.5,.9]);loss=np.maximum(tau*residual,(tau-1)*residual);risk[name]=loss.mean(axis=(1,2));v.update(pinball_mean_all6_bp=float(np.average(risk[name],weights=w)),pinball_mean_20_30_bp=float(np.average(loss[:,[3,5]].mean(axis=(1,2)),weights=w)),pinball_by_quantile_all6_bp={str(t):float(np.average(loss[:,:,i].mean(axis=1),weights=w)) for i,t in enumerate(tau)})
   for label,ii in (('all6',np.arange(6)),('20_30',np.array([3,5]))):
    v['coverage80_'+label]=float(np.average(((y[:,ii]>=q[:,ii,0])&(y[:,ii]<=q[:,ii,2])).mean(axis=1),weights=w));v['width80_'+label+'_bp']=float(np.average((q[:,ii,2]-q[:,ii,0]).mean(axis=1),weights=w))
  expected=original['metrics'][name]
  for key,value in v.items():
   if isinstance(value,dict):
    for k,x in value.items():assert np.isclose(x,expected[key][k],rtol=1e-10,atol=1e-10)
   else:assert np.isclose(value,expected[key],rtol=1e-10,atol=1e-10)
  out[name]=v
 pairs={}
 for name,existing in original['paired_gain'].items():
  candidate,base=name.split('_vs_');pairs[name]={str(k):blocks(err[base]-err[candidate],w,inst,k) for k in (5,10)}
  for k in ('5','10'):
   assert np.isclose(pairs[name][k]['gain_bp'],existing[k]['gain_bp'],atol=1e-10) and np.allclose(pairs[name][k]['ci95_bp'],existing[k]['ci95_bp'],atol=1e-10)
 pairs['LocalPrice_vs_LocalInitial']={str(k):blocks(err['LocalInitial']-err['LocalPrice'],w,inst,k) for k in (5,10)}
 risks={}
 for name,existing in original['secondary_all6_pinball_gain'].items():
  candidate,base=name.split('_vs_');risks[name]={str(k):blocks(risk[base]-risk[candidate],w,inst,k) for k in (5,10)}
  for k in ('5','10'):
   assert np.isclose(risks[name][k]['gain_bp'],existing[k]['gain_bp'],atol=1e-10) and np.allclose(risks[name][k]['ci95_bp'],existing[k]['ci95_bp'],atol=1e-10)
 risks['LocalInitial_vs_GlobalInitial']={str(k):blocks(risk['GlobalInitial']-risk['LocalInitial'],w,inst,k) for k in (5,10)}
 assert np.array_equal(d['Text'],d['Metadata']) and np.array_equal(d['Metadata'],d['LocalPrice'])
 assert np.array_equal(d['Text_quantiles'],d['Metadata_quantiles']) and np.array_equal(d['Metadata_quantiles'],d['LocalPrice_quantiles'])
 for name,folder in [('GlobalPrice','full-global'),('LocalPrice','full-local'),('Metadata','full-metadata'),('Text','full-text')]:
  status=json.loads((r/folder/'status.json').read_text());component=freeze['components'][name];assert status['status']=='complete' and status['checkpoint_sha256']==component['checkpoint_sha256'] and status.get('selected_tensor_sha256',status.get('final_tensor_sha256'))==component['selected_tensor_sha256']
  assert status.get('completed_epoch',status.get('selected_epoch'))==component['selected_epoch']
  ident=json.loads((r/folder/'identity.json').read_text())
  if name in ('GlobalPrice','LocalPrice'):assert ident['scope']=='full' and ident['mode']==('global' if name=='GlobalPrice' else 'local')
  else:
   assert ident['stage']==('metadata' if name=='Metadata' else 'text') and ident['price_checkpoint_sha256']==freeze['components']['LocalPrice']['checkpoint_sha256'] and ident['no_development_selection'] is True
   if name=='Text':assert ident['metadata_checkpoint_sha256']==freeze['components']['Metadata']['checkpoint_sha256']
  checkpoint=r/component['checkpoint_path'];assert sha(checkpoint)==component['checkpoint_sha256']
  state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert state['epoch']==component['selected_epoch'] and tensor_digest(state['model'])==component['selected_tensor_sha256']
 outdir=a.out;outdir.mkdir(parents=True,exist_ok=True)
 metrics={'schema':'volatility-semantic-independent-aggregates-v1','documents':142,'release_instants':len(set(inst.astype(str))),'dates':len(set(inst.astype(str).astype('U10'))),'metrics':out,'paired_gain':pairs,'secondary_all6_pinball_gain':risks,'constants_train_only_bp':{k:v.tolist() for k,v in const.items()},'engineering_decision':original['engineering_decision'],'exact_equality':'Both event stages selected pass zero: Text = Metadata = LocalPrice, including quantiles.','uncertainty':'2000 circular date-block percentile resamples, fixed seed 20261128, 5/10 date blocks; no multiplicity adjustment','scope':'Repeatedly exposed development; not independent confirmation.'}
 write(outdir/'metrics.json',metrics)
 prov={'schema':'volatility-semantic-independent-provenance-v1','freeze_sha256':sha(r/'full-freeze.json'),'prediction_receipt_sha256':sha(r/'predictions-v2/frozen-predictions.json'),'prediction_sha256':sha(predfile),'private_scored_prediction_sha256':sha(fp),'score_metrics_sha256':sha(r/'score-v2/metrics.json'),'development_audit_sha256':sha(r/'development-v2/audit.json'),'full_event_pack_sha256':sha(r/'full-events/events.npz'),'full_event_audit_sha256':sha(r/'full-events/audit.json'),'full_price_returns_sha256':sha(a.full_returns),'component_checkpoints_sha256':{k:v['checkpoint_sha256'] for k,v in freeze['components'].items()},'component_selected_tensors_sha256':{k:v['selected_tensor_sha256'] for k,v in freeze['components'].items()},'selected_passes':{k:v['selected_epoch'] for k,v in freeze['components'].items()},'source_commit':receipt['code_commit'],'source_sha256':receipt['source_sha256'],'analysis_sha256':sha(Path(__file__)),'method':'NumPy recomputation from private frozen predictions and train-only medians; compared every stored score and all stored paired intervals, plus independently loaded and hashed all four checkpoint tensors; extra LocalInitial comparisons are secondary.', 'privacy':'No individual events, labels or predictions published.'}
 write(outdir/'provenance.json',prov)
 fig,ax=plt.subplots(1,2,figsize=(10,4));names=['GlobalPrice','LocalPrice','Metadata','Text','Persistence'];ax[0].bar(['Global','Local','Meta','Text','Zero'],[out[n]['mae_20_30_bp'] for n in names],color=['#87999c','#276a70','#78a79f','#78a79f','#a5a5a5']);ax[0].set_ylabel('MAE (bp), 20/30 min');ax[0].set_title('Repeated-development forecasts');ax[0].set_ylim(0,max(out[n]['mae_20_30_bp'] for n in names)*1.12)
 risknames=['GlobalInitial','GlobalPrice','LocalInitial','LocalPrice'];ax[1].bar(['Global\ninitial','Global\ntrained','Local\ninitial','Local\ntrained'],[out[n]['pinball_mean_all6_bp'] for n in risknames],color=['#c3cccc','#87999c','#9fc4ba','#276a70']);ax[1].set_ylabel('Mean pinball (bp), all horizons');ax[1].set_title('Initial and trained interval scores')
 for x in ax:x.grid(axis='y',alpha=.18);x.set_axisbelow(True)
 fig.tight_layout();fig.savefig(outdir/'figure.png',dpi=150,metadata={'Software':'matplotlib'});plt.close(fig)
 local=out['LocalPrice']['mae_20_30_bp'];zero=out['Persistence']['mae_20_30_bp'];rel=100*(zero-local)/zero
 (outdir/'summary.md').write_text(f'''# Volatility-semantic innovation v1: repeated-development baseline\n\nThe frozen v1 pipeline did not demonstrate the prespecified text benefit. On 142 previously exposed development documents, Local Price, Metadata and Text all produced exactly the same forecasts because both event heads selected zero training passes. The zero Text-versus-Metadata gain and interval follow from that selection; they do not prove that all text lacks useful information. This result is the v1 baseline for the subsequent source-recovery work.\n\n| Forecast | 20/30-minute MAE (bp) | All-six mean pinball (bp) |\n|---|---:|---:|\n'''+''.join(f"| {n} | {out[n]['mae_20_30_bp']:.6f} | {out[n].get('pinball_mean_all6_bp',float('nan')):.6f} |\n" for n in ('GlobalInitial','GlobalPrice','LocalInitial','LocalPrice','Metadata','Text'))+f'''| Persistence | {zero:.6f} | — |\n| Full-price training median | {out['FullPriceMedian']['mae_20_30_bp']:.6f} | — |\n| Event-training weighted median | {out['EventWeightedMedian']['mae_20_30_bp']:.6f} | — |\n\nLocal Price has a descriptive {rel:.2f}% lower MAE than Persistence, a {pairs['LocalPrice_vs_Persistence']['5']['gain_bp']:.3f} bp gain with 5-date CI {pairs['LocalPrice_vs_Persistence']['5']['ci95_bp']} and 10-date CI {pairs['LocalPrice_vs_Persistence']['10']['ci95_bp']}. Local versus Global gains {pairs['LocalPrice_vs_GlobalPrice']['5']['gain_bp']:.3f} bp with respective intervals {pairs['LocalPrice_vs_GlobalPrice']['5']['ci95_bp']} and {pairs['LocalPrice_vs_GlobalPrice']['10']['ci95_bp']}. Both comparisons cross zero at both block lengths; these repeatedly examined development results do not establish a reliable price advantage. LocalInitial has the same zero median as Persistence; its interval scores provide the necessary comparison for fixed volatility scaling before learning. In the all-six pinball contrast, Local versus Global gains {risks['LocalPrice_vs_GlobalPrice']['5']['gain_bp']:.3f} bp with intervals {risks['LocalPrice_vs_GlobalPrice']['5']['ci95_bp']} and {risks['LocalPrice_vs_GlobalPrice']['10']['ci95_bp']}; Local versus LocalInitial gains {risks['LocalPrice_vs_LocalInitial']['5']['gain_bp']:.3f} bp with intervals {risks['LocalPrice_vs_LocalInitial']['5']['ci95_bp']} and {risks['LocalPrice_vs_LocalInitial']['10']['ci95_bp']}. The latter crosses zero and does not isolate a learned risk advantage. Local's observed all-six 80% interval coverage is {out['LocalPrice']['coverage80_all6']*100:.1f}%, a descriptive result rather than a proper score. See [metrics](metrics.json) for both block lengths, horizon details and all prespecified comparisons.\n\nFull price training used 205,201 original-training windows; Global and Local transferred the selected 12 and 9 passes. Metadata and Text transferred zero passes. The 142 documents come from a source-defined 149-document subset, with 132 release instants and 119 dates; the same period has been repeatedly exposed. The first preparation attempt failed before predictions and label access because timestamp units differed; the corrected run preserved the frozen models and is documented in [preparation recovery](preparation-recovery.json). No independent confirmation, trading result or causal attribution follows.\n''')
if __name__=='__main__':main()
