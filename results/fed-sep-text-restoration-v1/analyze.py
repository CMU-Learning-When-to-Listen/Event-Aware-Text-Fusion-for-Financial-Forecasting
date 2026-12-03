#!/usr/bin/env python3
"""Independent aggregate verification for SEP restoration, no public raw rows."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEXT_INIT='573df5f0d7e74ac2f5f47675f56fd2de188770759b1385ff3ba4401b0bdf42ec'
OLD_SCORE='800695d309ab5e37d4541a2ce9051b8dd13dcd39c94f93d0ff4c09e444db9b65'
OLD_METRICS='c4e5b3fe93a873f89e33169af11d2a5e12e058ae06e6231f2badab2bc7c28bc6'
ORIGINAL={'native':'f7fcc81875ed31bc7ce5e0b4c8711b120cd06db0b1557de789297c6a8a13e6c0','full':'5efa151207eb876f0017e41814def904a89d5328da9f993a01956d13d8039083'}
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def td(state):
 h=hashlib.sha256()
 for name,value in sorted(state.items()):
  x=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def interval(values,w,instants,block):
 _,ix=np.unique(np.asarray(instants).astype(str).astype('U10'),return_inverse=True);n=ix.max()+1;num=np.bincount(ix,weights=w*values);den=np.bincount(ix,weights=w);rng=np.random.default_rng(20261128);draw=[]
 for _ in range(2000):
  starts=rng.integers(0,n,size=int(np.ceil(n/block)));ids=((starts[:,None]+np.arange(block))%n).ravel()[:n];draw.append(num[ids].sum()/den[ids].sum())
 return float(num.sum()/den.sum()),np.quantile(draw,[.025,.975]).tolist()
def compare_banks(original,patched,addition):
 ids=original['event_ids'].astype(str);added=addition['event_ids'].astype(str);lookup={k:i for i,k in enumerate(added)};oo=original['doc_offsets'];po=patched['doc_offsets'];ao=addition['doc_offsets']
 assert len(ids)==170 and len(added)==16 and len(lookup)==16 and set(lookup)<=set(ids) and set(original)==set(patched)
 for key in original:
  if key not in ('doc_offsets','chunk_embeddings'):assert original[key].dtype==patched[key].dtype and np.array_equal(original[key],patched[key])
 for i,event in enumerate(ids):
  old=original['chunk_embeddings'][oo[i]:oo[i+1]];new=patched['chunk_embeddings'][po[i]:po[i+1]]
  assert np.array_equal(new[:len(old)],old)
  extra=addition['chunk_embeddings'][ao[lookup[event]]:ao[lookup[event]+1]] if event in lookup else np.empty((0,1024),dtype=old.dtype)
  assert np.array_equal(new[len(old):],extra)
 return {'events':170,'patched_events':16,'old_chunks':len(original['chunk_embeddings']),'added_chunks':len(addition['chunk_embeddings'])}
def metric(y,pred,q,w):
 err=np.abs(y-pred);h=np.average(err,axis=0,weights=w);result={'mae_20_30_bp':float(h[[3,5]].mean()),'mae_all6_bp':float(h.mean()),'mae_by_horizon_bp':{str(5*(i+1)):float(x) for i,x in enumerate(h)}}
 if q is not None:
  assert np.isfinite(q).all() and np.array_equal(q[:,:,1],pred) and (np.diff(q,axis=-1)>=0).all()
  r=y[:,:,None]-q;t=np.array([.1,.5,.9]);loss=np.maximum(t*r,(t-1)*r);result.update(pinball_mean_all6_bp=float(np.average(loss.mean(axis=(1,2)),weights=w)),pinball_mean_20_30_bp=float(np.average(loss[:,[3,5]].mean(axis=(1,2)),weights=w)),pinball_by_quantile_all6_bp={str(v):float(np.average(loss[:,:,i].mean(axis=1),weights=w)) for i,v in enumerate(t)})
  for label,ix in (('all6',np.arange(6)),('20_30',np.array([3,5]))):result['coverage80_'+label]=float(np.average(((y[:,ix]>=q[:,ix,0])&(y[:,ix]<=q[:,ix,2])).mean(axis=1),weights=w));result['width80_'+label+'_bp']=float(np.average((q[:,ix,2]-q[:,ix,0]).mean(axis=1),weights=w))
 return result,err[:,[3,5]].mean(axis=1),None if q is None else loss.mean(axis=(1,2))
def write(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
 a=argparse.ArgumentParser();
 for k in ('private','native-original','full-original','v1-native','v1-scored','v1-metrics','out'):a.add_argument('--'+k,type=Path,required=True)
 a=a.parse_args();p=a.private;freeze=json.loads((p/'full-freeze.json').read_text());native=json.loads((p/'native-text/status.json').read_text());full=json.loads((p/'full-text/status.json').read_text());curves=json.loads((p/'native-text/learning-curves.json').read_text());ea=json.loads((p/'encoded-train/aggregate.json').read_text())
 assert freeze['schema']=='sep-text-restoration-freeze-v1' and freeze['status']=='complete' and freeze['later_patch_opened'] is False and freeze['later_development_or_test_opened'] is False
 assert native['status']=='complete' and native['completed_epoch']==200 and native['updates']==800 and native['events_seen']==22800 and native['best_epoch']==0 and native['selected_checkpoint_reloaded'] is True
 assert full['status']=='complete' and full['completed_epoch']==0 and full['updates']==0 and full['events_seen']==0 and full['zero_selected_passes'] is True and full['selected_checkpoint_reloaded'] is True
 assert len(curves)==201 and [x['epoch'] for x in curves]==list(range(201)) and all(np.isfinite(x['mean_gradient_norm']) for x in curves[1:])
 candidates=[x for x in curves if 'dev' in x];best=min(x['dev']['mae_20_30_bp'] for x in candidates);assert curves[0]['dev']['mae_20_30_bp']==best and all(x['dev']['mae_20_30_bp']>best for x in candidates[1:])
 nc=p/'native-text/epoch-last.pt';fc=p/'full-text/final.pt';assert sha(nc)==native['checkpoint_sha256']==freeze['native_selection_checkpoint_sha256'] and sha(fc)==full['checkpoint_sha256']==freeze['text_checkpoint_sha256']
 native_cp=torch.load(nc,map_location='cpu',weights_only=False);full_cp=torch.load(fc,map_location='cpu',weights_only=False);old_cp=torch.load(a.v1_native/'text/epoch-last.pt',map_location='cpu',weights_only=False)
 assert td(native_cp['best_model'])==td(full_cp['model'])==td(old_cp['best_model'])==TEXT_INIT and td(native_cp['model'])!=TEXT_INIT
 with np.load(p/'encoded-train/train.npz',allow_pickle=False) as z:add={k:z[k] for k in z.files}
 assert sha(p/'encoded-train/train.npz')==ea['encoded_npz_sha256'] and len(ea['event_ids'])==16
 proofs={}
 for scope,original in (('native',a.native_original),('full',a.full_original)):
  assert sha(original)==ORIGINAL[scope];audit=json.loads((p/(scope+'-inputs/audit.json')).read_text());path=p/(scope+'-inputs/events.npz');assert sha(path)==audit['patched_pack_sha256']
  with np.load(original,allow_pickle=False) as z:o={k:z[k] for k in z.files}
  with np.load(path,allow_pickle=False) as z:new={k:z[k] for k in z.files}
  proofs[scope]=compare_banks(o,new,add)
 with np.load(p/'native-text/private-dev-predictions.npz',allow_pickle=False) as z:nd={k:z[k] for k in z.files}
 with np.load(a.v1_native/'text/private-dev-predictions.npz',allow_pickle=False) as z:
  assert set(z.files)==set(nd) and all(np.array_equal(z[k],nd[k]) for k in nd)
 assert np.array_equal(nd['initial'],nd['selected']) and np.array_equal(nd['initial_quantiles'],nd['quantiles'])
 nat_mae=float(np.average(np.abs(nd['truth'].astype(float)-nd['selected'].astype(float))[:,[3,5]].mean(axis=1),weights=nd['weights']))
 assert np.isclose(nat_mae,native['best_dev_mae_bp'],atol=1e-5)
 # Reconstruct the actual later bank, not just its producer receipt.
 assert sha(p/'v1-development-features.npz')=='642ec7e00a726580fe2bf68ccee743e06a762778da8833e02686f4cd5783543f'
 fa=json.loads((p/'development/audit.json').read_text());va=json.loads((p/'encoded-val/aggregate.json').read_text())
 assert fa['status']=='complete' and fa['later_labels_opened'] is False and fa['freeze_sha256']==sha(p/'full-freeze.json') and sha(p/'development/features.npz')==fa['features_sha256'] and sha(p/'encoded-val/val.npz')==va['encoded_npz_sha256']==fa['later_encoded_sha256']
 with np.load(p/'v1-development-features.npz',allow_pickle=False) as z:oldf={k:z[k] for k in z.files}
 with np.load(p/'development/features.npz',allow_pickle=False) as z:newf={k:z[k] for k in z.files}
 with np.load(p/'full-inputs/events.npz',allow_pickle=False) as z:trainbank={k:z[k] for k in ('event_ids','doc_offsets','chunk_embeddings')}
 with np.load(p/'encoded-val/val.npz',allow_pickle=False) as z:valadd={k:z[k] for k in ('event_ids','doc_offsets','chunk_embeddings')}
 assert set(oldf)==set(newf) and all(np.array_equal(oldf[k],newf[k]) and oldf[k].dtype==newf[k].dtype for k in oldf if k not in ('doc_offsets','chunk_embeddings'))
 ids=oldf['event_ids'].astype(str);oo=oldf['doc_offsets'];no=newf['doc_offsets'];vo=valadd['doc_offsets'];to=trainbank['doc_offsets'];vl={v:i for i,v in enumerate(valadd['event_ids'].astype(str))};assert len(vl)==4 and np.array_equal(ids[:170],trainbank['event_ids'].astype(str))
 changed=[]
 for i,event in enumerate(ids):
  old=oldf['chunk_embeddings'][oo[i]:oo[i+1]];new=newf['chunk_embeddings'][no[i]:no[i+1]];assert np.array_equal(new[:len(old)],old)
  if i<170:expected=trainbank['chunk_embeddings'][to[i]:to[i+1]]
  elif event in vl:
   j=vl[event];expected=np.concatenate((old,valadd['chunk_embeddings'][vo[j]:vo[j+1]]))
  else:expected=old
  assert np.array_equal(new,expected)
  if len(new)>len(old):changed.append(event)
 assert len(changed)==20 and set(changed)==set(fa['train_patched_ids'])|set(fa['development_patched_ids'])
 proofs['later']={'events':312,'train_patched':16,'development_patched':4,'nonsemantic_and_original_prefixes_equal':True}
 # The 142-event score is only consumed after its own frozen prediction receipt.
 score=json.loads((p/'score/metrics.json').read_text());receipt=json.loads((p/'predictions/frozen-predictions.json').read_text());npred=p/'predictions/predictions.npz';nscore=p/'score/private-scored-predictions.npz'
 assert receipt['status']=='complete' and receipt['development_labels_opened'] is False and receipt['freeze_sha256']==sha(p/'full-freeze.json') and sha(npred)==receipt['prediction_sha256'] and sha(p/'predictions/frozen-predictions.json')==score['prediction_receipt_sha256'] and sha(nscore)==score['private_prediction_sha256']
 assert sha(a.v1_scored)==OLD_SCORE and sha(a.v1_metrics)==OLD_METRICS
 with np.load(nscore,allow_pickle=False) as z:d={k:z[k] for k in z.files}
 with np.load(npred,allow_pickle=False) as z:assert set(z.files)==set(d)-{'truth'} and all(np.array_equal(z[k],d[k]) for k in z.files)
 with np.load(a.v1_scored,allow_pickle=False) as z:
  assert np.array_equal(z['truth'],d['truth']) and all(np.array_equal(z[k],d[k]) for k in z.files if k not in ('truth','Text','Text_quantiles')) and np.array_equal(z['Text'],d['BodyText']) and np.array_equal(z['Text_quantiles'],d['BodyText_quantiles'])
 y=d['truth'].astype(float);w=d['weights'].astype(float);inst=d['release_instants'];assert y.shape==(142,6) and np.isfinite(y).all();_,inv,n=np.unique(inst.astype(str),return_inverse=True,return_counts=True);assert np.allclose(w,1/n[inv],atol=1e-7)
 v1=json.loads(a.v1_metrics.read_text());constants=v1['constants_train_only_bp'];all_metrics={};errors={};risks={}
 for name,expected in score['metrics'].items():
  pred=d[name].astype(float) if name not in constants else np.broadcast_to(np.asarray(constants[name],float),y.shape);q=d[name+'_quantiles'].astype(float) if name not in constants else None
  actual,errors[name],risks[name]=metric(y,pred,q,w)
  for key,val in expected.items():
   if isinstance(val,dict):
    for k,x in val.items():assert np.isclose(x,actual[key][k],rtol=1e-9,atol=1e-9)
   else:assert np.isclose(val,actual[key],rtol=1e-9,atol=1e-9)
  all_metrics[name]=actual
 for group,vectors in (('paired_gain',errors),('secondary_all6_pinball_gain',risks)):
  for name,blocks in score[group].items():
   candidate,reference=name.split('_vs_')
   for n in ('5','10'):
    gain,ci=interval(vectors[reference]-vectors[candidate],w,inst,int(n));assert np.isclose(gain,blocks[n]['gain_bp'],atol=1e-9) and np.allclose(ci,blocks[n]['ci95_bp'],atol=1e-9)
 assert np.array_equal(d['Text'],d['Metadata']) and np.array_equal(d['Text_quantiles'],d['Metadata_quantiles'])
 a.out.mkdir(exist_ok=True,parents=True)
 metrics={'schema':'sep-restoration-independent-aggregates-v1','native_fit_documents':114,'native_development_documents':56,'native_selected_epoch':0,'native_curve':[{k:x.get(k) for k in ('epoch','updates','fit','dev')} for x in curves],'later_documents':142,'later_release_instants':len(set(inst.astype(str))),'later_dates':len(set(inst.astype(str).astype('U10'))),'later_metrics':all_metrics,'paired_gain':score['paired_gain'],'secondary_all6_pinball_gain':score['secondary_all6_pinball_gain'],'engineering_decision':score['engineering_decision'],'banks_verified':proofs,'scope':'Repeatedly exposed development; no independent confirmation.'}
 write(a.out/'metrics.json',metrics)
 provenance={'schema':'sep-restoration-independent-provenance-v1','source_commit':receipt['code_commit'],'score_source_sha256':receipt['source_sha256'],'freeze_sha256':sha(p/'full-freeze.json'),'new_prediction_receipt_sha256':sha(p/'predictions/frozen-predictions.json'),'new_prediction_sha256':sha(npred),'new_private_scored_sha256':sha(nscore),'new_score_metrics_sha256':sha(p/'score/metrics.json'),'old_scored_sha256':OLD_SCORE,'old_metrics_sha256':OLD_METRICS,'native_checkpoint_sha256':sha(nc),'full_checkpoint_sha256':sha(fc),'selected_text_tensor_sha256':TEXT_INIT,'native_event_pack_sha256':sha(p/'native-inputs/events.npz'),'full_event_pack_sha256':sha(p/'full-inputs/events.npz'),'train_encoded_sha256':sha(p/'encoded-train/train.npz'),'later_encoded_sha256':sha(p/'encoded-val/val.npz'),'later_features_sha256':sha(p/'development/features.npz'),'later_feature_audit_sha256':sha(p/'development/audit.json'),'analysis_sha256':sha(Path(__file__)),'validation':'Independently checked every saved prediction metric and paired date-block interval, exact v1 alignments, full bank reconstruction and selected tensor identity.'}
 write(a.out/'provenance.json',provenance)
 fig,ax=plt.subplots(figsize=(6.5,3.8));ev=[x for x in curves if 'dev' in x];ax.plot([x['epoch'] for x in ev],[x['fit']['mae_20_30_bp'] for x in ev],label='Fit: 114 events',color='#267b72');ax.plot([x['epoch'] for x in ev],[x['dev']['mae_20_30_bp'] for x in ev],label='Selection: 56 reused events',color='#a2543e');ax.set(xlabel='Training passes',ylabel='20/30-minute MAE (bp)',title='SEP text head: selected pass 0');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(a.out/'figure.png',dpi=150,metadata={'Software':'matplotlib'});plt.close(fig)
 (a.out/'summary.md').write_text(f'''# SEP text restoration: repeated-development result\n\nRestoring source-linked SEP text did not yield a selected text update. The text head completed 200 passes and 800 updates, but the 56-event selection set chose pass **0**. Its selected state is exactly the earlier v1 text initialization, and the full 170-event refit therefore also ran zero passes. On 142 repeatedly exposed later-development events, restored Text and Metadata are exactly equal; the zero gain and zero-width paired interval are algebraic consequences, not proof that text generally lacks information.\n\nThe 114-event fit MAE at 20/30 minutes fell from {curves[0]['fit']['mae_20_30_bp']:.3f} bp at pass 0 to {curves[-1]['fit']['mae_20_30_bp']:.3f} bp at pass 200. Over the same passes, selection MAE rose from {curves[0]['dev']['mae_20_30_bp']:.3f} to {curves[-1]['dev']['mae_20_30_bp']:.3f} bp. This is fit-versus-reused-selection behavior, not an independent generalization estimate.\n\n| Reused later-development forecast | 20/30 MAE (bp) |\n|---|---:|\n'''+''.join(f"| {k} | {all_metrics[k]['mae_20_30_bp']:.6f} |\n" for k in ('GlobalPrice','LocalPrice','Metadata','BodyText','Text','Persistence'))+f'''\nText versus Metadata gain: {score['paired_gain']['Text_vs_Metadata']['5']['gain_bp']:.6f} bp; Text versus earlier body-only Text gain: {score['paired_gain']['Text_vs_BodyText']['5']['gain_bp']:.6f} bp. Complete 5/10-date intervals, all-six pinball, coverage and other baselines are in [metrics](metrics.json).\n\nThe added training source contains 16 source-linked documents and 1,134 embedding chunks; earlier paragraph vectors and all non-text input arrays were independently verified unchanged. Later text restoration covers four eligible documents. Current source HTML/PDF consistency does not certify exact original release-time bytes, figures were not transcribed, and the same development periods were repeatedly used. The result does not establish independent confirmation, usefulness or uselessness of language, or profitability.\n''')
if __name__=='__main__':main()
