#!/usr/bin/env python3
"""Independently aggregate two fixed fit-only prediction sensitivities."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.run_event_distribution_paragraph import tensor_state_digest
from scripts.run_event_paragraph_interventions import ARMS,TENSORS

EXPECTED_COMMIT='af5f5f3d7a9c7f8b43f02e41c61953a9075406d6'
CANDIDATE_SHA='92a2db47be89102bbd11bae430ea222fbf9db0d54a0d2258517060f9a6aeced4'
REVIEW_SHA='4d591b1169b6d86bf519bf4c7649ba7e1f27def643c20a8040360f138b08e583'

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--private',type=Path,required=True);p.add_argument('--states',type=Path,required=True);p.add_argument('--arms',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.private;run=root/'collected-output'
 status=json.loads((run/'status.json').read_text());summary=json.loads((run/'summary.json').read_text());gate=json.loads((run/'encoding-gate.json').read_text());receipt=json.loads((run/'receipt.json').read_text());review=json.loads((root/'root-review.json').read_text());manifest=json.loads((root/'candidate-manifest-v2-source-review.json').read_text())
 assert status['status']=='complete' and status['predictions_computed'] is True and status['wandb_offline_complete'] is True and receipt['status']=='complete' and receipt['code_commit']==EXPECTED_COMMIT and receipt['market_targets_opened'] is False and receipt['training_performed'] is False
 assert receipt['candidate_manifest_sha256']==sha(root/'candidate-manifest-v2-source-review.json')==CANDIDATE_SHA and receipt['root_review_sha256']==sha(root/'root-review.json')==REVIEW_SHA and review['manifest_sha256']==CANDIDATE_SHA
 assert sha(run/'private-predictions.npz')==receipt['predictions_sha256'] and sha(run/'summary.json')==receipt['summary_sha256'] and sha(run/'encoding-gate.json')==receipt['encoding_gate_sha256']
 assert sha(a.states/'receipt.json')==receipt['states_receipt_sha256'];states=json.loads((a.states/'receipt.json').read_text())
 for name,(checkpoint,epoch,scale,_) in ARMS.items():
  state_path=a.arms/name/'epoch-last.pt';item=states['arms'][name];assert sha(state_path)==checkpoint==item['checkpoint_sha256'] and item['selected_epoch']==epoch and item['semantic_scale']==scale
  state=torch.load(state_path,map_location='cpu',weights_only=False);assert state['best_epoch']==epoch and tensor_state_digest(state['best_model'])==TENSORS[name]==item['tensor_sha256']
 checks=gate['checks'];assert len(checks)==gate['candidate_count']==summary['candidates']==2 and summary['token_matched']==2 and gate['all_identity_pass'] is True
 assert gate['identity_atol']==gate['identity_rtol']==receipt['identity_atol']==receipt['identity_rtol']==1e-5
 assert all(c['identity_pass'] is True and c['batch_size']==8 and c['max_absolute_error']==0.0 and c['tokens']['all_three_equal'] is True and len(set(c['tokens']['content']))==1 and len(set(c['tokens']['framed']))==1 and c['tokens']['framed'][0]==c['tokens']['content'][0]+1 for c in checks)
 with np.load(run/'private-predictions.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
 assert list(d['event_ids'].astype(str))==review['approved_event_ids']==[x['event_id'] for x in manifest['records']]
 results={}
 for name in ARMS:
  results[name]={};base=d[name+'_original_median'];q0=d[name+'_original_quantiles'];assert base.shape==(2,6) and q0.shape==(2,6,3)
  for kind in ('cached','joint','keep'):
   m=d[name+'_'+kind+'_median'];q=d[name+'_'+kind+'_quantiles'];assert m.shape==base.shape and q.shape==q0.shape and np.isfinite(m).all() and np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all() and np.array_equal(q[:,:,1],m)
   if name in ('metadata','text-std32') or kind=='cached':assert np.array_equal(m,base) and np.array_equal(q,q0)
   diff=np.abs(m[:,[3,5]]-base[:,[3,5]]).mean(axis=1);width=((q[:,[3,5],2]-q[:,[3,5],0])-(q0[:,[3,5],2]-q0[:,[3,5],0])).mean(axis=1)
   val={'mean_abs_median_delta_bp':float(diff.mean()),'max_abs_median_delta_bp':float(diff.max()),'mean_signed_interval_width_delta_bp':float(width.mean())}
   for key,value in val.items():assert np.isclose(value,summary['conditions'][name][kind][key],rtol=0,atol=1e-12)
   results[name][kind]=val
 a.out.mkdir(exist_ok=True,parents=True)
 metrics={'schema':'joint-policy-independent-aggregates-v1','candidates':2,'three_way_token_matched':2,'identity_gate':{'all_pass':True,'max_abs_error':0.,'absolute_tolerance':1e-5,'relative_tolerance':1e-5,'batch_size':8,'content_token_counts_sorted':sorted(c['tokens']['content'][0] for c in checks),'framed_token_counts_sorted':sorted(c['tokens']['framed'][0] for c in checks),'verification':'Read producer gate receipt; original vectors were not retained for independent vector recomputation.'},'conditions':results,'embedding_distance_producer_reported':summary['embedding_distance'],'embedding_distance_verification':'Producer aggregates are hash-verified; original/edited embedding vectors were not retained, so distances cannot be independently recomputed.','exact_invariance':'Metadata and TextStd32 for all six medians and quantiles; cached-vs-reencoded prediction replay also exact for all arms.','scope':'Two fit-only joint action/rate edits, no market outcomes, expected direction, forecast accuracy or general semantic capability conclusion.'}
 write(a.out/'metrics.json',metrics)
 provenance={'schema':'joint-policy-independent-provenance-v1','source_commit':EXPECTED_COMMIT,'source_sha256':receipt['source_sha256'],'candidate_manifest_sha256':CANDIDATE_SHA,'root_review_sha256':REVIEW_SHA,'producer_receipt_sha256':sha(run/'receipt.json'),'producer_summary_sha256':receipt['summary_sha256'],'encoding_gate_sha256':receipt['encoding_gate_sha256'],'private_predictions_sha256':receipt['predictions_sha256'],'states_receipt_sha256':receipt['states_receipt_sha256'],'selected_tensor_sha256':TENSORS,'event_pack_sha256':receipt['event_pack_sha256'],'event_audit_sha256':receipt['event_audit_sha256'],'paragraph_cache_sha256':receipt['paragraph_cache_sha256'],'model_manifest_sha256':receipt['model_manifest_sha256'],'runtime':receipt['runtime'],'analysis_sha256':sha(Path(__file__)),'verification':'Independent prediction and quantile recomputation and original selected-checkpoint tensor hashing; token/encoder identity and embedding distances rely on producer receipts.'}
 write(a.out/'provenance.json',provenance)
 v=results['text-native'];embedding=summary['embedding_distance']
 (a.out/'summary.md').write_text(f'''# Joint policy-text sensitivity: two fit cases\n\nTwo predeclared fit examples passed the three-way token-count gate and the original batch-of-eight encoder identity gate; the reported maximum vector discrepancy was zero. Recomputed predictions show that the selected TextNative model changed its 20/30-minute median by a mean absolute {v['joint']['mean_abs_median_delta_bp']:.6f} bp under the joint action/rate edit, versus {v['keep']['mean_abs_median_delta_bp']:.6f} bp under the `maintain`→`keep` wording control. Cached-versus-re-encoded prediction drift was exactly zero.\n\n| Encoder difference from re-encoded original | Producer-reported mean cosine distance |\n|---|---:|\n| Joint action and target edit | {embedding['joint']['mean_cosine_distance']:.6f} |\n| Wording control | {embedding['keep']['mean_cosine_distance']:.6f} |\n\nThe selected Metadata and zero-update TextStd32 models were exactly invariant for all six medians and quantiles. Independent analysis recomputed all saved prediction and interval-width differences and verified the selected checkpoint tensors. Original checkpoint loading materialized previously saved development fields, which were not used for selection. Token counts, encoder identity and embedding distances are taken from hash-verified producer records; changed vectors were not retained for independent recomputation.\n\nThese are two highly similar, non-independent fit cases. The joint intervention cannot isolate numeric and action components; the wording control is not guaranteed to be semantically inert. Source/vote consistency does not certify historical availability, hypothetical agreement, an actual policy surprise or an expected market direction. There are no returns, accuracy tests or independent confirmation here. Together with the earlier paragraph-removal controls, these two joint edits complete E05 as a bounded controlled sensitivity check. This status interprets the original task as requiring a check, not proof of semantic correctness or economic direction; it supersedes the earlier partial recommendation. The joint intervention cannot separately establish numeric and directional sensitivity or general text usefulness.\n''')
if __name__=='__main__':main()
