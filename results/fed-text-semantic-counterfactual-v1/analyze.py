#!/usr/bin/env python3
"""Recompute aggregate fit-only intervention statistics from private outputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):p.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();o=a.private/'output';receipt=json.loads((o/'receipt.json').read_text());saved=json.loads((o/'summary.json').read_text());assert receipt['status']=='complete' and receipt['map_sha256']==sha(a.private/'map.json') and receipt['states_receipt_sha256']==sha(a.private/'states/receipt.json')
 mapping=json.loads((a.private/'map.json').read_text());rows=mapping['records'];ids=[r['event_id'] for r in rows];matched=[r['event_id'] for r in rows if r['matched_10pct']];assert len(ids)==60 and len(matched)==13
 result={}
 for arm in ('metadata','text-native','text-std32'):
  file=o/(arm+'-private.npz');assert sha(file)==receipt['arms'][arm]
  with np.load(file,allow_pickle=False) as z:
   assert list(z['event_ids'].astype(str))==ids and list(z['matched_event_ids'].astype(str))==matched
   result[arm]={}
   for name,base in [('policy_zero60','baseline60'),('policy_zero13','baseline13'),('control_zero13','baseline13'),('swap13','baseline13')]:
    m=z[name+'_median'];bm=z[base+'_median'];q=z[name+'_quantiles'];bq=z[base+'_quantiles']; assert np.isfinite(m).all() and np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
    if arm in ('metadata','text-std32'):assert np.array_equal(m,bm) and np.array_equal(q,bq)
    delta=np.abs(m[:,[3,5]]-bm[:,[3,5]]).mean(axis=1);width=((q[:,[3,5],2]-q[:,[3,5],0])-(bq[:,[3,5],2]-bq[:,[3,5],0])).mean(axis=1)
    row={'count':len(delta),'mean_absolute_median_delta_bp':float(delta.mean()),'mean_signed_interval_width_delta_bp':float(width.mean()),'absolute_median_delta_bp_quantiles':np.quantile(delta,[0,.25,.5,.75,1]).tolist(),'signed_interval_width_delta_bp_quantiles':np.quantile(width,[0,.25,.5,.75,1]).tolist()}
    prior=saved['conditions'][arm][name]
    for key,value in row.items():assert np.allclose(value,prior[key],atol=1e-12,rtol=1e-7)
    result[arm][name]=row
 a.out.mkdir(exist_ok=True,parents=True)
 write(a.out/'metrics.json',{'schema':'event-paragraph-intervention-aggregates-v1','conditions':result,'metadata_and_std32_exact_invariance':'passed','population':'60 fit policy paragraphs; fixed 13 token-count-matched subset','limitations':'Sensitivity of fixed checkpoints on fit text; no market outcomes or economic direction.'})
 write(a.out/'provenance.json',{'schema':'event-paragraph-intervention-provenance-v1','code_commit':receipt['code_commit'],'source_sha256':receipt['source_sha256'],'event_pack_sha256':receipt['event_pack_sha256'],'event_audit_sha256':receipt['audit_sha256'],'private_map_sha256':receipt['map_sha256'],'private_states_receipt_sha256':receipt['states_receipt_sha256'],'private_inference_receipt_sha256':sha(o/'receipt.json'),'private_predictions_sha256':receipt['arms'],'runtime':receipt['runtime'],'analysis_script_sha256':sha(Path(__file__)),'selection_scope':'Existing checkpoint extraction materialized previously stored development predictions and optimizer, without using them; inference did not load outcomes.'})
 v=result['text-native'];names=['policy_zero60','policy_zero13','control_zero13','swap13'];labels=['Policy zero\n60 fit','Policy zero\n13 matched','Control zero\n13 matched','Swap\n13 matched'];means=[v[n]['mean_absolute_median_delta_bp'] for n in names]
 fig,ax=plt.subplots(figsize=(7,3.7));ax.bar(labels,means,color=['#28676c','#28676c','#999b96','#758e95']);ax.set_ylabel('Mean |change| in median (bp)\n20/30-minute average');ax.set_title('Native-scale text: fixed-slot sensitivity');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(a.out/'figure.png',dpi=150,metadata={'Software':'matplotlib'});plt.close(fig)
 (a.out/'summary.md').write_text(f'''# Policy-paragraph sensitivity: fit-only Phase A\n\nZeroing the policy paragraph changed TextNative’s median prediction by a mean {means[0]:.6f} bp across 60 fit documents (average over 20 and 30 minutes). In the fixed 13-document subset matched within 10% of cached original token count, mean absolute changes were {means[1]:.6f} bp for policy zero, {means[2]:.6f} bp for matched-paragraph zero and {means[3]:.6f} bp for swapping the two slots. Full distributions and interval-width changes are in [metrics.json](metrics.json).\n\nMetadata and the selected zero-head TextStd32 arm were exactly invariant for median and quantiles. Token matching applies to the original paragraph content-token counts; zeroing and swapping are artificial interventions, and the matched paragraph is not assumed meaningless. These are in-sample fixed-checkpoint sensitivities, not effects on market forecast accuracy, proof of semantic understanding, or a market-direction test. Numeric and directional edits remain untested; E05 remains partial.\n\nNo outcomes were loaded during inference. Extraction of previously selected checkpoints did materialize their stored development predictions and optimizer, without using them for selection.\n''')
if __name__=='__main__':main()
