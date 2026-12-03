#!/usr/bin/env python3
"""Aggregate the completed full-refit evidence; never open outcomes before score completion.

Private root must mirror the campaign's collected directory.  Source and private
weights stay outside public output; only aggregates and non-secret hashes are emitted.
"""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_event_distribution_adaptation import tensor_state_digest

CAMPAIGN='event-distribution-full-refit-v1'
COMMIT='3ae791ecd04111178b5229d1cff8f4a17f0ad6a4'
MANIFEST='e4a7467c073062107af1b18f5222b2768f302eba0c5c139d7f981d907840a4dc'
ARMS=('joint-Metadata','joint-Text','detached-Metadata','detached-Text')
BASES=('joint-Price','detached-Price')
PASS={'joint-Metadata':20,'joint-Text':20,'detached-Metadata':30,'detached-Text':40}
FPASS={'joint':9,'detached':19}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load(p):return json.loads(p.read_text())
def require(ok,message):
    if not ok:raise ValueError(message)
def inside(root,relative):
    p=(root/relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(root.resolve()):raise ValueError('artifact outside collected root')
    return p

def intervals(values,weights,instants,block):
    dates,inverse=np.unique(np.asarray(instants).astype(str).astype('U10'),return_inverse=True)
    num=np.bincount(inverse,weights=weights*values);den=np.bincount(inverse,weights=weights)
    rng=np.random.default_rng(20261128);boot=[]
    for _ in range(2000):
        starts=rng.integers(0,len(dates),size=int(np.ceil(len(dates)/block)))
        index=((starts[:,None]+np.arange(block))%len(dates)).ravel()[:len(dates)]
        boot.append(float(num[index].sum()/den[index].sum()))
    return float(num.sum()/den.sum()),np.quantile(boot,[.025,.975])

def validate_score(score,d):
    y=d['truth'].astype(float);w=d['weights'].astype(float);inst=d['release_instants'].astype(str)
    require(y.shape==(149,6) and np.isfinite(y).all() and w.shape==(149,),'bad private outcome shape')
    require(len(set(inst))==139 and len(set(inst.astype('U10')))==125,'release coverage changed')
    _,inv,counts=np.unique(inst,return_inverse=True,return_counts=True)
    require(np.allclose(w,1/counts[inv],rtol=1e-6,atol=1e-7),'instant weights changed')
    errors={}
    for arm in (*ARMS,*BASES):
        p=d[arm].astype(float);q=d[arm+'_quantiles'].astype(float)
        require(p.shape==(149,6) and q.shape==(149,6,3) and np.isfinite(p).all() and np.isfinite(q).all(),'bad prediction')
        require(np.array_equal(p,q[:,:,1]) and not np.any(np.diff(q,axis=2)<0),'bad quantile ordering')
        err=np.abs(y-p);errors[arm]=err[:,[3,5]].mean(axis=1)
        actual=np.average(err,axis=0,weights=w);reported=score['metrics'][arm]
        require(np.allclose(actual,[reported['mae_by_horizon_bp'][str(h)] for h in (5,10,15,20,25,30)],rtol=0,atol=1e-10),'horizon metrics mismatch')
        require(np.isclose(actual[[3,5]].mean(),reported['primary_20_30_mae_bp'],rtol=0,atol=1e-10),'primary metric mismatch')
        losses=[]
        for i,tau in enumerate((.1,.5,.9)):
            r=y-q[:,:,i];losses.append(np.maximum(tau*r,(tau-1)*r))
        pin=np.average(np.stack(losses,axis=-1).mean(axis=(1,2)),weights=w)
        coverage=np.average(((y>=q[:,:,0])&(y<=q[:,:,2])).mean(axis=1),weights=w)
        require(np.isclose(pin,reported['secondary_six_horizon_mean_pinball_bp'],rtol=0,atol=1e-10) and np.isclose(coverage,reported['secondary_80pct_coverage'],rtol=0,atol=1e-10),'distribution metric mismatch')
    pairs=[(mode+'-Text',mode+'-Metadata') for mode in ('joint','detached')]
    pairs += [(mode+'-'+arm,mode+'-Price') for mode in ('joint','detached') for arm in ('Metadata','Text')]
    pairs += [('joint-'+arm,'detached-'+arm) for arm in ('Metadata','Text','Price')]
    values={a+'_vs_'+b:errors[b]-errors[a] for a,b in pairs}
    values['joint_minus_detached_text_gain']=(errors['joint-Metadata']-errors['joint-Text'])-(errors['detached-Metadata']-errors['detached-Text'])
    for name,delta in values.items():
        for block in (5,10):
            gain,ci=intervals(delta,w,inst,block);saved=score['paired_gain'][name][str(block)]
            require(saved['resamples']==2000 and saved['date_block_length']==block and np.isclose(gain,saved['gain_bp'],rtol=0,atol=1e-10) and np.allclose(ci,saved['ci95_bp'],rtol=0,atol=1e-10),'paired interval mismatch '+name)

def validate_baselines(root,m,scored):
    audit_path=root/'baseline-audit.json';pred_path=root/'baseline-predictions.npz';audit=load(audit_path)
    require(sha(audit_path)=='9e9884a11e6d254c99cd98b52c6b4f9fbe4034184f22e6576d7ebd3bcbf4a5f0' and sha(pred_path)=='9a445d98764fcddcfe6980cbfe52f6a16bb5f9974a9216321a5dafcd290741d0','baseline evidence hash mismatch')
    require(audit['schema']=='event-distribution-full-refit-constant-baselines-v1' and audit['documents']==149 and audit['training_population_counts']=={'event':171,'full_price':205201} and audit['baseline_predictions_sha256']==sha(pred_path),'baseline audit mismatch')
    returns=root/'cache/full-returns.npy';events=root/'cache/events.npz';require(sha(returns)==m['arrays']['returns']['sha256'] and sha(events)==m['event']['sha256'],'baseline training array hash mismatch')
    require(audit['source_sha256']=={'event_pack':sha(events),'full_returns':sha(returns),'manifest':MANIFEST,'scored_arrays':sha(root/'score/private-scored-predictions.npz')},'baseline inputs differ')
    full=np.load(returns,mmap_mode='r',allow_pickle=False);require(full.shape==(205201,6),'baseline price shape')
    price_median=np.median(full,axis=0)
    with np.load(events,allow_pickle=False) as z:
        y=z['targets_bp'].astype(float);weights=z['weights'].astype(float)
    require(y.shape==(171,6) and weights.shape==(171,) and (weights>0).all(),'baseline event shape')
    event_median=[]
    for col in y.T:
        order=np.argsort(col,kind='stable');event_median.append(float(col[order[np.searchsorted(np.cumsum(weights[order]),weights.sum()/2,side='left')]]))
    constants={'Persistence':np.zeros(6),'FullPriceTrainMedian':price_median,'EventTrainWeightedMedian':np.array(event_median)}
    w=scored['weights'].astype(float);truth=scored['truth'].astype(float);inst=scored['release_instants'].astype(str)
    with np.load(pred_path,allow_pickle=False) as z:
        require(np.array_equal(z['event_ids'].astype(str),scored['event_ids'].astype(str)),'baseline event IDs differ')
        baseline_predictions={k:z[k].copy() for k in constants}
    for name,value in constants.items():
        require(np.allclose(value,audit['constant_values_bp'][name],atol=1e-12,rtol=0) and np.allclose(baseline_predictions[name],np.broadcast_to(value,(149,6)),atol=1e-12,rtol=0),'baseline constant mismatch')
        mae=float(np.average(np.abs(truth[:,[3,5]]-value[[3,5]]).mean(axis=1),weights=w));require(np.isclose(mae,audit['mae_20_30_bp'][name],atol=1e-10,rtol=0),'baseline MAE mismatch')
    for mode in ('joint','detached'):
        price=mode+'-Price';err_price=np.abs(truth[:,[3,5]]-scored[price][:,[3,5]]).mean(axis=1)
        for name,value in constants.items():
            err_base=np.abs(truth[:,[3,5]]-value[[3,5]]).mean(axis=1);contrast=audit['price_vs_constant_gain'][price+'_vs_'+name]
            for block in (5,10):
                gain,ci=intervals(err_base-err_price,w,inst,block);saved=contrast[str(block)]
                require(np.isclose(gain,saved['gain_bp'],atol=1e-10,rtol=0) and np.allclose(ci,saved['ci95_bp'],atol=1e-10,rtol=0),'baseline interval mismatch')
    return audit

def analyze(a):
    p=a.private_root.resolve();manifest_path=p/'cache/manifest.json';require(sha(manifest_path)==MANIFEST,'full cache manifest mismatch');m=load(manifest_path)
    require(m['schema']=='event-distribution-full-refit-inputs-v1' and m['retained_windows']==205201,'full input mismatch')
    audit=m['native_three_fold_audit'];require(audit['fold_counts']=={'fit':144244,'select':36032,'score':24855} and audit['safe_union_windows']==205131 and audit['full_only_windows']==70 and audit['union_is_disjoint_subset'] and audit['full_only_all_cross_internal_boundaries'],'population audit mismatch')
    require(sha(p/'cache'/audit['full_only_anchor_times_file'])==audit['full_only_anchor_times_file_sha256'],'extra anchor fingerprint mismatch')
    guard_path=p/'development-support-guard.json';guard=load(guard_path)
    require(guard['source_validation_npz_sha256']=='60a95ad266c9845971bee1a110b82e66361b509ef3ddd21ec5e5cbaa8bdf270f'
        and guard['fields_read']==['anchor_times','past_minutes'] and guard['no_validation_target_arrays_read'] is True
        and guard['full_price_training_and_validation_support_disjoint'] is True,'development support guard mismatch')
    gap=float((np.datetime64(guard['earliest_conservative_validation_history_bar_end_utc'])-np.datetime64(guard['full_train_latest_support_end_utc']))/np.timedelta64(1,'m'))
    require(gap>0 and gap==guard['gap_minutes'],'development support gap mismatch')
    freeze_path=p/'freeze.json';fr=load(freeze_path);freeze_sha=sha(freeze_path)
    require(fr['schema']=='event-distribution-refit-freeze-v1' and fr['campaign_id']==CAMPAIGN and fr['status']=='complete' and fr['source_commit']==COMMIT and fr['cache_manifest_sha256']==MANIFEST and fr['scales']==m['scales'] and fr['metadata_scaler']==m['event']['scaler'],'freeze mismatch')
    for name,digest in fr['source_sha256'].items():require(sha(ROOT/name)==digest,'frozen source mismatch: '+name)
    require(set(fr['arms'])==set(ARMS) and set(fr['foundations'])==set(FPASS),'incomplete factorial')
    foundations={};events={}
    for mode,passes in FPASS.items():
        f=fr['foundations'][mode];cp=inside(p,f['checkpoint_path']);sp=inside(p,f['status_path']);st=load(sp)
        require(sha(cp)==f['checkpoint_sha256'] and sha(sp)==f['status_sha256'] and st['status']=='complete' and st['completed_passes']==passes and st['updates']==101*passes and st['examples_seen']==205201*passes,'foundation status mismatch')
        state=torch.load(cp,map_location='cpu',weights_only=False)
        require(state['identity']['code_commit']==COMMIT and state['identity']['cache_manifest_sha256']==MANIFEST and state['identity']['mode']==mode and state['identity']['validation_or_test_opened'] is False and state['completed_passes']==passes and tensor_state_digest(state['model'])==f['final_tensor_sha256'] and state['initial_tensor_sha256']==f['initial_tensor_sha256'],'foundation checkpoint mismatch')
        require(len(state['curves'])==passes and [r['epoch'] for r in state['curves']]==list(range(1,passes+1)) and all('train_eval' in r for r in state['curves']),'missing foundation train curves')
        foundations[mode]={'completed_passes':passes,'updates':st['updates'],'examples_seen':st['examples_seen'],'checkpoint_sha256':f['checkpoint_sha256'],'initial_tensor_sha256':f['initial_tensor_sha256'],'final_tensor_sha256':f['final_tensor_sha256'],'elapsed_seconds':st['elapsed_seconds'],'training_curves':state['curves']}
    require(foundations['joint']['initial_tensor_sha256']==foundations['detached']['initial_tensor_sha256'],'initial foundations differ')
    for name in ARMS:
        arm=fr['arms'][name];cp=inside(p,arm['checkpoint_path']);sp=inside(p,arm['status_path']);st=load(sp);mode=name.split('-')[0];passes=PASS[name]
        require(sha(cp)==arm['checkpoint_sha256'] and sha(sp)==arm['status_sha256'] and st['status']=='complete' and st['completed_passes']==passes and st['updates']==passes*6 and st['examples_seen']==passes*171 and st['replay_seen']==passes*6*2048,'event status mismatch')
        state=torch.load(cp,map_location='cpu',weights_only=False)
        require(state['identity']['code_commit']==COMMIT and state['identity']['cache_manifest_sha256']==MANIFEST and state['identity']['arm']==name and state['identity']['validation_or_test_opened'] is False and state['zero_start_max_delta_bp']==0 and state['identity']['foundation_sha256']==foundations[mode]['checkpoint_sha256'] and state['metadata_scaler']==fr['metadata_scaler'] and tensor_state_digest(state['model'])==arm['final_tensor_sha256'] and tensor_state_digest({k[6:]:v for k,v in state['model'].items() if k.startswith('price.')})==foundations[mode]['final_tensor_sha256'],'event checkpoint mismatch')
        require([r['epoch'] for r in state['curves']]==list(range(0,passes+1)) and all('train_eval' in state['curves'][i] for i in [0,*range(5,passes+1,5)]),'missing event training curves')
        events[name]={'completed_passes':passes,'updates':st['updates'],'examples_seen':st['examples_seen'],'replay_seen':st['replay_seen'],'checkpoint_sha256':arm['checkpoint_sha256'],'initial_tensor_sha256':arm['initial_tensor_sha256'],'final_tensor_sha256':arm['final_tensor_sha256'],'frozen_base_tensor_sha256':arm['frozen_base_tensor_sha256'],'elapsed_seconds':st['elapsed_seconds'],'training_curves':state['curves']}
    for mode in FPASS:require(events[mode+'-Metadata']['initial_tensor_sha256']==events[mode+'-Text']['initial_tensor_sha256'],'paired event initial mismatch')
    # Strict outcome gate: no private prediction/label arrays opened until the actual completed scorer result exists.
    score_path=p/'score/metrics.json'
    if not score_path.is_file():raise RuntimeError('score not completed: no outcomes opened')
    score=load(score_path)
    require(score.get('schema')=='event-distribution-full-refit-development-metrics-v1' and score['campaign_id']==CAMPAIGN and score['status']=='completed_repeated_development' and score['documents']==149 and score['primary']=='joint-Text_vs_joint-Metadata' and score['freeze_sha256']==freeze_sha,'score completion/freeze mismatch')
    pred_path=p/'predictions/predictions.npz';receipt_path=p/'predictions/frozen-predictions.json';receipt=load(receipt_path)
    require(receipt['campaign_id']==CAMPAIGN and receipt['status']=='frozen' and receipt['freeze_sha256']==freeze_sha and receipt['manifest_sha256']==MANIFEST and receipt['development_labels_opened'] is False and receipt['code_commit']==COMMIT and receipt['model_tensor_sha256']=={k:fr['arms'][k]['final_tensor_sha256'] for k in ARMS} and receipt['scales']==fr['scales'] and receipt['metadata_scaler']==fr['metadata_scaler'] and receipt['predictions_sha256']==sha(pred_path) and score['predictions_receipt_sha256']==sha(receipt_path),'prediction freeze mismatch')
    private_path=p/'score/private-scored-predictions.npz';require(sha(private_path)==score['private_prediction_sha256'],'scored prediction hash mismatch')
    with np.load(private_path,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(pred_path,allow_pickle=False) as z:
        require('truth' not in z.files and all(np.array_equal(z[k],d[k]) for k in z.files),'scored rows differ from frozen predictions')
    require(d['event_ids'].shape==(149,) and len(set(d['event_ids'].astype(str)))==149,'event ID mismatch');validate_score(score,d)
    baseline=validate_baselines(p,m,d)
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/name).exists() for name in ('metrics.json','provenance.json','summary.md','candidate-record.json')):raise FileExistsError('result output already exists')
    result={'campaign_id':CAMPAIGN,'status':'completed_repeated_development','primary':'joint-Text_vs_joint-Metadata','development':score,
            'secondary_constant_baselines':baseline,'full_training':{'documents':171,'price_windows':205201,'three_fold_union':205131,'internal_boundary_additions':70,'internal_boundary_counts':audit['full_only_by_boundary'],'input_scale':m['scales']['input'],'target_scales':m['scales']['targets'],'foundations':foundations,'event_refits':events},
            'limits':['Repeatedly exposed development outcomes are not independent confirmation.','Fixed refit durations differ by arm; effects across campaigns change price training, normalization and replay population together.','Text release time and historical versions remain assumptions; 2,000-draw date-block intervals are exploratory without multiple-comparison adjustment.']}
    provenance={'source_commit':COMMIT,'source_sha256':fr['source_sha256'],'cache_manifest_sha256':MANIFEST,'extra_anchor_times_sha256':audit['full_only_anchor_times_file_sha256'],'event_pack_sha256':m['event']['sha256'],'development_support_guard_sha256':sha(guard_path),'development_support_guard':guard,'source_input_sha256':m['source_sha256'],'cache_array_sha256':{k:v['sha256'] for k,v in m['arrays'].items()},'freeze_sha256':freeze_sha,'prediction_receipt_sha256':sha(receipt_path),'frozen_predictions_sha256':sha(pred_path),'score_metrics_sha256':sha(score_path),'private_scored_predictions_sha256':sha(private_path),'foundation_checkpoints':{k:v['checkpoint_sha256'] for k,v in foundations.items()},'event_checkpoints':{k:v['checkpoint_sha256'] for k,v in events.items()},'analysis_script_sha256':sha(Path(__file__)),'independent_aggregate_and_date_block_recalculation':'passed within 1e-10 bp','locally_rehashed_training_arrays':['full-returns.npy','events.npz'],'remaining_raw_arrays_rehashed_by_this_analyzer':False,'full_raw_array_note':'The training returns and event pack were independently rehashed locally for constant baselines; remaining large price arrays were not local, and their listed digests were checked by the remote training runs.','baseline_audit_sha256':sha(p/'baseline-audit.json'),'baseline_predictions_sha256':sha(p/'baseline-predictions.npz'),'private_rows_published':False}
    primary=score['paired_gain']['joint-Text_vs_joint-Metadata'];secondary=score['paired_gain']['detached-Text_vs_detached-Metadata']
    def fmt_interval(v):return f"[{v['ci95_bp'][0]:+.4f}, {v['ci95_bp'][1]:+.4f}]"
    table='\n'.join(f"| {mode} | {kind} | {score['metrics'][mode+'-'+kind]['primary_20_30_mae_bp']:.6f} |" for mode in ('joint','detached') for kind in ('Price','Metadata','Text'))
    contrast_table='\n'.join(f"| {label} | {v['5']['gain_bp']:+.6f} | {fmt_interval(v['5'])} | {fmt_interval(v['10'])} |" for label,v in [('Joint text vs metadata (primary)',primary),('Detached text vs metadata',secondary),('Joint text vs price',score['paired_gain']['joint-Text_vs_joint-Price'])])
    exposure='\n'.join(f"| {name} | {v['completed_passes']} | {v['updates']} | {v['examples_seen']} | {v['replay_seen']} |" for name,v in events.items())
    lo5,hi5=primary['5']['ci95_bp'];lo10,hi10=primary['10']['ci95_bp']
    if lo5>0 and lo10>0: direction='Both exploratory intervals are above zero, favoring lower text MAE on this reused development set.'
    elif hi5<0 and hi10<0:direction='Both exploratory intervals are below zero, favoring lower metadata MAE on this reused development set.'
    elif lo5<=0<=hi5 and lo10<=0<=hi10:direction='Both exploratory intervals include zero and do not resolve an improvement.'
    else:direction='The exploratory intervals do not consistently resolve a direction across both block lengths.'
    baseline_rows='\n'.join(f"| {label} | {baseline['mae_20_30_bp'][name]:.6f} |" for name,label in [('Persistence','Persistence'),('FullPriceTrainMedian','Full-price-training median'),('EventTrainWeightedMedian','Event-training weighted median')])
    baseline_contrasts='\n'.join(f"| {mode} price vs {label} | {v['5']['gain_bp']:+.6f} | {fmt_interval(v['5'])} | {fmt_interval(v['10'])} |" for mode in ('joint','detached') for name,label in [('Persistence','Persistence'),('FullPriceTrainMedian','full-price median'),('EventTrainWeightedMedian','event median')] for v in [baseline['price_vs_constant_gain'][mode+'-Price_vs_'+name]])
    summary=f"""# Full-training event distribution refit: repeated-development result

No reliable signed-return MAE advantage over the simple references is established on this repeatedly exposed development set. The previously specified primary contrast is joint text versus joint metadata. Its paired gain is **{primary['5']['gain_bp']:+.6f} bp**; positive favors text. {direction} This is a repeatedly exposed 149-document development comparison, not independent confirmation or a new basis for choosing the winner.

| Foundation | Input | 20/30-minute MAE (bp) |
|---|---|---:|
{table}

| Comparison | Paired gain (bp) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---|---|
{contrast_table}

![Six price, metadata and text forecast MAEs and paired text-versus-metadata intervals on reused development.](figure.png)

The original full training period contains 205,201 calendar-valid price windows. The previous three purged folds contain 205,131; 70 additional windows cross the two internal fold boundaries. Both foundations start from the same initialization and use the frozen 60-pass schedule but stop at the previously selected **9 joint** and **19 detached** full passes. Full-training input scale is {m['scales']['input']:.9f}; six target scales are retained in [metrics](metrics.json). The event refits start afresh and use all 171 permitted original-training documents and a weighted full-training metadata scaler. A metadata-only support audit found a {guard['gap_minutes']:.0f}-minute gap between the full-training support end and the earliest conservative EMB development-history bar end; it read only `anchor_times` and `past_minutes`, not the 149 targets.

| Event refit | Fixed passes | Updates | Event examples | Dense replay examples |
|---|---:|---:|---:|---:|
{exposure}

The separately fitted constant references provide secondary context; they did not enter model selection or change the primary contrast:

| Constant reference | 20/30-minute MAE (bp) |
|---|---:|
{baseline_rows}

| Secondary comparison | Price gain (bp) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---|---|
{baseline_contrasts}

Positive gain means the named frozen price path has lower error than the constant. Both intervals cross zero for all six comparisons; these descriptive results do not establish a reliable price advantage over Persistence or either training median.

These prior-selected budgets differ between arms; the resulting comparisons do not establish a fixed-budget causal component effect. Complete training curves, exposure and optimizer diagnostics are retained in [metrics](metrics.json). The original [fixed-early-foundation comparison](../event-distribution-fusion-v1/summary.md) remains unchanged. The new comparison changes price training coverage, input and target normalization, and replay population together; it cannot isolate the effect of training-data quantity.

Intervals use 2,000 circular date-block resamples with fixed 5- and 10-date blocks and no multiple-comparison correction. Development outcomes were repeatedly examined; timestamps, bar labels and historical text versions remain uncertain. No independent confirmation, reliable economic benefit or profitability follows from this result. All six horizons, distribution diagnostics and predeclared paired comparisons remain in [metrics](metrics.json), with non-secret source and artifact hashes in [provenance](provenance.json). Private event predictions, outcomes and model weights are not published.
"""
    baseurl='https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/main/results/'+CAMPAIGN+'/'
    candidate={'id':CAMPAIGN,'kind':'Experiment','title':'Full-training event distribution refit','owner':'Nicole','status':'completed',
      'question':'Does matched text improve 20/30-minute cumulative-return MAE after the fixed full-training refit?',
      'configuration':'205201 full-period price windows; joint/detached foundations 9/19 passes; 171 event documents with fixed 20/20/30/40 passes; frozen 149-document reused development comparison.',
      'finding':f"No reliable signed-return advantage over simple references. Primary joint text versus metadata gain {primary['5']['gain_bp']:+.6f} bp; 5-date interval {fmt_interval(primary['5'])} and 10-date interval {fmt_interval(primary['10'])}. Joint text MAE {score['metrics']['joint-Text']['primary_20_30_mae_bp']:.6f} versus joint price {score['metrics']['joint-Price']['primary_20_30_mae_bp']:.6f} bp.",
      'limitations':'Repeated development, no resolved advantage over simple constants, unequal selected refit budgets, package-level changes, uncertain historical text/bar timing, unadjusted intervals; no independent confirmation.',
      'evidence':[{'label':'Summary','url':baseurl+'summary.md'},{'label':'Metrics','url':baseurl+'metrics.json'},{'label':'Provenance','url':baseurl+'provenance.json'}],
      'figure':{'alt':'Six frozen forecast MAEs and exploratory paired text-versus-metadata intervals.','url':'https://raw.githubusercontent.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/main/results/'+CAMPAIGN+'/figure.png'},
      'related':['event-distribution-fusion-v1'],'updated_at':datetime.now(timezone.utc).isoformat()}
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');(a.out/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True,allow_nan=False)+'\n')
    (a.out/'summary.md').write_text(summary);(a.out/'candidate-record.json').write_text(json.dumps(candidate,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'status':'verified','documents':149,'primary':primary}))

def main():
    p=argparse.ArgumentParser();p.add_argument('--private-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);analyze(p.parse_args())
if __name__=='__main__':main()
