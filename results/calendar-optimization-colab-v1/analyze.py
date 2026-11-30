#!/usr/bin/env python3
"""Aggregate a recovered price package; input contains no raw predictions or labels."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--input', type=Path, required=True, help='Recovered colab-price-collected-v1 directory')
p.add_argument('--out', type=Path, required=True)
a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
base = a.input/'campaign'; choice=read(a.input/'development-score/frozen-choice.json'); dev=read(a.input/'development-score/metrics.json'); constants=read(base/'fixed-baselines/metrics.json')
ids=sorted(choice['select_mae_bp']); assert len(ids)==7
items=[]; curves={}; hashes={}
for rid in ids:
    d=base/rid; m=read(d/'metrics.json'); c=rows(d/'learning-curves.csv'); steps=rows(d/'optimizer-steps.csv')
    assert sha(d/'metrics.json')==choice['candidates'][rid]['metrics_sha256']
    assert len(steps)==m['updates'] and float(m['selected_select']['mean_mae_bp'])==choice['select_mae_bp'][rid]
    g=np.array([float(x['gradient_norm_before_clip']) for x in steps]); lr=np.array([float(x['learning_rate']) for x in steps]); threshold=m['configuration']['settings']['clip_norm']
    numeric_step_fields=['training_objective','gradient_norm_before_clip','learning_rate','step_seconds','training_seconds','elapsed_seconds']
    nonfinite={k:sum(not math.isfinite(float(x[k])) for x in steps) for k in numeric_step_fields}
    ncurve=sum(not math.isfinite(float(r[k])) for r in c for k in r if k!='complete_epoch')
    selected=next(x for x in c if int(x['epoch'])==m['selected_epoch'])
    item={'recipe':rid,'objective':m['configuration']['objective'],'batch_size':m['configuration']['settings']['batch_size'],'learning_rate':m['configuration']['settings']['lr'],'epochs_completed':m['epochs_completed'],'updates':m['updates'],'examples_seen':m['examples_seen'],'training_seconds':m['training_seconds'],'selected_epoch':m['selected_epoch'],'select_mae_bp':m['selected_select']['mean_mae_bp'],'stop_reason':m['stop_reason'],'clipped_updates':int((g>threshold).sum()),'clip_fraction':float((g>threshold).mean()),'gradient_norm_median':float(np.median(g)),'gradient_norm_p95':float(np.percentile(g,95)),'gradient_norm_max':float(g.max()),'nonfinite_step_fields':nonfinite,'nonfinite_curve_values':ncurve,'first_epoch_train_mae_bp':float(c[0]['train_mean_mae_bp']),'selected_epoch_train_mae_bp':float(selected['train_mean_mae_bp']),'last_epoch_train_mae_bp':float(c[-1]['train_mean_mae_bp']),'selected_epoch_select_mae_bp':float(selected['select_mean_mae_bp']),'last_epoch_select_mae_bp':float(c[-1]['select_mean_mae_bp']),'last_epoch_train_smooth_l1':float(c[-1]['train_normalized_smooth_l1']),'last_learning_rate':float(lr[-1]),'peak_learning_rate':float(lr.max())}
    items.append(item);curves[rid]=c
    for name in ('metrics.json','learning-curves.csv','optimizer-steps.csv','config.json'):hashes[f'campaign/{rid}/{name}']=sha(d/name)
for path in ['campaign/fixed-baselines/metrics.json','development-score/metrics.json','development-score/frozen-choice.json','native-cache/manifest.json']:
    hashes[path]=sha(a.input/path)
assert min(items,key=lambda x:(x['select_mae_bp'],x['recipe']))['recipe']==choice['winner']
result={'scope':'Development only; no confidence intervals; no independent confirmation.', 'winner':choice['winner'],'fit_constants':constants['folds']['fit'],'select_constants':constants['folds']['select'],'development':{'winner_mae_bp':dev['scores'][choice['winner']]['mean_mae_bp'],'reference_mae_bp':dev['scores'][dev['reference']]['mean_mae_bp'],'train_median_mae_bp':dev['train_median']['mean_mae_bp'],'persistence_mae_bp':dev['persistence']['mean_mae_bp'],'previously_exposed':dev['development_score_previously_exposed']},'recipes':items,'input_sha256':hashes}
(a.out/'metrics.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
select_median=constants['folds']['select']['TrainMedian']['mean_mae_bp']; y=np.arange(len(items)); vals=[x['select_mae_bp']-select_median for x in items]
ax[0].barh(y,vals,color=['#166c73' if x['recipe']==choice['winner'] else '#8297a2' for x in items]);ax[0].set_yticks(y,[x['recipe'] for x in items]);ax[0].invert_yaxis();ax[0].axvline(0,color='black',lw=.8);ax[0].set(xlabel='Mean MAE minus TrainMedian (bp)',title='Selection: seven recipes');ax[0].grid(axis='x',alpha=.2)
dv=result['development']; labels=['Selected MAE recipe','Fresh SmoothL1 reference','Persistence']; delta=[dv['winner_mae_bp']-dv['train_median_mae_bp'],dv['reference_mae_bp']-dv['train_median_mae_bp'],dv['persistence_mae_bp']-dv['train_median_mae_bp']];ax[1].barh(range(3),delta,color=['#166c73','#8297a2','#b4a58e']);ax[1].set_yticks(range(3),labels);ax[1].invert_yaxis();ax[1].axvline(0,color='black',lw=.8);ax[1].set(xlabel='Mean MAE minus TrainMedian (bp)',title='Previously exposed development score');ax[1].grid(axis='x',alpha=.2);ax[1].xaxis.set_major_locator(plt.MaxNLocator(5))
fig.suptitle('Small differences from fixed TrainMedian · no confidence intervals');fig.savefig(a.out/'selection-and-development.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained'); cmap=plt.get_cmap('tab10')
for i,item in enumerate(items):
    c=curves[item['recipe']]; color=cmap(i); label=item['recipe'];
    for j,key in enumerate(['updates','examples_seen','training_seconds']):
        ax[j].plot([float(r[key]) for r in c],[float(r['train_mean_mae_bp'])-constants['folds']['fit']['TrainMedian']['mean_mae_bp'] for r in c],label=label,color=color,lw=1.4)
for j,label in enumerate(['Optimizer updates','Examples seen','Optimizer-step time (seconds)']):
    ax[j].axhline(0,color='black',lw=.8);ax[j].set(xlabel=label,ylabel='Fit MAE minus TrainMedian (bp)');ax[j].set_ylim(-.3,.35);ax[j].grid(alpha=.2)
fig.suptitle('Fit progress relative to fixed TrainMedian · y-axis clipped');handles, labels = ax[0].get_legend_handles_labels();fig.legend(handles, labels, loc='outside lower center',ncol=4,fontsize=8);fig.savefig(a.out/'fit-progress.png',dpi=180);plt.close(fig)
