import json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
colors={'prefix':'#777777','cosine':'#377eb8','reduced':'#e17c40'}
labels={'prefix':'Shared prefix','cosine':'Continue cosine','reduced':'Hold 3e-5'}
for mode in ('prefix','cosine','reduced'):
    rows=json.loads((r/(mode+'-learning-curves.json')).read_text())
    if mode!='prefix':rows=rows[14:]
    for ax,key in zip(axes[:2],('train_mean_mae_bp','select_mean_mae_bp')):
        ax.plot([x['epoch'] for x in rows],[x[key] for x in rows],label=labels[mode],color=colors[mode])
    steps=list(csv.DictReader((r/(mode+'-optimizer-steps.csv')).open()))
    axes[2].plot([float(x['examples_seen'])/144244 for x in steps],[float(x['learning_rate']) for x in steps],color=colors[mode],label=labels[mode])
b=json.loads((r/'baselines.json').read_text())
for ax,fold,title in zip(axes[:2],('fit','select'),('Training MAE','Selection MAE (2016-17)')):
    ax.axhline(b['folds'][fold]['TrainMedian']['mean_mae_bp'],linestyle=':',color='#333333',label='TrainMedian')
    ax.set(title=title,ylabel='Mean six-horizon MAE (bp)')
axes[2].set(title='Learning-rate intervention',ylabel='Learning rate')
axes[2].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
for ax in axes:
    ax.axvline(15,color='#999999',linestyle='--',linewidth=.7)
    ax.set_xlabel('Completed fit epochs');ax.spines[['top','right']].set_visible(False)
axes[0].legend(fontsize=7)
fig.suptitle('Shared starting state; equal continuation exposure; no independent outcome evaluated')
fig.savefig(r/'figure.png',dpi=180)
