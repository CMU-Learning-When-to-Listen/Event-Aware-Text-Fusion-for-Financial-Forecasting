"""Regenerate all-period development figures from public aggregate evidence."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
m=json.loads((root/'metrics.json').read_text())
folds=['outer2014_15','outer2016_17','outer2018_19']
labels=['2014–2015','2016–2017','2018–May2019\n(saved forecasts reused)']
candidates=['Ridge','AugmentedGBDT-MAE']
colors=['#d38b2e','#3a8f69']
fig,axes=plt.subplots(1,2,figsize=(11.7,4.4),sharex=True,sharey=True,layout='constrained')
for ax,candidate,color in zip(axes,candidates,colors):
 for index,fold in enumerate(folds):
  c=m['outer_folds'][fold]['comparisons'][candidate]
  point=c['mean_gain_bp'];lo,hi=c['ci95_bp_5_10_date_blocks']['10'][-1]
  ax.errorbar(point,index,xerr=[[point-lo],[hi-point]],fmt='o',color=color,capsize=4)
 ax.axvline(0,color='black',lw=.8)
 ax.set(title=candidate,xlabel='Gain over fit median (bp); positive is better',yticks=np.arange(3),yticklabels=labels)
 ax.grid(axis='x',alpha=.2)
axes[0].invert_yaxis()
fig.suptitle('Expanding chronological development · paired 10-date-block 95% intervals',fontsize=12.5)
fig.savefig(root/'chronological-gains.png',dpi=180);plt.close(fig)

values=[];rowlabels=[]
for candidate in candidates:
 for group in ['low','middle','high']:
  rowlabels.append(candidate+' · '+group)
  values.append([m['outer_folds'][fold]['score']['past_volatility_groups'][group]['metrics']['TrainMedian']['mean_mae_bp']-
    m['outer_folds'][fold]['score']['past_volatility_groups'][group]['metrics'][candidate]['mean_mae_bp'] for fold in folds])
values=np.asarray(values);limit=np.abs(values).max()
fig,ax=plt.subplots(figsize=(9.7,5.1),layout='constrained')
im=ax.imshow(values,cmap='RdYlGn',vmin=-limit,vmax=limit,aspect='auto')
for (row,col),value in np.ndenumerate(values):
 ax.text(col,row,f'{value:+.4f}',ha='center',va='center',color='black' if abs(value)<limit*.7 else 'white')
ax.set(xticks=np.arange(3),xticklabels=['2014–2015','2016–2017','2018–May2019'],yticks=np.arange(6),yticklabels=rowlabels,
 title='Observed-volatility groups · descriptive MAE gain over fit median (bp)')
fig.colorbar(im,ax=ax,label='Positive favors candidate; no subgroup selection')
fig.savefig(root/'volatility-gains.png',dpi=180);plt.close(fig)
