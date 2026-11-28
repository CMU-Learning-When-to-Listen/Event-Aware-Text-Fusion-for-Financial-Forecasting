"""Regenerate aggregate baseline figures without private forecasts."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
m=json.loads((root/'metrics.json').read_text())
names=['Persistence','trainMedian','Transformer','ridge','gbdt']
labels=['Persistence','Fit median','Transformer128×4','Ridge','GBDT']
colors=['#777777','#9b9b9b','#426bba','#df8a29','#49966b']
fig,axes=plt.subplots(1,2,figsize=(11.5,4.3),sharey=True,layout='constrained')
for ax,clock in zip(axes,['decision','embargo']):
 c=m['clocks'][clock]
 values={**c['fold_metrics']['score'],'Transformer':c['transformer_score']}
 for name,label,color in zip(names,labels,colors):
  ax.plot([5,10,15,20,25,30],[values[name]['mae_by_horizon_bp'][str(h)] for h in [5,10,15,20,25,30]],marker='o',ms=4,label=label,color=color)
 ax.set(title=f'{clock.capitalize()} clock · old-train development',xlabel='Forecast horizon (minutes)',xticks=[5,10,15,20,25,30])
 ax.grid(alpha=.2)
axes[0].set_ylabel('MAE (basis points)')
axes[1].legend(fontsize=8)
fig.suptitle('Fixed price baselines on identical purged development windows',fontsize=13)
fig.savefig(root/'baseline-mae.png',dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11.5,4.0),sharex=True,layout='constrained')
contrasts=['ridge_vs_trainMedian','gbdt_vs_trainMedian','Transformer_vs_trainMedian']
for ax,clock in zip(axes,['decision','embargo']):
 c=m['clocks'][clock]['comparisons']
 y=np.arange(3)
 for index,key in enumerate(contrasts):
  center=c[key]['mean_gain_bp'];lower,upper=c[key]['ci95_5_10_date_blocks']['10'][-1]
  ax.errorbar(center,index,xerr=[[center-lower],[upper-center]],fmt='o',capsize=4,color=colors[[3,4,2][index]])
 ax.axvline(0,color='black',lw=.8)
 ax.set(yticks=y,yticklabels=['Ridge','GBDT','Transformer128×4'],title=clock.capitalize()+' clock',xlabel='Gain over fit median (bp); positive is better')
 ax.grid(axis='x',alpha=.2)
fig.suptitle('Paired 10-date-block 95% intervals · exploratory development',fontsize=13)
fig.savefig(root/'paired-gains.png',dpi=180)
plt.close(fig)
