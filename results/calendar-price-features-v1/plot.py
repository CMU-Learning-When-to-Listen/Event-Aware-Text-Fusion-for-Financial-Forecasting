"""Regenerate fixed-feature development figures from public aggregates."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
m=json.loads((root/'metrics.json').read_text())
names=['raw_gbdt_mse','feature_gbdt_mse','feature_gbdt_mae','CalendarMedian','TrainMedian','Persistence']
labels=['Raw GBDT · MSE','Augmented GBDT · MSE','Augmented GBDT · MAE','Calendar median','Fit median','Persistence']
colors=['#aaaaaa','#e59b35','#3a8e65','#9c65a8','#48566b','#c7c7c7']
fig,axes=plt.subplots(1,2,figsize=(12.4,4.5),layout='constrained')
for name,label,color in zip(names,labels,colors):
 values=m['fold_metrics']['score'][name]['mae_by_horizon_bp']
 axes[0].plot([5,10,15,20,25,30],[values[str(h)] for h in [5,10,15,20,25,30]],marker='o',ms=3,color=color,label=label)
axes[0].set(xlabel='Forecast horizon (minutes)',ylabel='MAE (basis points)',xticks=[5,10,15,20,25,30],title='Same DEC development score windows')
axes[0].grid(alpha=.2);axes[0].legend(fontsize=7.5)
contrasts=['feature_gbdt_mse_vs_raw_gbdt_mse','feature_gbdt_mae_vs_feature_gbdt_mse','CalendarMedian_vs_TrainMedian','feature_gbdt_mae_vs_TrainMedian']
contrast_labels=['Feature package\nMSE fixed','Loss: MAE vs MSE\nfeatures fixed','Calendar vs fit median','Augmented MAE\nvs fit median (secondary)']
for index,(name,color) in enumerate(zip(contrasts,['#e59b35','#3a8e65','#9c65a8','#48566b'])):
 c=m['comparisons'][name];point=c['mean_gain_bp'];low,high=c['ci95_bp_5_10_date_blocks']['10'][-1]
 axes[1].errorbar(point,index,xerr=[[point-low],[high-point]],fmt='o',capsize=4,color=color)
axes[1].axvline(0,color='black',lw=.8)
axes[1].set(yticks=np.arange(4),yticklabels=contrast_labels,xlabel='MAE gain (bp), positive favors first',title='Paired 10-date-block 95% intervals')
axes[1].grid(axis='x',alpha=.2)
fig.suptitle('Fixed feature and loss contrasts · reused development score',fontsize=13)
fig.savefig(root/'feature-loss-comparison.png',dpi=180)
plt.close(fig)
