#!/usr/bin/env python3
"""Regenerate the aggregate-only selected-alpha figure; no private data."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'aggregate/metrics.json').read_text())
names=('PriceMetadata','CorrectedPrefix2048','CorrectedFull')
labels=('Price + metadata','Qwen prefix + price/meta','Qwen full + price/meta')
colors=('#526271','#d29b38','#507a91')
fig,ax=plt.subplots(figsize=(8.6,4.6));x=np.arange(4);width=.24
for i,(name,label,color) in enumerate(zip(names,labels,colors)):
    row=next(q for q in m['arms'][name] if q['alpha']==m['selected_alpha'][name])
    if row['alpha']!=10000:raise ValueError('Figure assumes selected alpha 10000')
    values=[f['mae']['mean_mae_bp'] for f in row['folds']]+[row['pooled_mae_bp']]
    ax.bar(x+(i-1)*width,values,width,label=label,color=color)
ax.set_xticks(x,['Fold 1','Fold 2','Fold 3','Pooled']);ax.set_ylabel('Weighted 20/30-minute MAE (bp)')
ax.set_title('Corrected Qwen representations on original-training folds',fontsize=13,loc='left')
ax.legend(loc='upper right',fontsize=9,frameon=False);ax.spines[['top','right']].set_visible(False)
ax.set_ylim(0,27);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.text(.125,.02,'Alpha 10,000 selected on these folds; exploratory, not independent confirmation.\nPrefix and full also differ in chunking and pooling.',fontsize=9,color='#454545')
fig.tight_layout(rect=(0,.11,1,1));fig.savefig(ROOT/'figure.png',dpi=180);fig.savefig(ROOT/'figure.svg');plt.close(fig)
