#!/usr/bin/env python3
"""Plot selected-alpha training-fold paragraph comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent
m=json.loads((P/'metrics.json').read_text())
names=['PriceMetadata','ContinuousFull','FullParagraph','ParagraphPrefix2048']
labels=['Price + metadata','Continuous full','Paragraph full','Paragraph prefix']
colors=['#3d4652','#6794ba','#d07b43','#8b67a4']
fig,ax=plt.subplots(figsize=(9.6,4.8),layout='constrained')
x=np.arange(4);width=.19
for i,(name,label,color) in enumerate(zip(names,labels,colors)):
    row=next(v for v in m['arms'][name] if v['alpha']==m['selected_alpha'][name])
    vals=[f['mae']['mean_mae_bp'] for f in row['folds']]+[row['pooled_mae_bp']]
    ax.bar(x+(i-1.5)*width,vals,width,label=label,color=color)
ax.set_xticks(x,['Fold 1','Fold 2','Fold 3','Pooled'])
ax.set_ylabel('Weighted 20/30-minute MAE (bp)')
ax.set_title('Paragraph representations on reused training-period folds\nSelected alpha 10,000 for every arm; exploratory, not independent',loc='left',fontsize=11,linespacing=1.5)
ax.set_ylim(0,28);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
ax.legend(ncol=2,fontsize=9,frameon=False,loc='upper right')
fig.savefig(P/'figure.png',dpi=170)
