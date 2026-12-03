import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
m=json.loads((root/'metrics.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
means=[m['representation'][f]['cosine_mean'] for f in ('chunk_embeddings','first2048_embeddings')]
axes[0].bar(['1,024-token chunks','First 2,048 tokens'],means,color='#6b7280')
axes[0].set(ylim=(0,1),title='Paired representation similarity',ylabel='Mean cosine (same text)')
for x,y in enumerate(means):axes[0].text(x,y+.025,f'{y:.3f}',ha='center')
for ax,field,title in [(axes[1],'accuracy','Document-category accuracy'),(axes[2],'macro_f1_fixed_five_types','Macro F1 across five categories')]:
    for j,(policy,label,color) in enumerate([('raw-content-v1','Raw content','#7795bd'),('model-default-v2','Default framing','#ca705a')]):
        values=[100*m['category_probes'][policy][name][field] for name in ('QwenFirst2048','QwenFull')]
        xs=np.arange(2)+(j-.5)*.34
        ax.bar(xs,values,width=.34,label=label,color=color)
        for x,y in zip(xs,values):ax.text(x,y+1,f'{y:.1f}',ha='center',fontsize=8)
    baseline=100*m['category_probes']['raw-content-v1']['Majority'][field]
    ax.axhline(baseline,linestyle=':',color='#555',label='Majority / TF-IDF')
    ax.set(xticks=[0,1],xticklabels=['First 2,048 tokens','Full content'],ylim=(0,100),title=title,ylabel='Percent')
axes[1].legend(fontsize=7,loc='lower right')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='x',labelsize=8)
fig.suptitle('Training-period diagnostics — no market returns evaluated',fontsize=12)
fig.savefig(root/'figure.png',dpi=180)
