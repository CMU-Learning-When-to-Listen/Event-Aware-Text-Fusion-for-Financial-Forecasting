#!/usr/bin/env python3
"""Plot the post-result supplement with the original four matched references."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; original=json.loads((P.parent/'fed-qwen-paragraph-comparison-v1/metrics.json').read_text());extra=json.loads((P/'metrics.json').read_text())
keys=['PriceMetadata','ContinuousFull','FullParagraph','ParagraphPrefix2048'];labels=['Price + metadata','Continuous full','Full paragraph','Paragraph prefix 2048','Single-pass first 2048']
values=[next(r['pooled_mae_bp'] for r in original['arms'][key] if r['alpha']==original['selected_alpha'][key]) for key in keys]
values.append(next(r['pooled_mae_bp'] for r in extra['alphas'] if r['alpha']==extra['selected_alpha']))
fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained');colors=['#536274','#8daec3','#d08048','#a784ae','#916254'];bars=ax.barh(labels[::-1],values[::-1],color=colors[::-1])
for bar in bars:ax.text(bar.get_width()+.12,bar.get_y()+bar.get_height()/2,f'{bar.get_width():.3f}',va='center',fontsize=9)
ax.set_xlim(0,20);ax.set_xlabel('Weighted 20/30-minute MAE (bp)');ax.set_title('Matched 128 training-fold OOF events, selected alpha 10,000\nSingle-pass prefix added after original results; exploratory',loc='left',fontsize=10)
ax.spines[['top','right']].set_visible(False);fig.savefig(P/'figure.png',dpi=170)
