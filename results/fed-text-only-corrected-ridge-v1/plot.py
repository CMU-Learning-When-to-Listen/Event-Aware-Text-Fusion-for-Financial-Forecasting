#!/usr/bin/env python3
"""Plot two frozen no-price references and exploratory paired intervals."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;m=json.loads((P/'metrics.json').read_text())
a=m['metrics'];gain=m['text_plus_metadata_gain_vs_metadata']
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.4,4.3),layout='constrained',gridspec_kw={'width_ratios':[1,1.25]})
values=[a['MetadataAvailability']['mean_mae_bp'],a['FullText+MetadataAvailability']['mean_mae_bp']]
ax.bar(['Metadata','Text + metadata'],values,color=['#526275','#c77b44'],width=.6)
for x,v in enumerate(values):ax.text(x,v+.25,f'{v:.3f}',ha='center',fontsize=10)
ax.set_ylabel('Weighted 20/30-minute MAE (bp)');ax.set_ylim(0,22);ax.spines[['top','right']].set_visible(False)
for y,block in [(1,5),(0,10)]:
    row=gain[f'date_block_{block}'];low,high=row['ci95_bp'];point=row['gain_bp']
    bx.plot([low,high],[y,y],color='#344a5f',lw=2.5);bx.scatter([point],[y],color='#c77b44',zorder=3)
bx.axvline(0,color='#60666c',lw=1,ls='--');bx.set_yticks([1,0],['5-date blocks','10-date blocks']);bx.set_xlabel('Paired MAE gain: metadata minus text + metadata (bp)')
bx.spines[['top','right']].set_visible(False);bx.set_xlim(-1.5,.2)
fig.suptitle('No-price references on previously exposed development\nExploratory 95% intervals; no multiplicity adjustment',fontsize=11)
fig.savefig(P/'figure.png',dpi=170)
