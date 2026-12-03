#!/usr/bin/env python3
"""Plot only verified aggregate metrics; no private inputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent
m=json.loads((P/'metrics.json').read_text());d=m['development'];metrics=d['metrics'];pairs=d['paired_gain']
names=('joint-Price','joint-Metadata','joint-Text','detached-Price','detached-Metadata','detached-Text')
labels=('Price','Metadata','Text','Price','Metadata','Text');colors=('#8494a1','#557c95','#d59a38')*2
fig,(ax,bx)=plt.subplots(1,2,figsize=(11.5,4.7),gridspec_kw={'width_ratios':[1.35,1]})
y=[metrics[k]['primary_20_30_mae_bp'] for k in names];x=np.arange(6);ax.bar(x,y,color=colors,width=.72)
for i,value in enumerate(y):ax.text(i,value+.15,f'{value:.3f}',ha='center',fontsize=8)
ax.set_xticks(x,labels,rotation=30,ha='right');ax.set_ylabel('20/30-minute MAE (bp)');ax.set_title('Six frozen forecasts',loc='left');ax.axvline(2.5,color='#b9c0c5',lw=.8)
ax.text(1,-.30,'Joint foundation',transform=ax.get_xaxis_transform(),ha='center',fontsize=9);ax.text(4,-.30,'Detached foundation',transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
max_y=max(y);ax.set_ylim(0,max_y*1.16 if max_y>0 else 1)
for i,(name,label) in enumerate((('joint-Text_vs_joint-Metadata','Joint text vs metadata (primary)'),('detached-Text_vs_detached-Metadata','Detached text vs metadata'))):
    item=pairs[name]['10'];lo,hi=item['ci95_bp'];gain=item['gain_bp'];bx.plot([lo,hi],[i,i],color=('#d59a38','#557c95')[i],lw=2.3);bx.scatter([gain],[i],color=('#d59a38','#557c95')[i],s=35,zorder=3)
bx.axvline(0,color='#6a747d',lw=1,linestyle='--');bx.set_yticks([0,1],['Joint (primary)','Detached']);bx.invert_yaxis();bx.set_xlabel('MAE gain in bp; positive favors text');bx.set_title('Text gain, 10-date 95% interval',loc='left')
for a in (ax,bx):a.spines[['top','right']].set_visible(False);a.grid(axis='y' if a is ax else 'x',alpha=.15);a.set_axisbelow(True)
fig.text(.06,.015,'149 previously exposed development documents; circular date-block percentile intervals are exploratory, not independent confirmation.',fontsize=9,color='#444')
fig.tight_layout(rect=(0,.10,1,1));fig.savefig(P/'figure.png',dpi=180);fig.savefig(P/'figure.svg');plt.close(fig)
