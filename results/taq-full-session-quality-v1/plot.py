"""Regenerate aggregate-only source coverage figure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
p=Path(__file__).resolve().parent
m=json.loads((p/'metrics.json').read_text())
b=m['arca']['boundaries'];w=m['arca']['windows']
fig,axes=plt.subplots(1,2,figsize=(9.4,3.8))
for ax,values,labels,title in zip(axes,
    ([b['known_valid'],b['unknown']+b['known_invalid']],
     [w['endpoint_valid_windows'],w['candidate_windows']-w['endpoint_valid_windows']]),
    (['Valid','Unknown / invalid'],['Eligible','Excluded']),
    ('Five-minute boundaries','35 past intervals + 6 future endpoints')):
    bars=ax.bar(labels,values,color=['#487d9c','#b77b55'])
    ax.bar_label(bars,padding=3);ax.set_title(title,fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.set_ylim(0,max(values)*1.2)
    ax.set_ylabel('Count')
fig.suptitle('One SPY session: conservative Arca endpoint availability',fontsize=12)
fig.text(.5,.015,'Development source check; no forecasting or NBBO claim',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.95));fig.savefig(p/'figure.png',dpi=160);plt.close(fig)
