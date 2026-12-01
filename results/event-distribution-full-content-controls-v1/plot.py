from pathlib import Path
import json
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
m=json.loads((p/'metrics.json').read_text())['contrasts']
keys=['semantic-zero','past-only-donor']; labels=['Real vs semantic-zero\n149 documents','Real vs earlier matched text\n142 documents']
fig,ax=plt.subplots(figsize=(7.8,3.0),constrained_layout=True)
for y,key in enumerate(keys):
    c=m[key]['date_block_10']; lo,hi=c['ci95_bp']; point=c['gain_bp']
    ax.plot([lo,hi],[y,y],color='#24558a',lw=3,solid_capstyle='round');ax.scatter([point],[y],color='#24558a',s=50,zorder=3)
ax.axvline(0,color='#68717c',lw=1,ls='--');ax.set_yticks(range(2),labels);ax.set_ylim(1.55,-.55);ax.set_xlabel('Paired MAE gain of real text (basis points)')
ax.set_title('Text-content sensitivity on exposed development events',loc='left',weight='bold',fontsize=12)
ax.text(0.0,-.24,'Points: weighted 20/30-minute gain; bars: 95% intervals, 10-date blocks. Positive favors real text.',transform=ax.transAxes,fontsize=8,color='#505760')
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.16)
fig.savefig(p/'figure.png',dpi=180,bbox_inches='tight')
