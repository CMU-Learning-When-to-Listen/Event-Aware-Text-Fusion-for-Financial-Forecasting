from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
m=json.loads((root/'metrics.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
names=['TrainMedian','MetadataAvailability','PriceMetadata','PriceMetadataFull','PriceMetadataDelta']
labels=['Median','Metadata','Price+meta','+Full text','+Text change']
axes[0].barh(labels,[m['validation'][n]['mean_mae_bp'] for n in names],color='#0072B2')
axes[0].set(xlabel='Mean 20/30-minute MAE (bp)',title='Same 149 documents, 139 instants')
for i,(key,label) in enumerate([('PriceMetadataFull_vs_PriceMetadata','Full vs price+meta'),
        ('PriceMetadataDelta_vs_PriceMetadata','Change vs price+meta'),
        ('true_full_vs_past_donor','True full vs past donor')]):
    v=m['paired_gain'][key]['10'];gain=v['gain_bp'];lo,hi=v['ci95_bp']
    axes[1].errorbar(gain,i,xerr=[[gain-lo],[hi-gain]],fmt='o',color='#0072B2',capsize=4)
axes[1].set(yticks=range(3),yticklabels=['Full vs price+meta','Change vs price+meta','True full vs past donor'],
            xlabel='MAE gain (bp), 95% date-block interval',title='No resolved text gain')
axes[1].axvline(0,color='grey',linewidth=1)
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.savefig(root/'reference-comparison.png',dpi=160)
