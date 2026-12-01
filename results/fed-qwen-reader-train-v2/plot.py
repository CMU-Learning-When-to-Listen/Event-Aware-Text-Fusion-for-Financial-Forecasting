import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
policies=('raw-content-v1','model-default-v2')
arms=('PriceOnly','MLP-Metadata','MLP-Text','Attn-Metadata','Attn-Text')
fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey='col',layout='constrained')
for row,policy in enumerate(policies):
    traces=json.loads((root/(policy+'-selection.json')).read_text())['inner']
    for col,key in enumerate(('train_mae_bp','dev_mae_bp')):
        for arm in arms:
            curve=traces[arm]['curve']
            axs[row,col].plot([p['update'] for p in curve],[p[key] for p in curve],label=arm)
        axs[row,col].set(title=policy+(' / fit' if col==0 else ' / inner development'),ylabel='20/30-minute MAE (bp)',xlabel='Full-batch updates')
        axs[row,col].spines[['top','right']].set_visible(False)
        axs[row,col].grid(alpha=.2)
axs[0,0].legend(fontsize=7)
fig.suptitle('Training errors fall; every evaluated development optimum remains at update 0')
fig.savefig(root/'figure.png',dpi=180)
