#!/usr/bin/env python3
"""Plot completed training-era paragraph selection and fixed secondary risk."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
COLORS={'Metadata':'#526b80','TextNative':'#9f79a9','TextStd32':'#c57845','Price':'#777777'}

def plot(result,path):
 fig,axes=plt.subplots(1,3,figsize=(13.4,4.5),layout='constrained')
 for arm in ('Metadata','TextNative','TextStd32'):
  rows=[r for r in result['curves'][arm] if 'dev_mae_bp' in r];x=[r['epoch'] for r in rows];y=[r['dev_mae_bp'] for r in rows]
  axes[0].plot(x,y,label=arm+' dev',color=COLORS[arm]);axes[0].axvline(result['runs'][arm]['selected_pass'],color=COLORS[arm],alpha=.6,ls=':')
  train=[r for r in rows if 'train_mae_bp' in r];axes[0].plot([r['epoch'] for r in train],[r['train_mae_bp'] for r in train],color=COLORS[arm],ls='--',alpha=.7,label=arm+' fit')
 axes[0].set_xlabel('Full training passes');axes[0].set_ylabel('20/30-minute MAE (bp)');axes[0].set_title('Fit 114 / selection 56');axes[0].legend(frameon=False,fontsize=7,ncol=2)
 arms=['Price','Metadata','TextNative','TextStd32'];labels=['Price','Metadata','Text\nnative','Text\nscale 32']
 for ax,metric,title in ((axes[1],'mae','Selected median MAE'),(axes[2],'pinball_mean','Secondary mean pinball')):
  values=[result['results'][arm]['20_30'][metric] for arm in arms];bars=ax.bar(labels,values,color=[COLORS[arm] for arm in arms])
  for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.3f}',ha='center',va='bottom',fontsize=8)
  ax.set_ylim(0,max(values)*1.24 if max(values)>0 else 1);ax.set_ylabel('20/30-minute score (bp)');ax.set_title(title)
 for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 fig.suptitle('Normalized-paragraph event arms: repeated inner development, not independent',fontsize=11)
 fig.savefig(path,dpi=170);plt.close(fig)

def main():
 result=json.loads((P/'metrics.json').read_text());out=P/'figure.png'
 if out.exists():raise FileExistsError('preserve existing figure')
 plot(result,out)
if __name__=='__main__':main()
