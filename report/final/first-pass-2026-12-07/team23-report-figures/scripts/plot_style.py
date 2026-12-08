"""Portable Team 23 plot style. Requires matplotlib; never loads model/test data."""
from pathlib import Path
import argparse,csv,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'price':'#4C78A8','text':'#D2693C','metadata':'#7C865C','neutral':'#65717E','ink':'#263445','grid':'#E6EBF0'}
def apply_style(base_size=9):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':base_size,'axes.titlesize':base_size+1,
  'axes.labelsize':base_size,'xtick.labelsize':base_size-1,'ytick.labelsize':base_size-1,'legend.fontsize':base_size-1,
  'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#A7B0BA',
  'axes.labelcolor':COLORS['ink'],'text.color':COLORS['ink'],'xtick.color':COLORS['neutral'],
  'ytick.color':COLORS['neutral'],'grid.color':COLORS['grid'],'grid.linestyle':'--','grid.linewidth':.6,
  'lines.linewidth':1.6,'lines.markersize':4,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
  'savefig.facecolor':'white','figure.facecolor':'white'})
def save_figure(fig,prefix,dpi=360):
 prefix=Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
 for ext in ['pdf','svg','png']:fig.savefig(str(prefix)+'.'+ext,dpi=dpi,bbox_inches='tight',facecolor='white')
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out-prefix',type=Path,required=True);args=p.parse_args()
 with args.input.open(newline='') as f:rows=list(csv.DictReader(f))
 required={'label','gain_bp','ci_low','ci_high','cohort','method','source'}
 if not rows or not required.issubset(rows[0]):raise ValueError('CSV must contain '+','.join(sorted(required)))
 for r in rows:
  for k in ['gain_bp','ci_low','ci_high']:r[k]=float(r[k])
  if not all(math.isfinite(r[k]) for k in ['gain_bp','ci_low','ci_high']) or not r['ci_low']<=r['gain_bp']<=r['ci_high']:raise ValueError('invalid paired interval')
 apply_style();fig,ax=plt.subplots(figsize=(7,max(2.5,.65*len(rows)+1.5)))
 for i,r in enumerate(rows):
  x=r['gain_bp'];ax.errorbar(x,i,xerr=[[x-r['ci_low']],[r['ci_high']-x]],fmt='o',color=COLORS['price'],capsize=3)
 ax.axvline(0,color=COLORS['neutral'],ls='--',lw=.8);ax.set_yticks(range(len(rows)),[r['label']+'\n'+r['cohort'] for r in rows]);ax.invert_yaxis()
 ax.set_xlabel('Paired MAE gain (bp)');ax.set_ylim(len(rows)-.5,-.5);ax.grid(axis='x');ax.set_axisbelow(True)
 fig.tight_layout(rect=(0,.07,1,1));fig.text(.5,.015,'Reference minus candidate; positive favors candidate',ha='center',fontsize=7,color=COLORS['neutral']);save_figure(fig,args.out_prefix)
 provenance=args.out_prefix.with_suffix('.sources.csv')
 with provenance.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Saved PDF, SVG, PNG and source CSV at',args.out_prefix)
if __name__=='__main__':main()
