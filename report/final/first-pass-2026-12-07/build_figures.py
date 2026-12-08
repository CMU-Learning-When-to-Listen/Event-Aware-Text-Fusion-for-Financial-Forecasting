"""Rebuild report figures from the frozen public aggregate evidence, without model execution."""
from pathlib import Path
import argparse, csv, json, hashlib, sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'team23-report-figures'/'scripts'))
from plot_style import apply_style, COLORS
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT=Path(__file__).resolve().parent
P=argparse.ArgumentParser(); P.add_argument('--repo',type=Path,required=True); A=P.parse_args()
R=A.repo; F=OUT/'figures'; F.mkdir(exist_ok=True)
BLUE=COLORS['price']; ORANGE=COLORS['text']; PURPLE=COLORS['metadata']; GRAY=COLORS['neutral']; INK=COLORS['ink']; LIGHT=COLORS['grid']; apply_style(10)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7B0BA','axes.labelcolor':INK,
 'text.color':INK,'xtick.color':GRAY,'ytick.color':GRAY,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
records=[]; figs=[]
def read(p): return json.loads((R/p).read_text())
def add(figid,series,x,y,source,**kw): records.append(dict(figure=figid,series=series,x=x,value=y,source=source,**kw))
def save(fig,n,title,caption,alt,sources):
 fig.savefig(F/(n+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
 fig.savefig(F/(n+'.pdf'),bbox_inches='tight',facecolor='white')
 fig.savefig(F/(n+'.svg'),bbox_inches='tight',facecolor='white')
 svg=F/(n+'.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 figs.append(dict(id=n,title=title,caption=caption,alt=alt,sources=sources))
 plt.close(fig)
def box(ax,x,y,w,h,text,color=BLUE,fs=10):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.018',linewidth=1,
  edgecolor=color,facecolor=color+'10'))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
def arrow(ax,x,y,xx,yy,color=GRAY): ax.annotate('',(xx,yy),(x,y),arrowprops=dict(arrowstyle='->',lw=1.3,color=color))

# 1. Schematic: coordinates are layout positions, not market observations.
fig,ax=plt.subplots(figsize=(9,3.45)); ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.02,.95,'A  Information available at the decision',weight='bold',fontsize=12)
box(ax,.02,.63,.25,.19,'35 completed OHLC bars\nHistory through the decision',BLUE,9)
box(ax,.32,.63,.26,.19,'Official Fed release\n2:00 p.m. Eastern',ORANGE)
box(ax,.65,.63,.32,.19,'Decision at 2:05 p.m.\nFirst reaction bar is observed',BLUE)
arrow(ax,.27,.72,.32,.72);arrow(ax,.58,.72,.65,.72)
ax.text(.02,.46,'B  Six future returns; two primary scoring horizons',weight='bold',fontsize=12)
xs=np.linspace(.18,.95,7); ax.plot(xs,[.29]*7,color=GRAY,lw=1)
for i,(x,minute) in enumerate(zip(xs,[0,5,10,15,20,25,30])):
 c=ORANGE if minute in [20,30] else BLUE
 ax.scatter(x,.29,s=70 if minute in [20,30] else 32,color=c,zorder=3)
 ax.text(x,.18,'Decision' if minute==0 else '+'+str(minute)+' min',ha='center',fontsize=9)
ax.text(.02,.01,'Target: 10,000 × log(C at decision + h / C at decision), in basis points.\nSchematic only. Price-bar timestamp convention is inferred; historical text versions remain uncertified.',fontsize=8.8,color=GRAY)
save(fig,'01-information-clock','What is known at 2:05 p.m.',
 'A 2:00 p.m. release example for the final REL5 task. The decision uses completed bars through 2:05 p.m.; the first reaction bar is therefore available. Six cumulative Close returns are predicted from +5 to +30 minutes after the decision. The primary score averages +20 and +30 minutes (2:25 and 2:35 p.m. here). This is a schematic, not observed market data. Bar-start semantics are inferred, and current source text is not certified as the exact release-time version.',
 'Two panels show available inputs, a decision five minutes after release, and six future horizons with twenty and thirty minutes highlighted.',
 ['data/decision_price_endpoints.py','experiments/volatility-semantic-innovation-v1/README.md'])

# 2. Native model structure and stage order.
fig,ax=plt.subplots(figsize=(9,4.8)); ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.01,.97,'Train price → freeze → train metadata → freeze → train text',weight='bold',fontsize=12)
box(ax,.01,.68,.20,.19,'OHLC history\n[B, 4, 35]',BLUE)
box(ax,.27,.68,.33,.19,'Local volatility scaling +\n4-block Transformer\n794,627 parameters',BLUE)
box(ax,.69,.68,.29,.19,'Price median [B, 6]\nQuantiles [B, 6, 3]\nStates [B, 6, 128]',BLUE)
arrow(ax,.21,.77,.27,.77);arrow(ax,.60,.77,.69,.77)
box(ax,.01,.39,.20,.18,'Release metadata\n[B, 15]',PURPLE)
box(ax,.27,.39,.33,.18,'Metadata residual\n35,331 parameters',PURPLE)
box(ax,.69,.39,.29,.18,'Additive correction\nSelected 0 passes',PURPLE)
arrow(ax,.21,.48,.27,.48);arrow(ax,.60,.48,.69,.48);arrow(ax,.55,.68,.55,.58)
box(ax,.01,.10,.20,.18,'Current + prior text\nParagraphs [B, P, 1024]',ORANGE,9)
box(ax,.27,.10,.33,.18,'Frozen Qwen3 embeddings →\nprice-conditioned text reader\n563,842 reader parameters',ORANGE,9)
box(ax,.69,.10,.29,.18,'g(text, z) − g(0, z)\nSelected 0 passes',ORANGE)
arrow(ax,.21,.19,.27,.19);arrow(ax,.60,.19,.69,.19);arrow(ax,.55,.39,.55,.29)
ax.text(.01,.015,'Final median = price + metadata correction + text correction.\nSelected event corrections are zero. Counts exclude the frozen Qwen3 encoder.',fontsize=8.8,color=GRAY)
save(fig,'02-staged-architecture','How the final staged forecaster works',
 'Final volatility-aware architecture. Price parameters are trained first and frozen before metadata fitting; the metadata reference is frozen before the semantic reader is fitted. The text increment subtracts a zero-semantics pass with identical context, giving an exact null. Both event stages selected pass zero. Counts were recomputed from the public PyTorch module constructors and exclude frozen Qwen3 encoder weights; 794,627 + 35,331 + 563,842 = 1,393,800 registered forecast parameters. Shapes use B for batch and P for variable paragraph count.',
 'Three colored pathways show price, release metadata and text. The selected event corrections are zero.',
 ['model/volatility_innovation.py','model/prediction_token_transformer.py','scripts/run_semantic_innovation.py'])

# 3. Do not pool tasks; one panel per well-defined comparison.
fig,axs=plt.subplots(3,1,figsize=(7,6.6))
r3=read('results/adaeze-screened-r3-h200-v2/metrics.json')['all_channel']['all']['conditions']
panels=[(['No change','R3 matched','R3 shuffled'],[r3[k]['mae_bp'] for k in ['zero_return','real_text','shuffled_text']],[GRAY,ORANGE,ORANGE],
 'A  Screened news','2,236 test events; OHLC, 140 steps','results/adaeze-screened-r3-h200-v2/metrics.json'),
 (['No change','Pooled text','Cross-attention'],[9.950,11.787,12.200],[GRAY,ORANGE,ORANGE],
 'B  Treasury pilot','12 statements; daily-yield validation','results/compact-treasury-crossattention-v1/summary.md'),
 (['No change','Price','Early + metadata','Early + text'],[18.319422,18.295773,20.358044,20.191992],[GRAY,BLUE,PURPLE,ORANGE],
 'C  Early-fusion Fed','149 documents; reused development','results/event-distribution-full-refit-v1/summary.md')]
for ax,(labs,vals,colors,title,sub,source) in zip(axs,panels):
 y=np.arange(len(labs));ax.barh(y,vals,color=colors,height=.56,alpha=.85)
 ax.set_yticks(y,labs);ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.29)
 ax.set_title(title,loc='left',weight='bold',pad=20)
 ax.text(0,1.045,sub,transform=ax.transAxes,fontsize=8.2,color=GRAY)
 for yi,v in zip(y,vals):ax.text(v+max(vals)*.025,yi,f'{v:.3f}',va='center',fontsize=9)
 ax.set_xlabel('MAE (bp) ↓');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 for l,v in zip(labs,vals):add('03-comparisons',l,'MAE bp',v,source)
fig.subplots_adjust(left=.24,right=.98,bottom=.08,top=.90,hspace=.95)
save(fig,'03-comparisons','What the architecture comparisons actually show',
 'Each panel is a separate task, population and checkpoint protocol. A: R3 scored on the screened news test split, averaging four OHLC channels and 140 steps; shuffled text changes predictions from the same trained checkpoint. B: ungated pooled versus cross-attention Treasury pilot, with three seeds averaged over 12 repeatedly used validation statements. C: full-refit joint early-fusion comparison on 149 exposed Fed development documents, using 20/30-minute Close-return MAE. No-change wins descriptively in A and B; in C text is worse than price alone. Bars start at zero; paired uncertainty belongs in the evidence table, not invented per-model error bars.',
 'Three independent panels compare screened-news R3, the Treasury pilot and early-fusion Fed results. Absolute values are not comparable across panels.',
 [p[-1] for p in panels])

# 4. Real checkpoint history, exported from the hash-verified native source mirror.
n=read('results/volatility-semantic-innovation-v1/native-aggregate.json')['event']
with (OUT/'source-evidence/native-text-learning-curve.csv').open(newline='') as f:curve=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(7.2,3.8))
for key,lab,color,marker in [('fit_mae_bp','Fitting: 114 documents',BLUE,'o'),('selection_mae_bp','Selection: 56 documents',ORANGE,'s')]:
 rows=[r for r in curve if r[key]!=''];xx=[int(r['pass_index']) for r in rows];vals=[float(r[key]) for r in rows]
 ax.plot(xx,vals,color=color,marker=marker,lw=1.6,markersize=3.4,label=lab)
 ax.annotate(f'{vals[-1]:.2f}',(xx[-1],vals[-1]),xytext=(8,0),textcoords='offset points',color=color,fontsize=10,va='center')
 for x,y in zip(xx,vals):add('04-fit-and-selection',lab,x,y,'source-evidence/native-text-learning-curve.csv')
assert np.isclose(float(curve[0]['fit_mae_bp']),n['text']['fit_at_zero_bp'])
assert np.isclose(float(curve[-1]['fit_mae_bp']),n['text']['fit_at_200_bp'])
assert np.isclose(float(curve[-1]['selection_mae_bp']),n['text']['dev_at_200_bp'])
selected=float(curve[0]['selection_mae_bp'])
ax.scatter([0],[selected],marker='D',facecolors='white',edgecolors=INK,s=42,zorder=6)
ax.annotate('Selected: pass 0\nZero text correction',(0,selected),xytext=(5,5.2),textcoords='data',fontsize=9,color=INK,arrowprops=dict(arrowstyle='-',lw=.8,color=GRAY),ha='left')
ax.set(xlim=(-8,226),ylim=(0,30),xticks=[0,50,100,150,200],xlabel='Training passes',ylabel='20/30-minute MAE (bp) ↓')
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.53,1.19),ncol=2,fontsize=9)
ax.grid(axis='y',alpha=.5);ax.set_axisbelow(True)
fig.subplots_adjust(bottom=.20,top=.80)
fig.text(.12,.025,'Recorded MAE every 10 passes, including pass 0. 800 optimizer updates total. No smoothing.',fontsize=8.5,color=GRAY)
save(fig,'04-fit-and-selection','Fitting the earlier events did not improve later selection',
 'The native text head ran 200 passes (800 updates) on 114 fitting documents. Fitting and selection MAE are recorded at 21 checkpoints, every ten passes including pass zero. Selection uses 56 later original-training documents. Lines join actual recorded values, with no smoothing. Fitting MAE fell from 27.1290 to 2.5680 bp; selection MAE changed from 13.6520 to 16.9068 bp. The earliest minimum selection error was at pass zero. Initial cohort errors differ; the curves alone do not distinguish memorization, sample size, drift or residual mismatch. The aggregate CSV was recovered from the hash-verified native source mirror.',
 'Fitting error falls across 200 training passes while the 21 recorded selection checkpoints remain above the initial zero-correction score. A diamond identifies selected pass zero.',
 ['source-evidence/native-text-learning-curve.csv','source-evidence/native-text-learning-curve-provenance.json','results/volatility-semantic-innovation-v1/native-aggregate.json'])

# 5. Paired intervals for the preselected price path, separately labelled methods.
v=read('results/volatility-semantic-innovation-v1/metrics.json'); fw=read('results/fed-spx-conditional-forward-2026-v1/metrics.json')
fig,axs=plt.subplots(1,2,figsize=(9,3.5),sharex=True)
for ax,d,title,source,ci_key in [(axs[0],v,'A  Reused 2019–2021 development', 'results/volatility-semantic-innovation-v1/metrics.json','dev'),(axs[1],fw,'B  Frozen 2026 check','results/fed-spx-conditional-forward-2026-v1/metrics.json','forward')]:
 stat=d['paired_gain']['LocalPrice_vs_Persistence'];stat=stat['5'] if ci_key=='dev' else stat
 g=stat['gain_bp'];lo,hi=stat['ci95_bp'];ax.axvline(0,color=GRAY,lw=1,ls='--')
 ax.errorbar(g,.45,xerr=[[g-lo],[hi-g]],fmt='o',color=BLUE,capsize=5,lw=2,ms=7)
 ax.text(g,.63,f'{g:+.3f} bp',ha='center',color=BLUE,weight='bold')
 p=d['metrics']['Persistence']['mae_20_30_bp'];l=d['metrics']['LocalPrice']['mae_20_30_bp']
 ax.text(.02,.79,f'No change {p:.3f} bp  |  LocalPrice {l:.3f} bp',transform=ax.transAxes,fontsize=8.5)
 ax.text(.02,.98,'142 documents · 119 dates' if ci_key=='dev' else '8 releases · 8 dates',transform=ax.transAxes,va='top',fontsize=9,color=GRAY)
 ax.set_title(title,loc='left',weight='bold',pad=13);ax.set(xlim=(-.65,1.15),ylim=(0,1),yticks=[],xlabel='No-change MAE − LocalPrice MAE (bp)')
 ax.spines['left'].set_visible(False);ax.grid(axis='x',alpha=.12)
 add('05-price-transfer','LocalPrice vs Persistence',ci_key,g,source,ci_low=lo,ci_high=hi)
fig.subplots_adjust(left=.05,right=.99,bottom=.22,top=.80,wspace=.22)
fig.text(.05,.04,'Positive favors LocalPrice. Whiskers: exploratory 95% intervals; both include zero.\nA: 2,000 percentile resamples, 5-date blocks. B: 5,000 BASIC resamples, 5-date blocks; 10-date interval ineligible.',fontsize=8.7,color=GRAY)
save(fig,'05-price-transfer','The development price advantage did not recur on eight new dates',
 'Paired no-change-minus-LocalPrice MAE, positive favoring LocalPrice. On 142 exposed development documents (132 release instants, 119 dates), the gain is 0.406747 bp with a 5-date 95% percentile interval [-0.047836, 1.020101]. On eight frozen 2026 dates it is -0.186718 bp, with exploratory 5-date BASIC interval [-0.530772, 0.157335]. Different resampling procedures are retained from their source protocols; no interval is pooled. The forward LocalPrice contrast is negative in every leave-one-date-out average. Eight dates and conditional source availability do not constitute certified independent confirmation. Text and metadata predictions equal LocalPrice because their selected corrections are zero.',
 'Two panels show the small positive development estimate and negative eight-date estimate, each with an interval spanning zero.',
 ['results/volatility-semantic-innovation-v1/metrics.json','results/fed-spx-conditional-forward-2026-v1/metrics.json'])

# 6. All numerical values are fixed aggregate table entries, not new fitting.
fig,ax=plt.subplots(figsize=(7.8,3.7))
alphas=[1,100,10000];arms={'Price + metadata':[37.2182,19.5520,15.5021], 'Continuous full text':[48.7238,32.1571,17.1661], 'Full paragraphs':[56.6877,31.4226,16.8767], 'Paragraph prefix':[59.6779,29.7204,17.0368]}
for (lab,values),color,mark in zip(arms.items(),[BLUE,ORANGE,PURPLE,GRAY],['o','s','^','D']):
 ax.plot(alphas,values,label=lab,color=color,marker=mark,lw=1.7,ms=5)
 for x,y in zip(alphas,values):add('06-regularization',lab,x,y,'results/fed-qwen-paragraph-comparison-v1/summary.md')
ax.set_xscale('log');ax.set(xticks=alphas,xticklabels=['1','100','10,000'],xlabel='Ridge penalty α (log scale)',ylabel='20/30-minute MAE (bp) ↓',ylim=(10,64))
ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.50,1.23),fontsize=9)
ax.grid(alpha=.15);fig.subplots_adjust(left=.10,right=.98,top=.75,bottom=.24)
fig.text(.10,.03,'Same 128 out-of-fold documents; all four recipes selected α = 10,000 on these displayed folds.\nExposed selection evidence. Paragraphs, tokens and folds do not add independent announcements.',fontsize=8.5,color=GRAY)
save(fig,'06-regularization','Simpler text representations and stronger regularization were tested',
 'Four Ridge representation packages evaluated at alpha 1, 100 and 10,000 on the same 128 out-of-fold original-training documents from the 170-document paragraph cohort. All arms selected the strongest tested penalty using the displayed folds. At that setting, full paragraphs score 16.8767 bp, continuous full text 17.1661 bp, and price plus metadata 15.5021 bp. These are selection-biased development results; they do not establish that increasing regularization indefinitely would help. Representation changes alter segmentation as well as semantic coverage and cannot isolate capacity alone. Table values are plotted at their archived precision.',
 'All four Ridge arms improve with the tested stronger penalty, but all text arms remain above the price-and-metadata reference.',
 ['results/fed-qwen-paragraph-comparison-v1/summary.md'])

fields=['figure','series','x','value','ci_low','ci_high','source']
with (OUT/'figure-data.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(records)
(OUT/'figure-catalog.json').write_text(json.dumps(figs,indent=2)+'\n')
from PIL import Image,ImageOps,ImageDraw
thumbs=[]
for f in figs:
 im=Image.open(F/(f['id']+'.png')).convert('RGB');im.thumbnail((760,420))
 canvas=Image.new('RGB',(800,460),'white');canvas.paste(im,((800-im.width)//2,20));ImageDraw.Draw(canvas).text((15,435),f['id'],fill=INK);thumbs.append(canvas)
sheet=Image.new('RGB',(1600,1380),'#E6EBF0')
for i,im in enumerate(thumbs):sheet.paste(im,((i%2)*800,(i//2)*460))
sheet.save(OUT/'figure-contact-sheet.png')
print(json.dumps({'figures':len(figs),'numeric_rows':len(records),'out':str(OUT)}))
