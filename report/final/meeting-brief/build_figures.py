"""Build the three presentation figures from committed aggregate evidence."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent/'figures'
INK='#172B4D';TEAL='#087F8C';BLUE='#3567A0';AMBER='#C77D2B';SLATE='#66758C';GRID='#DFE5ED';PALE='#F1F5F9';RED='#BE5B51'
plt.rcParams.update({'font.family':'Arial','font.size':13,'text.color':INK,'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':INK,'axes.edgecolor':GRID,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
def read(name,file='metrics.json'):return json.loads((ROOT/'results'/name/file).read_text())
def canvas(k,title,sub):
 f=plt.figure(figsize=(13.333,7.5),facecolor='white');f.text(.055,.941,k.upper(),fontsize=11,color=TEAL,weight='bold');f.text(.055,.881,title,fontsize=25,weight='bold');f.text(.055,.83,sub,fontsize=13,color=SLATE);return f
def save(f,name):
 OUT.mkdir(exist_ok=True)
 for ext in ('png','svg','pdf'):f.savefig(OUT/(name+'.'+ext),dpi=220,bbox_inches=None)
 v=OUT/(name+'.svg');v.write_text('\n'.join(line.rstrip() for line in v.read_text().splitlines())+'\n')
 plt.close(f)
def foot(f,t):f.text(.055,.035,t,fontsize=9.5,color=SLATE,va='bottom')
def card(ax,x,y,w,h,title,body,color=BLUE):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.015',facecolor=PALE,edgecolor=GRID,lw=1));ax.text(x+.018,y+h-.055,title,fontsize=15,color=color,weight='bold');ax.text(x+.018,y+h-.105,body,fontsize=11,color=INK,va='top',linespacing=1.6)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=16,lw=1.4,color=SLATE,connectionstyle='arc3,rad=0'))
# 1. Architecture: comparisons remain explicit, with a modest technical footer.
f=canvas('01  Research design','Do announcement words improve the forecast?','Compare matched forecasts with and without text. Exact historical availability remains an assumption.')
a=f.add_axes([.055,.19,.89,.59]);a.set_xlim(-.015,1.015);a.set_ylim(0,1);a.axis('off')
card(a,.01,.56,.26,.36,'OBSERVED PRICES','35 completed five-minute bars\nAll allowed price windows for training\n128d Transformer, 4 blocks')
card(a,.01,.05,.26,.36,'ANNOUNCEMENT TEXT','Current and earlier same-kind release\nPinned paragraph embedding model\nParagraph order and age retained',TEAL)
card(a,.36,.56,.28,.36,'PRICE REFERENCE','One shared learned forecast token\nReplicated six times + time positions\nLinear readout for each horizon')
card(a,.36,.05,.28,.36,'MATCHED TEXT ADDITION','Price-conditioned paragraph queries\nCurrent / prior / change features\nLearn only a residual correction',TEAL)
arrow(a,(.28,.74),(.345,.74));arrow(a,(.28,.23),(.345,.23));arrow(a,(.50,.55),(.50,.425))
card(a,.74,.30,.25,.42,'SAME FORECAST TASK','Six horizons: decision +5 to +30 min\nDecision: release +5 minutes\nPrimary score: mean MAE\nat decision +20 and +30 minutes')
arrow(a,(.65,.74),(.73,.60));arrow(a,(.65,.23),(.73,.42))
f.text(.055,.125,'Essential controls',fontsize=12,weight='bold');f.text(.20,.125,'Persistence     Event metadata     Text removed     Earlier text substituted',fontsize=12,color=SLATE)
foot(f,'Source: volatility-semantic-innovation-v1 architecture and frozen protocol. Schematic of the latest design, distinct from the original GS-Fuse reproduction.')
save(f,'01-research-design')
# 2. Training endpoints. Do not imply that endpoint lines show a complete curve.
n=read('volatility-semantic-innovation-v1','native-aggregate.json')['event']['text']
f=canvas('02  Training diagnosis','Fitting improves; later-period selection does not','Same text recipe, 114 fit documents and 56 later selection documents. Endpoints shown, not the full learning curve.')
a=f.add_axes([.075,.19,.53,.56]);a.set_xlim(-.12,1.18);a.set_ylim(0,32);a.set_xticks([0,1],['Before updates','After 200 passes']);a.set_ylabel('Mean six-horizon MAE (bp)');a.spines[['top','right','left']].set_visible(False);a.grid(axis='y',color=GRID,lw=.7);a.set_axisbelow(True)
for vals,color,label in [([n['fit_at_zero_bp'],n['fit_at_200_bp']],TEAL,'Fit'),([n['selected_dev_mae_bp'],n['dev_at_200_bp']],AMBER,'Later selection')]:
 a.plot([0,1],vals,color=color,lw=3,marker='o',ms=8)
 for x,y in enumerate(vals):a.annotate(f'{y:.2f}',(x,y),xytext=(0,12 if label=='Fit' else -22),textcoords='offset points',ha='center',fontsize=13,color=color,weight='bold')
 a.text(1.04,vals[-1],label,fontsize=12,color=color,va='center')
f.text(.69,.66,'800',fontsize=38,color=INK,weight='bold');f.text(.69,.61,'optimizer updates',fontsize=13,color=SLATE)
f.text(.69,.49,'0',fontsize=38,color=AMBER,weight='bold');f.text(.69,.44,'selected corrective passes',fontsize=13,color=SLATE)
f.text(.69,.29,'Observed: fit / transfer gap\nNot established: a unique cause\nNo general verdict on text value',fontsize=12,color=SLATE,linespacing=1.6)
foot(f,'Source: volatility-semantic-innovation-v1/native-aggregate.json. Selection chose the unchanged reference.\nThe line segments connect two measured endpoints; they do not represent intermediate training behavior.')
save(f,'02-fit-and-transfer')
# 3. Cohorts are deliberately separated; do not compare their absolute error levels.
v=read('volatility-semantic-innovation-v1');q=read('fed-spx-conditional-forward-2026-v1')
f=canvas('03  Frozen evaluation','The positive price point estimate did not recur','Paired MAE gain = reference error minus candidate error. Positive values favor the candidate.')
a=f.add_axes([.34,.30,.56,.43]);a.axvline(0,color=SLATE,lw=1.1);a.set_xlim(-.75,1.65);a.set_ylim(-.65,2.7);a.grid(axis='x',color=GRID,lw=.7);a.set_axisbelow(True);a.spines[['top','right','left']].set_visible(False)
rows=[(2,v['paired_gain']['LocalPrice_vs_Persistence']['5'],TEAL),(1,q['paired_gain']['LocalPrice_vs_Persistence'],RED),(0,q['paired_gain']['TextOnly_vs_NoPriceMetadata'],BLUE)]
for y,d,c in rows:
 g=d['gain_bp'];lo,hi=d['ci95_bp'];a.errorbar(g,y,xerr=[[g-lo],[hi-g]],fmt='o',ms=8,lw=2.5,capsize=5,color=c);a.text(g,y+.21,f'{g:+.3f} bp',color=c,ha='center',fontsize=14,weight='bold')
a.set_yticks([]);a.set_xlabel('Paired gain in basis points',labelpad=14)
for y,title,sub in [(2,'Reused development','Local price vs persistence\n142 documents / 119 dates'),(1,'New 2026 period','Local price vs persistence\n8 documents / 8 dates'),(0,'Secondary text check','No-price text + metadata vs metadata\nSame 8 new dates')]:
 a.text(-.81,y+.05,title,transform=a.transData,ha='right',va='center',fontsize=13,weight='bold');a.text(-.81,y-.18,sub,transform=a.transData,ha='right',va='center',fontsize=10.5,color=SLATE)
f.text(.055,.168,'Every interval crosses zero.',fontsize=16,weight='bold');f.text(.055,.119,'The text point estimate is exploratory. Selected fusion text = metadata = local price; the blue row is a separate reference.',fontsize=12,color=SLATE)
foot(f,'Sources: volatility-semantic-innovation-v1; fed-spx-conditional-forward-2026-v1. 95% exploratory 5-date intervals: 2,000 percentile draws (old), 5,000 BASIC draws (new).\nNo significance test of change between periods. New source/timing assumptions remain; N=8 cannot support the declared ten-date confirmation block.')
save(f,'03-frozen-evidence')
print('Built three figures as PNG, SVG and PDF')
