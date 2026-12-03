"""Slide-ready figures from committed aggregates; never interpolates missing measurements."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

HERE=Path(__file__).parent
OUT=HERE/'assets'
D=json.loads((HERE/'figure-data.json').read_text())
INK='#17364D';TEAL='#087F8C';AMBER='#BD7B28';SLATE='#66758B';GRID='#E0E6EC';PALE='#F1F5F8'
plt.rcParams.update({'font.family':'Arial','font.size':14,'text.color':INK,'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':INK,'axes.edgecolor':GRID,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
def base(k,title,subtitle):
 f=plt.figure(figsize=(13.333,7.5),facecolor='white')
 f.text(.055,.94,k,fontsize=12,weight='bold',color=TEAL)
 f.text(.055,.87,title,fontsize=26,weight='bold')
 f.text(.055,.815,subtitle,fontsize=13,color=SLATE)
 return f
def save(f,name):
 for ext in ('png','svg','pdf'):f.savefig(OUT/(name+'.'+ext),dpi=220)
 p=OUT/(name+'.svg');p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')
 plt.close(f)
def box(ax,x,y,w,h,title,body,color=INK):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.015',fc=PALE,ec=GRID,lw=1))
 ax.text(x+.02,y+h-.06,title,fontsize=16,color=color,weight='bold',va='top')
 ax.text(x+.02,y+h-.15,body,fontsize=13,va='top',linespacing=1.5)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=17,lw=1.6,color=SLATE))

f=base('METHOD','Read prices first. Test whether words improve the answer.','The six future spaces contain no future prices.')
a=f.add_axes([.055,.17,.89,.58]);a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
box(a,.015,.60,.24,.31,'RECENT PRICES','35 completed\nfive-minute summaries')
box(a,.36,.60,.27,.31,'PRICE NETWORK','One shared starting space,\ncopied to six future times')
box(a,.015,.10,.24,.31,'RELEASE TEXT','Current paragraphs\nEarlier release, if available',TEAL)
box(a,.36,.10,.27,.31,'TEXT READER','Read the paragraphs\nSuggest an adjustment',TEAL)
arrow(a,(.265,.755),(.35,.755));arrow(a,(.265,.255),(.35,.255));arrow(a,(.495,.585),(.495,.425))
box(a,.755,.32,.23,.36,'SIX ANSWERS','5, 10, 15, 20, 25, 30\nminutes after the decision')
arrow(a,(.64,.755),(.745,.60));arrow(a,(.64,.255),(.745,.40))
f.text(.055,.115,'Compare against: prices alone, known event information, and no price change.',fontsize=14,weight='bold')
f.text(.055,.045,'Simplified diagram of the Fed forecasting design. Main score: average absolute error at +20 and +30 minutes.\nDecision = release +5 minutes; completed-price availability is assumed.',fontsize=10.5,color=SLATE,linespacing=1.5)
save(f,'01-price-and-text-method')

f=base('FED TRAINING CHECK','Training errors fell. Later-example errors did not.','Latest restored-text run: the rule chose the starting forecast without a learned text adjustment.')
a=f.add_axes([.085,.23,.66,.50]);a.set(xlim=(-5,205),ylim=(0,30),xlabel='Passes through the training examples',ylabel='Average absolute error (basis points)')
a.spines[['top','right','left']].set_visible(False);a.grid(axis='y',color=GRID,lw=.8);a.set_axisbelow(True)
xs=[r['epoch'] for r in D['fit_curve']]
for key,c,label in [('training_mae',TEAL,'Training examples'),('selection_mae',AMBER,'Later selection examples')]:
 ys=[r[key] for r in D['fit_curve']];a.plot(xs,ys,c=c,lw=2.8,label=label)
 for idx in (0,-1):a.plot(xs[idx],ys[idx],'o',c=c,ms=6)
 a.annotate(f'{ys[-1]:.2f}',(xs[-1],ys[-1]),xytext=(10,0),textcoords='offset points',color=c,weight='bold',va='center')
a.legend(loc='upper right',frameon=False,fontsize=12)
f.text(.80,.59,'114',fontsize=29,weight='bold',color=TEAL);f.text(.80,.54,'training documents',fontsize=12,color=SLATE)
f.text(.80,.40,'56',fontsize=29,weight='bold',color=AMBER);f.text(.80,.35,'later documents\nfor choosing settings',fontsize=12,color=SLATE,linespacing=1.4)
f.text(.055,.11,'This checks training behavior; it is not a fresh independent test.',fontsize=14,weight='bold')
f.text(.055,.035,'Source: fed-sep-text-restoration-v1/metrics.json, mae_20_30_bp. Measured points every 10 passes, joined by straight segments.\nBoth curves average +20/+30-minute errors. One basis point = 0.01 percentage point. Previously reused selection; no causal explanation established.',fontsize=9.8,color=SLATE,linespacing=1.4)
save(f,'02-fed-training-and-later-errors')

f=base('SEPARATE DAILY STUDY','A promising gain after hiding dates and numbers','Next-session prediction: four standardized market measures, 810 reused validation sessions.')
a=f.add_axes([.34,.31,.58,.39]);a.axvline(0,c=SLATE,lw=1.3);a.set(xlim=(-.55,3.8),ylim=(-.6,1.6));a.spines[['top','right','left']].set_visible(False);a.grid(axis='x',color=GRID,lw=.8);a.set_axisbelow(True)
for y,row,c in zip([1,0],D['daily_rows'],[TEAL,SLATE]):
 g=row['gain_percent'];lo,hi=row['scaled_interval_percent'];a.errorbar(g,y,xerr=[[g-lo],[hi-g]],fmt='o',color=c,ms=10,lw=3,capsize=5)
 a.text(g,y+.25,f'+{g:.2f}%',ha='center',color=c,fontsize=20,weight='bold')
 a.text(-.7,y,row['label'].replace('Dates and numbers hidden','Real pairings\nDates and numbers hidden').replace('Scrambled training pairings','Scrambled training\npairings'),ha='right',va='center',fontsize=13,weight='bold')
a.set_yticks([]);a.set_xlabel('Squared-error reduction vs no-text forecast (%)',labelpad=16)
f.text(.055,.18,'Promising within this test. Independent confirmation is still needed.',fontsize=16,weight='bold')
f.text(.055,.12,'AI-written summaries; availability at the time is unverified. This is a different task from the minute-level Fed study.',fontsize=12,color=SLATE)
f.text(.055,.035,'Source: Joye/Zhaohan, camef-direction-ft-confirm-v1 at f6760f6. Ensemble results; real uses training-period selection, scrambled control a fixed step.\nWhiskers: reported 97.5% absolute-gain intervals divided by observed baseline MSE. Reused validation; intervals do not address all selection/source risks.',fontsize=9.7,color=SLATE,linespacing=1.4)
save(f,'03-daily-text-masked-result')
print('Built three figures in PNG, SVG and PDF')
