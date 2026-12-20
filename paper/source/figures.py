"""Rebuild the paper's display figures from its archived measurements.
Run with Python 3, NumPy and Matplotlib. Leave Figure 1 untouched.
"""
import csv, math, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Arc, Circle, FancyArrowPatch
from matplotlib.ticker import NullLocator
paper=Path(__file__).resolve().parents[1]
root=paper.parent
def read(name):
    with (root / 'csv' / (name+'.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))
N='#192D49'; B='#28497F'; R='#B53C34'; T='#087469'; S='#647993'; G='#A5B6CA'
F='#EFF3F8'; L='#D9E1EB'; P='#FAEDEA'; W='white'; K='#41556D'
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.labelsize':8.6,
    'axes.linewidth':.67,'axes.edgecolor':S,'text.color':N,'axes.labelcolor':N,
    'xtick.color':K,'ytick.color':K,'xtick.major.width':.57,'ytick.major.width':.57,
    'xtick.major.size':3,'ytick.major.size':3,'xtick.major.pad':3,'ytick.major.pad':3,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'legend.handlelength':1.35,'legend.handletextpad':.5,'legend.columnspacing':1.55,
    'legend.fontsize':8,'legend.borderpad':0,'lines.linewidth':1,'lines.markersize':4.5,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stixsans',
    'savefig.facecolor':W,'axes.unicode_minus':True,'svg.hashsalt':'InvRNA','path.simplify':False})
green='#17897C'; coral='#C4453C'; pale='#CCE5E2'; ice='#C9D2DD'
width=468
def start(h):
    global fig,hgt,pad
    hgt=h
    fig=plt.figure(figsize=(width/72,h/72),dpi=144)
    pad=fig.add_axes([0,0,1,1],zorder=8)
    pad.set_xlim(0,width);pad.set_ylim(h,0);pad.axis('off')
def label(x,y,t,size=8,c=N,b=False,ha='left',**opts):
    return pad.text(x,y,t,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal',**opts)
def line(x,y,u,v,c=L,lw=.6,ls='-'):
    pad.plot([x,u],[y,v],lw=lw,color=c,ls=ls,solid_capstyle='butt')
def panel(x,y,letter,title):
    label(x,y-.5,letter,12,N,True)
    label(x+16,y,title,10.1,N,True)
def key(x,y,t,c,m='o',open=False,sz=7.9):
    pad.plot(x,y,marker=m,ms=5,ls='none',mec=c,mew=1.1 if open else .55,mfc=W if open else c)
    label(x+7,y,t,sz)
def axes(x,y,w,h,grid='x',cat=False):
    a=fig.add_axes([x/width,1-(y+h)/hgt,w/width,h/hgt]);a.set_axisbelow(True)
    if grid:a.grid(axis=grid,color=L,lw=.48)
    if cat:
        a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0,pad=6,labelsize=7.9)
    return a
def save(name):
    fig.canvas.draw()
    for art in fig.findobj(mpl.text.Text):
        if not art.get_visible() or not art.get_text():continue
        t=art.get_window_extent(fig.canvas.get_renderer())
        if t.width and t.height and min(t.x0,t.y0,width*2-t.x1,hgt*2-t.y1)<2: print('Check margin:',name,art.get_text(),t.bounds)
    for folder,ext in [('figures','pdf'),('figures','svg'),('figures','png')]:
        (root/folder).mkdir(exist_ok=True)
        fig.savefig(root/folder/(name+'.'+ext),dpi=400)
    plt.close(fig)
def short(s):
    kind,n,*k=s.split('_')
    if kind=='taneda':return 'Taneda '+n
    if kind=='hairpin':return 'Hairpin '+n[1:]
    return ('Junction ' if kind=='junction' else 'Chain ')+n[1:]+':'+k[0][1:]
def side(a,i,t,off=1.03,c=N,sz=8,weight='bold',ha='left'):
    a.text(off,i,t,ha=ha,va='center',transform=a.get_yaxis_transform(),color=c,fontsize=sz,weight=weight,clip_on=False)
def rows(a,labs):
    a.set_ylim(len(labs)-.5,-.5)
    a.set_yticks(range(len(labs)),labs)
# Figure 2
survey=sorted(read('hitrate'),key=lambda v:(float(v['best_baseline']),int(v['target'].split('_')[-1]) if v['target'].startswith('taneda') else 0))
start(452)
panel(5,12,'a','Hit rate across 25 targets')
key(268,12,'Uniform',S);key(348,12,'Boltzmann',T,'D')
a=axes(47,31,411,177,None)
a.set_xlim(-.63,24.63);a.set_ylim(-2.93,2.32)
a.axhspan(0,2.32,color=F,lw=0);a.axhspan(-2.93,0,color=P,lw=0)
for k in [-2,-1,1,2]:a.axhline(k,lw=.48,color='#CFD8E3')
a.axhline(0,c=R,lw=.85,ls=(0,(4,2.5)))
a.text(24.20,-.32,'< 1 per 100 draws',ha='right',va='center',fontsize=8.1,color=R,weight='bold')
a.set_yticks([-2.63,-2,-1,0,1,2],['0','0.01','0.1','1','10','100'])
a.set_ylabel('Hit rate (%)',labelpad=6)
for i,v in enumerate(survey):
    vs=[float(v[k])*100 for k in ['uniform_hit','boltzmann_hit']]
    for j,(value,colour,m) in enumerate(zip(vs,[S,T],['o','D'])):
        x=i+(-.222 if j==0 else .222)
        a.plot(x,math.log10(value) if value else -2.63,ls='none',marker=m,ms=4.45 if j else 4.6,
               mec=W if value else colour,mew=.55 if value else .98,mfc=colour if value else W,zorder=4)
a.set_xticks(range(25),[short(v['target']) for v in survey],rotation=57,ha='right',rotation_mode='anchor',fontsize=7.6)
for tick,v in zip(a.get_xticklabels(),survey):
    if v['target'].startswith('taneda'):tick.set_weight('bold');tick.set_color(N)
a.tick_params(axis='x',pad=4)
panel(5,278,'b','Search space and verified designs')
walk={v['target']:int(v['n_distinct']) for v in read('designability')}
q=[v for v in survey if v['target'] in walk]
def magnitude(r):
    p=int(r['pairs']);return math.log10(6)*p+math.log10(4)*(int(r['length'])-2*p)
q=sorted(q,key=magnitude,reverse=True)
key(267,278,'Compatible',ice,'s');key(352,278,'Verified',green,'s')
a=axes(72,299,386,114,None,True)
rows(a,[short(v['target']) for v in q])
a.set_xlim(0,55)
a.set_xticks(range(0,51,10),['1']+['$10^{%d}$'%i for i in range(10,51,10)])
a.set_xlabel('Sequences (log scale)',labelpad=4)
for i,v in enumerate(q):
    m=magnitude(v); count=walk[v['target']]
    a.barh(i,m,color=ice,height=.56)
    a.barh(i,math.log10(count),color=green,height=.56)
    a.annotate(r'$10^{%d}$'%round(m),(m,i),xytext=(5,0),textcoords='offset points',
               ha='left',va='center',color=K,fontsize=8.75,bbox=dict(fc=W,ec='none',pad=.8))
    a.annotate('·',(m,i),xytext=(24,0),textcoords='offset points',va='center',
               ha='center',color=N,weight='bold',fontsize=11)
    a.annotate(f'{count:,}',(m,i),xytext=(29,0),textcoords='offset points',
               ha='left',va='center',color=T,weight='bold',fontsize=8.15,bbox=dict(fc=W,ec='none',pad=.8))
save('fig1_problem')
# Figure 3
start(469)
panel(5,13,'a','Designs found over time on Taneda 28')
a=axes(44,33,286,204,'y')
a.set(xlim=(0,600),ylim=(-13,700),xticks=range(0,601,100),yticks=range(0,701,100),xlabel='Elapsed time (s)',ylabel='Distinct designs')
curves=defaultdict(list)
# Use the archived 600-second run directly. No extra data files are needed.
with (root / 'results' / 'budget_taneda_28.json').open(encoding='utf8') as stream:
    budget_run=json.load(stream)
if budget_run['target']!='taneda_28' or budget_run['seconds']!=600:
    raise ValueError('Figure 3a requires the 600-second Taneda 28 record.')
for entry in budget_run['results']:
    curves[entry['method']]=[(float(t),int(n)) for t,n in entry['timeline'] if float(t)<=600]
def trace(prefix,text,colour,style,offset):
    v=next(q for k,q in curves.items() if k.startswith(prefix))
    end=v[-1][1]
    x,y=zip(*(v+[(600,end)]))
    a.step(x,y,where='post',c=colour,ls=style,lw=1.28)
    y0=33+204*(700-end)/713
    line(330,y0,342,y0+offset,colour,.8);line(342,y0+offset,347,y0+offset,colour,.8)
    label(351,y0+offset,text,8.05,colour,True)
    label(460,y0+offset,str(end),8.25,colour,True,'right')
trace('GFlowNet (inference','Inference only',B,'-',0)
trace('GFlowNet (training','Training included','#477AB1',(0,(4,2)),0)
trace('adaptive','Adaptive walk',R,'-',0)
trace('Boltzmann','Boltzmann',T,'-',-12)
trace('uniform','Uniform',S,(0,(2,2)),1)
panel(5,292,'b','Inference yield relative to baseline')
panel(286,292,'c','Break-even count')
budget=defaultdict(list)
for r in read('budget'):
    budget[(r['target'],int(float(r['budget_seconds'])))].append(r)
def gain(run):
    counts=[int(s['distinct_solutions']) for s in run]
    return counts[-1]/max(counts[:4])
records=sorted(budget.items(),key=lambda v:-gain(v[1]))
a=axes(91,316,151,98,'x',True);b=axes(304,316,122,98,'x',True)
rows(a,[short(n)+'   '+str(t)+' s' for (n,t),run in records]);rows(b,['']*5)
a.set_xscale('log')
a.set_xlim(1,17);a.set_xticks([1,2,5,10,15],['1×','2×','5×','10×','15×'])
a.xaxis.set_minor_locator(NullLocator())
a.set_xlabel('Gain over best classical method')
b.set(xlim=(0,900),xticks=[0,300,600,900],xlabel='Distinct designs')
for i,(_,run) in enumerate(records):
    ratio=gain(run)
    be=round(float(run[0]['break_even_solutions']))
    a.add_patch(FancyArrowPatch((1,i),(ratio,i),shrinkA=0,shrinkB=0,arrowstyle='-|>',
                                mutation_scale=9.4,lw=1.65,color=green,clip_on=False))
    a.plot(1,i,'o',ms=5.4,mfc=coral,mec='white',mew=.7,zorder=5,clip_on=False)
    a.annotate(f'{ratio:.1f}×',(ratio,i),xytext=(6,0),textcoords='offset points',
               va='center',ha='left',color=N,fontsize=8.3,weight='bold',bbox=dict(fc=W,ec='none',pad=.8))
    b.plot([0,be],[i,i],c=G,lw=2.5,solid_capstyle='butt')
    b.plot(be,i,'o',ms=6,mfc=B,mec=W,mew=.65)
    side(b,i,str(be),1.24,B,8.4,'bold','right')
key(93,455,'Best classical',coral)
pad.add_patch(FancyArrowPatch((166,455),(181,455),lw=1.45,color=green,arrowstyle='-|>',mutation_scale=8.5))
label(185,455,'GFlowNet inference',7.9)
save('fig2_budget')

# Figure 4
start(549)
panel(5,11,'a','Model and baseline hit rates')
panel(241,11,'b','Sequence diversity')
fits=defaultdict(lambda:defaultdict(list))
for r in read('sweep'):
    fits[r['target']][r['policy']].append(r)
def mean(t,p='full-history',col='gflownet_hit'):
    return np.mean([float(row[col]) for row in fits[t][p]])
def length(t):
    return int(fits[t]['full-history'][0]['length'])
order=sorted(fits,key=lambda t:mean(t,col='best_baseline'))
a=axes(42,29,166,151,None)
a.set(xlim=(-4,104),ylim=(-4,104),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100],xlabel='Best baseline hit rate (%)',ylabel='GFlowNet hit rate (%)')
a.fill_between([-4,104],[-4,104],104,color=F,lw=0)
a.fill_between([-4,104],-4,[-4,104],color=P,lw=0)
a.plot([-4,104],[-4,104],lw=.77,color=S,ls=(0,(4,3)))
a.text(4,92,'GFlowNet higher',fontsize=8.1,color=B,weight='bold',va='center')
a.text(98,8,'Baseline higher',fontsize=8.1,color=R,weight='bold',ha='right',va='center')
for t in order:
    x=100*mean(t,col='best_baseline');y=100*mean(t)
    c=B if y>x else R
    a.plot(x,y,ls='none',marker='o' if c==B else 's',ms=4.85 if x else 4.55,mfc=c if x else W,mec=W if x else c,mew=.68 if x else 1.25,zorder=4)
a.plot([2.4,11.5,18],[.99,4.6,4.6],lw=.7,c=B)
a.text(20,4.6,'Taneda 28',color=B,fontsize=8.2,weight='bold',va='center')
a=axes(304,29,121,151,'x',True)
q=sorted(fits,key=length)
rows(a,[short(t) for t in q])
a.set(xlim=(0,80),xticks=[0,20,40,60,80],xlabel='Positions that differ (%)')
for i,t in enumerate(q):
    x=100*mean(t,col='mean_hamming')/length(t)
    a.plot([0,x],[i,i],c=G,lw=2.4,solid_capstyle='butt')
    a.plot(x,i,marker='o',ms=5.6,mfc=B,mec=W,mew=.5)
    side(a,i,f'{x:.0f}%',1.289,B,8,'bold','right')
panel(5,232,'c','Transfer across targets')
key(303,232,'Training',green,'s');key(381,232,'Held out',coral,'s')
b=axes(66,248,352,159,'x',True)
def ratio(v):return float(v['amortized_hit'])/float(v['best_baseline'])
q=sorted(read('amortized'),key=lambda v:(v['split']=='holdout',-ratio(v)))
b.set_xscale('log');b.set_xlim(.21,165);b.set_xticks([.25,.5,1,2,5,10,25,50,100],['0.25','0.5','1','2','5','10','25','50','100'])
b.xaxis.set_minor_locator(NullLocator());b.set_xlabel('Hit rate relative to baseline (×)')
ys=[i+(i>=10)*.85 for i in range(14)]
b.set_yticks(ys,[short(r['target']) for r in q],fontsize=7.95)
b.set_ylim(14.45,-.65)
b.axvline(1,color=N,lw=.76);b.axhline(9.92,lw=.6,color=G,ls=(0,(3,2)))
for y,v in zip(ys,q):
    c=coral if v['split']=='holdout' else green
    x=ratio(v)
    b.barh(y,x-1,left=1,color=c,height=.56,zorder=3)
    if abs(x-1)<.02:b.plot([x,x],[y-.28,y+.28],c=c,lw=1.3,zorder=4,solid_capstyle='butt')
    side(b,y,f'{x:.2f}×',1.115,R if c==coral else T,7.95,'bold','right')
panel(5,458,'d','Eterna100 by length')
key(168,458,'Solved',green);key(220,458,'Unsolved',pale);key(281,458,'Control',ice,'o',True);key(337,458,'Solved control',coral,'o',True)
data=read('eterna')
for i,(lo,hi) in enumerate([(1,50),(51,100),(101,200),(201,400)]):
    y=480+i*17.5
    q=sorted([r for r in data if lo<=int(r['length'])<=hi],key=lambda r:int(r['puzzle']))
    known=[v for v in q if v['known_solvable_umfe']=='True']
    solved=sum(v['solved_here']=='True' for v in known)
    label(65,y,f'{lo}–{hi} nt',8,K,False,'right')
    for j,r in enumerate(q):
        hit=r['solved_here']=='True';control=r['known_solvable_umfe']!='True'
        c=(coral if hit else ice) if control else (green if hit else pale)
        pad.plot(82+11.1*j,y,marker='o',ms=5.55,mec=c,mew=(1.55 if hit else 1.05) if control else .5,mfc=W if control else c)
    label(461,y,f'{solved}/{len(known)}',8.2,N,True,'right')
save('fig3_advantage')
# Figure 5. Preserve the original 18-site worked example.
start(151)
# Colours sampled from the rendered Figure 1, including the darker rim.
paired='#27406E'; single='#9D2B2B'
panel(5,11,'a','Decision order')
key(269,11,'Base pair',paired);key(353,11,'Unpaired site',single)
steps=[1,2,3,7,4,5,6,8,9,10,11,6,5,4,12,3,2,1]
symbols='(((.(((....))).)))'
xp=np.linspace(66,449,len(steps))
for k in range(1,7):
    i,j=[n for n,s in enumerate(steps) if s==k]
    pad.add_patch(Arc(((xp[i]+xp[j])*.5,72),xp[j]-xp[i],2*(50-(k-1)*7.8),
                      theta1=180,theta2=360,color=paired,lw=.92))
label(8,82,'Target',8.3,K,True)
label(8,102,'Step',8.3,K,True)
for x,s,t in zip(xp,steps,symbols):
    c=paired if s<=6 else single
    label(x,81.3,t if t!='.' else '·',11.6,c,True,'center',family='DejaVu Sans Mono')
    # The same shadow, rim, face and highlight as the original Fig. 1 bead.
    r=8.55; y=102
    base=c
    edge=np.array(mpl.colors.to_rgb(base))*.86
    for dx,dy,scale,col,alpha in [(.05,.09,1,'#0B1220',.18),(0,0,1,edge,1),
                                    (0,0,.9,base,1),(-.30,-.30,.4,W,.30)]:
        pad.add_patch(Circle((x+dx*r,y+dy*r),r*scale,fc=col,alpha=alpha,ec='none'))
    label(x,102+.01*r,str(s),8.55,W,True,'center')
panel(5,139,'b','Training loop')
fig.savefig(paper/'source'/'decision-order.pdf')
plt.close(fig)

# Typeset panel b with pdfLaTeX and the same Latin Modern fonts as the paper.
import subprocess, tempfile
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(['pdflatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error',
                    '-jobname=fig4_method','-output-directory='+tmp,'source/method.tex'],
                   cwd=paper,check=True)
    pdf=root/'figures/fig4_method.pdf'
    pdf.write_bytes((Path(tmp)/'fig4_method.pdf').read_bytes())
    subprocess.run(['pdftocairo','-svg',str(pdf),str(root/'figures/fig4_method.svg')],check=True)
    subprocess.run(['pdftocairo','-png','-r','400','-singlefile',str(pdf),str(root/'figures/fig4_method')],check=True)
