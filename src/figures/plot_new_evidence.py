from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2]
D_CTRL=ROOT/'data/controls'
D_BAND=ROOT/'data/bands'
O=ROOT/'figures'
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.direction':'out','ytick.direction':'out','pdf.fonttype':42,'savefig.facecolor':'white'})
green='#246647';purple='#77539A';gray='#777777';blue='#395F8A'
def label(ax,s): ax.text(-.18,1.16,s,transform=ax.transAxes,weight='bold',va='top',ha='left',fontsize=9)
a=pd.read_csv(D_CTRL/'complete_control_records.csv')
fig,ax=plt.subplots(1,3,figsize=(6.69,2.28),gridspec_kw={'width_ratios':[1,1,1.06]})
for k,(g,title) in enumerate([('low','L'),('hi','H')]):
 p=a.query('group==@g and scale==8 and step==100').pivot(index='name',columns='branch',values='X')
 for arms,c,ln,mar,t in [(('SCR','FRZ'),purple,'--','s','Initial directions'),(('initial_norm_evolved_direction','NL'),green,'-','o','Evolved directions')]:
  v=p[list(arms)].to_numpy()
  for y in v:ax[k].plot([0,1],y,ls=ln,color=c,lw=.45,alpha=.30)
  ax[k].plot([0,1],v.mean(0),ls=ln,color=c,marker=mar,ms=4.4,lw=1.65,label=t)
 ax[k].set_xticks([0,1],['Initial','Evolved']);ax[k].set_xlabel('Modal norms');ax[k].set_xlim(-.12,1.12);ax[k].set_ylim(-.16,1.01);ax[k].set_yticks([0,.5,1]);ax[k].set_title(title,fontsize=9)
 ax[k].axhline(0,color='.8',lw=.5);label(ax[k],f'({chr(97+k)})')
ax[0].set_ylabel(r'Net-to-gross ratio $X$')
ax[1].set_yticklabels([])
ax[0].legend(frameon=False,fontsize=6.5,loc='center left',handlelength=1.8)
for g,m,ls in [('low','o','-'),('hi','s','--')]:
 p=a.query('group==@g and step==100').pivot(index=['name','scale'],columns='branch',values=['X','J'])
 for metric,col in [('X',blue),('J',gray)]:
  ss=(p[metric].NAT_frozen/p[metric].NAT).groupby('scale').mean().reindex([32,16,8,4])
  ax[2].plot(np.arange(4),ss,color=col,ls='-' if metric=='X' else ':',marker=m,ms=4,lw=1.3,mfc='white' if g=='hi' else col)
ax[2].set_xticks(range(4),['1/32','1/16','1/8','1/4']);ax[2].set_xlabel(r'$\ell/L_b$');ax[2].set_ylim(.60,1.03);ax[2].set_yticks([.6,.8,1]);ax[2].set_ylabel('Frozen NAT / NAT')
ax[2].axhline(1,color='.65',ls=':',lw=.7)
ax[2].legend(handles=[Line2D([],[],color=blue,label='$X$'),Line2D([],[],color=gray,ls=':',label='$J_\\ell$'),Line2D([],[],color='black',marker='o',ls='None',label='L'),Line2D([],[],color='black',ls='None',marker='s',mfc='white',label='H')],frameon=False,fontsize=6.4,loc='lower right',ncol=2,columnspacing=.7,handlelength=1.4)
label(ax[2],'(c)')
fig.subplots_adjust(left=.09,right=.985,bottom=.22,top=.85,wspace=.40);fig.savefig(O/'NewControl.pdf');fig.savefig(O/'NewControl.png',dpi=180);plt.close(fig)
# New band display only 64^3 L and L+; the H records cover t<=1.
old=[]
for p in (D_BAND/'band_histories').glob('band_low*.csv'):old.append(pd.read_csv(p))
extra=[]
for p in (D_BAND/'band_histories').glob('hold_low*.csv'):extra.append(pd.read_csv(p))
b=pd.concat(old+extra)
e=pd.concat([pd.read_csv(p) for p in (D_BAND/'extended_bands').glob('*.csv')])
z=pd.concat([b[b.step<100],e]);z['group']=np.where(z.i<5,'L','L+')
fig,ax=plt.subplots(1,3,figsize=(6.69,2.4),gridspec_kw={'width_ratios':[1,1,1.02]})
cols={233:'#6488B3',122:'#C8A24B',112:'#38556F'};marks={233:'o',122:'^',112:'s'}
for k,g in enumerate(['L','L+']):
 s=z.query('group==@g and scale==8')
 for tr in [233,122,112]:
  p=s[s.trip==tr].pivot(index='step',columns='i',values='gap')*1e3
  for c in p.columns:ax[k].plot(p.index/100,p[c],color=cols[tr],lw=.4,alpha=.23)
  ax[k].plot(p.index/100,p.mean(1),color=cols[tr],marker=marks[tr],markevery=25,lw=1.6,ms=3,label=str(tr))
 ax[k].set_title(g,fontsize=9);ax[k].set_xlabel('$t$');ax[k].set_xlim(0,2.03);ax[k].set_ylim(-2,20);ax[k].set_yticks([0,5,10,15,20]);ax[k].axvline(1,color='.6',ls=':',lw=.65);label(ax[k],f'({chr(97+k)})')
ax[0].set_ylabel(r'$10^3\Delta J_{abc}$');ax[0].legend(frameon=False,loc='upper left',ncol=1,fontsize=7)
ax[1].set_yticklabels([])
q=pd.read_csv(D_BAND/'endpoint_sensitivity.csv');r=pd.read_csv(D_BAND/'extended_endpoint_sensitivity.csv')
for g,m,l in [('L','o','-'),('L+','s','--')]:
 vals=pd.concat([q.query('group==@g and end<1').groupby('end').order.sum(),r.query('group==@g').groupby('end').order.sum()]).sort_index()
 ax[2].plot(vals.index,vals.values,marker=m,ls=l,color=blue if g=='L' else gray,lw=1.3,ms=3,label=g)
ax[2].set(xlim=(.45,2.05),ylim=(-.25,10.5),xlabel='Endpoint $T$',ylabel='Preserved ordering / 10');ax[2].set_yticks([0,2,4,6,8,10]);ax[2].axvline(1,color='.6',ls=':',lw=.65);label(ax[2],'(c)');ax[2].legend(frameon=False,loc='lower right',fontsize=7)
fig.subplots_adjust(left=.09,right=.985,bottom=.2,top=.85,wspace=.43);fig.savefig(O/'NewBand.pdf');fig.savefig(O/'NewBand.png',dpi=180);plt.close(fig)
