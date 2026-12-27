"""Summarize complete case outputs; never treat widths as independent starts."""
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import t
P=Path(__file__).resolve().parent
files=[p for p in (P/'control_results').glob('*.csv') if p.stem.startswith(('low','hi')) and not p.stem.startswith('audit')]
a=pd.concat([pd.read_csv(p) for p in files])
a=a.groupby('name',group_keys=False).filter(lambda x:len(x)==4*4*6 and set(x.step)=={0,20,50,100}).assign(group=lambda x:x.name.str[:-1])
assert len(a)>0
a.to_csv(P/'complete_control_records.csv',index=False)
rows=[]
for (group,step,scale),df in a.groupby(['group','step','scale']):
 for metric in ['X','J','bias','absJ']:
  z=df.pivot(index='name',columns='branch',values=metric)
  n=len(z)
  for tag in z.columns:
   q=z[tag];rows.append(dict(group=group,step=step,scale=scale,metric=metric,contrast=tag,n=n,mean=q.mean(),SE=q.std(ddof=1)/np.sqrt(n),min=q.min(),max=q.max()))
  for name,q in {'NAT_frozen_minus_NAT': z.NAT_frozen-z.NAT,
     'direction_initial_norm': z.initial_norm_evolved_direction-z.SCR,
     'direction_evolved_norm': z.NL-z.FRZ,
     'norm_scr_direction': z.FRZ-z.SCR,
     'norm_evolved_direction': z.NL-z.initial_norm_evolved_direction,
     'interaction': z.NL-z.FRZ-z.initial_norm_evolved_direction+z.SCR}.items():
   rows.append(dict(group=group,step=step,scale=scale,metric=metric,contrast=name,n=n,mean=q.mean(),SE=q.std(ddof=1)/np.sqrt(n),min=q.min(),max=q.max()))
  if metric in ['X','J'] and step>0 and (z.NAT>0).all() and (z.NL>0).all():
   for name,q in {'NAT_frozen_fraction_of_NAT': z.NAT_frozen/z.NAT,'initial_norm_direction_fraction_of_NL': z.initial_norm_evolved_direction/z.NL}.items():
    rows.append(dict(group=group,step=step,scale=scale,metric=metric,contrast=name,n=n,mean=q.mean(),SE=q.std(ddof=1)/np.sqrt(n),min=q.min(),max=q.max()))
out=pd.DataFrame(rows);out.to_csv(P/'control_summary.csv',index=False)
print(out.query("step==100 and metric=='X' and contrast in ['FRZ','NAT','NAT_frozen','NL','SCR','initial_norm_evolved_direction']").pivot(index=['group','scale'],columns='contrast',values='mean').round(3))
# extended history: combine only complete new histories 1 to 2, with archived histories t<1.
D=P/'analysis/v37/data'
rows=[]
for f in sorted((P/'extended_bands').glob('*.csv')):
 d=pd.read_csv(f)
 if d.step.max()!=200: continue
 i=int(f.stem[-1]);old=pd.read_csv(D/(('band_' if i<5 else 'hold_')+f.stem+'.csv'))
 a=pd.concat([old[old.step<100],d])
 for scale in [8,16]:
  for end in range(100,201,10):
   scores={}
   for tr in [233,122,112]:
    z=a[(a.scale==scale)&(a.trip==tr)&(a.step<=end)].sort_values('step');T=z.step.to_numpy()*.01;y=z.gap.to_numpy()
    if y[-1]<=0: scores[tr]=np.nan;continue
    j=np.flatnonzero(y>=.5*y[-1])[0];scores[tr]=T[j] if j==0 else T[j-1]+(T[j]-T[j-1])*(.5*y[-1]-y[j-1])/(y[j]-y[j-1])
   rows.append(dict(group='L' if i<5 else 'L+',name=f.stem,scale=scale,end=end*.01,**{'t50_'+str(tr):s for tr,s in scores.items()},lag=scores[112]-scores[122],order=scores[233]<scores[122]<scores[112]))
if rows:
 x=pd.DataFrame(rows);x.to_csv(P/'extended_endpoint_sensitivity.csv',index=False)
 print(x.query('end==2').groupby(['group','scale']).agg(n=('lag','count'),order=('order','sum'),mean_lag=('lag','mean')))
