from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent/'analysis/v37/data'
frames=[]
for pattern,group in [('band_low*.csv','L'),('band_hi*.csv','H'),('hold_low*.csv','L+')]:
 for p in sorted(D.glob(pattern)):
  frames.append(pd.read_csv(p).assign(group=group))
d=pd.concat(frames)
out=[]
for (group,i,scale),df in d.groupby(['group','i','scale']):
 for end in [50,60,70,80,90,100]:
  vals={}
  for trip in [233,122,112]:
   sub=df[(df.trip==trip)&(df.step<=end)].sort_values('step');t=sub.step.to_numpy()/100;y=sub.gap.to_numpy()
   if len(y)==0 or t[-1]!=end/100 or y[-1]<=0: vals[trip]=np.nan;continue
   z=np.where(y>=.5*y[-1])[0];ix=z[0]
   vals[trip]=t[ix] if ix==0 else t[ix-1]+(t[ix]-t[ix-1])*(.5*y[-1]-y[ix-1])/(y[ix]-y[ix-1])
  out.append([group,i,scale,end/100,*vals.values(),vals[112]-vals[122],bool(vals[233]<vals[122]<vals[112])])
r=pd.DataFrame(out,columns=['group','start','scale','end','t50_233','t50_122','t50_112','lag','order'])
r.to_csv('endpoint_sensitivity.csv',index=False)
s=r.groupby(['group','scale','end']).agg(n=('lag','count'),order=('order','sum'),min_lag=('lag','min'),mean_lag=('lag','mean'),max_lag=('lag','max'))
s.to_csv('endpoint_summary.csv')
print(s.to_string())
