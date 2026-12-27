"""Independently compare direction-only derivative against the previously archived one-mask values."""
import sys, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from task1 import hat, grid, rhs, tangent, bandderiv, crop, filt
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--archived-slopes',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
 old=pd.read_csv(a.archived_slopes); rows=[]
 for i in range(10):
  u=np.load(next(a.inputs.rglob(f'low{i}.npz')))['u'];n=64;k=grid(n)
  z=hat(np.random.default_rng(510001+i).standard_normal((128,)*3));ix=np.rint(np.fft.fftfreq(n)*n).astype(int);z=z[np.ix_(ix,ix,np.arange(n//2+1))];z/=np.abs(z)
  s=u*z;w=tangent(s,rhs(s,k))
  for den in (16,8):
   vals=bandderiv(crop(s),crop(w),grid(32),filt(grid(32),64,den))
   for t,v in zip((233,122,112),vals):
    orig=old[(old.name==f'low{i}')&(old.scale==den)&(old.trip==t)].d_gap_dt.iloc[0]
    rows.append(dict(start_id=f'low{i}',ell_over_Lb=1/den,target=t,archived=orig,recomputed=v,abs_error=abs(orig-v)))
 out=pd.DataFrame(rows);out.to_csv(a.out/'archived_directional_derivative_audit.csv',index=False);print('max abs error',out.abs_error.max())
