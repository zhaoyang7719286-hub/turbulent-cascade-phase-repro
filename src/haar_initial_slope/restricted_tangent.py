"""Same radius-8 support for all three legs and nonlinear RHS, same Haar masks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import argparse
from task1 import phase,grid,crop,rhs,tangent,derivative,filt,HERE
def run(args):
 p,count,base,out=args;i=int(p.stem[3:]);u=np.load(p)['u'];k=grid(32);g=[filt(k,64,w) for w in (16,8)]
 rows=[]
 for m in range(count):
  seed=base+100000*i+m
  s=crop(u*phase(64,seed)); v=rhs(s,k)*(np.sum(k*k,axis=0)<=64);w=tangent(s,v)
  for col,den in enumerate((16,8)):
   rows.append(dict(start_id=p.stem,mask=m,seed=seed,ell_over_Lb=1/den,target='total',num_tangent_restricted=derivative(s,w,k,g[col])))
 pd.DataFrame(rows).to_csv(out/(p.stem+'_restricted_tangent.csv'),index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE);p.add_argument('--masks',type=int,default=100);p.add_argument('--jobs',type=int,default=2);p.add_argument('--seed',type=int,default=730001);a=p.parse_args()
 with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(run,[(next(a.inputs.rglob(f'low{i}.npz')),a.masks,a.seed,a.out) for i in range(10)]))
