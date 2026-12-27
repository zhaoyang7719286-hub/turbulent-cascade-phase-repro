import argparse,ctypes as ct
from pathlib import Path
import numpy as np
import pandas as pd
from task1 import inv,compute_exact,AX,TARGETS,HERE
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE);a=p.parse_args()
 lib=ct.CDLL(str(HERE/'radial.so'));lib.radial.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
 rows=[]
 for i in range(10):
  u=np.load(next(a.inputs.rglob(f'low{i}.npz')))['u'];n=u.shape[1]
  full=np.ascontiguousarray(np.fft.fftn(inv(u),axes=AX,norm='forward'))
  v=np.zeros((4,2));lib.radial(n,8,full.ctypes.data,v.ctypes.data)
  e=compute_exact(u)
  for j,target in enumerate(TARGETS):
   for s,den in enumerate((16,8)):
    rows.append(dict(start_id=f'low{i}',ell_over_Lb=1/den,target=target,theory_exact_full=e[j,s],theory_exact_radial=v[j,s],theory_exact_tangent=e[j,s]-v[j,s]))
 pd.DataFrame(rows).to_csv(a.out/'task1_radial_theory.csv',index=False)
 z=pd.read_csv(a.out/'task1_haar_vs_num.csv').merge(pd.DataFrame(rows),on=['start_id','ell_over_Lb','target'])
 print(z.groupby('target')[['theory_exact_full','theory_exact_radial','theory_exact_tangent','num_deriv_mean']].mean())
