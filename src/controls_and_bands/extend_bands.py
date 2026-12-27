"""Extend original 64^3 low runs with the same solver and exact band calculator."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'analysis/v37'))
from runband import *
from concurrent.futures import ProcessPoolExecutor
OUT=Path(__file__).resolve().parent/'extended_bands';OUT.mkdir(exist_ok=True)
def extend(name):
    i=int(name[-1]);src=(V if i<5 else D)/(name+'.npz')
    u=np.load(src)['u'];u=np.ascontiguousarray(u*phase(64,i));f=u.copy();s=lib.make_solver(64)
    ref=pd.read_csv(D/(('band_' if i<5 else 'hold_')+name+'.csv'))
    lib.advance(s,f,100,.01,.015,1);rows=[]
    for j in range(100,201,2):
        if j>100:lib.advance(s,f,2,.01,.015,1)
        a=decompose(f);b=decompose(frozen(f,u))
        for col,scale in enumerate([16,8]):
            for l,tr in enumerate(trips):
                rows.append([name,i,64,scale,j,tr,a[l,col],b[l,col],a[l,col]-b[l,col]])
        if j==100:
            compare=pd.DataFrame(rows,columns=ref.columns).merge(ref[ref.step==100],on=['name','i','n','scale','step','trip'],suffixes=('_new','_old'))
            err=max(np.max(np.abs(compare[k+'_new']-compare[k+'_old'])) for k in ['NL','FRZ','gap'])
            assert len(compare)==70 and err<1e-10,(name,err)
            print(name,'endpoint replay max absolute error',err,flush=True)
        if j%10==0:
            pd.DataFrame(rows,columns=ref.columns).to_csv(OUT/(name+'.csv'),index=False)
            print(name,j,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as p:list(p.map(extend,sys.argv[2:]))
