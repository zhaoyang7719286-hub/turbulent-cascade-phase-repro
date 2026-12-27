"""Exact directional derivative of the signed band flux at scrambled t=0.
Cubic functional: symmetric difference minus h^2 J(w).
The tangent w removes the per-mode real radial part of the full NS RHS.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'analysis/v37'))
from runband import *
from concurrent.futures import ProcessPoolExecutor
OUT=Path(__file__).resolve().parent
def run(i):
    name=f'low{i}';src=(V if i<5 else D)/(name+'.npz');u=np.load(src)['u']*phase(64,i)
    full=fftn(inv(u),axes=AX)
    rhs,_=dns.rhs_hat(full,dns.make_operators(64),.015,.1)
    rhs=pack(rhs);norm2=np.sum(abs(u)**2,axis=0)
    radial=np.divide(np.sum((np.conj(u)*rhs).real,axis=0),norm2,out=np.zeros_like(norm2),where=norm2>0)
    w=np.ascontiguousarray(rhs-u*radial);w[:,norm2==0]=0
    assert np.max(np.abs(np.sum((np.conj(u)*w).real,axis=0)))<1e-12
    jw=decompose(w)
    def slope(h):return (decompose(u+h*w)-decompose(u-h*w))/(2*h)-h*h*jw
    a=slope(1e-3);b=slope(2e-4)
    assert np.max(abs(a-b))<1e-9
    ref=pd.read_csv(D/(('band_' if i<5 else 'hold_')+name+'.csv'))
    rows=[]
    for col,scale in enumerate([16,8]):
        for j,tr in enumerate(trips):
            v=ref[(ref.step==2)&(ref.scale==scale)&(ref.trip==tr)].gap.iloc[0]
            rows.append(dict(name=name,scale=scale,trip=tr,d_gap_dt=a[j,col],first_secant=v/.02,step_check=abs(a[j,col]-b[j,col])))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(2) as p: data=sum(p.map(run,range(10)),[])
    pd.DataFrame(data).to_csv(OUT/'initial_slope.csv',index=False)
    print('done',len(data),flush=True)
