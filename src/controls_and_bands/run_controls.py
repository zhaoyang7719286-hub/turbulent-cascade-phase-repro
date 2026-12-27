"""Replay archived initial fields with the unmodified archived solver and flux meter.
Four NL amplitude-direction combinations; contemporaneous NAT and frozen NAT.
All fields are reconstructed snapshots, not constrained dynamical trajectories.
"""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent/'analysis/v37'))
from clock import *
from concurrent.futures import ProcessPoolExecutor
import argparse
OUT=Path(__file__).resolve().parent/'control_results';OUT.mkdir(exist_ok=True)
def norms(u): return np.linalg.norm(u,axis=0)
def reconstruct(amplitudes, direction_field):
    target=norms(amplitudes);current=norms(direction_field)
    unsupported=(current==0)&(target>0)
    if np.any(unsupported):
        raise ValueError(f'{unsupported.sum()} nonzero target modes with absent direction')
    z=np.ascontiguousarray(direction_field*np.divide(target,current,out=np.zeros_like(target),where=current>0))
    err=norms(z)-target
    rel=np.max(abs(err[target>0])/target[target>0]) if np.any(target>0) else 0
    return z,float(rel)
def run(name):
    i=int(name[-1]);low=name.startswith('low');n=64 if low else 128
    nu=.015 if low else .007
    src=(V if low and i<5 else D)/(name+'.npz')
    a0=np.ascontiguousarray(np.load(src)['u']);b0=np.ascontiguousarray(a0*phase(n,i));a=a0.copy();b=b0.copy()
    old=pd.read_csv(D/f'metric_{name}.csv') if (D/f'metric_{name}.csv').exists() else None
    s=lib.make_solver(n);rows=[];audits=[]
    for t in (0,20,50,100):
        if t:
            lib.advance(s,a,t-prev,.01,nu,1);lib.advance(s,b,t-prev,.01,nu,1)
        prev=t
        fields={'NAT':(a,0),'NL':(b,0),'SCR':(b0,0),
                'FRZ':reconstruct(b,b0),
                'initial_norm_evolved_direction':reconstruct(b0,b),
                'NAT_frozen':reconstruct(a,a0)}
        for tag,(u,e) in fields.items():
            assert e<1e-12
            for scale,v in measureall(u,[32,16,8,4]):
                j=v.mean();g=np.abs(v).mean();x=j/g
                rows.append(dict(name=name,step=t,scale=scale,branch=tag,J=j,absJ=g,X=x,bias=(v>0).mean()-.5,norm_error=e))
                if old is not None and tag in ('NAT','NL','FRZ'):
                    ref=old[(old.step==t)&(old.scale==scale)&(old.branch==tag)]
                    if len(ref)==1:
                        err=max(abs(x-ref.X.iloc[0]),abs(j-ref.J.iloc[0]),abs((v>0).mean()-.5-ref.bias.iloc[0]))
                        audits.append(err)
                        assert err<2e-8,(name,tag,t,scale,err)
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    print(name,'archived comparisons',len(audits),'max error',max(audits,default=float('nan')),flush=True)
    return name,len(audits),max(audits,default=float('nan'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',type=int,default=2);ap.add_argument('names',nargs='+');a=ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool: audit=list(pool.map(run,a.names))
    pd.DataFrame(audit,columns=['name','archive_comparisons','max_error']).to_csv(OUT/('audit_'+a.names[0]+'.csv'),index=False)
