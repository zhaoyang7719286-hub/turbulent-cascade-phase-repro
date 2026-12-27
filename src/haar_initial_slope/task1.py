import argparse, time, json, hashlib, ctypes as ct, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.fft import rfftn, irfftn
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
AX=(-3,-2,-1)
HERE=Path(__file__).resolve().parent
TARGETS=['total','233','122','112']
def hat(v): return rfftn(v,axes=AX,norm='forward',workers=1)
def inv(v): return irfftn(v,axes=AX,norm='forward',workers=1)
def grid(n):
    f=np.rint(np.fft.fftfreq(n)*n).astype(int)
    return np.array(np.meshgrid(f,f,np.arange(n//2+1),indexing='ij'))
def filt(k,n,div):
    w=n//div
    return np.prod(np.sinc(k*w/n)/np.sinc(k/n),axis=0)**2
def phase(n,seed):
    # independent conjugate-symmetric Haar phases from FFT of iid Gaussian real field
    a=hat(np.random.default_rng(seed).standard_normal((n,)*3))
    a/=np.abs(a)
    a[0,0,0]=1
    return a
def rhs(u,k):
    # projected rotationally-equivalent quadratic nonlinearity; exact 2/3 truncation
    v=inv(u)
    n=v.shape[-1]
    curl=inv(1j*np.cross(k,u,axisa=0,axisb=0,axisc=0))
    q=hat(np.cross(v,curl,axisa=0,axisb=0,axisc=0))
    k2=np.sum(k*k,axis=0)
    q-=k*np.divide(np.sum(k*q,axis=0),k2,out=np.zeros_like(q[0]),where=k2>0)
    q*=np.all(3*np.abs(k)<n,axis=0)&(k2>0)
    return q
def tangent(u,q):
    n2=np.sum(abs(u)**2,axis=0)
    a=np.divide(np.sum((u.conj()*q).real,axis=0),n2,out=np.zeros_like(n2),where=n2>0)
    w=q-u*a
    w[:,n2==0]=0
    return w
def strain(u,k,g):
    ij=[(i,j) for i in range(3) for j in range(i,3)]
    return inv(np.stack([1j*g*(k[j]*u[i]+(k[i]*u[j] if i!=j else 0)) for i,j in ij]))
def products(a,b):
    return np.stack([a[i]*b[j] for i in range(3) for j in range(i,3)])
def dproducts(u,w): return products(u,w)+products(w,u)
def derivative(u,w,k,g):
    a,b=inv(u),inv(w)
    return -np.mean(np.sum(dproducts(a,b)*strain(u,k,g)+products(a,a)*strain(w,k,g),axis=0))
def bandderiv(u,w,k,g):
    # exact periodic cubic permutation sum for 112,122,233.
    r=np.sum(k*k,axis=0)
    masks=[(r>0)&(r<=4),(r>4)&(r<=16),(r>16)&(r<=64)]
    uh=[u*m for m in masks];wh=[w*m for m in masks]
    vv=[inv(x) for x in uh]; ww=[inv(x) for x in wh]
    su=[strain(x,k,g) for x in uh];sw=[strain(x,k,g) for x in wh]
    out=[]
    for a,b in [(2,1),(1,0),(0,1)]: # repeated a, single b
        v,z=vv[a],vv[b];x,y=ww[a],ww[b]
        t=dproducts(v,x)*su[b]+products(v,v)*sw[b]
        t+=(products(x,z)+products(v,y)+products(y,v)+products(z,x))*su[a]
        t+=(products(v,z)+products(z,v))*sw[a]
        out.append(-np.mean(np.sum(t,axis=0)))
    return out
def crop(u,n2=32):
    n=u.shape[1]; kk=np.rint(np.fft.fftfreq(n2)*n2).astype(int)
    a=u[:,kk[:,None,None]%n,kk[None,:,None]%n,np.arange(n2//2+1)[None,None,:]].copy()
    a*=np.sum(grid(n2)**2,axis=0)<=64
    return a
def compute_exact(u):
    full=np.ascontiguousarray(np.fft.fftn(inv(u),axes=AX,norm='forward'))
    lib=ct.CDLL(str(HERE/'exact.so'));lib.exact.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    v=np.zeros((4,2));lib.exact(u.shape[1],8,full.ctypes.data,v.ctypes.data)
    return v
def run(args):
    p,count,base,out=args; start=time.perf_counter(); i=int(p.stem[3:])
    u=np.load(p)['u']; n=u.shape[1]; k=grid(n); k32=grid(32)
    assert n==64 and u.shape==(3,n,n,n//2+1)
    assert np.max(abs(u[:,~np.all(3*np.abs(k)<n,axis=0)]))<1e-12
    assert np.max(abs(np.sum(k*u,axis=0)))<1e-11
    g=[filt(k,n,a) for a in (16,8)]
    # filter values evaluated at original sampling grid (not reduced-grid box response)
    gg=[filt(k32,n,a) for a in (16,8)]
    # filter formula uses original n=64 both in sinc argument and width.
    theory=compute_exact(u)
    path=out/(p.stem+'_samples.csv')
    existing=pd.read_csv(path) if path.exists() else pd.DataFrame()
    done=set(existing['mask'].unique()) if len(existing) else set()
    for m in range(count):
        if m in done:continue
        seed=base+100000*i+m
        s=u*phase(n,seed); v=rhs(s,k); w=tangent(s,v)
        sc=crop(s);vc=crop(v);wc=crop(w)
        # Separate truncated low-band total for a valid exact-total comparison.
        vlow=rhs(sc,k32)
        rows=[]
        for col,div in enumerate((16,8)):
            full=[derivative(s,v,k,g[col]),*bandderiv(sc,vc,k32,gg[col])]
            tang=[derivative(s,w,k,g[col]),*bandderiv(sc,wc,k32,gg[col])]
            restricted=derivative(sc,vlow*(np.sum(k32*k32,axis=0)<=64),k32,gg[col])
            for tid,target in enumerate(TARGETS):
                rows.append(dict(start_id=p.stem,mask=m,seed=seed,ell_over_Lb=1/div,target=target,theory_exact=theory[tid,col],mc_full=full[tid] if tid else restricted,num_tangent=tang[tid],full_untruncated=full[tid]))
        frame=pd.DataFrame(rows);frame.to_csv(path,mode='a',header=not path.exists(),index=False)
        if m%10==0: print(p.stem,m,round(time.perf_counter()-start,2),flush=True)
    return p.stem,time.perf_counter()-start
def aggregate(out,count,elapsed):
    paths=sorted(out.glob('low*_samples.csv'))
    if not paths:return
    df=pd.concat([pd.read_csv(p) for p in paths])
    rows=[]
    for (start,ell,target),a in df.groupby(['start_id','ell_over_Lb','target']):
        rows.append(dict(start_id=start,ell_over_Lb=ell,target=target,theory_exact=a.theory_exact.iloc[0],theory_scope='|k|<=8 all three legs' if target=='total' else 'all triads of target',mc_mean=a.mc_full.mean(),mc_se=a.mc_full.sem(),num_deriv_mean=a.num_tangent.mean(),num_deriv_se=a.num_tangent.sem(),mc_full_untruncated_mean=a.full_untruncated.mean(),mc_full_untruncated_se=a.full_untruncated.sem(),n=len(a)))
    z=pd.DataFrame(rows);z.to_csv(out/'task1_haar_vs_num.csv',index=False)
    summary={'status':'completed' if len(z)==80 and z.n.min()>=count else 'partial','runtime_seconds':elapsed,'requested_masks':count,'actual_start_count':len(paths),'scope':'exact total is restricted to radius 8; individual 233/122/112 exact all retained triads; MC matches full nonlinear derivative (low-restricted total), tangent measures NL minus radial replay, not same functional.','metrics':{}}
    for target in TARGETS:
        f=z[z.target==target];a=f.theory_exact.to_numpy()
        for key in ['mc_mean','num_deriv_mean']:
            b=f[key].to_numpy()
            summary['metrics'][target+'_'+key]={'relative_l2':float(np.linalg.norm(a-b)/np.linalg.norm(a)),'pearson':float(pearsonr(a,b).statistic) if len(a)>1 else None}
    (out/'task1_summary.json').write_text(json.dumps(summary,indent=2))
    fig,axs=plt.subplots(2,2,figsize=(8,7))
    for ax,target in zip(axs.flat,TARGETS):
        f=z[z.target==target]
        ax.errorbar(f.theory_exact,f.mc_mean,yerr=f.mc_se,fmt='o',label='Full nonlinear MC')
        ax.errorbar(f.theory_exact,f.num_deriv_mean,yerr=f.num_deriv_se,fmt='s',label='NL−FRZ tangent MC')
        lim=[min(f.theory_exact.min(),f.mc_mean.min(),f.num_deriv_mean.min()),max(f.theory_exact.max(),f.mc_mean.max(),f.num_deriv_mean.max())]
        ax.plot(lim,lim,'k--',lw=.8); ax.set(title=target,xlabel='Eq. (4.5)',ylabel='Numerical slope')
    axs[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'task1_comparison.png',dpi=180);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE);p.add_argument('--masks',type=int,default=100);p.add_argument('--jobs',type=int,default=2);p.add_argument('--seed',type=int,default=730001);p.add_argument('--aggregate-only',action='store_true')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);tic=time.perf_counter()
    inputs=[]
    for i in range(10):
        hits=list(a.inputs.rglob(f'low{i}.npz'))
        if len(hits)!=1:raise ValueError(f'low{i}: need unique input, found {hits}')
        inputs.append(hits[0])
    (a.out/'input_manifest.json').write_text(json.dumps([{'start_id':p.stem,'path':str(p.relative_to(a.inputs)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],indent=2))
    if not a.aggregate_only:
        with ProcessPoolExecutor(a.jobs) as pool:
            for f in as_completed([pool.submit(run,(x,a.masks,a.seed,a.out)) for x in inputs]):
                print('completed',f.result(),flush=True);aggregate(a.out,a.masks,time.perf_counter()-tic)
    aggregate(a.out,a.masks,time.perf_counter()-tic)
