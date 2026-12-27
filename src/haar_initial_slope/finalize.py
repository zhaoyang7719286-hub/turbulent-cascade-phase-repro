"""Combine full and tangent expectations with matched-support numerical estimates."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from task1 import aggregate,HERE
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);p.add_argument('--masks',type=int,default=100);p.add_argument('--runtime',type=float,required=True);a=p.parse_args()
 aggregate(a.out,a.masks,a.runtime)
 z=pd.read_csv(a.out/'task1_haar_vs_num.csv')
 z=z.merge(pd.read_csv(a.out/'task1_radial_theory.csv'),on=['start_id','ell_over_Lb','target'],validate='one_to_one')
 f=pd.concat([pd.read_csv(p) for p in a.out.glob('low*_restricted_tangent.csv')])
 # Restrict separate tangent calculation to the masks which actually completed full analysis.
 completed=pd.concat([pd.read_csv(p) for p in a.out.glob('low*_samples.csv')])
 valid=completed[completed.target=='total'][['start_id','mask','seed','ell_over_Lb','target']]
 f=f.merge(valid,on=['start_id','mask','seed','ell_over_Lb','target'],validate='one_to_one')
 f=f.groupby(['start_id','ell_over_Lb','target']).num_tangent_restricted.agg(['mean','sem','count']).reset_index()
 z=z.merge(f,on=['start_id','ell_over_Lb','target'],how='left')
 z.rename(columns={'num_deriv_mean':'num_deriv_untruncated_mean','num_deriv_se':'num_deriv_untruncated_se'},inplace=True)
 z['num_deriv_mean']=np.where(z.target=='total',z['mean'],z.num_deriv_untruncated_mean)
 z['num_deriv_se']=np.where(z.target=='total',z['sem'],z.num_deriv_untruncated_se)
 z['n_tangent']=np.where(z.target=='total',z['count'],z.n)
 z.drop(columns=['mean','sem','count'],inplace=True)
 z['mc_relative_error']=abs(z.mc_mean-z.theory_exact)/abs(z.theory_exact)
 z['tangent_relative_error']=abs(z.num_deriv_mean-z.theory_exact_tangent)/abs(z.theory_exact_tangent)
 z['mc_diff']=z.mc_mean-z.theory_exact
 z['mc_z']=z.mc_diff/z.mc_se
 z['tangent_diff_uncorrected']=z.num_deriv_mean-z.theory_exact
 z['tangent_z_uncorrected']=z.tangent_diff_uncorrected/z.num_deriv_se
 z['tangent_diff_corrected']=z.num_deriv_mean-z.theory_exact_tangent
 z['tangent_z_corrected']=z.tangent_diff_corrected/z.num_deriv_se
 z.to_csv(a.out/'task1_haar_vs_num.csv',index=False)
 summary=json.loads((a.out/'task1_summary.json').read_text())
 summary['status']='complete_requested_masks' if len(z)==80 and z.n.min()>=a.masks and z.n_tangent.min()>=a.masks else 'partial_masks'
 summary['runtime_seconds']=a.runtime
 summary['scope']='Total: restricted radius<=8 theory and both matched Monte Carlo derivatives, with full untruncated estimates as additional columns. Band targets: complete all eligible triplets. theory_exact is supplied Eq(4.5) full nonlinear slope; theory_exact_tangent subtracts exact expected radial contribution on same triads.'
 summary['metrics']={}
 for target in z.target.unique():
  d=z[z.target==target]
  for label,x,y,se in [('eq45_vs_full_mc','theory_exact','mc_mean','mc_se'),('eq45_vs_direction_only_mc','theory_exact','num_deriv_mean','num_deriv_se'),('corrected_tangent_vs_mc','theory_exact_tangent','num_deriv_mean','num_deriv_se')]:
   r=d[x].to_numpy();v=d[y].to_numpy();e=v-r
   summary['metrics'][target+'_'+label]={'relative_l2':float(np.linalg.norm(e)/np.linalg.norm(r)),'pearson':float(pearsonr(r,v).statistic),'mean_relative_abs_error':float(np.mean(abs(e)/abs(r))), 'fraction_within_1p96_se':float(np.mean(abs(e)<=1.96*d[se])), 'max_abs_z':float(np.max(abs(e/d[se]))), 'count_gt_2se':int(np.sum(abs(e)>2*d[se])), 'rows':len(d)}
 if (a.out/'archived_directional_derivative_audit.csv').exists():summary['archived_60_row_max_abs_error']=float(pd.read_csv(a.out/'archived_directional_derivative_audit.csv').abs_error.max())
 (a.out/'task1_summary.json').write_text(json.dumps(summary,indent=2))
 fig,axs=plt.subplots(2,4,figsize=(13,6))
 for j,target in enumerate(['total','233','122','112']):
  f=z[z.target==target]
  for i,x,y,se in [(0,'theory_exact','mc_mean','mc_se'),(1,'theory_exact_tangent','num_deriv_mean','num_deriv_se')]:
   ax=axs[i,j]
   ax.errorbar(f[x],f[y],yerr=f[se],fmt='o',ms=3,color='#284f75')
   lo=min(f[x].min(),f[y].min());hi=max(f[x].max(),f[y].max());ax.plot([lo,hi],[lo,hi],'k--',lw=.8)
   ax.set(title=target+(' (radius 8)' if target=='total' else ''),xlabel='Eq. (4.5)' if i==0 else 'Corrected tangent theory',ylabel='Full nonlinear MC' if i==0 else 'Direction-only MC')
 fig.tight_layout();fig.savefig(a.out/'task1_comparison.png',dpi=180);plt.close(fig)
