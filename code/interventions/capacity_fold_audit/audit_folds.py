import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,csv
import numpy as np
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
inputs=json.loads((HERE/'INPUTS.json').read_text());z=np.load(HERE/'inputs.npz');rows=[]
for r in inputs:
 A=z[r['network_id']];p=len(A);L=np.diag(A.sum(1))-A;I=np.eye(p);x=z[r['case']];n,R=x[:p],x[p:];d=r['DN'];t=r['theta_fold'];c=r['core']
 P=R*n*n;res=np.max(abs(np.r_[P-t*n-d*L@n,2-R-P-L@R]));G=np.linalg.inv(I+L);s=G[c,c]**-.5
 B=-d*L.copy();B[c,c]+=s;k=np.linalg.eigvalsh(B)[-1]
 J=np.block([[np.diag(2*R*n-t)-d*L,np.diag(n*n)],[-np.diag(2*R*n),-np.diag(1+n*n)-L]])
 ev=np.linalg.eigvals(J);j=np.argmin(abs(ev));others=np.delete(ev,j);H=np.linalg.inv(I+L+np.diag(n*n))
 # Two resource-relaxed effects for the approximate full fold profile: support depletion and population replacement.
 U=np.linalg.inv(t*I+d*L);Pout=P.copy();Pout[c]=0
 rr=dict(case=r['case'],network_id=r['network_id'],family=r['family'],P=p,DN=d,core_1based=c+1,capacity=float(k),theta_fold=t,signed_error_percent=float(100*(k-t)/t),peripheral_production_fraction=float((P.sum()-P[c])/P.sum()),population_emigrant_fraction=float(1-t*U[c,c]),resource_depletion=float(G[c]@Pout),population_return=float(U[c]@Pout),residual=float(res),zero_abs=float(abs(ev[j])),other_alpha=float(max(others.real)),capacity_recompute_difference=float(k-r['archived_capacity']))
 assert res<1e-8 and abs(ev[j])<1e-7 and max(others.real)<-1e-7 and np.argmax(P)==c
 assert abs(k-r['archived_capacity'])<1e-8
 rows.append(rr)
with (HERE/'PAIRED_FOLDS.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
e=np.array([r['signed_error_percent'] for r in rows]);chi=np.array([r['peripheral_production_fraction'] for r in rows])
s={'n_fold_conditions':len(rows),'n_graphs':len({r['network_id'] for r in rows}),'median_absolute_error_percent':float(np.median(abs(e))),'max_absolute_error_percent':float(max(abs(e))),'signed_error_range_percent':[float(min(e)),float(max(e))],'chi_range':[float(min(chi)),float(max(chi))],'spearman_signed_error_vs_chi':float(spearmanr(e,chi).statistic),'max_residual':max(r['residual'] for r in rows),'max_zero_eigenvalue_abs':max(r['zero_abs'] for r in rows),'max_other_alpha':max(r['other_alpha'] for r in rows),'scope':'376 preselected certified dominant-core branch folds; one graph contributes multiple DN values; not a global bound or exhaustive equilibrium atlas.'}
(HERE/'SUMMARY.json').write_text(json.dumps(s,indent=2));print(json.dumps(s),flush=True)
