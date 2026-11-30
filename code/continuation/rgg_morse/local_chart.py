"""Exact local equilibrium slices on the two sides of the RGG Morse point."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,numpy as np
from scipy.optimize import root
import trace as E
M=json.loads((E.HERE/'organizer_morse.json').read_text());P=E.P
n0=np.array(M['state'][:P]);v=np.array(M['v_reduced']);nt=np.array(M['theta_tangent']);H=np.array(M['reduced_hessian']);t0=M['theta'];d0=M['DN']
rows=[];failed=0
for delta in (-1e-8,1e-8):
 d=d0+delta
 for u in np.linspace(-.006,.006,601):
  coeff=[.5*H[1,1],H[0,1]*u,.5*H[0,0]*u*u+M['a_DN']*delta]
  for branch,dt in enumerate(np.roots(coeff)):
   if abs(dt.imag)>1e-12:continue
   dt=float(dt.real)
   fun=lambda z:np.r_[E.field(z[:P],z[P],d),v@(z[:P]-n0)-u]
   jac=lambda z:np.vstack((np.column_stack((E.jac(z[:P],z[P],d),-z[:P])),np.r_[v,0.]))
   sol=root(fun,np.r_[n0+u*v+nt*dt,t0+dt],jac=jac,tol=1e-11)
   res=float(max(abs(fun(sol.x))))
   if res>1e-9:failed+=1;continue
   r=E.record(sol.x,d);r.update(u=float(u),side=int(np.sign(delta)),delta_DN=delta,chart_branch=branch,augmented_residual=res);rows.append(r)
folds=[]
delta=1e-8
gap=np.sqrt(2*H[0,0]*M['a_DN']*delta/(-np.linalg.det(H)))
for dt in (-gap,gap):
 u=-H[0,1]*dt/H[0,0]
 try:folds.append(E.fold(np.r_[n0+u*v+nt*dt,t0+dt],d0+delta))
 except AssertionError:pass
out={'rows':rows,'folds':folds,'failed_quadratic_seeds':failed,'scope':'Actual equilibrium solutions, no polynomial curves plotted. Some quadratic guesses can fall outside the curved exact slice near its turn.'}
(E.HERE/'local_morse_slices.json').write_text(json.dumps(out))
print('rows',len(rows),'residual',max(r['residual'] for r in rows),'failed guesses',failed)
print('folds',[(f['DN'],f['theta'],f['zero_abs'],f['other_alpha']) for f in folds])
