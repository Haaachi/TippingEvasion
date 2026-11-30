import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
from scipy.optimize import root
from scipy.linalg import eig
H=Path(__file__).resolve().parent;B=H.parent/'regime_path_feasibility_20261014';RUN=H.parents[1];ROOT=RUN.parents[2]
sys.path.insert(0,str(ROOT/'Computation/campaigns/fig34_capacity_paths_20261009/structural'))
from run_correction import EpsilonModel,closure_prediction
cases=json.loads((B/'AUDIT.json').read_text())['alternative_counterexamples'];out=[];records=[];arrays={}
for ci,c in enumerate(cases):
 gid=c['network_id'];D=c['DN'];A=np.asarray(np.load(ROOT/'Computation/networks'/gid/'network.npz')['adjacency'],float);P=len(A)
 primary=json.loads((B/'folds'/f'{gid}.json').read_text());r=max([r for r in primary['records'] if r['target_DN']==D and r['accepted_fold']],key=lambda r:r['theta_fold'])
 cores=[r['target_core'],c['alternative_core']];expected=[r['theta_fold'],c['alternative_fold']];branch=[]
 for bi,(core,goal) in enumerate(zip(cores,expected)):
  pred=closure_prediction(A,core,D);z=np.array(pred['closure_augmented']);trajectory=[];states=[];prev=0.
  for eps in np.linspace(0,1,101):
   M=EpsilonModel(A,core,float(eps));sol=root(lambda u:M.fold(u,D),z,jac=lambda u:M.fold_jac(u,D),tol=1e-11,options={'maxfev':250});z=sol.x
   assert abs(M.fold(z,D)).max()<1e-9
   x=M.state(z[:P],z[P],D);N,R=x[:P],x[P:];t=float(z[P]);J=M.jac(x,t,D);ev,vl,vr=eig(J,left=True,right=True);ix=np.argmin(abs(ev));q=vr[:,ix].real;q/=np.linalg.norm(q);p=vl[:,ix].real;p/=p@q;alpha=float(p@np.r_[-N,np.zeros(P)]);periph=R*N*N;periph[core]=0
   addN=-p[:P]*periph/alpha;addR=p[P:]*periph/alpha;dn=float(addN.sum());dr=float(addR.sum())
   assert x.min()>0 and abs(ev[ix])<1e-7 and np.delete(ev,ix).real.max()<-1e-7
   rr=dict(case=ci,network_id=gid,DN=D,branch=bi,core=core,epsilon=float(eps),theta=t,derivative=dn+dr,population=dn,resource=dr,
    periphery_unweighted_production=float(periph.sum()),periphery_actual_production_fraction=float(eps*periph.sum()/(R[core]*N[core]**2+eps*periph.sum())),
    residual=float(abs(M.field(x,t,D)).max()),noncritical_alpha=float(np.delete(ev,ix).real.max()))
   records.append(rr);trajectory.append(rr);states.append(x);arrays[f'case{ci}_branch{bi}_eps{eps:.2f}_dN']=addN;arrays[f'case{ci}_branch{bi}_eps{eps:.2f}_dR']=addR
  assert abs(z[P]-goal)<1e-8,(gid,D,core,z[P],goal)
  ep=np.array([r['epsilon'] for r in trajectory]);Nint=float(np.trapezoid([r['population'] for r in trajectory],ep));Rint=float(np.trapezoid([r['resource'] for r in trajectory],ep));change=goal-pred['theta_closure'];err=Nint+Rint-change
  branch.append(dict(core=core,core_label=core+1,degree=float(A.sum(1)[core]),kappa=pred['theta_closure'],full_fold=goal,shift=change,
   first_order_fold=pred['theta_first_correction'],first_order_population=pred['population_return_contribution'],first_order_resource=pred['resource_competition_contribution'],
   integrated_population=Nint,integrated_resource=Rint,integral_error=err,
   periphery_production_fraction=trajectory[-1]['periphery_actual_production_fraction'],full_state=states[-1].tolist()))
  arrays[f'case{ci}_branch{bi}_states']=np.array(states);arrays[f'case{ci}_branch{bi}_theta']=np.array([r['theta'] for r in trajectory]);arrays[f'case{ci}_branch{bi}_eps']=ep
 a,b=branch;diff=np.array([r['theta'] for r in records if r['case']==ci and r['branch']==1])-np.array([r['theta'] for r in records if r['case']==ci and r['branch']==0]);cross=np.flatnonzero(diff>0)
 out.append(dict(case=ci,network_id=gid,sample_id=c['sample_id'],DN=D,regime=c['regime'],branches=branch,
  theory_margin=a['kappa']-b['kappa'],full_reversal=b['full_fold']-a['full_fold'],differential_shift=b['shift']-a['shift'],
  differential_population=b['integrated_population']-a['integrated_population'],differential_resource=b['integrated_resource']-a['integrated_resource'],
  first_order_reverses=b['first_order_fold']>a['first_order_fold'],first_crossing_epsilon_bracket=[max(0,(int(cross[0])-1)/100),int(cross[0])/100] if len(cross) else None))
 print(json.dumps({k:out[-1][k] for k in ['sample_id','DN','theory_margin','full_reversal','differential_population','differential_resource','first_order_reverses','first_crossing_epsilon_bracket']}),flush=True)
np.savez_compressed(H/'HOMOTOPY_STATES.npz',**arrays)
with (H/'HOMOTOPY.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
sources=[Path(__file__),ROOT/'Computation/campaigns/fig34_capacity_paths_20261009/structural/run_correction.py',B/'AUDIT.json']
(H/'RESULTS.json').write_text(json.dumps(dict(status='passed',cases=out,normalization='eps multiplies peripheral RN² in both population and resource equations; core reaction unchanged, DN and DR fixed; epsilon1 original model,0 exact capacity closure.',scope='Retrospective mechanism test of10 selected ranking reversals; not generalization of correction accuracy.',sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]),indent=2)+'\n')
