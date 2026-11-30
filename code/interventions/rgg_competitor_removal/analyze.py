"""Summarize every frozen arm, independently rechecking accepted-state residuals."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,csv,numpy as np
HERE=Path(__file__).resolve().parent
plan=json.loads((HERE/'FROZEN_PLAN.json').read_text());A=np.load(HERE/'network.npz')['adjacency'].astype(float);L=np.diag(A.sum(1))-A;p=len(A)
rows=[];comparisons=[]
for r in plan['routes']:
 for file in sorted((HERE/'results').glob(r['id']+'*/RESULT.json')):
  d=json.loads(file.read_text());z=np.load(file.parent/'TRAJECTORY.npz');j=d['last_accepted_living_index'];x=z['states'][j];q=x[:p]**2*x[p:]
  mask=(z['status']==2);mask[0]=False;N=z['states'][mask,:p];R=z['states'][mask,p:];th=z['theta'][mask]
  rr=np.concatenate([R*N*N-th[:,None]*N-.1*N@L.T,2-R-R*N*N-R@L.T],axis=1)
  residual=float(abs(rr).max());alphas=[v['spectral_abscissa'] for v in d['records'] if v['status']=='pattern' and not v['inherited_parent']]
  assert d['status']=='extinct' and residual<1.1e-9 and max(alphas)<-1e-8
  ix=np.flatnonzero((R[:,32]*N[:,32]-th)>1e-8);lastproducer=float(th[ix[-1]]) if len(ix) else None
  row=dict(route=r['id'],arm=d['intervention']['arm'],fraction=d['intervention']['fraction'],dose=d['intervention']['dose'],node_1based=d['intervention']['node_1based'],last_living_theta=d['endpoint_bracket'][0],extinct_theta=d['endpoint_bracket'][1],terminal_core_1based=int(np.argmax(q))+1,target_is_terminal=bool(np.argmax(q)==32),target_last_producer_theta=lastproducer,accepted_state_max_residual=residual,accepted_state_max_alpha=float(max(alphas)),after_hold_N33=float(z['states'][1,32]),after_hold_theta=float(z['theta'][1]),tag=file.parent.name)
  rows.append(row)
  if row['arm']=='none':
   old=np.load(HERE/(r['id']+'_input.npz'));errors=[]
   for k,tt in enumerate(z['theta']):
    if k<2 or z['status'][k]!=2:continue
    i=np.argmin(abs(old['theta']-tt));assert abs(old['theta'][i]-tt)<1e-9
    errors.append(np.max(abs(z['states'][k]-old['states'][i])))
   comparisons.append(dict(route=r['id'],max_state_difference_from_archived_continuation=float(max(errors)),endpoint=d['endpoint_bracket']))
assert len(rows)==26
with (HERE/'ALL_OUTCOMES.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summ=[]
for r in plan['routes']:
 rs=[q for q in rows if q['route']==r['id']];base=next(q for q in rs if q['arm']=='none');top=[q for q in rs if q['arm']=='rank1'];good=[q for q in top if q['target_is_terminal']];bad=[q for q in top if not q['target_is_terminal']]
 summ.append(dict(route=r['id'],pulse_theta=r['theta'],top_node_1based=r['top_0based']+1,control_node_1based=r['control_0based']+1,baseline_terminal=base['terminal_core_1based'],baseline_endpoint=base['last_living_theta'],rescued_endpoint=good[0]['last_living_theta'] if good else None,improvement=good[0]['last_living_theta']-base['last_living_theta'] if good else None,n_targeted_rescue=len(good),n_control_rescue=sum(q['target_is_terminal'] for q in rs if q['arm']=='lowrank'),tested_dose_threshold_bracket_fraction=[max(q['fraction'] for q in bad),min(q['fraction'] for q in good)] if good and bad else None,minimum_successful_tested_removal=min(q['dose'] for q in good) if good else None))
summary={'arms':len(rows),'routes':summ,'baseline_reproduction':comparisons,'max_equilibrium_residual':max(q['accepted_state_max_residual'] for q in rows),'max_stable_alpha':max(q['accepted_state_max_alpha'] for q in rows),'interpretation':'Finite one-off population removal. Rankings fixed before outcomes; matched absolute removal and inherited RNG streams. Extremal score comparison in two existing routes, not validation of the whole ranking or an infinitesimal-response theorem.'}
(HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
