"""Freeze competitor ranking and matched doses using only pre-intervention states."""
from pathlib import Path
import sys,json,hashlib,datetime
import numpy as np
HERE=Path(__file__).resolve().parent;CORE=HERE.parents[2]
sys.path.insert(0,str(CORE/'code'));from data_access import Archive
ar=Archive();npth='Computation/campaigns/spatial_proximity36_20261014/network.npz'
b=ar.read(npth);(HERE/'network.npz').write_bytes(b)
A=ar.numpy(npth)['adjacency'].astype(float);L=np.diag(A.sum(1))-A
eng='Computation/campaigns/fig34_forest_accessibility_20261010/compute/frozen_exit_engine.py'
(HERE/'frozen_exit_engine.py').write_bytes(ar.read(eng))
manifest={'created':datetime.datetime.now().isoformat(),'DN':.1,'DR':1,'target_1based':33,'network_sha256':hashlib.sha256(b).hexdigest(),'score':'2*Nc^2*H[c,j]*Rj*Nj-DN*A[c,j], H=(I+L+diag(N^2))^-1','selection':'largest versus smallest score among all other active production sources; equal absolute removals','doses_fraction_of_smaller_competitor':[.05,.1,.2,.4,.7,.95],'routes':[]}
for h in ['c1_h02','c1_h32']:
 p='Computation/campaigns/spatial_proximity36_20261014/histories/'+h
 z=ar.numpy(p+'.npz');m=ar.json(p+'.json');ts=z['theta'];N=z['states'][:,:36];R=z['states'][:,36:]
 act=R*N-ts[:,None]>1e-8;i=int(np.flatnonzero((ts[:-1]>1)&act[:-1,32]&~act[1:,32])[0]);n,r=N[i],R[i]
 H=np.linalg.inv(np.eye(36)+L+np.diag(n*n));score=2*n[32]**2*H[32]*r*n-.1*A[32]
 ix=np.flatnonzero(act[i]);ix=ix[ix!=32];ix=ix[np.argsort(score[ix])[::-1]];top,low=int(ix[0]),int(ix[-1]);scale=float(min(n[top],n[low]))
 rank=[dict(node_1based=int(j+1),N=float(n[j]),score=float(score[j]),adjacent=bool(A[32,j])) for j in ix]
 np.savez_compressed(HERE/(h+'_input.npz'),state=z['states'][i],theta=z['theta'],states=z['states'],status=z['status'])
 manifest['routes'].append(dict(id=h,theta=float(ts[i]),source_index=i,source_npz=p+'.npz',source_sha256=ar.record(p+'.npz')['sha256'],seed=m['seed'],rng_state=m['records'][i]['rng_state_after_perturbation'],protocol=m['protocol'],ranking=rank,top_0based=top,control_0based=low,dose_scale=scale,parent_record=m['records'][i]))
(HERE/'FROZEN_PLAN.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps([{k:r[k] for k in ['id','theta','top_0based','control_0based','dose_scale']} for r in manifest['routes']],indent=2))
