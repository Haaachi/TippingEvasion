"""Independent all-node capacity curves and reuse-only endpoint comparisons.

Writes only this analysis/capacity workpackage. No ODE, graph generation or fit.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import csv,json,hashlib,time
from collections import defaultdict,Counter
import numpy as np
import networkx as nx
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent;COMP=HERE.parents[3]
OLD=COMP/'campaigns/terminal_degree_tradeoff_20261010/data'
EXIT=COMP/'campaigns/nonlinear_exit_Dv1_20261008'
REPS=[('BA','BA_N16_2_r00'),('WS','WS_N16_0p5_r00'),('River','BearValley_SSN2_netID1'),('ER','ER_N16_None_r00')]
MODEL='cooperative_resource_Rn2_supply2_turnover1_v1'
STRICT_RTOL=1e-10;Q_RTOL=1e-6

def table(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def writejson(p,v):
 p=HERE/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def writecsv(p,rr):
 p=HERE/p;p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rr for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def flag(v):return v in (True,'True','1')
def val(x):return None if x in ('',None,'None') else float(x)
def ints(x):return ';'.join(map(str,np.asarray(x,dtype=int).tolist()))
def signature(A):return hashlib.sha256(np.asarray(A,dtype=np.uint8).tobytes()).hexdigest()
def pct(k):
 return (rankdata(k,method='average')-1)/(len(k)-1) if len(k)>1 else np.full(1,.5)
def summaries(x):
 x=np.asarray(list(x),float)
 if not len(x):return dict(n=0,mean=None,median=None,q25=None,q75=None)
 return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)))

def orbits(A):
 """Exact root-preserving VF2 tests, prepartitioned only by exact WL colours."""
 G=nx.from_numpy_array(A);n=len(A);col=np.asarray(A.sum(1),int)
 for _ in range(n):
  sig=[(int(col[i]),tuple(sorted(int(col[j]) for j in G.neighbors(i)))) for i in range(n)]
  unique={s:i for i,s in enumerate(sorted(set(sig)))};new=np.array([unique[s] for s in sig])
  if all((col[:,None]==col[None,:]).ravel()==(new[:,None]==new[None,:]).ravel()):col=new;break
  col=new
 orbit=np.full(n,-1,int);tests=0;classes=[];witnesses=[]
 for r in range(n):
  if orbit[r]>=0:continue
  members=[r];orb=len(classes);orbit[r]=orb
  for j in range(r+1,n):
   if orbit[j]>=0 or col[j]!=col[r]:continue
   H=G.copy();J=G.copy();nx.set_node_attributes(H,0,'root');nx.set_node_attributes(J,0,'root');H.nodes[r]['root']=1;J.nodes[j]['root']=1
   matcher=nx.algorithms.isomorphism.GraphMatcher(H,J,node_match=nx.algorithms.isomorphism.categorical_node_match('root',0));tests+=1
   if matcher.is_isomorphic():
    perm=[int(matcher.mapping[i]) for i in range(n)];assert np.array_equal(A,A[np.ix_(perm,perm)])
    orbit[j]=orb;members.append(j);witnesses.append(dict(from_node=r,to_node=j,permutation=perm))
  classes.append(members)
 return orbit,dict(method='exact rooted VF2 after exact WL prepartition',classes=classes,n_classes=len(classes),tests=tests,witnesses=witnesses)

def all_capacity(lam,U,s,ds):
 """Positive rank-one eigenvalue from the spectral secular equation."""
 n=len(s);w=U*U;D=ds[:,None,None]*lam[None,None,:]
 lo=np.broadcast_to(s[None,:]/n,(len(ds),n)).copy();hi=np.broadcast_to(s,(len(ds),n)).copy()
 for _ in range(58):
  mid=(lo+hi)/2
  rhs=s[None,:]*np.sum(w[None,:,:]/(mid[:,:,None]+D),axis=2)
  lo=np.where(rhs>1,mid,lo);hi=np.where(rhs<=1,mid,hi)
 kap=(lo+hi)/2;kap[ds==0]=s
 residual=s[None,:]*np.sum(w[None,:,:]/(kap[:,:,None]+D),axis=2)-1
 return kap,float(abs(residual).max())


def main():
 tic=time.monotonic();plan=json.loads((EXIT/'PLAN.json').read_text());assert plan['model_id']==MODEL and plan['Dv']==1
 gi=table(OLD/'GRAPH_INDEX.csv');assert len(gi)==97
 nr=table(OLD/'NETWORK_ROWS.csv');hr=table(OLD/'HISTORY_ROWS.csv');rawh={r['history_id']:r for r in table(EXIT/'analysis/HISTORY_ENDPOINTS.csv')}
 jobs={r['history_id']:r for r in plan['jobs']};bank=dict(np.load(EXIT/'analysis/TERMINAL_STATES.npz'))
 ds=np.unique(np.r_[np.linspace(0,.4,801),np.asarray(plan['Du_values'])]);ds.sort();dlookup={round(float(d),12):i for i,d in enumerate(ds)}
 labels={r['representative_label']:r['network_id'] for r in gi};representatives=[]
 for family,label in REPS:
  assert label in labels
  representatives.append(dict(family=family,sample_id=label,network_id=labels[label],selection='prespecified label, not endpoint performance',
    curve_file=f"graphs/{labels[label]}.npz"))
 writejson('DESIGN.json',dict(schema='independent-all-node-capacity.v1',model_id=MODEL,DR=1,transport='fixed-per-edge raw symmetric combinatorial L',
  theory='kappa_i(DN)=lambda_max(s_i e_i e_i^T-DN L), s_i=[(I+L)^-1_ii]^-1/2',
  interpretation='single-production-core prediction; not a full-model upper bound, stability test or observed endpoint',
  DN_dense=[0,.4,801],DN_actual=plan['Du_values'],DN_union=ds.tolist(),capacity_initialized_from_observed_endpoints=False,
  near_tie_relative_thresholds=[.001,.01],exact_tie=dict(rtol=STRICT_RTOL,atol=1e-12),q_tie=dict(rtol=Q_RTOL,atol='1e-10*sum(q)'),
  degree_percentile='(average ascending rank - 1)/(N - 1); all-equal degree ->0.5',
  representatives=representatives,source_protocol_id=plan['protocol_id'],source_protocol=plan['protocol'],
  budget_scope='old random graphs have1history; lattice and river have10; retain n per row and never relabel1as10',
  files=[source(p) for p in [OLD/'GRAPH_INDEX.csv',OLD/'NETWORK_ROWS.csv',OLD/'HISTORY_ROWS.csv',EXIT/'PLAN.json',EXIT/'analysis/HISTORY_ENDPOINTS.csv',EXIT/'analysis/TERMINAL_STATES.npz',Path(__file__)]],
  no_ODE=True,no_parameter_fit=True,no_new_graphs=True))
 graphs={};metadata=[];node_rows=[];curve_checks=[];oldpred={}
 for r in table(EXIT/'analysis/NODE_PREDICTIONS.csv'):
  oldpred[(r['network_id'],round(float(r['D_N']),12),int(r['node_id']))]=float(r['kappa_capacity'])
 for idx,row in enumerate(gi):
  netid=row['network_id'];p=COMP/row['graph_path'];A=np.load(p)['adjacency'].astype(float);n=len(A);k=A.sum(1);L=np.diag(k)-A;G=np.linalg.solve(np.eye(n)+L,np.eye(n));s=np.diag(G)**-.5
  assert signature(A)==row['adjacency_sha256'];assert np.all(A==A.T) and nx.is_connected(nx.from_numpy_array(A))
  lam,U=np.linalg.eigh(L);assert abs(lam[0])<1e-10;lam[0]=0
  kap,res=all_capacity(lam,U,s,ds);maximum=kap.max(1);wins=np.isclose(kap,maximum[:,None],rtol=STRICT_RTOL,atol=1e-12)
  near001=kap>=maximum[:,None]*(1-.001);near01=kap>=maximum[:,None]*(1-.01)
  degreepct=pct(k);orbit,orbitinfo=orbits(A);graph=nx.from_numpy_array(A)
  eta=(s*s-1)/k;A2=A@A;A3=A2@A;A4=A2@A2
  # Populated arrays are only finite graph predictions; no state values enter.
  path=HERE/f'graphs/{netid}.npz';path.parent.mkdir(exist_ok=True)
  winner_pct=np.sum(wins*degreepct[None,:],axis=1)/wins.sum(1)
  np.savez_compressed(path,DN=ds,kappa=kap,kappa_max=maximum,argmax_mask=wins,nearmax_0p1pct_mask=near001,nearmax_1pct_mask=near01,
    winner_degree_percentile=winner_pct,winner_degree_min=np.where(wins,k[None,:],np.inf).min(1),
    winner_degree_max=np.where(wins,k[None,:],-np.inf).max(1),degree=k,degree_percentile=degreepct,s=s,eta=eta,forest_diagonal=np.diag(G),
    laplacian_eigenvalues=lam,node=np.arange(n),automorphism_orbit=orbit)
  directerr=0.;oldmaxerr=0.;automerr=0
  for oi in np.unique(orbit):automerr=max(automerr,float(np.ptp(kap[:,orbit==oi],axis=1).max()))
  for d in [0,.001,.03,.1,.2,.4]:
   j=dlookup[round(d,12)]
   for core in sorted(set([0,n-1,int(np.argmax(k)),int(np.argmin(k)),int(np.argmax(kap[j]))])):
    B=-d*L.copy();B[core,core]+=s[core];directerr=max(directerr,abs(float(np.linalg.eigvalsh(B)[-1])-kap[j,core]))
  for d in plan['Du_values']:
   j=dlookup[round(d,12)]
   for core in range(n):oldmaxerr=max(oldmaxerr,abs(kap[j,core]-oldpred[(netid,round(d,12),core)]))
  assert directerr<2e-11 and oldmaxerr<2e-10 and automerr<2e-11 and res<1e-10
  assert np.all(np.diff(kap,axis=0)<2e-10)
  neighbor=nx.average_neighbor_degree(graph);tri=nx.triangles(graph);clust=nx.clustering(graph);coreness=nx.core_number(graph)
  samplepath=COMP/'networks'/netid/'samples'/f"{row['representative_label']}.json"
  sample=json.loads(samplepath.read_text()) if samplepath.exists() else {}
  if not sample:raise RuntimeError('missing representative sample provenance')
  struct=[]
  for i in range(n):
   ee=np.array([j for j in range(n) if j!=i]);a=A[ee,i];h=1+k[ee];B=A[np.ix_(ee,ee)];u=a/h;terms=[]
   for order in range(3):terms.append(float(a@u));u=(B@u)/h
   rr=dict(network_id=netid,sample_id=row['representative_label'],node=i,node_label=i+1,degree=int(k[i]),degree_percentile=float(degreepct[i]),
      orbit=int(orbit[i]),orbit_size=int(np.sum(orbit==orbit[i])),s_i=float(s[i]),eta_i=float(eta[i]),forest_Gii=float(G[i,i]),
      resource_return_exact=float(1+k[i]-1/G[i,i]),return_2edges=terms[0],return_3edges=terms[1],return_4edges=terms[2],
      A2_ii=float(A2[i,i]),A3_ii=float(A3[i,i]),A4_ii=float(A4[i,i]),neighbor_degree_mean=float(neighbor[i]),triangles=int(tri[i]),clustering=float(clust[i]),k_core=int(coreness[i]))
   struct.append(rr);node_rows.append(rr)
  g=dict(A=A,L=L,G=G,s=s,kap=kap,max=maximum,wins=wins,near001=near001,near01=near01,k=k,pct=degreepct,orbit=orbit,
    source_path=p,representative=row['representative_label'],n=n,regular=bool(np.ptp(k)==0))
  graphs[netid]=g
  m=dict(network_id=netid,representative_label=row['representative_label'],sample_labels=row['sample_labels'].split(';'),N=n,E=int(A.sum()/2),
    regular=g['regular'],family=sample.get('family'),parameter=sample.get('parameter'),generation=sample.get('generation'),
    sample_provenance=sample,source_graph=source(p),source_sample=source(samplepath),curve_file=f'graphs/{netid}.npz',automorphisms=orbitinfo,
    nodes=struct,eigenvalues=lam.tolist(),secular_residual=res,direct_eigenvalue_error=directerr,existing_prediction_error=oldmaxerr,
    symmetry_capacity_error=automerr)
  metadata.append(m);curve_checks.append(dict(network_id=netid,secular=res,direct=directerr,existing=oldmaxerr,automorphism=automerr))
  if (idx+1)%20==0:print('graph curves',idx+1,'of',len(gi),'elapsed',round(time.monotonic()-tic,1),flush=True)
 writejson('GRAPH_METADATA.json',dict(graphs=metadata,representatives=representatives,DN=ds.tolist(),node_indexing='zero-based; display label=node+1'))
 writecsv('NODE_STRUCTURAL_SIGNATURES.csv',node_rows)

 # Actual endpoint fields are re-read from saved states, never copied from theory tags.
 def compare(r,finite_field):
  g=graphs[r['network_id']];d=float(r['DN']);j=dlookup[round(d,12)];cap=g['kap'][j];maxcap=float(g['max'][j]);win=np.flatnonzero(g['wins'][j]);near001=np.flatnonzero(g['near001'][j]);near01=np.flatnonzero(g['near01'][j]);n=g['n']
  out=dict(network_id=r['network_id'],sample_id=r['sample_id'],family=r['family'],parameter=r['parameter'],DN=d,DR=1,N=n,
    primary_label=flag(r['primary_label']),regular=g['regular'],finite=flag(r[finite_field]),
    theta_lower=val(r['theta_lower']),theta_upper=val(r['theta_upper']),predicted_capacity_max=maxcap,predicted_nodes=ints(win),
    predicted_orbits=ints(np.unique(g['orbit'][win])),predicted_degree_mean=float(g['k'][win].mean()),
    predicted_degree_percentile_mean=float(g['pct'][win].mean()),predicted_degree_percentile_min=float(g['pct'][win].min()),predicted_degree_percentile_max=float(g['pct'][win].max()),
    predicted_near0p1pct_nodes=ints(near001),predicted_near1pct_nodes=ints(near01))
  history=r.get('history_id') or r.get('winner_history_id');rh=rawh.get(history)
  if not rh or not rh['terminal_bank']:return out
  state=bank[rh['terminal_bank']][int(rh['terminal_bank_index'])];N,R=state[:n],state[n:];q=R*N*N;assert q.sum()>0
  qnodes=np.flatnonzero(np.isclose(q,q.max(),rtol=Q_RTOL,atol=1e-10*q.sum()));nnodes=np.flatnonzero(np.isclose(N,N.max(),rtol=Q_RTOL,atol=1e-10*N.sum()))
  assert int(rh['core']) in qnodes and abs(float(rh['core_production_share'])-q.max()/q.sum())<1e-10
  observed_orbit=g['orbit'][qnodes];winorbit=np.unique(g['orbit'][win]);ov=np.isin(qnodes,win)
  lower=out['theta_lower'];upper=out['theta_upper'];bd=None
  if out['finite'] and lower is not None and upper is not None:bd=maxcap-lower if maxcap<lower else maxcap-upper if maxcap>upper else 0.
  out.update(history_id=history,protocol_id=jobs[history]['protocol_id'],noise_index=int(jobs[history]['noise_index']),seed=int(jobs[history]['seed']),
    terminal_bank=rh['terminal_bank'],terminal_bank_index=int(rh['terminal_bank_index']),observed_qmax_nodes=ints(qnodes),
    observed_abundance_max_nodes=ints(nnodes),production_and_abundance_max_set_equal=bool(set(qnodes)==set(nnodes)),
    observed_qmax_orbits=ints(np.unique(observed_orbit)),production_concentration=float(q.max()/q.sum()),effective_production_cores=float(q.sum()**2/(q@q)),
    observed_degree_mean=float(g['k'][qnodes].mean()),observed_degree_min=int(g['k'][qnodes].min()),observed_degree_max=int(g['k'][qnodes].max()),
    observed_degree_percentile_mean=float(g['pct'][qnodes].mean()),observed_degree_percentile_min=float(g['pct'][qnodes].min()),observed_degree_percentile_max=float(g['pct'][qnodes].max()),
    core_capacity_mean=float(cap[qnodes].mean()),capacity_best_observed_core=float(cap[qnodes].max()),
    top_node_hit_any=bool(np.any(ov)),top_node_hit_all=bool(np.all(ov)),top_node_hit_fraction=float(ov.mean()),
    automorphism_hit_any=bool(np.any(np.isin(observed_orbit,winorbit))),automorphism_hit_fraction=float(np.mean(np.isin(observed_orbit,winorbit))),
    near0p1pct_hit_any=bool(np.any(np.isin(qnodes,near001))),near1pct_hit_any=bool(np.any(np.isin(qnodes,near01))),
    capacity_gap_best_observed=maxcap-float(cap[qnodes].max()),capacity_relative_gap_best_observed=(maxcap-float(cap[qnodes].max()))/maxcap,
    theory_minus_observed_lower=maxcap-lower if lower is not None else None,
    theory_signed_distance_to_bracket=bd,relative_bracket_distance=bd/lower if bd is not None else None,
    total_population=float(N.sum()),total_resource=float(R.sum()),raw_state_source=source(EXIT/'analysis/TERMINAL_STATES.npz')['path'])
  return out

 comparisons=[];hcomparisons=[]
 for r in nr:
  out=compare(r,'finite_pattern_max')
  for key in ['winner_history_id','n_histories','expected_histories','n_pattern_histories','n_unresolved','n_censored','complete_fates','no_pattern']:
   out[key]=r[key]
  comparisons.append(out)
 for r in hr:
  out=compare(r,'finite_pattern_endpoint')
  for key in ['history_id','status','has_pattern','pattern_is_last_living','noise_index','seed']:out[key]=r[key]
  hcomparisons.append(out)
 writecsv('ACTUAL_NETWORK_COMPARISON.csv',comparisons);writecsv('HISTORY_COMPARISON.csv',hcomparisons)
 primary=[r for r in comparisons if r['primary_label']];assert len(primary)==97*len(plan['Du_values'])
 families=['ALL']+sorted(set(r['family'] for r in primary));summary=[]
 for d in plan['Du_values']:
  for family in families:
   rows=[r for r in primary if r['DN']==d and (family=='ALL' or r['family']==family)]
   for filtername,filt in [('all',lambda r:True),('nonregular',lambda r:not r['regular']),('nonregular_Cq090',lambda r:not r['regular'] and r.get('production_concentration',0)>=.9),('nonregular_Cq095',lambda r:not r['regular'] and r.get('production_concentration',0)>=.95)]:
    finite=[r for r in rows if r['finite'] and filt(r)]
    rr=dict(DN=d,family=family,subset=filtername,n_graphs_available=len(rows),n_finite=len(finite),
      n_one_history=sum(int(r['expected_histories'])==1 for r in finite),n_ten_histories=sum(int(r['expected_histories'])==10 for r in finite))
    for key in ['top_node_hit_any','automorphism_hit_any','near0p1pct_hit_any','near1pct_hit_any']:
     rr[key]=float(np.mean([r[key] for r in finite])) if finite else None
    for key in ['observed_degree_percentile_mean','predicted_degree_percentile_mean','capacity_relative_gap_best_observed','relative_bracket_distance','theta_lower','predicted_capacity_max']:
     for name,value in summaries(r[key] for r in finite if r.get(key) is not None).items():rr[key+'_'+name]=value
    rr['bracket_contains_theory_fraction']=float(np.mean([r['theory_signed_distance_to_bracket']==0 for r in finite])) if finite else None
    summary.append(rr)
 writecsv('DN_COMPARISON_SUMMARY.csv',summary)
 # Equal graph sampling, all curves, independent of survival selection for Figure3e.
 theoretical=[]
 for j,d in enumerate(ds):
  for family in families:
   selected=[g for g in metadata if family=='ALL' or g['family']==family]
   for include_regular in [False,True]:
    used=[g for g in selected if include_regular or not g['regular']]
    pp=[];low=[];high=[]
    for gm in used:
     g=graphs[gm['network_id']];win=g['wins'][j];pp.append(float(g['pct'][win].mean()));low.append(float(g['pct'][win].min()));high.append(float(g['pct'][win].max()))
    rr=dict(DN=float(d),family=family,include_regular=include_regular,n_graphs=len(used),**summaries(pp));theoretical.append(rr)
 writecsv('THEORETICAL_DEGREE_PERCENTILE.csv',theoretical)
 # Reuse existing full-model folds only on the exact same registered BA graph.
 oldfold=COMP/'campaigns/fig34_capacity_paths_20261009/analysis/ba_node_capacity_20261010'
 fullfold=[]
 if oldfold.exists():
  vf=json.loads((oldfold/'VALIDATION.json').read_text());valid={(r['core'],r['DN']):r for r in vf['rows']}
  g=graphs['net_58840dc852711390069d']
  for p in sorted(oldfold.glob('fold_node_*.json')):
   for idx,r in enumerate(json.loads(p.read_text())['records']):
    v=valid[r['core'],r['DN']]
    if not v['display']:continue
    d=r['DN'];j=dlookup[round(d,12)];fullfold.append(dict(network_id='net_58840dc852711390069d',node=r['core'],DN=d,DR=1,
      theta_fold=r['theta_fold'],kappa=float(g['kap'][j,r['core']]),other_unstable=v['other_unstable'],
      is_stable_fold=v['other_unstable']==0,source_file=str(p),source_record_index=idx,source_sha256=sha(p),
      full_residual=r['full_residual'],critical_abs=r['critical_abs']))
 writecsv('EXISTING_FULL_FOLD_COMPARISON.csv',fullfold)
 repdata=[]
 for r in representatives:
  rows=[z for z in primary if z['network_id']==r['network_id']]
  repdata.append(dict(**r,actual=rows,folds=[z for z in fullfold if z['network_id']==r['network_id']]))
 writejson('REPRESENTATIVES.json',dict(representatives=repdata,DN=ds.tolist(),node_ids='zero-based; display +1'))
 manifest=dict(status='complete',graphs=97,curve_grid_points=len(ds),node_curves=sum(g['n'] for g in graphs.values()),
  actual_network_rows=len(comparisons),primary_network_rows=len(primary),history_rows=len(hcomparisons),existing_full_folds=len(fullfold),
  no_ODE=True,max_secular_residual=max(r['secular'] for r in curve_checks),max_direct_eigenvalue_error=max(r['direct'] for r in curve_checks),
  max_existing_prediction_error=max(r['existing'] for r in curve_checks),max_orbit_symmetry_error=max(r['automorphism'] for r in curve_checks),
  automorphism_orbits=sum(m['automorphisms']['n_classes'] for m in metadata),source_protocol_id=plan['protocol_id'],
  max_vs_endpoint_not_global_atlas=True,compute_seconds=time.monotonic()-tic,
  output_bytes=sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file()),
  note='Regular graphs retain percentile0.5; actual absent/no-pattern/censored rows have missing endpoints and never0. Source stochastic protocol is not a proven quasistatic limit.')
 writejson('SUMMARY.json',manifest);print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
