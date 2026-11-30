"""Read the exact archived fold of each selected graph/core/DN condition."""
from pathlib import Path
import json,csv,io,sys
import numpy as np
HERE=Path(__file__).resolve().parent;CORE=HERE.parents[2]
sys.path.insert(0,str(CORE/'code'));from data_access import Archive
ar=Archive();pre='Computation/campaigns/fig34_forest_accessibility_20261010/analysis/regime_path_feasibility_20261014/'
rows=[r for r in csv.DictReader(io.StringIO(ar.read(pre+'FOLD_CASES.csv').decode())) if r['observation_role']=='fifty']
assert len(rows)==376
cache={};arrays={};inputs=[]
for row in rows:
 gid=row['network_id'];d=float(row['DN']);c=int(row['core']);case=row['id']
 if gid not in cache:
  path=pre+'folds/'+gid;cache[gid]=(ar.json(path+'.json'),ar.numpy(path+'.npz'));arrays[gid]=cache[gid][1]['adjacency'].astype(float)
 meta,z=cache[gid];recs=[r for r in meta['records'] if r['target_core']==c and abs(r['target_DN']-d)<1e-12];assert len(recs)==1
 r=recs[0];assert r['accepted_fold'] and abs(r['theta_fold']-float(row['fold']))<1e-10
 x=z[f'core{c}_D{d:g}_fold'][:2*int(row['P'])];arrays[case]=x
 inputs.append(dict(case=case,network_id=gid,DN=d,core=c,P=int(row['P']),family=row['family'],theta_fold=r['theta_fold'],archived_capacity=float(row['kappa']),certification={k:r[k] for k in ['accepted_fold','ordinary_fold','transversely_stable','stable_witness_verified','normalform_a','normalform_b','reduced_fold_residual','reduced_theta_difference']},source=pre+'folds/'+gid+'.npz',source_sha256=ar.record(pre+'folds/'+gid+'.npz')['sha256']))
np.savez_compressed(HERE/'inputs.npz',**arrays)
(HERE/'INPUTS.json').write_text(json.dumps(inputs,indent=2));print('prepared',len(inputs),'folds',len(cache),'graphs')
