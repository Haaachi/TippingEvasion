"""Read the completed campaign; compare first patterned and last living states.

No ODE is run and no source file is modified. Node order is preserved.
"""
from pathlib import Path
import csv, json, hashlib
from collections import Counter
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'data/derived/rgg_paths'
OUT.mkdir(parents=True,exist_ok=True)
CAMPAIGN=ROOT/'independent_analysis_gpt6Astra/rgg_DN_noise_forward_20261103'

def corr(a,b):
    a=a-a.mean(); b=b-b.mean()
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm>1e-16 else None

def stats(vals):
    a=np.asarray(vals,float)
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else None,
                median=float(np.median(a)),min=float(a.min()),max=float(a.max())) if len(a) else dict(n=0)

def main():
    meta=list(csv.DictReader((CAMPAIGN/'HISTORIES.csv').open()))
    with np.load(CAMPAIGN/'network.npz') as z:
        A=z['adjacency'].astype(float); xy=z['coordinates'].copy()
    assert np.array_equal(A,A.T) and np.all(np.diag(A)==0)
    n=len(A); deg=A.sum(1); L=np.diag(deg)-A
    rows=[]; ON=[]; END=[]; IDS=[]; track_ids=[]; track_ptr=[0]; track_theta=[]; track_corr=[]; track_status=[]; provenance=[]
    for m in meta:
        folder=CAMPAIGN/'results'/m['id']
        parts=[folder]+sorted(p for p in folder.glob('extension_*') if (p/'TRAJECTORY.npz').exists())
        arrays={key:[] for key in ['states','theta','status']}
        for j,p in enumerate(parts):
            f=p/'TRAJECTORY.npz'
            with np.load(f) as z:
                for k in arrays: arrays[k].append(z[k][0 if j==0 else 1:].copy())
            provenance.append({'id':m['id'],'file':str(f.relative_to(CAMPAIGN)), 'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
        X,th,st=(np.concatenate(arrays[k]) for k in ['states','theta','status'])
        living=np.flatnonzero(np.isin(st,[1,2])); patterned=np.flatnonzero(st==2)
        assert len(living)>0 and abs(th[living[-1]]-float(m['last_stable_theta']))<1e-12
        r={k:m[k] for k in ['id','DN','epsilon','epsilon_index','history','seed']}
        r.update(patterned=bool(len(patterned)),theta_end=float(th[living[-1]]),theta_onset=None,
                 relative_length=None,window_over_theta_H=None,postfold_extension=float(th[living[-1]]-1),
                 similarity=None,spearman_similarity=None,source_jaccard=None,
                 terminal_population_at_initial_sources=None,first_sources='',last_sources='',
                 terminal_patterned=bool(st[living[-1]]==2))
        if len(patterned):
            first=int(patterned[0]);last=int(living[-1]); a=X[first,:n];b=X[last,:n]
            assert st[last]==2
            src0=L@a>1e-8;src1=L@b>1e-8
            union=np.sum(src0|src1)
            r.update(theta_onset=float(th[first]),relative_length=float((th[last]-th[first])/th[last]),
                window_over_theta_H=float(th[last]-th[first]),similarity=corr(a,b),
                spearman_similarity=float(spearmanr(a,b).statistic),
                source_jaccard=float(np.sum(src0&src1)/union) if union else None,
                terminal_population_at_initial_sources=float(b[src0].sum()/b.sum()),
                first_sources=';'.join(map(str,np.flatnonzero(src0)+1)),
                last_sources=';'.join(map(str,np.flatnonzero(src1)+1)))
            r['first_source_count']=int(src0.sum());r['last_source_count']=int(src1.sum())
            r['onset_peak_node']=int(a.argmax()+1);r['terminal_peak_node']=int(b.argmax()+1)
            ON.append(X[first]);END.append(X[last]);IDS.append(m['id'])
            ix=np.flatnonzero((np.arange(len(th))>=first)&(st==2))
            track_ids.append(m['id']);track_theta.extend(th[ix]);track_corr.extend(corr(a,X[k,:n]) for k in ix)
            track_status.extend(st[ix]);track_ptr.append(len(track_theta))
        else:
            r.update(first_source_count=None,last_source_count=None,onset_peak_node=None,terminal_peak_node=None)
        rows.append(r)
    with (OUT/'RGG_PATH_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/'RGG_PATH_STATES.npz',ids=np.asarray(IDS),onset=np.asarray(ON),terminal=np.asarray(END),adjacency=A,coordinates=xy)
    np.savez_compressed(OUT/'RGG_SIMILARITY_PATHS.npz',ids=np.asarray(track_ids),indptr=np.asarray(track_ptr),theta=np.asarray(track_theta),correlation=np.asarray(track_corr))
    groups=[]
    for dn in sorted({float(r['DN']) for r in rows}):
        for eps in [None,1e-5,1e-4,1e-3,1e-2,1e-1]:
            rr=[r for r in rows if float(r['DN'])==dn and (eps is None or float(r['epsilon'])==eps)]
            pp=[r for r in rr if r['patterned']]
            groups.append(dict(DN=dn,epsilon=eps,n_histories=len(rr),n_patterns=len(pp),
                n_postfold=sum(r['theta_end']>1 for r in pp),
                similarity=stats([r['similarity'] for r in pp]),
                relative_length=stats([r['relative_length'] for r in pp]),
                terminal_population_at_initial_sources=stats([r['terminal_population_at_initial_sources'] for r in pp]),
                source_jaccard=stats([r['source_jaccard'] for r in pp]),
                theta_end=stats([r['theta_end'] for r in rr]),
                first_source_count=stats([r['first_source_count'] for r in pp]),
                last_source_count=stats([r['last_source_count'] for r in pp]),
                terminal_sources=dict(Counter(r['last_sources'] for r in pp))))
    summary=dict(n_histories=len(rows),n_patterned=sum(r['patterned'] for r in rows),
        n_without_stable_pattern=sum(not r['patterned'] for r in rows),
        n_postfold=sum(r['theta_end']>1 for r in rows if r['patterned']),groups=groups,
        definitions=dict(relative_length='(theta_end - theta_onset)/theta_end',
            similarity='Pearson correlation of node populations at first stable patterned and last stable living states',
            source='N_i > mean population of neighbors, threshold (L N)_i > 1e-8',
            note='At DN=0 the geometric contrast defines the high-side nodes, not a nonzero net population export. Seeds are paired across amplitudes; all histories use one graph.'))
    (OUT/'RGG_PATH_SUMMARY.json').write_text(json.dumps(summary,indent=2))
    (OUT/'RGG_SOURCE_HASHES.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2))
    for g in groups:
        if g['epsilon'] in [None,1e-5]:print(json.dumps(g))

if __name__=='__main__':main()
