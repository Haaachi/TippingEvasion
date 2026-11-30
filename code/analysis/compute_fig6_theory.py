"""Finite-network onset envelopes and maximal single-patch refuge capacities.

Small deterministic spectral/steady-state calculations, no ODE histories.
Default input graphs are saved explicitly with node order and generator seeds.
Run: python code/analysis/compute_fig6_theory.py --output data/derived/figure6_theory
"""
from pathlib import Path
import argparse, json, hashlib, csv
import numpy as np
import networkx as nx
from scipy.optimize import brentq, root
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from model import equilibrium_resources, rhs, jacobian


def networks():
    return [
        ('path16','Path, 16',nx.path_graph(16),'left',dict(type='path',n=16)),
        ('cycle16','Cycle, 16',nx.cycle_graph(16),'left',dict(type='cycle',n=16)),
        ('grid9','Grid, 3 × 3',nx.grid_2d_graph(3,3),'left',dict(type='open_square_grid',shape=[3,3])),
        ('ba_tree16','BA tree, 16',nx.barabasi_albert_graph(16,1,seed=42),'left',dict(type='BA',n=16,m=1,seed=42)),
        ('star9','Star, 9',nx.star_graph(8),'right',dict(type='star',leaves=8)),
        ('complete16','Complete, 16',nx.complete_graph(16),'right',dict(type='complete',n=16)),
        ('ba16','BA, 16',nx.barabasi_albert_graph(16,3,seed=42),'right',dict(type='BA',n=16,m=3,seed=42)),
        ('er16','ER, 16',nx.erdos_renyi_graph(16,.5,seed=0),'right',dict(type='ER',n=16,p=.5,seed=0)),
    ]


def onset_modes(lam, dispersal):
    """Solve each exact homogeneous modal determinant-zero condition."""
    ans=np.full((len(dispersal),len(lam)-1),np.nan)
    residual=0.
    for j,l in enumerate(lam[1:]):
        ok=dispersal<=1/(2+l)+2e-15;d=dispersal[ok]
        lo=np.ones(len(d));hi=np.full(len(d),np.sqrt(1+l))
        for _ in range(65):
            n=(lo+hi)/2
            predicted=2*n*(1+l-n*n)/(l*(1+n*n)*(1+n*n+l))
            move=predicted>d;lo=np.where(move,n,lo);hi=np.where(move,hi,n)
        n=(lo+hi)/2;theta=2*n/(1+n*n);ans[ok,j]=theta
        r=2/(1+n*n)
        det=(2*r*n-theta-d*l)*(-1-n*n-l)+2*r*n**3
        residual=max(residual,float(np.max(abs(det))))
    return ans,residual


def capacities(s, lam, weights, dispersal):
    """Vectorized positive secular roots, one root per patch and dispersal."""
    ans=np.empty((len(dispersal),len(s)))
    for j,d in enumerate(dispersal):
        if d==0:ans[j]=s;continue
        lo=s/len(s)*.5;hi=s.copy()
        for _ in range(62):
            mid=(lo+hi)/2
            value=s*np.sum(weights/(mid[:,None]+d*lam[None,:]),axis=1)
            move=value>1;lo=np.where(move,mid,lo);hi=np.where(move,hi,mid)
        ans[j]=(lo+hi)/2
    return ans


def tied_max(v,atol=2e-10):
    return np.flatnonzero(v>=max(v)-atol).tolist()


def stable_witness(A, dt, dp, patch, s):
    """Verify one full-system equilibrium inside the predicted right-hand gap."""
    n=len(A);L=np.diag(A.sum(1))-A;I=np.eye(n)
    d=(dt+dp)/2
    k=np.linalg.eigvalsh(s*np.outer(I[patch],I[patch])-d*L)[-1]
    theta=1+.2*(k-1)
    H=np.linalg.inv(theta*I+d*L);disc=1-1/(s*H[patch,patch])**2
    assert disc>0
    q=s*s*(1+np.sqrt(disc));guess=q*H[:,patch]
    def fun(N):
        R=equilibrium_resources(N,L)
        return R*N*N-theta*N-d*L@N
    def jac(N):
        R=equilibrium_resources(N,L);B=I+L+np.diag(N*N)
        return np.diag(2*R*N-theta)-d*L-np.diag(N*N)@np.linalg.solve(B,np.diag(2*R*N))
    sol=root(fun,guess,jac=jac,tol=1e-11)
    N=sol.x;R=equilibrium_resources(N,L);state=np.r_[N,R]
    res=float(max(abs(rhs(state,theta,d,L))));eig=np.linalg.eigvals(jacobian(state,theta,d,L))
    abscissa=float(max(eig.real))
    assert res<1e-9 and min(state)>0 and np.ptp(N)>.1 and abscissa<0 and d>dt and theta>1
    return dict(DN=float(d),theta=float(theta),N=N.tolist(),R=R.tolist(),
                residual=res,spectral_abscissa=abscissa,
                jacobian_eigenvalues=[[float(x.real),float(x.imag)] for x in eig],
                method='Algebraic Newton root with exact resource elimination; full 2M Jacobian stability.')


def evaluate(ident,title,g,side,generator):
    A=nx.to_numpy_array(g,dtype=float);n=len(A);L=np.diag(A.sum(1))-A
    lam,V=np.linalg.eigh(L);assert abs(lam[0])<1e-12 and lam[1]>0;lam[0]=0
    weights=V*V;Gcc=weights@(1/(1+lam));s=Gcc**-.5;dt=float(1/(2+lam[1]))
    tests=s*(weights@(1/(1+dt*lam)))
    cutoffs=np.array([brentq(lambda d:s[c]*np.dot(weights[c],1/(1+d*lam))-1,0,1,xtol=2e-14) for c in range(n)])
    dp=float(max(cutoffs));assert (dp<dt)==(side=='left')
    assert (max(tests)<1)==(side=='left')
    # Put both exact endpoint coordinates into the plotted grid.
    ds=np.unique(np.r_[0,np.linspace(0,.52,401),np.geomspace(1e-5,.52,161),dt,dp,cutoffs])
    cap=capacities(s,lam,weights,ds);upper=cap.max(axis=1)
    all_modes,onset_residual=onset_modes(lam,ds)
    valid=np.isfinite(all_modes).any(axis=1)
    onset=np.full(len(ds),np.nan);onset[valid]=np.nanmin(all_modes[valid],axis=1)
    selected_mode=np.zeros(len(ds),dtype=int)
    selected_mode[valid]=np.nanargmin(all_modes[valid],axis=1)+1
    dominant=[]
    for v in cap:dominant.append(tied_max(v))
    check=[]
    for d in [0,.03,.15,dt,dp,.5]:
        j=int(np.argmin(abs(ds-d)));dd=ds[j]
        for c in range(n):
            dense=np.linalg.eigvalsh(s[c]*np.outer(np.eye(n)[c],np.eye(n)[c])-dd*L)[-1]
            check.append(abs(dense-cap[j,c]))
    assert max(check)<2e-11 and onset_residual<2e-10
    assert abs(upper[np.argmin(abs(ds-dp))]-1)<1e-11
    identity_nodes=list(g.nodes());coords=nx.spring_layout(g,seed=7)
    if generator['type']=='path':coords={node:np.array([i/(n-1),0.]) for i,node in enumerate(g.nodes())}
    if generator['type'] in ['cycle','complete']:coords=nx.circular_layout(g)
    if generator['type']=='open_square_grid':coords={node:np.array(node,dtype=float) for node in g.nodes()}
    # Compact, precisely auditable selection changes; ties retained explicitly.
    transitions=[];previous=None
    for d,indices in zip(ds,dominant):
        ids=tuple(indices)
        if ids!=previous:transitions.append(dict(DN=float(d),patches_one_based=[i+1 for i in ids],degrees=[int(A.sum(1)[i]) for i in ids]));previous=ids
    final=tied_max(cutoffs);zero=tied_max(s)
    best_test=tied_max(tests)
    row=dict(id=ident,title=title,side=side,generator=generator,nodes=n,edges=int(A.sum()/2),
             node_order=[list(v) if isinstance(v,tuple) else int(v) for v in identity_nodes],
             adjacency=A.astype(int).tolist(),coordinates=[coords[v].tolist() for v in identity_nodes],
             degrees=A.sum(1).astype(int).tolist(),laplacian_eigenvalues=lam.tolist(),
             lambda2=float(lam[1]),lambda_max=float(lam[-1]),DT=dt,DP_hat=dp,
             DB=float(1/(1+np.sqrt(1+lam[1]))),gap=dp-dt,ordering_score=float(max(tests)),
             resource_support=s.tolist(),G_diagonal=Gcc.tolist(),patch_cutoffs=cutoffs.tolist(),
             ordering_score_by_patch=tests.tolist(),best_at_DT=[i+1 for i in best_test],
             best_at_zero=[i+1 for i in zero],best_at_cutoff=[i+1 for i in final],
             best_cutoff_degrees=[int(A.sum(1)[i]) for i in final],selection_transitions=transitions,
             max_direct_eigenvalue_error=float(max(check)),max_modal_determinant_residual=onset_residual)
    if side=='right':row['stable_witness']=stable_witness(A,dt,dp,final[0],s[final[0]])
    arrays=dict(adjacency=A,eigenvalues=lam,eigenvectors=V,DN=ds,capacity_by_patch=cap,
                capacity_envelope=upper,onset_by_mode=all_modes,onset_envelope=onset,
                onset_mode_index=selected_mode,resource_support=s,patch_cutoffs=cutoffs)
    return row,arrays


def mechanism_checks():
    """Closed-form resolvents and controlled graph families, no stochastic sweep."""
    rows=[];err=0.
    for n in [5,8,9,16,32,64]:
        for kind,g in [('path',nx.path_graph(n)),('cycle',nx.cycle_graph(n)),('star',nx.star_graph(n-1)),('complete',nx.complete_graph(n))]:
            A=nx.to_numpy_array(g);L=np.diag(A.sum(1))-A;lam,V=np.linalg.eigh(L);lam[0]=0;weights=V*V
            s=(weights@(1/(1+lam)))**-.5;dt=float(1/(2+lam[1]))
            dp=max(brentq(lambda d:s[c]*np.dot(weights[c],1/(1+d*lam))-1,0,1) for c in range(n))
            if kind=='complete':
                ss=np.sqrt((n+1)/2);exact=(ss-1)/(n-ss);err=max(err,abs(dp-exact))
            if kind=='star':
                for t in [0,.1,1]:
                    hub=(1+t)/(1+n*t)
                    leaf=1/n+(n-2)/(n-1)/(1+t)+1/(n*(n-1))/(1+n*t)
                    direct=np.diag(np.linalg.inv(np.eye(n)+t*L));err=max(err,abs(direct[0]-hub),max(abs(direct[1:]-leaf)))
            rows.append(dict(family=kind,n=n,lambda2=float(lam[1]),DT=dt,DP_hat=float(dp),gap=float(dp-dt)))
    assert err<1e-11
    return dict(size_series=rows,max_closed_form_error=err,
                cycle_large_M_DP=(np.sqrt(5)-1)/4,
                path_endpoint_large_M_DP=float(np.sqrt((1+np.sqrt(5))/2)*(np.sqrt((1+np.sqrt(5))/2)-1)),
                star_large_M_DP=float(np.sqrt(2)-1),star_DT=1/3)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    results=[]
    for spec in networks():
        row,arrays=evaluate(*spec);np.savez_compressed(out/(row['id']+'.npz'),**arrays);row['npz_sha256']=hashlib.sha256((out/(row['id']+'.npz')).read_bytes()).hexdigest();results.append(row)
        print(f"{row['id']}: DT={row['DT']:.9f}, DP_hat={row['DP_hat']:.9f}, score={row['ordering_score']:.9f}",flush=True)
    checks=mechanism_checks()
    # Graphs with the SAME M and lambda2 give opposite orderings.
    grid=next(x for x in results if x['id']=='grid9');star=next(x for x in results if x['id']=='star9')
    assert abs(grid['DT']-star['DT'])<1e-12 and grid['gap']<0<star['gap']
    report=dict(model='P=RN^2, h=2-R, DR=1; undirected unweighted combinatorial Laplacian; transport per edge.',
        theory='Exact homogeneous linear onset; equation (6) single-patch fold-capacity envelope.',
        scope='DP_hat is the single-patch prediction, not a measured/global stable-state boundary DP. Right examples additionally contain a verified full-system postfold equilibrium with DN>DT.',
        indexing='one-based patch numbers in JSON; zero-based columns in NPZ',
        software=dict(numpy=np.__version__,networkx=nx.__version__),graphs=results,mechanism_checks=checks)
    (out/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'THRESHOLDS.csv').open('w',newline='') as f:
        fields=['id','nodes','edges','lambda2','DT','DP_hat','gap','ordering_score','best_at_zero','best_at_cutoff','best_cutoff_degrees'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in results)
    print('All direct spectral, closed-form, endpoint and stability checks passed.',flush=True)

if __name__=='__main__':main()
