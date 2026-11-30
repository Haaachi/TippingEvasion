"""4 total nodes, 3 leaves; DR=1. Algebraic branch-fold continuation, no ODE."""
from pathlib import Path
import json,csv,sys,io,hashlib
import numpy as np
from scipy.optimize import root,brentq
from scipy.linalg import eig

HERE=Path(__file__).resolve().parent;CORE=HERE.parents[1]
A=np.zeros((4,4));A[0,1:]=1;A[1:,0]=1;L=np.diag(A.sum(1))-A
G=np.linalg.inv(np.eye(4)+L);s=np.diag(G)**-.5

def resources(n):return np.linalg.solve(np.eye(4)+L+np.diag(n*n),np.full(4,2.))
def field(n,t,d):return resources(n)*n*n-t*n-d*L@n
def reduced_jac(n,t,d):
    R=resources(n);B=np.eye(4)+L+np.diag(n*n)
    return np.diag(2*R*n-t)-d*L-np.diag(n*n)@np.linalg.solve(B,np.diag(2*n*R))
def full_jac(n,t,d):
    R=resources(n)
    return np.block([[np.diag(2*R*n-t)-d*L,np.diag(n*n)],[-np.diag(2*R*n),-np.diag(1+n*n)-L]])
def fold_eq(z,d):
    n,t,v=z[:4],z[4],z[5:]
    return np.r_[field(n,t,d),reduced_jac(n,t,d)@v,v@v-1]
def capacity(d,core):
    Q=-d*L.copy();Q[core,core]+=s[core]
    return np.linalg.eigvalsh(Q)[-1]
def onset(d,l):
    if d>=1/(2+l):return None
    q=l if d==0 else brentq(lambda q:2*np.sqrt(1+q)*(l-q)/(l*(2+q)*(2+q+l))-d,0,l,xtol=1e-14)
    return 2*np.sqrt(1+q)/(2+q)
def writecsv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    source='Computation/campaigns/paper_closure_12h_20261014/analysis/star_size_theory/CURVES.csv'
    sys.path.insert(0,str(CORE/'code'));from data_access import Archive
    archive=Archive(CORE);raw=archive.read(source);old=list(csv.DictReader(io.StringIO(raw.decode())));archive.close()
    errors=[]
    for r in old:
        if r['M']!='4':continue
        d=float(r['DN'])
        if r['quantity']=='capacity_estimate':pred=max(capacity(d,0),capacity(d,1))
        else:pred=min(x for l in [1,4] if (x:=onset(d,l)) is not None)
        errors.append(abs(pred-float(r['theta'])))
    dc=brentq(lambda d:max(capacity(d,0),capacity(d,1))-1,.3,.5)
    b=7.;q=8/(np.sqrt(b*b+16)+b);ts=2*np.sqrt(1+q)/(2+q);ds=ts/(7+q)
    selected=[0,.01,.1,.2,.25,.3,.32,.33,1/3,.34,.35,.36,.4]
    grid=sorted(set(np.linspace(0,.4,201))|set(selected)|{dc,ds})
    curves=[]
    for d in grid:
        a,b=onset(d,1),onset(d,4);valid=[v for v in [a,b] if v is not None]
        curves.append(dict(DN=float(d),leaf_onset=a,hub_onset=b,first_onset=min(valid) if valid else None,
                           hub_capacity=capacity(d,0),leaf_capacity=capacity(d,1)))
    writecsv('ENTRY_CAPACITY.csv',curves)
    rows=[];statebank=[];failures=[]
    for core,label in [(0,'hub'),(1,'single_leaf')]:
        n=np.zeros(4);n[core]=s[core];v=np.eye(4)[core];z=np.r_[n,s[core],v]
        for d in grid:
            sol=root(fold_eq,z,args=(d,),tol=1e-10)
            err=float(max(abs(fold_eq(sol.x,d))))
            if err>1e-8:
                failures.append(dict(core=label,DN=d,residual=err,message=sol.message));break
            if np.linalg.norm(sol.x-z)>1:
                failures.append(dict(core=label,DN=d,residual=err,message='branch step too large; stopped'));break
            z=sol.x;n,t=z[:4],float(z[4]);R=resources(n);J=full_jac(n,t,d)
            ev,vl,vr=eig(J,left=True,right=True);iz=np.argmin(abs(ev));u=vr[:,iz].real;u/=np.linalg.norm(u);w=vl[:,iz].real;w/=w@u
            others=np.delete(ev,iz);a=float(w@np.r_[-n,np.zeros(4)]);q2=2*R*u[:4]**2+4*n*u[:4]*u[4:];b=float(.5*w@np.r_[q2,-q2])
            physical=bool(n.min()>-1e-9 and R.min()>0)
            row=dict(core=label,DN=float(d),theta_fold=t,residual=err,zero_abs=float(abs(ev[iz])),
                     noncritical_alpha=float(others.real.max()),normalform_a=a,normalform_b=b,
                     physical=physical,stable_other_directions=bool(others.real.max()<-1e-7),
                     ordinary_fold=bool(abs(a)>1e-7 and abs(b)>1e-7 and sum(abs(ev)<1e-6)==1))
            rows.append(row);statebank.append(row|dict(N=n.tolist(),R=R.tolist()))
        print(label,'last',rows[-1],flush=True)
    writecsv('FULL_FOLDS.csv',rows);(HERE/'FOLD_STATES.json').write_text(json.dumps(statebank,indent=2))
    near=min((x for x in statebank if x['core']=='single_leaf'),key=lambda x:abs(x['DN']-.36))
    n=np.array(near['N']);_,vectors=np.linalg.eigh(reduced_jac(n,near['theta_fold'],near['DN']).T@reduced_jac(n,near['theta_fold'],near['DN']))
    def crossing_eq(z):
        n,d,v=z[:4],z[4],z[5:]
        return np.r_[field(n,1.,d),reduced_jac(n,1.,d)@v,v@v-1]
    sol=root(crossing_eq,np.r_[n,near['DN'],vectors[:,0]],tol=1e-11)
    assert max(abs(crossing_eq(sol.x)))<1e-9
    dleaf=float(sol.x[4]);ev=np.linalg.eigvals(full_jac(sol.x[:4],1.,dleaf));iz=np.argmin(abs(ev))
    crossing=dict(DN=dleaf,theta=1.,N=sol.x[:4].tolist(),R=resources(sol.x[:4]).tolist(),
                  residual=float(max(abs(crossing_eq(sol.x)))),zero_abs=float(abs(ev[iz])),noncritical_alpha=float(np.delete(ev,iz).real.max()))
    # Correct nearby steady states on both fold sides; retain a full-system
    # stable witness above theta=1 without using an ODE trajectory.
    witnesses=[]
    for r in statebank:
        if r['core']!='single_leaf' or r['DN'] not in selected or r['theta_fold']<=1:continue
        nf=np.array(r['N']);t=r['theta_fold']-min(1e-5,(r['theta_fold']-1)/2);Jr=reduced_jac(nf,r['theta_fold'],r['DN'])
        vals,vec=np.linalg.eig(Jr);v=vec[:,np.argmin(abs(vals))].real;v/=np.linalg.norm(v)
        candidates=[]
        for sign in [-1,1]:
            ss=root(lambda n:field(n,t,r['DN']),nf+sign*.02*v,tol=1e-11);N=ss.x;R=resources(N)
            residual=float(max(abs(field(N,t,r['DN']))));alpha=float(np.linalg.eigvals(full_jac(N,t,r['DN'])).real.max())
            if residual<1e-9 and alpha<-1e-7 and N.min()>-1e-10 and R.min()>0:
                candidates.append(dict(DN=r['DN'],theta=t,N=N.tolist(),R=R.tolist(),residual=residual,alpha=alpha))
        assert candidates,('No stable witness',r['DN'])
        witnesses.append(candidates[0])
    (HERE/'STABLE_WITNESSES.json').write_text(json.dumps(witnesses,indent=2))
    summary=dict(nodes=4,leaves=3,DR=1,model='RN^2; supply=2; unit undirected edges; unnormalized Laplacian',
                 laplacian_spectrum=[0,1,1,4],hub_resource_support=float(s[0]),leaf_resource_support=float(s[1]),
                 onset_mode_switch_DN=float(ds),onset_mode_switch_theta=float(ts),onset_cutoff_DN=1/3,
                 maximum_capacity_crosses_one_DN=float(dc),old_theory_source=source,source_sha256=hashlib.sha256(raw).hexdigest(),
                 full_leaf_fold_crosses_one=crossing,stable_witnesses_above_one=len(witnesses),
                 old_theory_checks=len(errors),max_old_theory_error=float(max(errors)),continuation_failures=failures,
                 scope='Two selected fold families continued algebraically; not an exhaustive branch census or observed noisy pathway.',ode_runs=0,
                 selected_curves=[r for r in curves if r['DN'] in selected],
                 selected_folds=[r for r in rows if r['DN'] in selected])
    assert max(errors)<1e-10
    (HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
