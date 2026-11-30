"""Algebraic continuation of the end-node single-core fold to DN=.4."""
from run import HERE, P, L, EYE, np, json, root
from scipy.linalg import eig


def resources(n):
    return np.linalg.solve(EYE+L+np.diag(n*n),np.full(P,2.))


def field(n,t,d):
    return resources(n)*n*n-t*n-d*L@n


def reduced_jac(n,t,d):
    r=resources(n)
    return (np.diag(2*r*n-t)-d*L-
            np.diag(n*n)@np.linalg.solve(EYE+L+np.diag(n*n),np.diag(2*n*r)))


def full_jac(n,t,d):
    r=resources(n)
    return np.block([[np.diag(2*r*n-t)-d*L,np.diag(n*n)],
                     [-np.diag(2*r*n),-np.diag(1+n*n)-L]])


def equations(z,d):
    n,t,v=z[:P],z[P],z[P+1:]
    return np.r_[field(n,t,d),reduced_jac(n,t,d)@v,v@v-1]


def main():
    support=np.diag(np.linalg.inv(EYE+L))**-.5
    n=np.zeros(P);n[0]=support[0]
    z=np.r_[n,support[0],EYE[0]]
    rows=[]
    for d in np.linspace(0,.4,201):
        sol=root(equations,z,args=(d,),tol=1e-11)
        residual=float(np.max(abs(equations(sol.x,d))))
        if residual>1e-9 or np.linalg.norm(sol.x-z)>1:
            raise RuntimeError((d,residual,sol.message))
        z=sol.x;n,t=z[:P],float(z[P]);r=resources(n)
        vals,vl,vr=eig(full_jac(n,t,d),left=True,right=True)
        idx=np.argmin(abs(vals));v=vr[:,idx].real;v/=np.linalg.norm(v)
        w=vl[:,idx].real;w/=w@v
        a=float(w@np.r_[-n,np.zeros(P)])
        q=2*r*v[:P]**2+4*n*v[:P]*v[P:]
        b=float(.5*w@np.r_[q,-q])
        rows.append(dict(DN=float(d),theta_fold=t,N=n.tolist(),R=r.tolist(),
                         residual=residual,zero_eigenvalue_abs=float(abs(vals[idx])),
                         noncritical_alpha=float(np.max(np.delete(vals,idx).real)),
                         normal_form_a=a,normal_form_b=b,
                         small_eigenvalue_count=int(sum(abs(vals)<1e-7))))
    final=rows[-1]
    n=np.array(final['N']);tf=final['theta_fold'];t=tf-1e-5
    vals,vec=np.linalg.eig(reduced_jac(n,tf,.4))
    v=vec[:,np.argmin(abs(vals))].real;v/=np.linalg.norm(v)
    nearby=[]
    for sign in [-1,1]:
        sol=root(lambda n:field(n,t,.4),n+sign*.02*v,tol=1e-11)
        if max(abs(field(sol.x,t,.4)))>1e-9:
            raise RuntimeError('No nearby equilibrium')
        nearby.append(dict(theta=t,N=sol.x.tolist(),R=resources(sol.x).tolist(),
                           residual=float(max(abs(field(sol.x,t,.4)))),
                           alpha=float(np.linalg.eigvals(full_jac(sol.x,t,.4)).real.max())))
    result=dict(core_node=1,scope='one continued end-core family; not an exhaustive atlas',
                fold=final,nearby_equilibria=nearby,continuation=rows)
    (HERE/'END_CORE_FOLD.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(fold=final,nearby_equilibria=nearby)),flush=True)


if __name__=='__main__':
    main()
