"""Fixed-DN pseudo-arclength continuation of selected path10 equilibrium families."""
from run import HERE, P, DN, L, np, json, root
from fold import resources,field,reduced_jac,full_jac


def constraint_matrix(z):
    return np.column_stack([reduced_jac(z[:P],z[P],DN),-z[:P]])


def tangent(z,previous=None):
    _,_,vh=np.linalg.svd(constraint_matrix(z),full_matrices=True)
    v=vh[-1]
    if previous is not None and v@previous<0:
        v=-v
    return v/np.linalg.norm(v)


def record(z):
    n,t=z[:P],float(z[P]);r=resources(n)
    eig=np.linalg.eigvals(full_jac(n,t,DN))
    return dict(theta=t,N=n.tolist(),R=r.tolist(),mean_N=float(n.mean()),max_N=float(n.max()),
                alpha=float(eig.real.max()),unstable_dimension=int(sum(eig.real>1e-8)),
                residual=float(max(abs(field(n,t,DN)))))


def trace(seed,direction,label,limit=3500):
    z=seed.copy();v=tangent(z,direction)
    rows=[record(z)];ds=.001
    stop='point_limit'
    for step in range(limit):
        contrast=np.linalg.norm(z[:P]-np.mean(z[:P]))
        ds=min(ds,.01,max(.000001,.10*contrast))
        ok=False
        for retry in range(14):
            prediction=z+ds*v
            def f(q):return np.r_[field(q[:P],q[P],DN),v@(q-prediction)]
            def j(q):return np.vstack([constraint_matrix(q),v])
            sol=root(f,prediction,jac=j,tol=1e-11)
            residual=max(abs(f(sol.x)))
            if residual<1e-10 and np.linalg.norm(sol.x-prediction)<2*ds:
                ok=True;break
            ds*=.5
        if not ok:
            stop='corrector_failed';break
        z=sol.x;v=tangent(z,v)
        rows.append(record(z))
        if min(z[:P])<-1e-7:
            stop='left_positive_states';break
        if z[P]<.82 or z[P]>1.025 or max(z[:P])>3.5:
            stop='plot_domain_boundary';break
        if np.ptp(z[:P])<2e-5:
            stop='near_uniform_branch';break
        if step>100 and np.linalg.norm(z-seed)<.5*ds:
            stop='closed_curve';break
        ds=min(.01,1.2*ds)
    result=dict(label=label,stop=stop,points=rows)
    print(json.dumps(dict(label=label,points=len(rows),stop=stop,
                          theta_min=min(r['theta'] for r in rows),theta_max=max(r['theta'] for r in rows),
                          stable_points=sum(r['alpha']<-1e-8 for r in rows),last=rows[-1])),flush=True)
    return result


def main():
    previous=json.loads((HERE/'END_CORE_FOLD.json').read_text())
    f=previous['fold'];seed=np.r_[f['N'],f['theta_fold']]
    v=tangent(seed)
    branches=[trace(seed,v,'end_core_1'),trace(seed,-v,'end_core_2')]
    theory=json.loads((HERE/'THEORY.json').read_text())
    for row in theory['modal_onsets']:
        if row['theta_onset'] is None:continue
        k=row['mode_index'];theta=row['theta_onset']
        v=np.sqrt(2/P)*np.cos(np.pi*k*(np.arange(P)+.5)/P)
        nh=(1+np.sqrt(1-theta**2))/theta
        for sign in ([1] if k==1 else [1,-1]):
            amplitude=sign*.002
            def f(q):return np.r_[field(q[:P],q[P],DN),v@q[:P]-amplitude]
            sol=root(f,np.r_[np.full(P,nh)+amplitude*v,theta],tol=1e-11)
            if max(abs(f(sol.x)))>1e-10:raise RuntimeError('Mode seed failed')
            seed=sol.x
            direction=tangent(seed)
            if sign*(v@direction[:P])<0:direction=-direction
            outward=trace(seed,direction,f'mode_{k}_sign_{sign}')
            inward=trace(seed,-direction,f'mode_{k}_sign_{sign}_to_onset',limit=250)
            outward['points']=list(reversed(inward['points']))+outward['points'][1:]
            outward['onset_approach_stop']=inward['stop']
            branches.append(outward)
    output=dict(graph='path10',DN=DN,DR=1.,
                method='pseudo-arclength on resource-eliminated full equilibrium equations; full 20D stability',
                scope='selected end-core and two Turing-mode families; not all pattern branches',branches=branches)
    (HERE/'BRANCHES.json').write_text(json.dumps(output))


if __name__=='__main__':main()
