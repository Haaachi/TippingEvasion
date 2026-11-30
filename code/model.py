"""RN² model, exact resource equilibrium elimination, and the full Jacobian.

Default units: I=2, DR=1, unnormalised graph Laplacian, fixed transport per edge.
State order is [N_0,...,N_{n-1},R_0,...,R_{n-1}]. No ODE is started on import.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

def laplacian(adjacency):
    A=np.asarray(adjacency,dtype=float)
    if A.ndim!=2 or A.shape[0]!=A.shape[1] or not np.allclose(A,A.T):
        raise ValueError('Expected a symmetric square adjacency matrix.')
    return np.diag(A.sum(axis=1))-A

def rhs(state,theta,DN,L,I=2.0,DR=1.0):
    n=L.shape[0];N,R=np.asarray(state)[:n],np.asarray(state)[n:]
    production=R*N*N
    return np.r_[production-theta*N-DN*(L@N),I-R-production-DR*(L@R)]

def jacobian(state,theta,DN,L,I=2.0,DR=1.0):
    n=L.shape[0];N,R=np.asarray(state)[:n],np.asarray(state)[n:]
    return np.block([[np.diag(2*R*N-theta)-DN*L,np.diag(N*N)],
                     [-np.diag(2*R*N),-np.eye(n)-np.diag(N*N)-DR*L]])

def equilibrium_resources(N,L,I=2.0,DR=1.0):
    N=np.asarray(N,dtype=float)
    return np.linalg.solve(np.eye(len(N))+DR*L+np.diag(N*N),np.full(len(N),I))

def recovery_rate(J,node):
    """Population pulse/readout at node; only valid for a strictly stable full J."""
    if np.max(np.linalg.eigvals(J).real)>=0:raise ValueError('Recovery requires a stable equilibrium.')
    e=np.zeros(len(J));e[node]=1
    # J^T X + X J = - e e^T, so X[node,node] is the response-square integral.
    X=solve_continuous_lyapunov(J.T,-np.outer(e,e))
    return 1/(2*X[node,node])
