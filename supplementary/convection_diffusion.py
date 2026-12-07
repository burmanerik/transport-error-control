"""CIP/Nitsche benchmark for an exact half-plane convection--diffusion layer.

The literal inlet jump is measured in L2, not in its infinite energy norm.
The upstream-shifted family permits finite diffusion-weighted energy-plus-L2 errors.
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from transport_experiments import mesh,quadrature
from halfplane_layer import exact
GAMMA=.05
NITSCHE=20.

def sparse(local,dofs,nv):
    rr=np.broadcast_to(dofs[:,:,None],local.shape).ravel()
    cc=np.broadcast_to(dofs[:,None,:],local.shape).ravel()
    return coo_matrix((local.ravel(),(rr,cc)),shape=(nv,nv)).tocsr()

def field(xy,eps,shift,patch=False,order=48,gradients=True):
    if patch:
        return 1+xy[...,0]+2*xy[...,1],np.broadcast_to(np.array([1.,2.]),xy.shape)
    return exact(xy,eps,shift,order,gradients)

def assemble(n,eps,shift,order=16,patch=False):
    m=mesh(n);p=m['pts'];tr=m['tri'];ar=m['area'];gr=m['grad'];nv=len(p)
    M=sparse(ar[:,None,None]*(np.ones((3,3))+np.eye(3))/12,tr,nv)
    local=eps*ar[:,None,None]*np.einsum('tik,tjk->tij',gr,gr)
    local+=ar[:,None,None]/3*np.broadcast_to(gr[:,None,:,0],local.shape)
    A=sparse(local,tr,nv);rhs=np.asarray(M@np.ones(nv)) if patch else np.zeros(nv)
    ed=m['interior'];l=ed[:,4];normal=ed[:,5:7];it=ed[:,2].astype(int);jt=ed[:,3].astype(int)
    dofs=np.c_[tr[it],tr[jt]]
    jumps=np.c_[np.einsum('tik,tk->ti',gr[it],normal),-np.einsum('tik,tk->ti',gr[jt],normal)]
    J=sparse(GAMMA*l[:,None,None]**3*normal[:,0,None,None]**2*jumps[:,:,None]*jumps[:,None,:],dofs,nv)
    A=A+J
    ed=m['boundary'];left=ed[:,4]<-.5
    q,qw=np.polynomial.legendre.leggauss(order);q=(q+1)/2;qw=qw/2
    for isleft in [True,False]:
        e=ed[left if isleft else ~left];vs=e[:,:2].astype(int);it=e[:,2].astype(int);l=e[:,3];normal=e[:,4:6]
        xy=(1-q)[None,:,None]*p[vs[:,0,None]]+q[None,:,None]*p[vs[:,1,None]]
        g,dg=field(xy,eps,shift,patch)
        # Barycentric traces on each adjacent triangle.
        cent=p[tr[it]].mean(1)
        phi=1/3+np.einsum('tqk,tik->tqi',xy-cent[:,None,:],gr[it])
        if isleft:
            dn=np.einsum('tik,tk->ti',gr[it],normal)
            mass=np.einsum('t,q,tqi,tqj->tij',l,qw,phi,phi)
            integ=np.einsum('t,q,tqi->ti',l,qw,phi)
            penalty=1+NITSCHE*eps/l
            loc=penalty[:,None,None]*mass-eps*(integ[:,:,None]*dn[:,None,:]+dn[:,:,None]*integ[:,None,:])
            A=A+sparse(loc,tr[it],nv)
            load=np.einsum('t,q,tq,tqi->ti',l,qw,g,penalty[:,None,None]*phi-eps*dn[:,None,:])
        else:
            flux=eps*np.einsum('tqk,tk->tq',dg,normal)
            load=np.einsum('t,q,tq,tqi->ti',l,qw,flux,phi)
        np.add.at(rhs,tr[it].ravel(),load.ravel())
    return m,A.tocsr(),rhs,J

def measure(m,u,J,eps,shift,order=10,korder=48,patch=False):
    n=m['n'];p=m['pts'];tr=m['tri'];ar=m['area'];gr=m['grad'];h=m['h']
    tau=min(h*h/eps,h) if eps else h
    du=np.einsum('ti,tik->tk',u[tr],gr)
    l2=energy=stream=0.;vol=float(np.sum(ar*du[:,0]**2)) if not patch else float(np.sum(ar*(1-du[:,0])**2))
    lam,w,q,qw=quadrature(order)
    for st in range(0,len(tr),256):
        sl=slice(st,st+256);xy=np.einsum('qi,tij->tqj',lam,p[tr[sl]])
        ue,ge=field(xy,eps,shift,patch,korder,gradients=(shift>0 or eps==0 or patch))
        uh=np.einsum('qi,ti->tq',lam,u[tr[sl]])
        l2+=np.einsum('t,q,tq->',ar[sl],w,(ue-uh)**2)
        if shift>0 or eps==0 or patch:
            de=ge-du[sl,None,:]
            energy+=eps*np.einsum('t,q,tq->',ar[sl],w,np.sum(de*de,axis=-1))
            stream+=tau*np.einsum('t,q,tq->',ar[sl],w,de[:,:,0]**2)
    ed=m['interior'];l=ed[:,4];it=ed[:,2].astype(int);jt=ed[:,3].astype(int);normal=ed[:,5:7]
    jump=eps*np.einsum('tk,tk->t',du[it]-du[jt],normal)
    omega=np.minimum(l/eps,1) if eps else np.ones_like(l)
    flux=float(np.sum(omega*l*jump**2));flux_d=float(np.sum(l*l/eps*jump**2)) if eps else None
    neumann=dirichlet=trace=neumann_d=0.
    ed=m['boundary'];q,qw=np.polynomial.legendre.leggauss(max(2*order,20));q=(q+1)/2;qw=qw/2
    for isleft in [True,False]:
        left=ed[:,4]<-.5;e=ed[left if isleft else ~left];vs=e[:,:2].astype(int);it=e[:,2].astype(int);l=e[:,3];normal=e[:,4:6]
        xy=(1-q)[None,:,None]*p[vs[:,0,None]]+q[None,:,None]*p[vs[:,1,None]]
        ue,ge=field(xy,eps,shift,patch,korder)
        uh=(1-q)[None,:]*u[vs[:,0,None]]+q[None,:]*u[vs[:,1,None]]
        diff=ue-uh
        trace+=.5*np.einsum('t,t,q,tq->',l,abs(normal[:,0]),qw,diff*diff)
        if isleft:
            dirichlet+=np.einsum('t,t,q,tq->',l,1+eps/l,qw,diff*diff)
        else:
            df=eps*np.einsum('tqk,tk->tq',ge-du[it,None,:],normal)
            omega=np.minimum(l/eps,1) if eps else np.ones_like(l)
            neumann+=np.einsum('t,t,q,tq->',l,omega,qw,df*df)
            if eps:neumann_d+=np.einsum('t,t,q,tq->',l,l/eps,qw,df*df)
    penalty=max(float(u@(J@u)),0.)
    eta2=tau*vol+flux+neumann+dirichlet+penalty
    eta_diff2=h*h/eps*vol+flux_d+neumann_d+dirichlet+penalty if eps else None
    E2=l2+energy+stream+trace if shift>0 or eps==0 or patch else None
    return dict(l2=float(np.sqrt(l2)),E=float(np.sqrt(l2)+np.sqrt(energy)) if E2 is not None else None,
          graph_error=float(np.sqrt(E2)) if E2 is not None else None,
          weighted_gradient_error=float(np.sqrt(energy)) if E2 is not None else None,
          eta=float(np.sqrt(eta2)),eta_diff=float(np.sqrt(eta_diff2)) if eps else None,
          volume_sq=float(tau*vol),flux_sq=float(flux),neumann_sq=float(neumann),
          inflow_sq=float(dirichlet),cip_sq=penalty,energy_sq=float(energy) if E2 is not None else None,
          stream_sq=float(stream) if E2 is not None else None,trace_sq=float(trace),
          min_u=float(u.min()),max_u=float(u.max()))

def runone(n,eps,shift,order=10,korder=48):
    start=time.perf_counter();m,A,f,J=assemble(n,eps,shift)
    u=spsolve(A.tocsc(),f);rr=np.linalg.norm(A@u-f)/max(np.linalg.norm(f),1e-30)
    d=measure(m,u,J,eps,shift,order,korder);d.update(n=n,eps=eps,shift=shift,Pe=1/eps if eps else None,Pe_h=m['h']/eps if eps else None,ndof=len(u),linear_residual=float(rr),seconds=time.perf_counter()-start)
    return d,u,m

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='reproduced_layer.json');parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    out={'metadata':{'beta':[1,0],'gamma_cip':GAMMA,'nitsche_penalty':NITSCHE,'shift_companion':.125,'method':'CG1/CIP, symmetric diffusive Nitsche plus weak inflow','error_norm_jump':'L2 only for positive diffusion','comparison_norm':'sqrt(epsilon)*||grad(error)|| + ||error||'},'checks':{},'runs':[]}
    for eps in [1.,.01,0.]:
        m,A,f,J=assemble(8,eps,0,patch=True);u=spsolve(A.tocsc(),f)
        err=float(np.max(abs(u-(1+m['pts'][:,0]+2*m['pts'][:,1]))));assert err<1e-10
        out['checks'][f'affine_patch_eps_{eps}']=err
    for shift in [0.,.125]:
        for eps in ([1.,.01,.0001,0.] if args.quick else [1.,.1,.01,.001,.0001,.00001,0.]):
            for n in ([16] if args.quick else [16,32,64,128]):
                d,u,m=runone(n,eps,shift,order=12);out['runs'].append(d)
                print('shift',shift,'eps',eps,'N',n,'L2',d['l2'],'eta',d['eta'],'ratioE',d['eta']/d['E'] if d['E'] else None,'seconds',round(d['seconds'],2),flush=True)
                Path(args.output).write_text(json.dumps(out,indent=2))
