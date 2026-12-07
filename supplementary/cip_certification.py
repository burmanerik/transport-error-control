"""Two-dimensional conventional CIP certification experiments for the transport review.

Run with Python, NumPy and SciPy; imports mesh/quadrature from the accompanying
transport_experiments.py. No finite element package is required. All errors
are measured against analytic solutions, never a numerical reference solution.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from transport_experiments import mesh, quadrature, BETA, TRANS

GAMMA = .05

def field(x, k, mu, patch=False):
    if patch:
        u = 1+x[..., 0]+2*x[..., 1]
        du = np.full_like(u, BETA[0]+2*BETA[1])
    else:
        s=x@BETA; t=x@TRANS
        u=np.sin(np.pi*s)*np.sin(2*np.pi*k*t)
        du=np.pi*np.cos(np.pi*s)*np.sin(2*np.pi*k*t)
    return u, du, du+mu*u

def assemble(n, k, mu, order=14, patch=False):
    m=mesh(n); tr=m['tri']; p=m['pts']; ar=m['area']; gr=m['grad']; nv=len(p)
    loc=ar[:,None,None]*(np.ones((3,3))+np.eye(3))/12
    rr=np.broadcast_to(tr[:,:,None],loc.shape).ravel()
    cc=np.broadcast_to(tr[:,None,:],loc.shape).ravel()
    M=coo_matrix((loc.ravel(),(rr,cc)),shape=(nv,nv)).tocsr()
    adv=np.broadcast_to(ar[:,None,None]/3*(gr@BETA)[:,None,:],loc.shape)
    A=mu*M+coo_matrix((adv.ravel(),(rr,cc)),shape=M.shape).tocsr()
    ed=m['interior']; t=ed[:,2].astype(int); s=ed[:,3].astype(int)
    normal=ed[:,5:7]; length=ed[:,4]
    dofs=np.concatenate([tr[t],tr[s]],axis=1)
    jump=np.concatenate([np.einsum('tik,tk->ti',gr[t],normal),
                         -np.einsum('tik,tk->ti',gr[s],normal)],axis=1)
    loc=GAMMA*length[:,None,None]**3*((normal@BETA)**2)[:,None,None]*jump[:,:,None]*jump[:,None,:]
    rr=np.broadcast_to(dofs[:,:,None],loc.shape).ravel();cc=np.broadcast_to(dofs[:,None,:],loc.shape).ravel()
    J=coo_matrix((loc.ravel(),(rr,cc)),shape=M.shape).tocsr()
    ed=m['boundary']; dofs=ed[:,:2].astype(int); length=ed[:,3]; bn=ed[:,4:6]@BETA
    loc=length[:,None,None]/6*np.array([[2.,1.],[1.,2.]])[None,:,:]
    rr=np.broadcast_to(dofs[:,:,None],loc.shape).ravel();cc=np.broadcast_to(dofs[:,None,:],loc.shape).ravel()
    Bm=coo_matrix(((loc*np.maximum(-bn,0)[:,None,None]).ravel(),(rr,cc)),shape=M.shape).tocsr()
    lam,w,q,qw=quadrature(order); f=np.zeros(nv); dp=np.zeros(nv)
    for start in range(0,len(tr),512):
        sl=slice(start,start+512); xy=np.einsum('qi,tij->tqj',lam,p[tr[sl]])
        val=field(xy,k,mu,patch)[2]
        load=np.einsum('t,q,qi,tq->ti',ar[sl],w,lam,val)
        np.add.at(f,tr[sl].ravel(),load.ravel())
    fl=np.stack([1-q,q],axis=1);xy=np.einsum('qi,tij->tqj',fl,p[dofs])
    g=field(xy,k,mu,patch)[0]
    load=np.einsum('t,t,q,qi,tq->ti',length,np.maximum(-bn,0),qw,fl,g)
    np.add.at(dp,dofs.ravel(),load.ravel())
    return dict(m=m,A=A,M=M,J=J,Bm=Bm,f=f,dp=dp)

def solve(o):
    tic=time.perf_counter()
    mat=(o['A']+o['Bm']+o['J']).tocsc();rhs=o['f']+o['dp']
    u=spsolve(mat,rhs)
    residual=np.linalg.norm(mat@u-rhs)/max(np.linalg.norm(rhs),1.e-30)
    return u,float(residual),time.perf_counter()-tic,int(mat.nnz)

def evaluate(n,u,xy):
    i=np.minimum((xy[:,0]*n).astype(int),n-1);j=np.minimum((xy[:,1]*n).astype(int),n-1)
    r=xy[:,0]*n-i;s=xy[:,1]*n-j;a=i*(n+1)+j;b=a+n+1;c=b+1;d=a+1
    return np.where(s<=r,(1-r)*u[a]+(r-s)*u[b]+s*u[c],
                    (1-s)*u[a]+r*u[c]+(s-r)*u[d])

def recover_quadratic(m,u):
    """C0 P2 recovery: original vertex values, averaged local-fit edge values.

    Each vertex fit uses its nearest 3x3 grid-node stencil (one-sided at the
    boundary). All six quadratic coefficients are fitted by least squares.
    The two endpoint predictions are averaged at each edge midpoint.
    """
    n=m['n'];ii,jj=np.meshgrid(np.arange(n+1),np.arange(n+1),indexing='ij')
    ii=ii.ravel();jj=jj.ravel();ib=np.clip(ii-1,0,n-2);jb=np.clip(jj-1,0,n-2)
    coeff=np.empty((len(u),6));ox,oy=np.meshgrid(np.arange(3),np.arange(3),indexing='ij')
    ox=ox.ravel();oy=oy.ravel()
    for dx in [-2,-1,0]:
        for dy in [-2,-1,0]:
            idx=np.where((ib-ii==dx)&(jb-jj==dy))[0]
            if not len(idx):continue
            x=ox+dx;y=oy+dy;P=np.c_[np.ones(9),x,y,x*x,x*y,y*y]
            nodes=(ib[idx,None]+ox)*(n+1)+jb[idx,None]+oy
            coeff[idx]=u[nodes]@np.linalg.pinv(P).T
    def mid(a,b):
        xy=(m['pts'][b]-m['pts'][a])*n/2;x=xy[:,0];y=xy[:,1]
        P=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]
        Q=P.copy();Q[:,1:3]*=-1
        return .5*(np.sum(coeff[a]*P,axis=1)+np.sum(coeff[b]*Q,axis=1))
    tr=m['tri'];loc=np.c_[u[tr],mid(tr[:,0],tr[:,1]),mid(tr[:,1],tr[:,2]),mid(tr[:,2],tr[:,0])]
    ed=m['boundary'][:,:2].astype(int);bd=np.c_[u[ed],mid(ed[:,0],ed[:,1])]
    return loc,bd

def measure_recovery(o,u,k,mu,base_n,base_u,order=18):
    m=o['m'];loc,bd=recover_quadratic(m,u);lam,w,q,qw=quadrature(order)
    phi=np.c_[lam*(2*lam-1),4*lam[:,0]*lam[:,1],4*lam[:,1]*lam[:,2],4*lam[:,2]*lam[:,0]]
    a=0. if mu==1 else 2*(1-mu);kappa=mu+a/2;rho_min=np.exp(-a*np.sum(BETA))
    l2=0.;R=0.;D=0.;recovery_diff=0.;grad=m['grad']@BETA
    for start in range(0,len(loc),128):
        sl=slice(start,start+128);ar=m['area'][sl]
        xy=np.einsum('qi,tij->tqj',lam,m['pts'][m['tri'][sl]])
        v=np.einsum('qi,ti->tq',phi,loc[sl]);ue,_,f=field(xy,k,mu)
        dphi=(4*lam[None,:,:]-1)*grad[sl,None,:]
        edges=np.stack([4*(lam[None,:,i]*grad[sl,None,j]+lam[None,:,j]*grad[sl,None,i]) for i,j in [(0,1),(1,2),(2,0)]],axis=2)
        dv=np.einsum('tqi,ti->tq',np.concatenate([dphi,edges],axis=2),loc[sl])
        residual=f-dv-mu*v;rho=np.exp(-a*(xy@BETA))
        base=evaluate(base_n,base_u,xy.reshape(-1,2)).reshape(v.shape)
        l2+=np.einsum('t,q,tq->',ar,w,(ue-v)**2)
        R+=np.einsum('t,q,tq->',ar,w,rho*residual**2)
        D+=np.einsum('t,q,tq->',ar,w,(v-base)**2)
        raw=np.einsum('qi,ti->tq',lam,u[m['tri'][sl]])
        recovery_diff+=np.einsum('t,q,tq->',ar,w,(v-raw)**2)
    ed=m['boundary'];fl=np.c_[1-q,q];phib=np.c_[fl*(2*fl-1),4*q*(1-q)]
    xy=np.einsum('qi,tij->tqj',fl,m['pts'][ed[:,:2].astype(int)])
    v=np.einsum('qi,ti->tq',phib,bd);g=field(xy,k,mu)[0];rho=np.exp(-a*(xy@BETA))
    B=np.einsum('t,t,q,tq->',ed[:,3],np.maximum(-(ed[:,4:6]@BETA),0),qw,rho*(g-v)**2)
    M=np.sqrt((R/kappa**2+B/kappa)/rho_min);d=np.sqrt(D)
    return dict(recovered_l2=float(np.sqrt(l2)),recovered_majorant=float(M),recovered_d=float(d),
                recovery_discrepancy=float(np.sqrt(recovery_diff)),
                recovered_theta=float(M/d),recovered_lower=float(max(0,d-M)),recovered_upper=float(d+M),
                recovered_certified_half=bool(M<=d/3))

def invisible_cip():
    from math import factorial
    fine=mesh(8);cent=fine['pts'][fine['tri']].mean(1)
    K=int(np.argmin(np.linalg.norm(cent-np.array([.55,.40]),axis=1)))
    pts=fine['pts'][fine['tri'][K]];grad=fine['grad'][K];area=fine['area'][K]
    lam,w,_,_=quadrature(26);xy=lam@pts;ue=np.zeros(len(w));du=ue.copy()
    for i in range(3):
        for j in range(3):
            powers=6-np.bincount([i,j],minlength=3)
            coeff=np.prod([factorial(6)/factorial(int(p)) for p in powers])*(grad[i]@TRANS)*(grad[j]@TRANS)
            ue+=coeff*np.prod(lam**powers,axis=1)
            for b in range(3):
                pp=powers.copy();pp[b]-=1
                du+=coeff*powers[b]*(grad[b]@BETA)*np.prod(lam**pp,axis=1)
    scale=np.sqrt(area*np.sum(w*ue*ue));ue/=scale;du/=scale;f=ue+du
    rows=[]
    for n in [4,8]:
        o=assemble(n,1,1,order=4);m=o['m'];center=m['pts'][m['tri']].mean(1)
        bary_all=1/3+np.einsum('ti,tji->tj',pts.mean(0)-center,m['grad'])
        t=int(np.where(np.min(bary_all,axis=1)>-1e-12)[0][0])
        bary=1/3+(xy-center[t])@m['grad'][t].T
        o['f']=np.zeros(len(m['pts']));o['f'][m['tri'][t]]=area*np.einsum('q,qi,q->i',w,bary,f)
        o['dp']=np.zeros_like(o['f']);u,rr,_,_=solve(o)
        rows.append(dict(n=n,load_vector_norm=float(np.linalg.norm(o['f'])),
                         solution_l2=float(np.sqrt(u@(o['M']@u))),
                         exact_l2_error=float(np.sqrt(1+u@(o['M']@u)-2*area*np.sum(w*ue*(bary@u[m['tri'][t]]))))))
    return dict(rows=rows,full_load_norm=float(np.sqrt(area*np.sum(w*f*f))),exact_solution_norm=1.)

def measure(o,u,k,mu,order=18,patch=False):
    m=o['m'];tr=m['tri'];p=m['pts'];ar=m['area'];gr=m['grad'];lam,w,q,qw=quadrature(order)
    # Fixed, stated stability weights; kappa=1 in all three reaction cases.
    a=0. if mu==1 else 2*(1-mu)
    kappa=mu+a/2;rho_min=np.exp(-a*np.sum(BETA))
    totals=dict(l2sq=0.,graphsq=0.,residualsq=0.,weighted_residualsq=0.,exact_l2sq=0.)
    du=np.einsum('ti,tik,k->t',u[tr],gr,BETA)
    for start in range(0,len(tr),512):
        sl=slice(start,start+512);xy=np.einsum('qi,tij->tqj',lam,p[tr[sl]])
        ue,de,f=field(xy,k,mu,patch);uv=np.einsum('qi,ti->tq',lam,u[tr[sl]])
        r=f-du[sl,None]-mu*uv;rho=np.exp(-a*(xy@BETA))
        for key,val in [('l2sq',(ue-uv)**2),('graphsq',(de-du[sl,None])**2),
                        ('residualsq',r*r),('weighted_residualsq',rho*r*r),('exact_l2sq',ue*ue)]:
            totals[key]+=float(np.einsum('t,q,tq->',ar[sl],w,val))
    ed=m['boundary'];nodes=ed[:,:2].astype(int);length=ed[:,3];bn=ed[:,4:6]@BETA
    fl=np.stack([1-q,q],1);xy=np.einsum('qi,tij->tqj',fl,p[nodes]);uv=fl@u[nodes].T
    diff=field(xy,k,mu,patch)[0]-uv.T;rho=np.exp(-a*(xy@BETA))
    totals['boundarysq']=float(.5*np.einsum('t,t,q,tq->',length,np.abs(bn),qw,diff**2))
    totals['inflowsq']=float(np.einsum('t,t,q,tq->',length,np.maximum(-bn,0),qw,diff**2))
    totals['weighted_inflowsq']=float(np.einsum('t,t,q,tq->',length,np.maximum(-bn,0),qw,rho*diff**2))
    totals['majorant']=float(np.sqrt((totals['weighted_residualsq']/kappa**2+totals['weighted_inflowsq']/kappa)/rho_min))
    totals['l2']=float(np.sqrt(totals['l2sq']))
    totals['penalty']=float(u@(o['J']@u));totals['weight_exponent']=a
    totals['E1']=float(np.sqrt(totals['l2sq']+totals['boundarysq']+m['h']*totals['graphsq']))
    return totals

def checks():
    out={}
    for mu in (1,0,-1):
        o=assemble(4,2,mu,patch=True);u,rr,_,_=solve(o)
        err=float(np.max(abs(u-field(o['m']['pts'],2,mu,True)[0])))
        assert err<1e-10
        out[f'affine_patch_mu_{mu}']=err
    o=assemble(8,2,1);u,_,_,_=solve(o)
    f=assemble(16,2,1);uf,_,_,_=solve(f)
    pu=evaluate(8,u,f['m']['pts']);c=uf-pu;mat=f['A']+f['Bm']+f['J']
    rhs=f['f']+f['dp']-mat@pu
    defect=float(np.linalg.norm(mat@c-rhs)/np.linalg.norm(f['f']+f['dp']))
    out['correction_equation_relative_defect']=defect;assert defect<1e-10
    p=o['m']['pts'];qv=1+p[:,0]+2*p[:,1]+3*p[:,0]**2+4*p[:,0]*p[:,1]+5*p[:,1]**2
    loc,_=recover_quadratic(o['m'],qv);tr=o['m']['tri']
    defects=[]
    for j,(a,b) in enumerate([(0,1),(1,2),(2,0)]):
        mid=(p[tr[:,a]]+p[tr[:,b]])/2
        qe=1+mid[:,0]+2*mid[:,1]+3*mid[:,0]**2+4*mid[:,0]*mid[:,1]+5*mid[:,1]**2
        defects.append(float(np.max(abs(qe-loc[:,3+j]))))
    out['quadratic_recovery_patch_error']=max(defects);assert max(defects)<1e-10
    return out

def run(path):
    path=Path(path)
    data={'metadata':{'method':'conventional CG1/CIP','beta':BETA.tolist(),'gamma':GAMMA,
          'cip_weight':'(beta.n)^2','mesh':'unit square, SW--NE diagonals','certificate_theta':1/3,
          'timing_scope':'sparse direct solve; excludes assembly'},'checks':checks(),
          'invisible_cip':invisible_cip(),'runs':[],'certificates':[]}
    for mu,k,ns,base_n in [(1,2,[4,8,16,32,64,128],4),(1,8,[8,16,32,64,128,256],16),
                          (0,2,[8,16,32,64,128],8),(-1,2,[8,16,32,64,128],8)]:
        base_u=None;previous=None
        for n in ns:
            order=14+int(np.ceil(2*k/n));o=assemble(n,k,mu,order=order)
            u,rr,secs,nnz=solve(o);r=measure(o,u,k,mu,order=order+3)
            r.update(n=n,k=k,mu=mu,method='cip',ndof=len(u),algebraic_relative_residual=rr,
                     solve_seconds=secs,matrix_nnz=nnz,quadrature_order=order)
            if previous:r['q1']=float(r['E1']/np.sqrt(previous['l2sq']+previous['boundarysq']+o['m']['h']*previous['graphsq']))
            previous=r.copy();data['runs'].append(r)
            assert r['l2']<=r['majorant']*(1+1e-10)
            if n==base_n:base_u=u.copy();base_error=r['l2']
            if base_u is not None and n>base_n:
                c=u-evaluate(base_n,base_u,o['m']['pts']);d=float(np.sqrt(c@(o['M']@c)));D=r['majorant']
                row=dict(mu=mu,k=k,base_n=base_n,n=n,base_error=base_error,d=d,Delta=D,
                         lower=max(0,d-D),upper=d+D,theta=D/d,certified_half_contraction=bool(D<=d/3),
                         true_contraction=r['l2']/base_error)
                row.update(measure_recovery(o,u,k,mu,base_n,base_u,order=order+3))
                row['raw_theta_via_recovery']=(row['recovered_majorant']+row['recovery_discrepancy'])/d
                assert row['recovered_lower']<=base_error*(1+1e-9)<=row['recovered_upper']*(1+1e-9)
                assert row['recovered_l2']<=row['recovered_majorant']*(1+1e-9)
                assert r['l2']<=(row['recovered_majorant']+row['recovery_discrepancy'])*(1+1e-9)
                assert row['lower']<=base_error*(1+1e-9)<=row['upper']*(1+1e-9)
                data['certificates'].append(row)
                print(mu,k,n,'L2',r['l2'],'theta',row['theta'],'recovered',row['recovered_theta'],flush=True)
            else:print(mu,k,n,'base L2',r['l2'],flush=True)
            path.write_text(json.dumps(data,indent=2))
    data['quadrature_checks']=[]
    for mu,k,n in [(1,8,8),(-1,2,16)]:
        o=assemble(n,k,mu,order=18);u,_,_,_=solve(o);r=measure(o,u,k,mu,order=21)
        p=assemble(n,k,mu,order=26);v,_,_,_=solve(p);t=measure(p,v,k,mu,order=29)
        uc=float(np.linalg.norm(u-v)/np.linalg.norm(v));mc=float(abs(r['majorant']-t['majorant'])/t['majorant'])
        assert max(uc,mc)<1e-10
        data['quadrature_checks'].append(dict(mu=mu,k=k,n=n,solution_relative_change=uc,majorant_relative_change=mc))
    data['recovery_quadrature_checks']=[]
    for mu,k,n,base_n in [(1,8,32,16),(-1,2,32,8)]:
        o=assemble(n,k,mu,order=20);u,_,_,_=solve(o)
        b=assemble(base_n,k,mu,order=20);base,_,_,_=solve(b)
        low=measure_recovery(o,u,k,mu,base_n,base,order=20)
        high=measure_recovery(o,u,k,mu,base_n,base,order=28)
        diff=float(abs(low['recovered_majorant']-high['recovered_majorant'])/high['recovered_majorant'])
        assert diff<1e-10
        data['recovery_quadrature_checks'].append(dict(mu=mu,k=k,n=n,majorant_relative_change=diff))
    path.write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='cip_certification_results.json')
    run(parser.parse_args().output)
