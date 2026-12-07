"""Reproducible 2D CG1/CIP experiments for the review. Python + NumPy/SciPy.
Run: python transport_experiments.py --output results.json
No FEM package is required. Uniform diagonal triangles, exact P1 matrices,
tensor Gauss quadrature under a Duffy map, sparse direct linear solves.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.linalg import eigvalsh
from math import factorial

BETA = np.array([1., .3]) / np.sqrt(1.09)
TRANS = np.array([-BETA[1], BETA[0]])
GAMMA = .05

def mesh(n):
    x,y = np.meshgrid(np.arange(n+1)/n, np.arange(n+1)/n, indexing='ij')
    pts = np.column_stack([x.ravel(), y.ravel()])
    i,j = np.meshgrid(np.arange(n),np.arange(n), indexing='ij')
    a = (i*(n+1)+j).ravel(); b=a+n+1; c=b+1; d=a+1
    tri = np.concatenate([np.stack([a,b,c],1),np.stack([a,c,d],1)])
    p = pts[tri];a=p[:,1]-p[:,0];b=p[:,2]-p[:,0];area=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2
    grad=np.stack([np.column_stack([p[:,1,1]-p[:,2,1],p[:,2,0]-p[:,1,0]]),
                   np.column_stack([p[:,2,1]-p[:,0,1],p[:,0,0]-p[:,2,0]]),
                   np.column_stack([p[:,0,1]-p[:,1,1],p[:,1,0]-p[:,0,0]])],1)/(2*area[:,None,None])
    edges={}
    for t,vs in enumerate(tri):
        for k,l in [(0,1),(1,2),(2,0)]:
            key=tuple(sorted((int(vs[k]),int(vs[l]))));edges.setdefault(key,[]).append(t)
    interior=[];boundary=[]
    for (a,b),ts in edges.items():
        tangent=pts[b]-pts[a];length=np.linalg.norm(tangent)
        normal=np.array([tangent[1],-tangent[0]])/length
        if len(ts)==2: interior.append((a,b,*ts,length,*normal))
        else:
            t=ts[0]
            if np.dot(normal,p[t].mean(0)-(pts[a]+pts[b])/2)>0: normal=-normal
            boundary.append((a,b,t,length,*normal))
    return dict(n=n,pts=pts,tri=tri,area=area,grad=grad,
                interior=np.array(interior),boundary=np.array(boundary),h=np.sqrt(2)/n)

def quadrature(order):
    a,w=leggauss(order);a=(a+1)/2;w=w/2
    r,s=np.meshgrid(a,a,indexing='ij');wr,ws=np.meshgrid(w,w,indexing='ij')
    lam=np.stack([(1-r)*(1-s),r,(1-r)*s],-1).reshape(-1,3)
    return lam,(2*wr*ws*(1-r)).ravel(),a,w

def operators(kind):
    if kind=='scalar': return np.array([[[BETA[0]]],[[BETA[1]]]])
    return np.array([[[0.,1,0],[1,0,0],[0,0,0]],[[0.,0,1],[0,0,0],[1,0,0]]])

def exact(x,kind,k=1,patch=False):
    if patch:
        if kind=='scalar':
            u=(1+x[...,0]+2*x[...,1])[...,None]
            az=np.full_like(u,BETA[0]+2*BETA[1])
        else:
            u=np.stack([np.zeros(x.shape[:-1]),x[...,0],x[...,1]],-1)
            az=np.zeros_like(u);az[...,0]=2
        return u,az,u+az
    if kind=='scalar':
        s=x@BETA;t=x@TRANS
        u=(np.sin(np.pi*s)*np.sin(2*np.pi*k*t))[...,None]
        az=(np.pi*np.cos(np.pi*s)*np.sin(2*np.pi*k*t))[...,None]
        return u,az,u+az
    # chi = sin(pi*x)^2 sin(pi*y)^2 sin(2*pi*k*y)/(2*pi*k)
    xx=x[...,0];y=x[...,1];om=2*np.pi*k
    X=np.sin(np.pi*xx)**2;Xp=np.pi*np.sin(2*np.pi*xx)
    Y=np.sin(np.pi*y)**2;Yp=np.pi*np.sin(2*np.pi*y)
    v1=X*(Yp*np.sin(om*y)/om+Y*np.cos(om*y))
    v2=-Xp*Y*np.sin(om*y)/om
    u=np.stack([np.zeros_like(xx),v1,v2],-1)
    return u,np.zeros_like(u),u

def assemble(m,kind,k=1,alpha=0.,order=12,patch=False):
    tri=m['tri'];p=m['pts'];gr=m['grad'];ar=m['area'];A=operators(kind);nc=A.shape[-1]
    nv=len(p);dofs=(tri[:,:,None]*nc+np.arange(nc)).reshape(-1,3*nc)
    mass=(np.ones((3,3))+np.eye(3))/12
    local=np.einsum('t,ij,ab->tiajb',ar,mass,np.eye(nc))
    adv=np.einsum('kab,tjk->tjab',A,gr)
    local+=np.broadcast_to(ar[:,None,None,None,None]/3*adv[:,None,:,:,:].transpose(0,1,3,2,4),local.shape)
    local=local.reshape(-1,3*nc,3*nc)
    rows=[np.broadcast_to(dofs[:,:,None],local.shape).ravel()]
    cols=[np.broadcast_to(dofs[:,None,:],local.shape).ravel()];vals=[local.ravel()]
    lam,w,q,qw=quadrature(order);rhs=np.zeros(nv*nc)
    # Batch quadrature to cap memory at the largest mesh.
    for start in range(0,len(tri),512):
        sl=slice(start,start+512);xy=np.einsum('qi,tij->tqj',lam,p[tri[sl]])
        f=exact(xy,kind,k,patch)[2]
        r=np.einsum('t,q,qi,tqa->tia',ar[sl],w,lam,f)
        np.add.at(rhs,dofs[sl].ravel(),r.ravel())
    penalty_rows=[];penalty_cols=[];penalty_vals=[]
    for aa,bb,tt,ss,ll,nx,ny in m['interior']:
        t=int(tt);s=int(ss);normal=np.array([nx,ny]);nodes=np.union1d(tri[t],tri[s])
        jumps=np.zeros(len(nodes))
        for sign,cell in [(1,t),(-1,s)]:
            for z,node in enumerate(tri[cell]): jumps[np.searchsorted(nodes,node)]+=sign*np.dot(gr[cell,z],normal)
        if kind=='scalar':G=GAMMA*(np.dot(BETA,normal)**2+alpha)*np.eye(1)
        else:
            G=np.zeros((3,3));G[0,0]=1;G[1:,1:]=np.outer(normal,normal)
            G=GAMMA*(G+alpha*np.eye(3))
        block=ll**3*np.einsum('i,j,ab->iajb',jumps,jumps,G).reshape(len(nodes)*nc,-1)
        dd=(nodes[:,None]*nc+np.arange(nc)).ravel()
        penalty_rows.extend(np.repeat(dd,len(dd)));penalty_cols.extend(np.tile(dd,len(dd)));penalty_vals.extend(block.ravel())
    J=coo_matrix((penalty_vals,(penalty_rows,penalty_cols)),shape=(nv*nc,nv*nc)).tocsr()
    for aa,bb,tt,ll,nx,ny in m['boundary']:
        nodes=np.array([int(aa),int(bb)]);normal=np.array([nx,ny]);bn=np.dot(BETA,normal)
        if kind=='scalar':C=np.array([[max(-bn,0)]])
        else:
            C=np.zeros((3,3));C[0,0]=.5;C[1:,0]=-normal
        block=ll/6*np.einsum('ij,ab->iajb',np.array([[2,1],[1,2]]),C).reshape(2*nc,-1)
        dd=(nodes[:,None]*nc+np.arange(nc)).ravel()
        rows.append(np.repeat(dd,len(dd)));cols.append(np.tile(dd,len(dd)));vals.append(block.ravel())
        if kind=='scalar' and bn<0:
            fl=np.stack([1-q,q],1);xy=fl@p[nodes]
            g=exact(xy,kind,k,patch)[0][:,0]
            np.add.at(rhs,dd,ll*(-bn)*np.einsum('q,qi,q->i',qw,fl,g))
    mat=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=J.shape).tocsr()+J
    u=spsolve(mat,rhs).reshape(nv,nc)
    relative=np.linalg.norm(mat@u.ravel()-rhs)/max(np.linalg.norm(rhs),1e-30)
    return u,J,relative,mat,rhs

def measure(m,u,kind,k=1,order=14,patch=False):
    tri=m['tri'];p=m['pts'];gr=m['grad'];ar=m['area'];A=operators(kind)
    uh=u[tri];au=np.einsum('kab,tjk,tjb->ta',A,gr,uh)
    lam,w,q,qw=quadrature(order);L2=0.;graph=0.;res=0.;exactnorm=0.
    for start in range(0,len(tri),512):
        sl=slice(start,start+512);xy=np.einsum('qi,tij->tqj',lam,p[tri[sl]])
        ue,ae,f=exact(xy,kind,k,patch);val=np.einsum('qi,tia->tqa',lam,uh[sl])
        for key,err in [('l2',ue-val),('graph',ae-au[sl,None,:]),('res',f-val-au[sl,None,:]),('exact',ue)]:
            v=np.einsum('t,q,tqa,tqa->',ar[sl],w,err,err)
            if key=='l2':L2+=v
            elif key=='graph':graph+=v
            elif key=='res':res+=v
            else:exactnorm+=v
    boundary=0.;b_res=0.
    for aa,bb,tt,ll,nx,ny in m['boundary']:
        nodes=[int(aa),int(bb)];fl=np.stack([1-q,q],1);xy=fl@p[nodes];val=fl@u[nodes]
        ue=exact(xy,kind,k,patch)[0]
        if kind=='scalar':
            bn=BETA@np.array([nx,ny]);boundary+=.5*ll*abs(bn)*np.sum(qw*(ue[:,0]-val[:,0])**2)
            if bn<0:b_res+=ll*abs(bn)*np.sum(qw*(ue[:,0]-val[:,0])**2)
        else:
            boundary+=.5*ll*np.sum(qw*val[:,0]**2)
            b_res+=1.25*ll*np.sum(qw*val[:,0]**2)
    return dict(l2sq=float(L2),graphsq=float(graph),boundarysq=float(boundary),residualsq=float(res),boundary_residualsq=float(b_res),exact_l2sq=float(exactnorm))

def norm_at(r,h,xi=1):return np.sqrt(r['l2sq']+r['boundarysq']+xi*h*r['graphsq'])

def prolong(m,u):
    # Exact evaluation of a coarse continuous P1 function at midpoint-refined nodes.
    n=m['n'];fine=mesh(2*n);xy=fine['pts'];i=np.minimum((xy[:,0]*n).astype(int),n-1);j=np.minimum((xy[:,1]*n).astype(int),n-1)
    r=xy[:,0]*n-i;s=xy[:,1]*n-j;a=i*(n+1)+j;b=a+n+1;c=b+1;d=a+1
    ans=np.empty((len(xy),u.shape[1]));mask=s<=r
    ans[mask]=(1-r[mask,None])*u[a[mask]]+(r[mask]-s[mask])[:,None]*u[b[mask]]+s[mask,None]*u[c[mask]]
    mask=~mask
    ans[mask]=(1-s[mask,None])*u[a[mask]]+r[mask,None]*u[c[mask]]+(s[mask]-r[mask])[:,None]*u[d[mask]]
    return fine,ans

def checks():
    result={}
    rng=np.random.default_rng(123)
    for kind in ['scalar','system']:
        m=mesh(4);u,J,rr,mat,rhs=assemble(m,kind,alpha=.1,patch=True)
        ue=exact(m['pts'],kind,patch=True)[0]
        err=float(np.max(abs(u-ue)));assert err<1e-10
        # Energy identity: reaction mass + boundary quadratic form + penalty.
        v=rng.normal(size=u.shape);zero=measure(m,v,kind,patch=True)
        lam,w,_,_=quadrature(4);values=np.einsum('qi,tia->tqa',lam,v[m['tri']])
        mass=np.einsum('t,q,tqa,tqa->',m['area'],w,values,values)
        bd=0.
        for aa,bb,tt,ll,nx,ny in m['boundary']:
            vv=v[[int(aa),int(bb)]]
            if kind=='scalar':bd+=.5*ll*abs(BETA@np.array([nx,ny]))*(vv[0,0]**2+vv[0,0]*vv[1,0]+vv[1,0]**2)/3
            else:bd+=.5*ll*(vv[0,0]**2+vv[0,0]*vv[1,0]+vv[1,0]**2)/3
        lhs=v.ravel()@(mat@v.ravel());right=mass+bd+v.ravel()@(J@v.ravel())
        defect=float(abs(lhs-right)/max(abs(lhs),1));assert defect<1e-11
        fine,pv=prolong(m,v);_,Jf,_,_,_=assemble(fine,kind,alpha=.1)
        jr=float(abs(pv.ravel()@(Jf@pv.ravel())-.25*v.ravel()@(J@v.ravel()))/abs(v.ravel()@(J@v.ravel())))
        assert jr<1e-11
        result[kind]=dict(affine_max_error=err,energy_relative_defect=defect,penalty_scaling_defect=jr)
    return result

def kernel_experiment():
    m=mesh(2);tri=m['tri'];p=m['pts'];cent=p[tri].mean(1)
    selected=set(np.where(cent[:,0]>cent[:,1])[0]);detail=np.array([3,4,7]);dd=(detail[:,None]*3+np.arange(3)).ravel()
    mass=np.zeros((27,27));j0=mass.copy();ji=mass.copy()
    for t in selected:
        d=(tri[t,:,None]*3+np.arange(3)).ravel()
        mass[np.ix_(d,d)]+=m['area'][t]*np.kron((np.ones((3,3))+np.eye(3))/12,np.eye(3))/np.sqrt(2)
    for aa,bb,tt,ss,ll,nx,ny in m['interior']:
        t=int(tt);s=int(ss)
        if t not in selected or s not in selected:continue
        normal=np.array([nx,ny]);v=np.zeros(9)
        for sign,c in [(1,t),(-1,s)]:v[tri[c]]+=sign*(m['grad'][c]@normal)
        Dabs=np.zeros((3,3));Dabs[0,0]=1;Dabs[1:,1:]=np.outer(normal,normal)
        j0+=GAMMA*ll**3*np.kron(np.outer(v,v),Dabs)
        ji+=GAMMA*ll**3*np.kron(np.outer(v,v),np.eye(3))
    rows=[]
    for alpha in [0.,.001,.01,.1,1.]:
        ev=eigvalsh((j0+alpha*ji)[np.ix_(dd,dd)],mass[np.ix_(dd,dd)])
        rows.append(dict(alpha=alpha,eigenvalues=ev.tolist(),min_eigenvalue=float(ev[0]),nullity=int(np.sum(abs(ev)<1e-10))))
    return rows

def invisible_experiment(order=24):
    fine=mesh(8);cent=fine['pts'][fine['tri']].mean(1)
    K=int(np.argmin(np.linalg.norm(cent-np.array([.55,.40]),axis=1)))
    pts=fine['pts'][fine['tri'][K]];grad=fine['grad'][K];area=fine['area'][K]
    lam,w,_,_=quadrature(order);x=lam@pts
    power=6;u=np.zeros(len(w));adu=u.copy()
    # Differentiate the barycentric bubble analytically, without finite differences.
    for i in range(3):
        for j in range(3):
            counts=np.bincount([i,j],minlength=3);exps=power-counts
            coef=np.prod([factorial(power)/factorial(int(e)) for e in exps])*(grad[i]@TRANS)*(grad[j]@TRANS)
            u+=coef*np.prod(lam**exps,axis=1)
            for b in range(3):
                ee=exps.copy();ee[b]-=1
                adu+=coef*exps[b]*(grad[b]@BETA)*np.prod(lam**ee,axis=1)
    scale=np.sqrt(area*np.sum(w*u*u));u/=scale;adu/=scale;f=u+adu
    result=dict(K_vertices=pts.tolist(),bubble_power=power,order=order,exact_l2=1.,exact_graph_sq=float(area*np.sum(w*adu**2)),load_l2=float(np.sqrt(area*np.sum(w*f*f))),levels=[])
    for n in [4,8]:
        m=mesh(n);_,J,_,mat,_=assemble(m,'scalar',order=4)
        if n==8:t=K;bary=lam
        else:
            cc=m['pts'][m['tri']].mean(1);ct=pts.mean(0)
            allb=1/3+np.einsum('ti,tji->tj',ct-cc,m['grad'])
            t=int(np.where(np.min(allb,axis=1)>-1e-12)[0][0])
            bary=1/3+(x-cc[t])@m['grad'][t].T
        rhs=np.zeros(len(m['pts']));rhs[m['tri'][t]]=area*np.einsum('q,qi,q->i',w,bary,f)
        uh=spsolve(mat,rhs);common_h=np.sqrt(2)/8
        masssq=0.;derivsq=0.;boundarysq=0.
        for tr,ar,gr in zip(m['tri'],m['area'],m['grad']):
            vals=uh[tr];masssq+=ar/12*(np.sum(vals)**2+vals@vals);derivsq+=ar*((vals@gr)@BETA)**2
        for aa,bb,tt,ll,nx,ny in m['boundary']:
            va,vb=uh[[int(aa),int(bb)]];boundarysq+=.5*ll*abs(BETA@np.array([nx,ny]))*(va*va+va*vb+vb*vb)/3
        cross=area*np.sum(w*u*(bary@uh[m['tri'][t]]))
        dval=(uh[m['tri'][t]]@m['grad'][t])@BETA
        dcross=area*np.sum(w*adu*dval)
        error_sq=1+masssq-2*cross+boundarysq+common_h*(result['exact_graph_sq']+derivsq-2*dcross)
        result['levels'].append(dict(n=n,load_vector_norm=float(np.linalg.norm(rhs)),solution_l2=float(np.sqrt(masssq)),common_E1=float(np.sqrt(error_sq))))
    result['q1']=result['levels'][1]['common_E1']/result['levels'][0]['common_E1']
    return result

def run(output):
    data={'metadata':dict(beta=BETA.tolist(),gamma=GAMMA,domain='unit square',triangulation='each square split SW--NE',mesh_size='sqrt(2)/N'), 'checks':checks(),'scalar':[],'system':[]}
    for kind,ks,ns,alphas in [('scalar',[2,8,16],[4,8,16,32,64,128,256],[0.]),('system',[4],[8,16,32,64],[0.,.01,.1,1.])]:
        for k in ks:
            for alpha in alphas:
                prev=None
                for n in ns:
                    t=time.time();order=max(10,10+int(np.ceil(2*k/n)))
                    m=mesh(n);u,J,rr,mat,rhs=assemble(m,kind,k,alpha,order)
                    r=measure(m,u,kind,k,order+2);r.update(n=n,k=k,alpha=alpha,ndof=u.size,algebraic_relative_residual=rr,quadrature_order=order)
                    r['penalty']=float(u.ravel()@(J@u.ravel()));r['E0']=norm_at(r,m['h'],0);r['E1']=norm_at(r,m['h'])
                    r['eta']=float(np.sqrt(min(1,m['h'])*r['residualsq']+r['boundary_residualsq']+r['penalty']))
                    if prev:
                        r['q0']=r['E0']/norm_at(prev,m['h'],0);r['q1']=r['E1']/norm_at(prev,m['h'])
                    data[kind].append(r);prev=r
                    print(kind,k,alpha,n,'E1',r['E1'],'q1',r.get('q1'),f'{time.time()-t:.2f}s',flush=True)
                    Path(output).write_text(json.dumps(data,indent=2))
    # Independent higher quadrature repetition on the most oscillatory coarse scalar solve
    # and a representative coupled system. Compare the solved coefficients and diagnostics.
    data['quadrature_checks']=[]
    for kind,k,n,alpha in [('scalar',16,4,0.),('scalar',16,16,0.),('system',4,16,.1)]:
        order=10+int(np.ceil(2*k/n));m=mesh(n)
        u,J,_,_,_=assemble(m,kind,k,alpha,order)
        v,_,_,_,_=assemble(m,kind,k,alpha,order+8)
        r=measure(m,u,kind,k,order+2);s=measure(m,v,kind,k,order+10)
        check=dict(kind=kind,k=k,n=n,alpha=alpha,coefficient_relative_change=float(np.linalg.norm(u-v)/max(np.linalg.norm(v),1e-30)),E1_relative_change=float(abs(norm_at(r,m['h'])-norm_at(s,m['h']))/norm_at(s,m['h'])))
        print('quadrature',check,flush=True);data['quadrature_checks'].append(check)
    data['kernel']=kernel_experiment()
    data['invisible']=invisible_experiment()
    data['invisible_quadrature_check']=invisible_experiment(30)
    Path(output).write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='results.json');args=parser.parse_args();run(args.output)
