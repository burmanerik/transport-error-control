"""Curved characteristic layer: P1 CIP, conforming longest-edge refinement.
Python + NumPy/SciPy. Exact solution and velocity from Burman (2009), Section 5.
Error integration uses polar rays through each triangle, splitting at the layer.
Run python curved_layer.py --output curved_layer_results.json
"""
import argparse, json, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from transport_experiments import mesh, quadrature
leggauss = lru_cache(None)(leggauss)
MU=.1
GAMMA=.01
CENTER=np.array([0.,-1.])

def beta(x):
    z=x-CENTER;r=np.linalg.norm(z,axis=-1)
    return np.stack([z[...,1]/r,-z[...,0]/r],axis=-1)

def exact(x,eps):
    z=x-CENTER;r=np.linalg.norm(z,axis=-1);theta=np.arctan2(z[...,1],z[...,0])
    return np.exp(MU*r*theta)*np.arctan((r-1.5)/eps)

def geometry(p,tr):
    tr=tr.copy();x=p[tr];a=x[:,1]-x[:,0];b=x[:,2]-x[:,0];det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    flip=det<0;tr[flip]=tr[flip][:,[0,2,1]];x=p[tr]
    ar=np.abs(det)/2
    gr=np.stack([np.c_[x[:,1,1]-x[:,2,1],x[:,2,0]-x[:,1,0]],
                 np.c_[x[:,2,1]-x[:,0,1],x[:,0,0]-x[:,2,0]],
                 np.c_[x[:,0,1]-x[:,1,1],x[:,1,0]-x[:,0,0]]],1)/(2*ar[:,None,None])
    ed=np.sort(np.concatenate([tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]]]),axis=1)
    edges,inv=np.unique(ed,axis=0,return_inverse=True);te=inv.reshape(3,-1).T
    inc=[[] for _ in edges]
    for t,ee in enumerate(te):
        for e in ee:inc[e].append(t)
    tangent=p[edges[:,1]]-p[edges[:,0]];length=np.linalg.norm(tangent,axis=1)
    normal=np.c_[tangent[:,1],-tangent[:,0]]/length[:,None]
    first=np.array([a[0] for a in inc]);second=np.array([a[1] if len(a)==2 else -1 for a in inc])
    bd=second<0;mid=p[edges].mean(axis=1)
    flip=bd & (np.einsum('ei,ei->e',normal,x[first].mean(axis=1)-mid)>0);normal[flip]*=-1
    angles=[]
    for k in range(3):
        a=x[:,(k+1)%3]-x[:,k];b=x[:,(k+2)%3]-x[:,k]
        angles.append(np.arccos(np.clip(np.einsum('ti,ti->t',a,b)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1),-1,1)))
    return dict(pts=p,tri=tr,area=ar,grad=gr,edges=edges,te=te,length=length,normal=normal,first=first,second=second,h=length[te].max(axis=1),minangle=float(np.min(angles)*180/np.pi))

def refine(m,marked):
    """Conforming longest-edge bisection closure of marked triangle edges.

    Before splitting an edge, recursively split any longer edge in its
    incident triangles. Original parent indices are retained for error ratios.
    """
    pp=[x.copy() for x in m['pts']];tri=[tuple(t) for t in m['tri']]
    parents=list(range(len(tri)));active=set(range(len(tri)));inc={}
    def edges(t):
        a,b,c=tri[t];return [tuple(sorted(e)) for e in [(a,b),(b,c),(c,a)]]
    def register(t):
        for e in edges(t):inc.setdefault(e,set()).add(t)
    for t in active:register(t)
    def length2(e):
        z=pp[e[0]]-pp[e[1]];return z@z
    def split(e):
        if e not in inc:return
        while True:
            need=None
            for t in list(inc[e]):
                longest=max(edges(t),key=lambda f:(length2(f),f))
                if length2(longest)>length2(e)*(1+1e-12):need=longest;break
            if need is None:break
            split(need)
            if e not in inc:return
        a,b=e;mid=len(pp);pp.append((pp[a]+pp[b])/2)
        affected=list(inc[e])
        for t in affected:
            c=next(v for v in tri[t] if v not in e)
            for edge in edges(t):
                inc[edge].remove(t)
                if not inc[edge]:del inc[edge]
            active.remove(t)
            for child in [(a,mid,c),(mid,b,c)]:
                i=len(tri);tri.append(child);parents.append(parents[t]);active.add(i);register(i)
    wanted=set()
    for t in marked:wanted.update(edges(int(t)))
    for e in sorted(wanted,key=lambda f:(-length2(f),f)):split(e)
    keep=sorted(active)
    return geometry(np.array(pp),np.array([tri[t] for t in keep])),np.array([parents[t] for t in keep])

def edge_rule(a,b,eps,order=12,layer=True):
    """Split at radii near the layer so even eps=1e-8 inflow is integrated."""
    v=b-a;z=a-CENTER;cuts=[0.,1.]
    radii=[1.5]
    if layer:
        scales=eps*10.**np.arange(0,max(1,int(np.ceil(np.log10(1/eps)))+1))
        radii+=list(1.5+scales)+list(1.5-scales)
    for r in radii:
        if r<=0:continue
        co=[v@v,2*(z@v),z@z-r*r];disc=co[1]**2-4*co[0]*co[2]
        if disc>=0:
            for t in [(-co[1]-np.sqrt(disc))/(2*co[0]),(-co[1]+np.sqrt(disc))/(2*co[0])]:
                if 0<t<1:cuts.append(t)
    cuts=np.unique(cuts);q,w=leggauss(order);q=(q+1)/2;w=w/2
    t=(cuts[:-1,None]+np.diff(cuts)[:,None]*q).ravel();ww=(np.diff(cuts)[:,None]*w).ravel()*np.linalg.norm(v)
    return a+t[:,None]*v,ww,np.c_[1-t,t]

def assemble(m,eps,order=8,patch=False):
    p=m['pts'];tr=m['tri'];ar=m['area'];gr=m['grad'];nv=len(p)
    lam,w,q,qw=quadrature(order);rows=[];cols=[];vals=[];rhs=np.zeros(nv)
    for start in range(0,len(tr),256):
        sl=slice(start,start+256);xy=lam@p[tr[sl]];bv=beta(xy)
        adv=np.einsum('tqd,tjd->tqj',bv,gr[sl])
        loc=ar[sl,None,None]*(MU*(np.ones((3,3))+np.eye(3))[None]/12+np.einsum('q,qi,tqj->tij',w,lam,adv))
        rows.append(np.broadcast_to(tr[sl,:,None],loc.shape).ravel());cols.append(np.broadcast_to(tr[sl,None,:],loc.shape).ravel());vals.append(loc.ravel())
        if patch:
            f=MU*(1+xy[...,0]+2*xy[...,1])+bv[...,0]+2*bv[...,1]
            load=np.einsum('t,q,qi,tq->ti',ar[sl],w,lam,f);np.add.at(rhs,tr[sl].ravel(),load.ravel())
    for e,(a,b) in enumerate(m['edges']):
        t=m['first'][e];s=m['second'][e];normal=m['normal'][e];le=m['length'][e]
        xy,ww,fl=edge_rule(p[a],p[b],eps,order+4,layer=(s<0 and not patch))
        bn=beta(xy)@normal
        if s>=0:
            dofs=np.r_[tr[t],tr[s]];jump=np.r_[gr[t]@normal,-gr[s]@normal]
            loc=GAMMA*le**2*np.sum(ww*bn**2)*np.outer(jump,jump)
        else:
            dofs=np.array([a,b]);weight=ww*np.maximum(-bn,0)
            loc=fl.T@(weight[:,None]*fl)
            g=1+xy[:,0]+2*xy[:,1] if patch else exact(xy,eps)
            np.add.at(rhs,dofs,fl.T@(weight*g))
        rows.append(np.broadcast_to(dofs[:,None],loc.shape).ravel());cols.append(np.broadcast_to(dofs[None,:],loc.shape).ravel());vals.append(loc.ravel())
    A=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(nv,nv)).tocsc()
    u=spsolve(A,rhs);res=np.linalg.norm(A@u-rhs)/max(np.linalg.norm(rhs),1e-30)
    return u,float(res)

def polar_rule(vertices,eps,order=10):
    """Triangle integration in (theta,r), with exact radial intersections.

    Angle intervals split at vertices and circle/edge intersections; radial
    intervals split at the layer and decade-spaced distances from it.
    """
    z=vertices-CENTER;th=np.arctan2(z[:,1],z[:,0]);angles=list(th)
    radii=[1.5];scales=eps*10.**np.arange(0,max(1,int(np.ceil(np.log10(1/eps)))+1))
    radii+=list(1.5+scales)+list(1.5-scales);radii=np.sort(np.array([r for r in radii if r>0]))
    # Only the central circle is needed for angular subdivision. The auxiliary
    # radial cuts are continuous partitions of a smooth integrand.
    for a,b in [(z[0],z[1]),(z[1],z[2]),(z[2],z[0])]:
        v=b-a;aa=v@v;bb=2*a@v;cc=a@a-1.5**2;disc=bb*bb-4*aa*cc
        if disc>=0:
            for s in [(-bb-np.sqrt(disc))/(2*aa),(-bb+np.sqrt(disc))/(2*aa)]:
                if 0<s<1:
                    q=a+s*v;angles.append(np.arctan2(q[1],q[0]))
    angles=np.unique(angles);q,w=leggauss(order);q=(q+1)/2;w=w/2
    theta=(angles[:-1,None]+np.diff(angles)[:,None]*q).ravel();tw=(np.diff(angles)[:,None]*w).ravel()
    d=np.c_[np.cos(theta),np.sin(theta)];rr=[]
    for a,b in [(z[0],z[1]),(z[1],z[2]),(z[2],z[0])]:
        v=b-a;den=d[:,0]*v[1]-d[:,1]*v[0]
        den=np.where(np.abs(den)<1e-30,1e-30,den)
        r=(a[0]*v[1]-a[1]*v[0])/den
        s=(a[0]*d[:,1]-a[1]*d[:,0])/den
        rr.append(np.where((s>=-1e-10)&(s<=1+1e-10)&(r>0),r,np.nan))
    rr=np.array(rr);lo=np.nanmin(rr,axis=0);hi=np.nanmax(rr,axis=0)
    cuts=np.sort(np.c_[lo,hi,np.clip(np.broadcast_to(radii,(len(lo),len(radii))),lo[:,None],hi[:,None])],axis=1)
    dl=np.diff(cuts,axis=1);ii,jj=np.where(dl>1e-15)
    r=cuts[ii,jj,None]+dl[ii,jj,None]*q
    xy=(CENTER+d[ii,None,:]*r[:,:,None]).reshape(-1,2)
    ww=(tw[ii,None]*dl[ii,jj,None]*w*r).ravel()
    return xy,ww

def measure(m,u,eps,old=None,parent=None,order=10):
    p=m['pts'];tr=m['tri'];gr=m['grad'];nt=len(tr)
    gu=np.einsum('ti,tij->tj',u[tr],gr);base=u[tr[:,0]]
    cell_l2=np.zeros(nt);cell_der=np.zeros(nt);cell_res=np.zeros(nt);cell_old=np.zeros(nt);old_l2=0.;area_err=0.
    if old is not None:
        om,ou=old;og=np.einsum('ti,tij->tj',ou[om['tri']],om['grad']);ob=ou[om['tri'][:,0]]
    for t in range(nt):
        xy,w=polar_rule(p[tr[t]],eps,order);ue=exact(xy,eps);bv=beta(xy)
        uh=base[t]+(xy-p[tr[t,0]])@gu[t];du=bv@gu[t]
        cell_l2[t]=w@((ue-uh)**2);cell_der[t]=w@((-MU*ue-du)**2)
        cell_res[t]=w@((du+MU*uh)**2)
        area_err=max(area_err,abs(w.sum()-m['area'][t])/m['area'][t])
        if old is not None:
            s=parent[t];v=ob[s]+(xy-om['pts'][om['tri'][s,0]])@og[s]
            old_l2+=w@((ue-v)**2);cell_old[t]=w@((-MU*ue-bv@og[s])**2)
    inflow=0.;trace=0.;old_trace=0.;pen=0.;eta_cell=m['h']*cell_res
    for e,(a,b) in enumerate(m['edges']):
        t=m['first'][e];s=m['second'][e];normal=m['normal'][e];le=m['length'][e]
        xy,w,fl=edge_rule(p[a],p[b],eps,order+4,layer=s<0);bn=beta(xy)@normal
        if s>=0:
            val=GAMMA*le**2*(w@(bn**2))*((gu[t]-gu[s])@normal)**2
            pen+=val;eta_cell[t]+=val/2;eta_cell[s]+=val/2
        else:
            err=exact(xy,eps)-fl@u[[a,b]];val=w@(np.maximum(-bn,0)*err**2)
            inflow+=val;eta_cell[t]+=val;trace+=w@(np.abs(bn)*err**2)
            if old is not None:
                s0=parent[t];v=ob[s0]+(xy-om['pts'][om['tri'][s0,0]])@og[s0]
                old_trace+=w@(np.abs(bn)*(exact(xy,eps)-v)**2)
    l2=cell_l2.sum();e0=MU*l2+.5*trace;e1=e0+m['h']@cell_der
    row=dict(dofs=len(p),elements=nt,hmax=float(m['h'].max()),hmin=float(m['h'].min()),minangle=m['minangle'],l2=float(np.sqrt(l2)),E0=float(np.sqrt(e0)),E1=float(np.sqrt(e1)),eta=float(np.sqrt(eta_cell.sum())),bulk=float(np.sqrt(m['h']@cell_res)),penalty=float(np.sqrt(pen)),inflow=float(np.sqrt(inflow)),area_quadrature_error=float(area_err))
    if old is not None:
        old0=MU*old_l2+.5*old_trace
        row.update(q0=float(np.sqrt(e0/old0)),q1=float(np.sqrt(e1/(old0+m['h']@cell_old))))
    return row,eta_cell

def run(output,levels=5,adapt_steps=60,order=10):
    result=dict(description=__doc__,mu=MU,gamma=GAMMA,runs=[],validation={})
    for eps in [.01,1e-8]:
        for mode in ['uniform','adaptive']:
            tic=time.time();mm=mesh(8);m=geometry(mm['pts'],mm['tri']);old=None;parent=None
            steps=levels if mode=='uniform' else adapt_steps
            for level in range(steps):
                u,res=assemble(m,eps);row,eta=measure(m,u,eps,old,parent,order)
                row.update(eps=eps,mode=mode,level=level,algebraic_residual=res)
                result['runs'].append(row);print(row,flush=True)
                output.write_text(json.dumps(result,indent=2))
                # Save meshes and nodal solutions for figures and independent checks.
                np.savez_compressed(output.parent/f'curved_{eps:g}_{mode}_{level}.npz',pts=m['pts'],tri=m['tri'],u=u,eta=eta)
                if level==steps-1 or (mode=='adaptive' and len(u)>8000):break
                old=(m,u)
                marked=np.arange(len(m['tri'])) if mode=='uniform' else np.flatnonzero(eta>=.5*eta.max())
                m,parent=refine(m,marked)
            print('completed',eps,mode,time.time()-tic,flush=True)
    mm=mesh(8);m=geometry(mm['pts'],mm['tri']);u,res=assemble(m,.01,patch=True)
    result['validation']['affine_patch_max_error']=float(np.max(np.abs(u-(1+m['pts'][:,0]+2*m['pts'][:,1]))))
    result['validation']['patch_algebraic_residual']=res
    output.write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--output',type=Path,default=Path('curved_layer_results.json'));pa.add_argument('--levels',type=int,default=5);pa.add_argument('--adapt-steps',type=int,default=60);pa.add_argument('--order',type=int,default=10);args=pa.parse_args();run(args.output,args.levels,args.adapt_steps,args.order)
