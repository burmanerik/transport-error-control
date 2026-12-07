"""Separate certification experiment; does not edit the review or its packages.

Curved-layer data: Burman (2009), Section 5. Coarse field: initial 81-dof CIP.
Certificate: d=||v-u_H||, Delta=M(v), theta=Delta/d; theta<=1/3 certifies
half contraction. Quadratic reconstruction is continuous across every edge.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
from matplotlib.tri import Triangulation
from curved_layer import geometry,beta,exact,polar_rule,edge_rule,assemble,refine,MU,CENTER
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'inputs'
A=1.8
TMAX=np.pi/(2*np.sqrt(2))
KAPPA=MU+A/2
RHO_MIN=np.exp(-A*TMAX)

def rho(x):
    z=x-CENTER;r=np.linalg.norm(z,axis=-1)
    travel=r*np.arctan2(z[...,0],z[...,1])
    return np.exp(-A*travel)

def recovery(m,u,nnear=12):
    p=m['pts'];dist,idx=cKDTree(p).query(p,k=min(nnear,len(p)))
    scale=dist[:,-1];xy=(p[idx]-p[:,None,:])/scale[:,None,None];x=xy[:,:,0];y=xy[:,:,1]
    P=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],axis=2)
    coeff=np.einsum('tij,tj->ti',np.linalg.pinv(P),u[idx])
    a,b=m['edges'].T;mid=(p[a]+p[b])/2
    vals=[]
    for end in [a,b]:
        xy=(mid-p[end])/scale[end,None];x,y=xy.T
        Q=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]
        vals.append(np.einsum('ti,ti->t',Q,coeff[end]))
    edgeval=.5*(vals[0]+vals[1])
    return np.c_[u[m['tri']],edgeval[m['te']]],edgeval

def coarse_on_fine(m,bm,bu):
    ctr=m['pts'][m['tri']].mean(axis=1)
    ids=Triangulation(bm['pts'][:,0],bm['pts'][:,1],bm['tri']).get_trifinder()(ctr[:,0],ctr[:,1])
    assert np.all(ids>=0)
    g=np.einsum('ti,tij->tj',bu[bm['tri']],bm['grad'])
    # Every auxiliary mesh refines the original 8x8 mesh; verify containment.
    bary=1/3+np.einsum('tvi,tji->tvj',m['pts'][m['tri']]-bm['pts'][bm['tri'][ids]].mean(axis=1)[:,None,:],bm['grad'][ids])
    assert np.min(bary)>-1e-10
    vals=bu[bm['tri'][ids,0]]+np.einsum('ti,ti->t',m['pts'][m['tri'][:,0]]-bm['pts'][bm['tri'][ids,0]],g[ids])
    return vals,g[ids]

def shape(m,t,xy):
    gr=m['grad'][t];lam=(xy-m['pts'][m['tri'][t,0]])@gr.T;lam[:,0]+=1
    phi=np.c_[lam*(2*lam-1),4*lam[:,0]*lam[:,1],4*lam[:,1]*lam[:,2],4*lam[:,2]*lam[:,0]]
    grad=(4*lam[:,:,None]-1)*gr[None,:,:]
    grad=np.concatenate([grad,np.stack([4*(lam[:,i,None]*gr[j]+lam[:,j,None]*gr[i]) for i,j in [(0,1),(1,2),(2,0)]],axis=1)],axis=1)
    return lam,phi,grad

def certify(m,u,eps,bm,bu,order=10,loc_override=None,field_label="P2 recovery"):
    loc,edgeval=recovery(m,u)
    if loc_override is not None:loc=loc_override
    coarseval,coarsegrad=coarse_on_fine(m,bm,bu)
    rawgrad=np.einsum('ti,tij->tj',u[m['tri']],m['grad'])
    sums=np.zeros((2,7)) # error^2,d^2,R^2,Rrho^2,B^2,Brho^2,disc^2
    baseerr=0.
    for t,vs in enumerate(m['tri']):
        xy,w=polar_rule(m['pts'][vs],eps,order);ue=exact(xy,eps);bv=beta(xy);rh=rho(xy)
        lam,phi,grad=shape(m,t,xy);raw=lam@u[vs];v=phi@loc[t];dv=np.einsum('qid,i,qd->q',grad,loc[t],bv)
        base=coarseval[t]+(xy-m['pts'][vs[0]])@coarsegrad[t]
        baseerr+=w@((ue-base)**2)
        for i,(val,der) in enumerate([(raw,bv@rawgrad[t]),(v,dv)]):
            rr=der+MU*val
            sums[i,0]+=w@((ue-val)**2);sums[i,1]+=w@((val-base)**2)
            sums[i,2]+=w@(rr*rr);sums[i,3]+=w@(rh*rr*rr);sums[i,6]+=w@((val-raw)**2)
    for e in np.flatnonzero(m['second']<0):
        a,b=m['edges'][e];xy,w,fl=edge_rule(m['pts'][a],m['pts'][b],eps,order+4)
        wt=w*np.maximum(-(beta(xy)@m['normal'][e]),0);rh=rho(xy);g=exact(xy,eps)
        raw=fl@u[[a,b]];_,ph,_=shape(m,m['first'][e],xy);v=ph@loc[m['first'][e]]
        for i,val in enumerate([raw,v]):
            sums[i,4]+=wt@((g-val)**2);sums[i,5]+=(wt*rh)@((g-val)**2)
    rows=[]
    for method,s in zip(['CIP',field_label],sums):
        error,d,R,Rw,B,Bw,disc=np.sqrt(s)
        delta0=np.sqrt(s[2]/MU**2+s[4]/MU)
        deltaw=np.sqrt((s[3]/KAPPA**2+s[5]/KAPPA)/RHO_MIN)
        row=dict(field=method,error=float(error),d=float(d),residual=float(R),inflow=float(B),weighted_residual=float(Rw),weighted_inflow=float(Bw),Delta_unweighted=float(delta0),Delta=float(deltaw),theta_unweighted=float(delta0/d) if d>1e-14 else None,theta=float(deltaw/d) if d>1e-14 else None,lower=float(max(0,d-deltaw)),upper=float(d+deltaw),base_error=float(np.sqrt(baseerr)),true_contraction=float(error/np.sqrt(baseerr)),recovery_discrepancy=float(disc),certified_half=bool(deltaw<=d/3))
        assert error<=deltaw*(1+1e-9)
        assert row['lower']<=row['base_error']*(1+1e-9)<=row['upper']*(1+1e-9)
        rows.append(row)
    rows[1]['theta_CIP_via_recovery']=float((rows[1]['Delta']+rows[1]['recovery_discrepancy'])/rows[0]['d']) if rows[0]['d']>1e-14 else None
    return rows

def load(eps,mode,level,folder=SOURCE):
    d=np.load(folder/f'curved_{eps:g}_{mode}_{level}.npz');return geometry(d['pts'],d['tri']),d['u']

def run(out):
    old=json.loads((SOURCE/'curved_layer_results.json').read_text());results=dict(metadata=dict(mu=MU,weight_exponent=A,travel_max=TMAX,kappa=KAPPA,rho_min=RHO_MIN,coarse_dofs=81,relative_threshold=1/3,recovery='P2: vertices retained, edge values from averaged endpoint quadratic least-squares fits to 12 nearest vertices'),rows=[],checks={})
    for eps in [.01,1e-8]:
        bm,bu=load(eps,'uniform',0)
        for mode,levels in [('uniform',[1,2,3,4]),('adaptive',[19,39,59])]:
            for level in levels:
                tic=time.time();m,u=load(eps,mode,level);rows=certify(m,u,eps,bm,bu)
                for r in rows:r.update(eps=eps,mode=mode,level=level,dofs=len(u),elements=len(m['tri']),seconds=time.time()-tic)
                results['rows']+=rows;out.write_text(json.dumps(results,indent=2));print([(r['eps'],mode,level,r['field'],r['theta'],r['error']) for r in rows],flush=True)
    m,u=load(.01,'uniform',1);p=m['pts'];f=lambda p:1+p[:,0]+2*p[:,1]+3*p[:,0]**2+4*p[:,0]*p[:,1]+5*p[:,1]**2
    loc,edge=recovery(m,f(p));results['checks']['quadratic_patch_max_error']=float(np.max(np.abs(edge-f(p[m['edges']].mean(axis=1)))))
    assert results['checks']['quadratic_patch_max_error']<1e-11
    out.write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'certification_results.json');a=p.parse_args();run(a.output)
