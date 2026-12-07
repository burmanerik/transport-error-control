"""Continuous P2 auxiliary solve minimizing the weighted residual majorant.
This is an additional global least-squares solve, not local postprocessing.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from curved_layer import quadrature,beta,edge_rule,exact,MU
from run_certification import ROOT,load,rho,KAPPA,certify,recovery

def patch_field(x):
    xx=x[...,0];y=x[...,1]
    val=1+xx+2*y+3*xx*xx+4*xx*y+5*y*y
    grad=np.stack([1+6*xx+4*y,2+4*xx+10*y],axis=-1)
    return val,grad

def least_squares(m,eps,order=8,patch=False):
    p=m['pts'];tr=m['tri'];gr=m['grad'];ar=m['area'];nv=len(p);ne=len(m['edges']);nd=nv+ne
    dofs=np.c_[tr,nv+m['te']];lam,w,_,_=quadrature(order)
    phi=np.c_[lam*(2*lam-1),4*lam[:,0]*lam[:,1],4*lam[:,1]*lam[:,2],4*lam[:,2]*lam[:,0]]
    rows=[];cols=[];vals=[];rhs=np.zeros(nd)
    for start in range(0,len(tr),128):
        sl=slice(start,start+128);xy=lam@p[tr[sl]];bv=beta(xy)
        gg=(4*lam[None,:,:,None]-1)*gr[sl,None,:,:]
        gg=np.concatenate([gg,np.stack([4*(lam[None,:,i,None]*gr[sl,None,j,:]+lam[None,:,j,None]*gr[sl,None,i,:]) for i,j in [(0,1),(1,2),(2,0)]],axis=2)],axis=2)
        op=np.einsum('tqid,tqd->tqi',gg,bv)+MU*phi[None,:,:]
        loc=np.einsum('t,q,tq,tqi,tqj->tij',ar[sl],w,rho(xy)/KAPPA**2,op,op)
        dd=dofs[sl]
        if patch:
            pv,pg=patch_field(xy);f=MU*pv+np.einsum('tqd,tqd->tq',bv,pg)
            load=np.einsum('t,q,tq,tqi,tq->ti',ar[sl],w,rho(xy)/KAPPA**2,op,f)
            np.add.at(rhs,dd.ravel(),load.ravel())
        rows.append(np.broadcast_to(dd[:,:,None],loc.shape).ravel());cols.append(np.broadcast_to(dd[:,None,:],loc.shape).ravel());vals.append(loc.ravel())
    for e in np.flatnonzero(m['second']<0):
        a,b=m['edges'][e];xy,w,fl=edge_rule(p[a],p[b],eps,order+6)
        bn=beta(xy)@m['normal'][e];weight=w*rho(xy)*np.maximum(-bn,0)/KAPPA
        ph=np.c_[fl*(2*fl-1),4*fl[:,0]*fl[:,1]];dd=np.array([a,b,nv+e])
        loc=ph.T@(weight[:,None]*ph)
        rows.append(np.broadcast_to(dd[:,None],loc.shape).ravel());cols.append(np.broadcast_to(dd[None,:],loc.shape).ravel());vals.append(loc.ravel())
        np.add.at(rhs,dd,ph.T@(weight*(patch_field(xy)[0] if patch else exact(xy,eps))))
    mat=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(nd,nd)).tocsc()
    tic=time.time();z=spsolve(mat,rhs);secs=time.time()-tic;res=np.linalg.norm(mat@z-rhs)/np.linalg.norm(rhs)
    return z[dofs],z,float(res),secs

if __name__=='__main__':
    dest=ROOT/'least_squares_results.json';result={'method':'P2 residual minimization','rows':[]}
    for eps in [.01,1e-8]:
        bm,bu=load(eps,'uniform',0)
        for level in [1,2,3,4]:
            m,u=load(eps,'uniform',level);tic=time.time();loc,z,res,secs=least_squares(m,eps)
            rows=certify(m,u,eps,bm,bu,loc_override=loc,field_label='P2 residual minimization')
            row=rows[1];row.update(eps=eps,mode='uniform',level=level,dofs=len(z),vertex_dofs=len(u),algebraic_residual=res,solve_seconds=secs,total_seconds=time.time()-tic)
            result['rows'].append(row);dest.write_text(json.dumps(result,indent=2));np.savez_compressed(ROOT/f'least_squares_{eps:g}_{level}.npz',z=z,local=loc)
            print(row,flush=True)
