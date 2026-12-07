"""Adaptive continuous P2 least-squares auxiliary fields for certification.
Refine a Dörfler set carrying >=50% of the squared continuous majorant.
Stop at theta<=1/3, 20 solves, or 30000 auxiliary P2 unknowns.
"""
import json,time
import numpy as np
from curved_layer import quadrature,beta,edge_rule,exact,refine,assemble,MU
from run_certification import ROOT,load,rho,KAPPA,RHO_MIN,certify
from residual_minimization import least_squares

def indicators(m,loc,eps,order=10):
    p=m['pts'];tr=m['tri'];gr=m['grad'];ar=m['area'];lam,w,_,_=quadrature(order)
    phi=np.c_[lam*(2*lam-1),4*lam[:,0]*lam[:,1],4*lam[:,1]*lam[:,2],4*lam[:,2]*lam[:,0]]
    ind=np.zeros(len(tr))
    for start in range(0,len(tr),128):
        sl=slice(start,start+128);xy=lam@p[tr[sl]];bv=beta(xy)
        gg=(4*lam[None,:,:,None]-1)*gr[sl,None,:,:]
        gg=np.concatenate([gg,np.stack([4*(lam[None,:,i,None]*gr[sl,None,j,:]+lam[None,:,j,None]*gr[sl,None,i,:]) for i,j in [(0,1),(1,2),(2,0)]],axis=2)],axis=2)
        op=np.einsum('tqid,tqd->tqi',gg,bv)+MU*phi[None,:,:]
        residual=np.einsum('tqi,ti->tq',op,loc[sl])
        ind[sl]=ar[sl]*np.einsum('q,tq,tq->t',w,rho(xy),residual**2)/(KAPPA**2*RHO_MIN)
    for e in np.flatnonzero(m['second']<0):
        t=m['first'][e];a,b=m['edges'][e];xy,w,fl=edge_rule(p[a],p[b],eps,order+6)
        bn=beta(xy)@m['normal'][e]
        lam=(xy-p[tr[t,0]])@gr[t].T;lam[:,0]+=1
        ph=np.c_[lam*(2*lam-1),4*lam[:,0]*lam[:,1],4*lam[:,1]*lam[:,2],4*lam[:,2]*lam[:,0]]
        ind[t]+=np.sum(w*rho(xy)*np.maximum(-bn,0)*(exact(xy,eps)-ph@loc[t])**2)/(KAPPA*RHO_MIN)
    return ind

if __name__=='__main__':
    dest=ROOT/'adaptive_results.json';result={'method':'adaptive P2 residual minimization','bulk_fraction':.5,'rows':[]}
    for eps in [.01,1e-8]:
        bm,bu=load(eps,'uniform',0);m=bm
        for level in range(20):
            tic=time.time();loc,z,res,secs=least_squares(m,eps)
            # Raw-CIP reference is computed on the same mesh; neither exact
            # errors nor this CIP reference are used in marking or acceptance.
            u,cipres=assemble(m,eps)
            rows=certify(m,u,eps,bm,bu,loc_override=loc,field_label='P2 residual minimization')
            ind=indicators(m,loc,eps);row=rows[1]
            row.update(eps=eps,mode='certificate-adaptive',level=level,dofs=len(z),vertex_dofs=len(u),elements=len(m['tri']),algebraic_residual=res,solve_seconds=secs,total_seconds=time.time()-tic,indicator_consistency=float(abs(ind.sum()/row['Delta']**2-1)))
            result['rows'].append(row);dest.write_text(json.dumps(result,indent=2));np.savez_compressed(ROOT/f'adaptive_{eps:g}_{level}.npz',pts=m['pts'],tri=m['tri'],local=loc,z=z,cip=u,indicator=ind)
            print(row,flush=True)
            if row['certified_half'] or len(z)>=30000:break
            idx=np.argsort(ind)[::-1];n=np.searchsorted(np.cumsum(ind[idx]),.5*ind.sum())+1
            m,_=refine(m,idx[:n])
