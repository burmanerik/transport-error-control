"""Validate successful certificates and representative failed tests."""
import json
import numpy as np
from run_certification import ROOT,load,certify,geometry,shape,recovery,rho,TMAX
from residual_minimization import least_squares,patch_field
checks={}
m,u=load(.01,'uniform',0);loc,z,res,secs=least_squares(m,.01,patch=True)
p=m['pts'];nodes=np.r_[p,p[m['edges']].mean(axis=1)]
checks['P2_manufactured_patch_max_error']=float(np.max(np.abs(z-patch_field(nodes)[0])))
checks['P2_patch_algebraic_residual']=res
assert checks['P2_manufactured_patch_max_error']<1e-9
# Independent check of reconstructed gradients and quadratic reproduction.
uq=patch_field(p)[0];rec,_=recovery(m,uq);errors=[]
for t in range(len(m['tri'])):
 xy=np.array([[.2,.3,.5],[.6,.1,.3]])@p[m['tri'][t]]
 _,phi,gg=shape(m,t,xy);v=phi@rec[t];dv=np.einsum('qid,i->qd',gg,rec[t]);ev,eg=patch_field(xy)
 errors.extend([np.max(np.abs(v-ev)),np.max(np.abs(dv-eg))])
checks['recovery_value_and_gradient_patch_error']=float(max(errors));assert max(errors)<1e-10
checks['higher_order']=[]
for eps in [.01,1e-8]:
 bm,bu=load(eps,'uniform',0)
 # Validate final adaptive residual-minimizing solution and transfer to CIP.
 result=json.loads((ROOT/'adaptive_results.json').read_text())
 row=[r for r in result['rows'] if r['eps']==eps][-1];lev=row['level']
 data=np.load(ROOT/f'adaptive_{eps:g}_{lev}.npz');m=geometry(data['pts'],data['tri']);u=data['cip'];loc=data['local']
 high=certify(m,u,eps,bm,bu,order=20,loc_override=loc,field_label='P2 residual minimization')
 loc2,z2,res,secs=least_squares(m,eps,order=16)
 alternative=certify(m,u,eps,bm,bu,order=20,loc_override=loc2,field_label='P2 residual minimization')[1]
 changes={k:abs(high[1][k]/row[k]-1) for k in ['Delta','d','theta','error']}
 assembly_changes={k:abs(alternative[k]/high[1][k]-1) for k in ['Delta','d','theta','error']}
 entry=dict(eps=eps,mode='certificate-adaptive',level=lev,dofs=row['dofs'],quadrature_relative_changes=changes,assembly_relative_changes=assembly_changes,high_order_rows=high,assembly_algebraic_residual=res)
 checks['higher_order'].append(entry);print(entry,flush=True)
 # Validate local recovery on the finest existing uniform mesh.
 m,u=load(eps,'uniform',4)
 low=certify(m,u,eps,bm,bu,order=10);high=certify(m,u,eps,bm,bu,order=20)
 changes=[{k:abs(h[k]/l[k]-1) for k in ['Delta','d','theta','error']} for l,h in zip(low,high)]
 checks['higher_order'].append(dict(eps=eps,mode='uniform',level=4,fields=['CIP','P2 recovery'],quadrature_relative_changes=changes))
 print('uniform recovery quadrature',eps,changes,flush=True)
(ROOT/'validation_results.json').write_text(json.dumps(checks,indent=2))
print('patch',checks['P2_manufactured_patch_max_error'],checks['recovery_value_and_gradient_patch_error'],flush=True)
