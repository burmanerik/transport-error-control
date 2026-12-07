"""Independent higher-order quadrature and nested-mesh consistency checks."""
from pathlib import Path
import argparse,json
import numpy as np
from curved_layer import geometry,assemble,measure,refine

def validate(folder):
 out=folder/'curved_layer_results.json';result=json.loads(out.read_text());checks=[]
 for eps in [.01,1e-8]:
  for mode in ['uniform','adaptive']:
   runs=sorted([r for r in result['runs'] if r['eps']==eps and r['mode']==mode],key=lambda r:r['level'])
   row=runs[-2] if mode=='uniform' else runs[-1];lev=row['level']
   d=np.load(folder/f'curved_{eps:g}_{mode}_{lev}.npz');m=geometry(d['pts'],d['tri']);u=d['u']
   prev=np.load(folder/f'curved_{eps:g}_{mode}_{lev-1}.npz');pm=geometry(prev['pts'],prev['tri'])
   mark=np.arange(len(pm['tri'])) if mode=='uniform' else np.flatnonzero(prev['eta']>=.5*prev['eta'].max())
   nm,parent=refine(pm,mark)
   assert np.array_equal(nm['tri'],m['tri']) and np.array_equal(nm['pts'],m['pts'])
   high,_=measure(m,u,eps,(pm,prev['u']),parent,order=20)
   u2,res=assemble(m,eps,order=16)
   # Nodal comparison is supplemented by remeasuring the error and indicator.
   alt,_=measure(m,u2,eps,order=20)
   ndiff=np.linalg.norm(u2-u)/np.linalg.norm(u)
   metrics=['l2','E0','E1','eta','q0','q1']
   diff={k:abs(high[k]/row[k]-1) for k in metrics}
   assembly={k:abs(alt[k]/high[k]-1) for k in ['l2','E0','E1','eta']}
   assert len(m['pts'])-len(m['edges'])+len(m['tri'])==1
   assert abs(m['area'].sum()-1)<1e-12
   bd=m['edges'][m['second']<0];mid=m['pts'][bd].mean(axis=1)
   assert np.all(np.any(np.isclose(mid,0)|np.isclose(mid,1),axis=1))
   entry=dict(eps=eps,mode=mode,level=lev,dofs=len(u),quadrature_relative_changes=diff,assembly_relative_changes=assembly,nodal_solution_change=float(ndiff),algebraic_residual=res,minangle=m['minangle'],area_sum=float(m['area'].sum()))
   checks.append(entry);print(entry,flush=True)
 result['validation']['higher_order_checks']=checks
 out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',nargs='?',type=Path,default=Path(__file__).resolve().parent);validate(p.parse_args().folder)
