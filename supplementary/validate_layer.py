import json
from convection_diffusion import *
from scipy.integrate import quad
from scipy.special import k1e
out={}
# Independently adaptive integration of the original kernel, with scale breakpoints.
def ref(x,t,eps):
 a=.5/eps
 def f(s):
  r=np.hypot(x,s);return a*x/(np.pi*r)*np.exp(-a*s*s/(r+x))*k1e(a*r)
 pts=sorted(set([0.,abs(t)]+[s for s in [x,np.sqrt(2*eps*x),eps] if 0<s<abs(t)]))
 v=sum(quad(f,p,q,epsabs=2e-13,epsrel=2e-12,limit=200)[0] for p,q in zip(pts[:-1],pts[1:]))
 return .5+np.sign(t)*v
sample=np.array([[x,.5+t] for x in [1e-5,.001,.1,1.] for t in [-.3,-.01,.01,.3]])
maxu=maxg=maxref=0.
for eps in [1.,.01,1e-5]:
 u,g=exact(sample,eps,order=48);uu,gg=exact(sample,eps,order=96)
 maxu=max(maxu,float(np.max(abs(u-uu))));maxg=max(maxg,float(np.max(abs(g-gg))))
 ur=np.array([ref(x,y-.5,eps) for x,y in sample]);maxref=max(maxref,float(np.max(abs(u-ur))))
out['kernel_order48_vs96_value']=maxu;out['kernel_order48_vs96_gradient']=maxg;out['adaptive_kernel_value_check']=maxref
assert maxu<1e-10 and maxref<1e-10 and maxg<1e-8
pts=np.array([[.03,.51],[.1,.52],[.5,.48],[1.,.6]])
errors=[]
for eps in [1.,.01,.0001]:
 u,g=exact(pts,eps,order=80);d=1e-6
 up,gp=exact(pts+[d,0],eps,order=80);um,gm=exact(pts-[d,0],eps,order=80)
 vp,hp=exact(pts+[0,d],eps,order=80);vm,hm=exact(pts-[0,d],eps,order=80)
 lap=(gp[:,0]-gm[:,0]+hp[:,1]-hm[:,1])/(2*d)
 errors.append(float(np.max(abs(-eps*lap+g[:,0])/(1+abs(g[:,0])+eps*abs(lap)))))
out['finite_difference_pde_scaled_defect']=max(errors);assert max(errors)<1e-7
out['quadrature_checks']=[]
for shift,eps,n in [(0.,1.,16),(0.,1e-5,16),(.125,1.,32),(.125,.001,32),(.125,1e-5,16)]:
 m,A,f,J=assemble(n,eps,shift,order=16);u=spsolve(A.tocsc(),f)
 _,A2,f2,_=assemble(n,eps,shift,order=32);v=spsolve(A2.tocsc(),f2)
 d=measure(m,u,J,eps,shift,order=12,korder=48);e=measure(m,v,J,eps,shift,order=24,korder=64)
 row={'n':n,'eps':eps,'shift':shift,'solution_relative_change':float(np.linalg.norm(u-v)/np.linalg.norm(v))}
 for key in ['l2','E','eta']:
  if d[key] is not None:row[key+'_relative_change']=abs(d[key]-e[key])/e[key]
 out['quadrature_checks'].append(row);print(row,flush=True)
Path('reproduced_layer_validation.json').write_text(json.dumps(out,indent=2));print(out)
