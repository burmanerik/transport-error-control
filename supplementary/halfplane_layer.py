"""Exact half-plane solution of -eps*Delta u + u_x = 0 with a step trace.

Scaled Bessel kernels are integrated centrally or in the tail. Terms beyond
an exponential argument of 45 are neglected (double-precision evaluation).
The x=0 trace uses H(0)=1/2; derivative placeholders there are zero and
are not used to impose Neumann data. At eps=0 the transport step is returned;
its returned gradient represents the streamline derivative, not the singular
transverse distribution, and must not be used in a diffusive energy norm.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import k0e,k1e
from scipy.integrate import quad

def exact(xy,eps,shift=0.,order=48,gradients=True):
    xy=np.asarray(xy); shape=xy.shape[:-1];x=(xy[...,0]+shift).ravel();t=(xy[...,1]-.5).ravel()
    u=np.where(t>0,1.,np.where(t<0,0.,.5));ux=np.zeros_like(u);uy=np.zeros_like(u)
    if eps==0:return u.reshape(shape),np.stack([ux,uy],-1).reshape(shape+(2,))
    a=.5/eps;r=np.hypot(x,t);exp_arg=a*t*t/(r+x+1e-300)
    active=(x>0)&(exp_arg<45)
    ids=np.where(active)[0];z,w=leggauss(order);z=(z+1)/2;w=w/2
    for start in range(0,len(ids),4096):
        ii=ids[start:start+4096];xx=x[ii];tt=t[ii]
        width=xx/np.sqrt(1+a*xx);th=np.arctan(abs(tt)/width)
        tail=abs(tt)>2*width
        angle=th[:,None]*z;ss=width[:,None]*np.tan(angle)
        jac=width[:,None]/np.cos(angle)**2*th[:,None]
        if np.any(tail):
            smax=np.sqrt((45/a)*(2*xx[tail]+45/a))
            vmax=np.log(smax/abs(tt[tail]))
            ss[tail]=abs(tt[tail,None])*np.exp(vmax[:,None]*z)
            jac[tail]=ss[tail]*vmax[:,None]
        rr=np.hypot(xx[:,None],ss)
        ex=np.exp(-a*ss*ss/(rr+xx[:,None]));b1=k1e(a*rr)
        P=a*xx[:,None]/(np.pi*rr)*ex*b1
        integ=np.sum(P*jac*w,axis=1)
        u[ii]=np.where(tail,np.where(tt>0,1-integ,integ),.5+np.sign(tt)*integ)
        if gradients:
            # Differentiate the original kernel at fixed transverse coordinate.
            Px=a/np.pi*ex*((1/rr-2*xx[:,None]**2/rr**3+a*xx[:,None]/rr)*b1-a*xx[:,None]**2/rr**2*k0e(a*rr))
            ux[ii]=np.where(tail,-1,1)*np.sign(tt)*np.sum(Px*jac*w,axis=1)
            rt=r[ii];uy[ii]=a*xx/(np.pi*rt)*np.exp(-exp_arg[ii])*k1e(a*rt)
    return u.reshape(shape),np.stack([ux,uy],-1).reshape(shape+(2,))

