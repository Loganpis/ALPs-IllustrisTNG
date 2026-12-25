"""Calibration of noisy_spectra.py with Gaussian input fields, and a check of the expected chi-square against spectra with real Poisson noise.
Usage: python closure_noisy.py OUT CATALOG CUTOUT_PATTERN - START STEP"""
import sys, os, time, ctypes as C, numpy as np
import closure_fields as cf; from closure_fields import draw; from gaussian_fields import *; import gaussian_fields as gf; rp=gf.rp; OUT=gf.OUT; AR=gf.AR; H=os.path.dirname(os.path.abspath(__file__))
s=open(H+'/noisy_spectra.py').read(); s=s[s.index('L=C.CDLL'):s.index('for i in range(int(a)')].replace('IN,OUT,a,b=sys.argv[1:5]; ','').replace('D=4;','D=2;'); exec(s); Path=gf.Path
GC=np.array([5,10,20])*1e-13
def one(i):
    f=f'{OUT}/ns_{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False)
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); n4=gf.NS; x,y=(b*np.cos(th))[:n4],(b*np.sin(th))[:n4]; ring=layout(x,y)[1]
    t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); F=[];N=[]
    for c in range(6):
        ax,sg=c//2,1-2*(c%2); u1,u2=rp.AX[ax]; n=np.zeros((n4,3)); n[:,ax]=sg*np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); F.append(np.einsum('kij,ik->ij',v[:3],e)); N.append(v[3])
    G0=draw(np.array(F),x,y,(i,21)); Q=np.empty((len(GC),2,6,NS),'f'); rng=np.random.default_rng([99,i])
    for q in range(6):
        T0=G0[q].astype(float); c0=np.empty((NS,200))
        for r in range(5): t_=ring==r; mu=T0[t_].mean(0); w,u=np.linalg.eigh(np.cov(T0[t_].T,bias=True)); k=np.flatnonzero(t_[:NS]); c0[k]=mu+rng.standard_normal((len(k),200))@(u*np.sqrt(np.maximum(w,0))).T
        for j,g in enumerate(GC):
            for k,Z in enumerate((T0[:NS],c0)): Q[j,k,q]=chi2(prop(Z,N[q][:NS],g))
    o=dict(Q=Q,GC=GC)
    if i%10==0:                                           # Poisson spectra: power-law fit to noisy counts, chi-square with model variance
        M=[]
        for j,(g,cts) in enumerate(((1e-12,1e6),(2e-12,1e5),(5e-13,1e7))):
            p=prop(F[0][:NS],N[0][:NS],g); q0=chi2(p); m=cts*n0*(1-p); d=rng.poisson(m).astype(float); c=np.tile([np.log(cts),0.],(NS,1))
            for _ in range(8): mo=n0*np.exp(c@X.T); c+=np.linalg.solve(np.einsum('sb,bi,bj->sij',mo,X,X),((d-mo)@X)[...,None])[...,0]
            mo=n0*np.exp(c@X.T); M.append([cts*q0,((d-mo)**2/mo).sum(1)])
        o['poisson']=np.array(M)
    np.savez(f'{OUT}/t_ns_{i}.npz',**o); os.rename(f'{OUT}/t_ns_{i}.npz',f); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])]: one(int(i))
