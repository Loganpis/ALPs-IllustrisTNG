"""Mock spectra of a source at the cluster center: 3 caps x 600 sightlines per cluster, original field, plasma phase, exact propagation, m_a = 1e-12 eV.
Saves, per source count, the expected chi-square of the ALP modulation left after refitting a power law (90 bins of 0.1 keV, photon index 1.8).
Controls: Gaussian profiles with the mean and covariance of the sightlines in the same ring, with the same electron density.
Usage: python noisy_spectra.py PROFILES OUT START STEP"""
import sys, os, time, ctypes as C, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); from alp_tail import pos, layout
L=C.CDLL(H+'/spec.so'); dp=C.POINTER(C.c_double); IN,OUT,a,b=sys.argv[1:5]; KPC=1.5637e26; NS=600; D=4; G=np.array([1,3,5,10,20,30])*1e-13
E=1+(np.arange(360)+.5)*.025; EB=1+(np.arange(90)+.5)*.1; ed=1+np.arange(91)*.1; n0=ed[:-1]**-.8-ed[1:]**-.8; n0/=n0.sum(); X=np.c_[np.ones(90),np.log(EB)]
def prop(F,ne,g):
    F=np.ascontiguousarray(F,float); ne=np.ascontiguousarray(ne,float); o=np.empty((len(F),90)); p=lambda q:q.ctypes.data_as(dp); L.propn(len(F),200,360,4,p(F),p(ne),C.c_double(g*1e-9),C.c_double(1e-12),p(E),C.c_double(2*KPC),p(o)); return o
def chi2(P):                                             # expected chi-square per source count after a weighted power-law fit
    S=np.clip(1-P,1e-9,1); y=np.log(S); w=n0*S; A=np.einsum('sb,bi,bj->sij',w,X,X); c=np.linalg.solve(A,np.einsum('sb,bi,sb->si',w,X,y)[...,None])[...,0]
    for _ in range(3): m=n0*np.exp(c@X.T); r=n0*S-m; A=np.einsum('sb,bi,bj->sij',m,X,X); c+=np.linalg.solve(A,(r@X)[...,None])[...,0]
    m=n0*np.exp(c@X.T); return ((n0*S-m)**2/m).sum(1)
for i in range(int(a),100,int(b)):
    f=f'{OUT}/n{i}.npz'
    if os.path.exists(f): continue
    t0=time.time(); d=np.load(f'{IN}/p{i}.npz'); x,y=pos(i); ring=layout(x,y)[1]; Q=np.empty((len(G),1+D,3,NS),'f'); PM=np.empty((3,NS),'f')
    for q in range(3):
        rng=np.random.default_rng([5150,i,q]); B=d['CB'][q]*(float(d['CB_s'])/32767); N=d['CN'][q][:NS]*(float(d['CN_s'])/32767); S=[B[:NS]]; g0=np.empty((D,NS,200))
        for r in range(5):
            t=ring==r; mu=B[t].mean(0); w,u=np.linalg.eigh(np.cov(B[t].T,bias=True)); k=np.flatnonzero(t[:NS]); g0[:,k]=mu+rng.standard_normal((D,len(k),200))@(u*np.sqrt(np.maximum(w,0))).T
        S+=list(g0)
        for j,g in enumerate(G):
            for k,F in enumerate(S):
                P=prop(F,N,g); Q[j,k,q]=chi2(P)
                if k==0 and j==0: PM[q]=P.max(1)
    np.savez(f,Q=Q,PM=PM,G=G); print(i,round(time.time()-t0,1),flush=True)
