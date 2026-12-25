"""Mock spectra of unpolarized light from a source at the cluster center: three cones, 600 sightlines each, original field, three-state propagation, m_a = 1e-12 eV.
Q: expected chi-square per count left after a power-law refit (90 bins of 0.1 keV). Kinds: TNG, 2 Gaussian fields, and for the calibration a Gaussian input field and the Gaussian field drawn from it.
Usage: python spectra3.py OUT CATALOG CUBES - START STEP"""
import ctypes as ct
from tests5 import *
H=os.path.dirname(os.path.abspath(__file__)); s=open(H+'/noisy_spectra.py').read(); a=s.index('X=np.c_'); E=1+(np.arange(180)+.5)*.05; EB=1+(np.arange(90)+.5)*.1; ed=1+np.arange(91)*.1; n0=ed[:-1]**-.8-ed[1:]**-.8; n0/=n0.sum(); X=np.c_[np.ones(90),np.log(EB)]
exec(s[s.index('def chi2'):s.index('for i in range(int(a)')]); L3=ct.CDLL(H+'/spec3.so'); dp=ct.POINTER(ct.c_double); GG=np.array([3,5,7,10,14,20,30])*1e-13; NQ=600
def prop3(B,ne,g):
    f=[np.ascontiguousarray(q,float) for q in (B[:,:200],B[:,200:],ne)]; o=np.empty((len(B),90)); L3.prop3(len(B),200,180,2,*[q.ctypes.data_as(dp) for q in f],ct.c_double(g*1e-9),ct.c_double(1e-12),E.ctypes.data_as(dp),ct.c_double(2*rp.KPC),o.ctypes.data_as(dp)); return o
def gauss(T0,ring,rng,n,corr=None):                       # independent sightlines with the ring mean and covariance (both components)
    o=np.empty((n,NQ,400))
    for r in range(5): t=ring==r; mu=T0[t].mean(0); w,u=np.linalg.eigh(np.cov(T0[t].T,bias=True)); k=np.flatnonzero(t[:NQ]); o[:,k]=mu+rng.standard_normal((n,len(k),400))@(u*np.sqrt(np.maximum(w,0))).T
    return o
def spec(i):
    f=f'{OUT}/spec_{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); z=np.load(f'{CUB}/s_{i}.npz'); F,N=un(z,'F'),un(z,'N'); x,y=xy(i); ring=layout(x,y)[1]; Q=np.empty((len(GG),5,3,NQ),'f'); PM=np.empty((3,NQ),'f')
    for c in range(3):
        rng=np.random.default_rng([616,i,c]); B=np.concatenate([F[2*c],F[2*c+1]],1); g0=field(params(B,ring,x,y,rng),ring,x,y,rng); K=[B[:NQ],*gauss(B.astype(float),ring,rng,2),g0[:NQ],gauss(g0.astype(float),ring,rng,1)[0]]; ne=N[c][:NQ]
        for j,g in enumerate(GG):
            for k,S in enumerate(K):
                P=prop3(S,ne,g); Q[j,k,c]=chi2(P)
                if k==0 and j==0: PM[c]=P.max(1)
    np.savez(f'{OUT}/t_spec_{i}.npz',Q=Q,PM=PM,G=GG); os.rename(f'{OUT}/t_spec_{i}.npz',f); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])]: spec(int(i))
