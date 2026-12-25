"""Detection of the ALP modulation in spectra of unpolarized light (spectra3.py): TNG against Gaussian fields, calibrated with Gaussian input fields. Output: results_spectra3.json"""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
W=os.environ['CS_WORKDIR']; ids=[i for i in range(100) if os.path.exists(f'{W}/.cache/t5/spec_{i}.npz')]; Z=[np.load(f'{W}/.cache/t5/spec_{i}.npz') for i in ids]; G=Z[0]['G']; Q=np.array([z['Q'] for z in Z]).astype(float); PM=np.array([z['PM'] for z in Z])   # cluster, coupling, kind, cone, sightline
BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float)[:,ids]; BW/=BW.sum(1,keepdims=True); q=lambda b:np.quantile(b,[.025,.975],axis=0).tolist()
crit=chi2.isf(.0027,88); lam=np.r_[0,np.logspace(-2,5,300)]; pdl=np.r_[.0027,ncx2.sf(crit,88,lam[1:])]; det=lambda l:np.interp(l,lam,pdl); gg=np.logspace(-13,np.log10(3e-12),30); lQ=np.log(np.maximum(Q,1e-30))
def at(g,sel=None):                                      # chi-square per count at coupling g: log-log interpolation in the coupling, proportional to g^4 below the grid
    ix=list(range(len(G))) if sel is None else sel; H=G[ix]
    if g<H[0]: return lQ[:,ix[0]]+4*np.log(g/H[0])
    k=min(np.searchsorted(H,g*(1+1e-9),side='right')-1,len(H)-2); f=np.log(g/H[k])/np.log(H[k+1]/H[k]); return lQ[:,ix[k]]*(1-f)+lQ[:,ix[k+1]]*f
def frac(l,N): d=det(N*np.exp(l)); return np.stack([d[:,0].mean((1,2)),d[:,1:3].mean((1,2,3)),d[:,3].mean((1,2)),d[:,4].mean((1,2))])   # TNG, Gaussian, Gaussian input, its control
reach=lambda F,p:np.array([np.interp(p,f,np.log10(gg)) for f in F]); out={'n':len(ids),'sightlines':int(Q.shape[3]*Q.shape[4]*len(ids)),'Pmax_median_99_max_at_3e-13':np.quantile(PM,[.5,.99,1]).tolist(),'G':G.tolist()}
out['interp_check']={}                                   # leave out every second coupling and predict it
for N in (1e5,1e6,1e7):
    F=np.array([frac(at(g),N) for g in gg]); T,H,U,V=[BW@F[:,k].T for k in range(4)]; d=100*(T-H-(U-V)); raw=100*(T-H); e=dict(g=gg.tolist(),tng=(100*T[0]).tolist(),gauss=(100*H[0]).tolist(),diff=d[0].tolist(),diff_ci=q(d[1:]),raw=raw[0].tolist(),bias=(100*(U-V)[0]).tolist())
    for p in (.05,.1,.5): r=10**(reach(T,p)-reach(H,p)-reach(U,p)+reach(V,p)); e[f'reach_{p}']=[float(r[0]),*q(r[1:])]; e[f'g_{p}']=float(10**reach(T[:1],p)[0])
    out['%g'%N]=e; out['interp_check']['%g'%N]=[(100*(frac(at(G[k],[0,2,4,6]),N)-frac(lQ[:,k],N)).mean(1)).tolist() for k in (1,3,5)]
json.dump(out,open(W+'/results_spectra3.json','w'))
