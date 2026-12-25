"""Fraction of spectra in which the ALP modulation is detected (chi-square test of a power-law fit at 3 sigma, 90 bins): TNG against Gaussian fields, source at the cluster center.
The bias of the comparison, measured with Gaussian input fields (closure_noisy.py), is subtracted. Output: results_noisy.json"""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
W=os.environ['CS_WORKDIR']; Z=[np.load(f'{W}/.cache/ns/n{i}.npz') for i in range(100)]; G=Z[0]['G']; Q=np.array([z['Q'] for z in Z]); PM=np.array([z['PM'] for z in Z])   # cluster, coupling, kind, cap, sightline
ic=[i for i in range(100) if os.path.exists(f'{W}/.cache/gc/ns_{i}.npz')]; Y=[np.load(f'{W}/.cache/gc/ns_{i}.npz') for i in ic]; GC=Y[0]['GC']; QC=np.array([z['Q'] for z in Y])
BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float); q=lambda b:np.quantile(b,[.025,.975],axis=0).tolist()
crit=chi2.isf(.0027,88); lam=np.r_[0,np.logspace(-2,5,300)]; pdl=np.r_[.0027,ncx2.sf(crit,88,lam[1:])]; det=lambda l:np.interp(l,lam,pdl); gg=np.logspace(-13,np.log10(3e-12),30)
def curve(lq,G,N):                                       # detected fraction against coupling: chi-square interpolated in log-log, proportional to g^4 below the grid
    a=[];b=[]
    for g in gg:
        if g<G[0]: l=N*np.exp(lq[:,0]+4*np.log(g/G[0]))
        else: k=min(np.searchsorted(G,g,side='right')-1,len(G)-2); f=(np.log(g)-np.log(G[k]))/(np.log(G[k+1])-np.log(G[k])); l=N*np.exp(lq[:,k]*(1-f)+lq[:,k+1]*f)
        d=det(l); a.append(d[:,0].mean((1,2))); b.append(d[:,1:].mean((1,2,3)))
    return np.array(a).T,np.array(b).T
wm=lambda w,x:(w@x)/w.sum(1,keepdims=True); W1,W2=BW,BW[:,ic]; reach=lambda F,p:np.array([np.interp(p,f,np.log10(gg)) for f in F])
out={'n':100,'n_cal':len(ic),'sightlines':int(Q.shape[3]*Q.shape[4]*100),'Pmax_median_99_max_at_1e-13':np.quantile(PM,[.5,.99,1]).tolist()}
for N in (1e5,1e6,1e7):
    t,h=curve(np.log(np.maximum(Q,1e-30)),G,N); u,v=curve(np.log(np.maximum(QC,1e-30)),GC,N); T,H,U,V=wm(W1,t),wm(W1,h),wm(W2,u),wm(W2,v); d=100*(T-H-(U-V)); raw=100*(T-H); e=dict(g=gg.tolist(),tng=(100*T[0]).tolist(),gauss=(100*H[0]).tolist(),diff=d[0].tolist(),diff_ci=q(d[1:]),raw=raw[0].tolist(),raw_ci=q(raw[1:]),bias=(100*(U-V)[0]).tolist())
    for p in (.05,.1,.5): r=10**(reach(T,p)-reach(H,p)-reach(U,p)+reach(V,p)); e[f'reach_{p}']=[float(r[0]),*q(r[1:])]; e[f'g_{p}']=float(10**reach(T[:1],p)[0])
    out['%g'%N]=e
P=np.array([z['poisson'] for z in Y if 'poisson' in z]); out['poisson']=[[float(det(P[:,k,0]).mean()),float((P[:,k,1]>crit).mean())] for k in range(3)]; out['poisson_spectra']=int(P.shape[0]*P.shape[3])
json.dump(out,open(f'{W}/results_noisy.json','w'))
