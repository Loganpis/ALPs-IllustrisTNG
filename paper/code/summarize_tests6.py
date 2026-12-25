"""Collect tests6.py. Output: results_tests6.json: patchy Gaussian fields and phase scrambling for unpolarized light, strength correlation of the two polarizations, tail of the mock-spectra sample."""
import os, json, numpy as np
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; D=W+'/.cache/t6/'; ids=[i for i in range(100) if os.path.exists(D+f'uinj_{i}.npz')]; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; USE=[1,2,3,4,5,7,8,9,10,11]; Z=[np.load(D+f'uinj_{i}.npz') for i in ids]; U=[np.load(W+f'/.cache/t5/unpol_{i}.npz') for i in ids]
BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float)[:,ids]; L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)] if np.ndim(v)<2 else [L(x) for x in v]
S=lambda G,k,j:BW@np.array([g[k][...,j].mean(0) for g in G]); q=lambda b:np.nanquantile(b,[.025,.975],axis=0)
def ci(b): m=b[:,USE].mean(1); return dict(X=L(b[0]),ci=L(q(b[1:])),mean=[float(m[0]),*q(m[1:]).tolist()])
out={'n':len(ids)}
for t in (3,5,6,8,10):
    j=T.index(t); R0=S(U,'cal',j)/S(U,'calg',j); F0=S(U,'cal_fix',j)/S(U,'calg_fix',j); C=S(U,'tng',j)/S(U,'gauss',j)/R0; I=S(Z,'inj',j)/S(Z,'injg',j)/R0; TR=S(Z,'true_p',j)/S(Z,'true_g',j)
    out[str(t)]=dict(tng=ci(C),patchy=ci(I),true=ci(TR),recovered_over_true=ci(I/TR),patchy_over_tng=ci(I/C),scrambled=ci(S(Z,'scr',j)/S(U,'gauss',j)/R0),scr_over_tng=ci(S(Z,'scr',j)/S(U,'tng',j)),patchy_fix=ci(S(Z,'inj_fix',j)/S(Z,'injg_fix',j)/F0),tng_fix=ci(S(U,'tng_fix',j)/S(U,'gauss_fix',j)/F0),scr_fix=ci(S(Z,'scr_fix',j)/S(U,'gauss_fix',j)/F0))
X=np.array([np.load(D+f'strength2_{i}.npz')['xi'].mean(1) for i in range(100)]); d=X[:,0]-X[:,1]; out['xi_same']=L(d[:,:2].mean((0,1))); out['xi_cross']=L(d[:,2].mean(0)); b=np.random.default_rng(2).integers(0,100,(4000,100)); r=lambda a:a[:,2,:4].mean()/a[:,:2,:4].mean(); out['cross_ratio']=[float(r(d)),*q(np.array([r(d[k]) for k in b])).tolist()]
x=np.array([np.load(D+f'conex_{i}.npz')['x'] for i in range(100)]); out['spectra_sample']={str(t):dict(sightlines=(x>t).sum((0,1,2)).tolist(),clusters=(x>t).any((1,2)).sum(0).tolist()) for t in (5,10)}
json.dump(out,open(W+'/results_tests6.json','w'))
