"""Data of the left and middle panels of Fig. 3: conversion probability and a mock spectrum for a typical and a strongly converting TNG sightline from the center of one cluster.
Same sightlines, field, density and refit as in tests12.py; unpolarized light, m_a = 1e-12 eV. Typical: expected chi-square (2-10 keV) closest to the median of all sightlines of all clusters; strong: closest to the 90th percentile.
Usage: python example_spectra.py OUT CATALOG CUTOUT_PATTERN CLUSTER MEDIAN,P90 COUPLING  (the paper: 26 3.61915863e-05,2.99862193e-04 1e-12)"""
import sys,os,json; C0=int(sys.argv[4]); LV=[float(v) for v in sys.argv[5].split(',')]; G0=float(sys.argv[6]); sys.argv=sys.argv[:4]+['x','0','1']
from tests11 import *
i=C0; P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne=P[ok],B[ok],ne[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i)
t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8))[:NQ]; ph=np.arctan2(y,x)[:NQ]; A=[]
for ax in range(3):
    u1,u2=rp.AX[ax]; n=np.zeros((NQ,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
    v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); A.append((np.concatenate([np.einsum('kij,ik->ij',v[:3],w) for w in (e_,h)],1),v[3]))
Q=np.array([prop3(b,m,G0) for b,m in A]).reshape(-1,90); c2=chi2b(Q,10); o=dict(halo=i,coupling=G0,E=EB.tolist() if 'EB' in globals() else (1+(np.arange(90)+.5)*.1).tolist(),n_above=[float((c2>l).mean()) for l in LV]); rng=np.random.default_rng([141,i])
for nm,l in zip(('typical','strong'),LV):
    k=int(np.abs(np.log(c2)-np.log(l)).argmin()); p=Q[k]; q=n0[10:]/n0[10:].sum(); s=1-p[10:]; Y=np.c_[np.ones(80),np.log(np.array(o['E'])[10:])]; N=1e6
    def fit(d):                                           # power-law fit of counts d (weights of the model)
        c=np.linalg.lstsq(Y*np.sqrt(d)[:,None],np.log(d)*np.sqrt(d),rcond=None)[0]
        for _ in range(20): m=np.exp(Y@c); c=c+np.linalg.solve((Y*m[:,None]).T@Y,Y.T@(d-m))
        return np.exp(Y@c)
    mu=N*q*s; d=rng.poisson(mu).astype(float); m=fit(d); m0=fit(mu); o[nm]=dict(index=k,P=p.tolist(),chi2_per_count=float(c2[k]),ratio=(d/m).tolist(),err=(np.sqrt(d)/m).tolist(),expected=(mu/m0).tolist(),chi2=float(((d-m)**2/m).sum()),expected_chi2=float(N*c2[k]),counts=N)
json.dump(o,open(f'{OUT}/example_spectra.json','w')); print(json.dumps({k:{a:b for a,b in o[k].items() if a not in('P','ratio','err','expected')} for k in('typical','strong')}),o['n_above'])
