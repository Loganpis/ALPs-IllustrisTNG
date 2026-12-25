"""Check of gaussian_fields.py: replace the TNG field by one Gaussian field with the same statistics and repeat the whole comparison. The ratio should be one.
Usage: python closure_fields.py OUT CATALOG CUTOUT_PATTERN - START STEP"""
import sys, os, time, numpy as np
from gaussian_fields import *; import gaussian_fields as gf; rp=gf.rp; OUT=gf.OUT; AR=gf.AR
def draw(F,x,y,seed):
    rg=layout(x,y)[1]; GR=groups(F.shape[2]); O=np.empty_like(F)
    for q in range(6):
        rng=np.random.default_rng([777,*seed,q]); B=F[q].astype('f'); mu=np.array([B[rg==r].mean(0) for r in range(5)]); U=np.empty_like(B); RT=[]
        for r in range(5): t=rg==r; Q=B[t]-mu[r]; C=(Q.T@Q/t.sum()).astype(float); U[t]=Q@sq(C,True); RT.append(sq(C).astype('f'))
        Q=(B-mu[rg]).astype(float); E=np.linalg.eigh(Q.T@Q/NS)[1][:,::-1].astype('f'); M=U@E; s,a,b,kk=pairs(x,y,rng,1100,edges); cn=np.maximum(np.bincount(kk,minlength=len(mid)),1); SQ=[]
        for g in range(len(GR)-1): m=M[s][:,GR[g]:GR[g+1]]; G=m@m.T/m.shape[1]; G/=np.trace(G)/len(G); SQ.append(amp(np.bincount(kk,G[a,b],len(mid))/cn))
        g=modes(SQ,GR,x,y,rng)@E.T
        for r in range(5): t=rg==r; O[q][t]=mu[r]+g[t]@RT[r]
    return O
def one(i):
    f=f'{OUT}/closure_{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False)
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); x,y=(b*np.cos(th))[:NS],(b*np.sin(th))[:NS]
    F,N=cube(tr,x,y,1.,-199.+2*np.arange(200),B*S,ne); np.savez(f'{OUT}/t_closure_{i}.npz',**test(draw(F,x,y,(i,1)),N,Path(200,2.,True),x,y,(i,9),4,1)); os.rename(f'{OUT}/t_closure_{i}.npz',f); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in list(range(99,-1,-1))[int(AR[5])::int(AR[6])]: one(i)
