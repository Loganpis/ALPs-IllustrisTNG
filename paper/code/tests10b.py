"""Which part of the covariance absorbs the excess (kb_{i}). TNG against Gaussian fields (flattened field, main geometry) with one correlation matrix along the path pooled over viewing axes, polarizations and rings, and
 a: rms along the path from each viewing axis, polarization and ring; b: the same and the mean of each ring; c: pooled rms, with the mean of each ring.     Usage: python tests10b.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests10 import *
def go2(i):
    if os.path.exists(f'{OUT}/kb_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; z=-199.+2*np.arange(200); Bf=(B*S).astype('f'); F=[];N=[]
    for ax in (2,0,1):
        c1,c2=((1,0) if ax==2 else rp.AX[ax]); o1,o2=rp.AX[ax]; p=np.empty((NS,200,3)); p[...,o1]=x[:,None]; p[...,o2]=y[:,None]; p[...,ax]=z; v=at(tr,p,[Bf[:,c1],Bf[:,c2],ne]); F+=[v[0],v[1]]; N.append(v[2])
    del P,B,ne,tr,Bf; PHS=[phases(n,2.,True) for n in N]; rng=np.random.default_rng([108,i]); R={}; Z=lambda *s:np.zeros(s+(12,len(T))); sm=lambda d:np.sqrt(np.array([np.convolve(np.pad(q,10,'edge'),np.ones(21)/21,'valid') for q in d]))
    mu=[np.array([f[rg==r].mean(0) for r in range(5)]) for f in F]; MU={}
    pc=poolfit(F,rg,x,y,rng,True)
    def fit(Y,m):                                        # own rms for each projection and ring
        D=[sm(np.array([(f[rg==r]**2).mean(0) for r in range(5)])) for f in Y]; W_=[f/d[rg] for f,d in zip(Y,D)]; g=poolfit(W_,rg,x,y,rng,False); return [(mm.astype('f'),[g[1][r]*D[k][r][None].astype('f') for r in range(5)],*g[2:]) for k,mm in enumerate(m)]
    pa=fit(F,[0*q for q in mu]); pb=fit([f-m[rg] for f,m in zip(F,mu)],mu); s2=[np.sqrt((f**2).mean()) for f in F]
    pC=poolfit([f-m[rg] for f,m in zip(F,mu)],rg,x,y,rng,True); sc=[np.sqrt(((f-m[rg])**2).mean()) for f,m in zip(F,mu)]
    def both(k,Y,a,f): A=[P4(np.ascontiguousarray(q,'f'),PHS[a]) for q in Y]; R.setdefault('p_'+k,Z(3))[a]+=.5*(surv(A[0])+surv(A[1]))*f; R.setdefault('u_'+k,Z(3))[a]+=surv_u(*A)*f
    for a in range(3):
        both('tng',F[2*a:2*a+2],a,1.); J=(2*a,2*a+1)
        for _ in range(ND):
            both('a',[field(pa[k],rg,x,y,rng) for k in J],a,1/ND); both('b',[field(pb[k],rg,x,y,rng) for k in J],a,1/ND); both('c',[field(pC,rg,x,y,rng)*sc[k]+mu[k][rg] for k in J],a,1/ND)
    np.savez(f'{OUT}/t_kb{i}.npz',**R); os.rename(f'{OUT}/t_kb{i}.npz',f'{OUT}/kb_{i}.npz'); print('b',i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in np.random.default_rng(5).permutation(100)[int(AR[5])::int(AR[6])]: go2(int(i))
