"""Do the two polarizations reach high conversion together? Per cluster (pr_{i}), plasma phase, TNG and Gaussian fields with the same mean and covariance.
own: survival of x for unpolarized light. mix: the same after pairing one polarization of each sightline with the other polarization of a random sightline of the same ring. cor: correlation coefficient of the two powers.
_sep: each polarization divided by its own field strength.     Usage: python tests9b.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests8 import *
def go(i):
    if os.path.exists(f'{OUT}/pr_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]
    F,N=cube(tr,x,y,1.,-199.+2*np.arange(200),(B*S).astype('f'),ne); del P,B,S,tr; R={}; ring=[np.flatnonzero(rg==q) for q in range(5)]
    for a in range(3):
        rng=np.random.default_rng([103,i,a]); BB=np.concatenate([F[2*a],F[2*a+1]],1); PH=phases(N[a],2.,True); p=params(BB,rg,x,y,rng); PM=[]
        for _ in range(4):
            m=np.arange(NS)
            for q in ring: m[q]=rng.permutation(q)
            PM.append(m)
        def add(k,Y,f):
            A1,A2=P4(Y[:,:200],PH),P4(Y[:,200:],PH); s1,s2=(np.sqrt((Y[:,c:c+200]**2).mean(1))[:,None] for c in (0,200))
            for s,U,W_ in (('',A1,A2),('_sep',A1/s1,A2/s2)):
                R.setdefault(k+'_own'+s,np.zeros((3,12,len(T))))[a]+=surv_u(U,W_)*f; R.setdefault(k+'_mix'+s,np.zeros((3,12,len(T))))[a]+=np.mean([surv_u(U,W_[m]) for m in PM],0)*f
                I,J=np.abs(U)**2,np.abs(W_)**2; I=I-I.mean(0); J=J-J.mean(0); R.setdefault(k+'_cor'+s,np.zeros((3,12)))[a]+=(I*J).mean(0)/np.sqrt((I*I).mean(0)*(J*J).mean(0))*f
        add('tng',BB,1.); add('scr',scram(BB,rng),1.)
        for _ in range(2): add('gauss',field(p,rg,x,y,rng),.5)
    np.savez(f'{OUT}/t_pr{i}.npz',**R); os.rename(f'{OUT}/t_pr{i}.npz',f'{OUT}/pr_{i}.npz'); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
