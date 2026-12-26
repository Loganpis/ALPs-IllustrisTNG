"""Tests of the ninth revision, per cluster (r9_{i}).
pat, patg: patchy Gaussian fields for unpolarized light (as in tests6.py and tests8.py) analyzed as if they were TNG, and Gaussian fields estimated from them; true_p, true_g: patchy and ordinary Gaussian fields with the same known mean and covariance.
   No suffix: main normalization; _tot: every amplitude divided by the total strength of the sightline; _sep: each polarization divided by its own strength; p_*: one polarization.
prof: volume-weighted mean and rms of the original field strength (G) and mean electron density in spherical shells with edges RE (kpc).  acf: autocorrelation of the original field along 1,000 paths per axis, along and across the path.  rm: rms Faraday depth (rad/m^2) from the midplane to the observer in rings of projected distance.
For clusters 0, 1 and 2 also the profiles for the ALPro comparison (alpro_{i}): ten TNG and ten Gaussian sightlines.
Usage: python tests9.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests8 import *
RE=np.array([0,25,50,100,150,200,300,400.]); RB=np.array([0,25,50,100,150,200.])
def go(i):
    if os.path.exists(f'{OUT}/r9_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); k=np.digitize(r,RE)-1; g=k<len(RE)-1; b2=(B*B).sum(1); w=np.bincount(k[g],V[g],len(RE)-1); av=lambda q:np.bincount(k[g],(V*q)[g],len(RE)-1)/w; prof=np.array([av(np.sqrt(b2)),np.sqrt(av(b2)),av(ne)])
    S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; z=-199.+2*np.arange(200)
    F,N=cube(tr,x,y,1.,z,(B*S).astype('f'),ne); R={}; acf=np.zeros((3,2,100)); rm=np.zeros((3,len(RB)-1)); b=np.hypot(x,y)
    for a,ax in enumerate((2,0,1)):
        o1,o2=rp.AX[ax]; q=np.empty((1000,200,3)); q[...,o1]=x[:1000,None]; q[...,o2]=y[:1000,None]; q[...,ax]=z; v=at(tr,q,[B[:,ax],B[:,o1],B[:,o2],ne]).astype(float)
        c=np.array([[(u[:,:200-l]*u[:,l:]).mean() for l in range(100)] for u in v[:3]]); acf[a]=[c[0],.5*(c[1]+c[2])]
        fd=812.*(v[3]*v[0]*1e6)[:,100:].sum(1)*2.; h=np.digitize(b[:1000],RB)-1; rm[a]=[np.sqrt((fd[h==u]**2).mean()) if (h==u).any() else np.nan for u in range(len(RB)-1)]
        rng=np.random.default_rng([101,i,a]); BB=np.concatenate([F[2*a],F[2*a+1]],1); PH=phases(N[a],2.,True); p=params(BB,rg,x,y,rng)
        def add(k,Y,f):
            A1,A2=P4(Y[:,:200],PH),P4(Y[:,200:],PH); s1,s2=(np.sqrt((Y[:,c:c+200]**2).mean(1))[:,None] for c in (0,200)); st=np.sqrt(.5*(s1**2+s2**2))
            for n_,w_ in ((k,surv_u(A1,A2)),(k+'_tot',surv_u(A1/st,A2/st)),(k+'_sep',surv_u(A1/s1,A2/s2)),('p_'+k,.5*(surv(A1)+surv(A2))),('p_'+k+'_fix',.5*(surv(A1/s1)+surv(A2/s2)))): R.setdefault(n_,np.zeros((3,12,len(T))))[a]+=w_*f
        for _ in range(2):
            J=patchy(p,rg,x,y,rng); add('pat',J,.5); add('true_p',J,.25); pp=params(J,rg,x,y,rng)
            for _ in range(2): add('patg',field(pp,rg,x,y,rng),.25)
            add('true_p',patchy(p,rg,x,y,rng),.25)
            for _ in range(2): add('true_g',field(p,rg,x,y,rng),.25)
        if a==0 and i<3:
            s=np.random.default_rng([7,i]).choice(NS,10,replace=False); G=field(p,rg,x,y,rng); np.savez(f'{OUT}/alpro_{i}.npz',tng=BB[s,:200],gauss=G[s,:200],ne=N[0][s],index=s)
    np.savez(f'{OUT}/t_{i}.npz',prof=prof,acf=acf,rm=rm,**R); os.rename(f'{OUT}/t_{i}.npz',f'{OUT}/r9_{i}.npz'); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
