"""Mock spectra of the eleventh revision (m_{i}): the calculation of spectra3.py with the same sightlines and random numbers, evaluated for 1-10 keV and for 2-10 keV.
Q[band, coupling, kind, cone, sightline]: expected chi-square per count in the band after a power-law refit; band 0: 1-10 keV, 1: 2-10 keV.  Kinds: 0 TNG, 1 and 2 Gaussian fields, 3 Gaussian input field, 4 Gaussian field drawn from it.
QK, couplings 7, 10, 14, 20 e-13: Kolmogorov fields, 0 wavelengths 2-34 kpc with the rms profile of the simulation, 1 the same with ne^0.5, 2 wavelengths 14-34 kpc (only scales that TNG300-1 can resolve) with the rms profile.
Usage: python tests11.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; import tests10 as t10; from tests10 import *; from spectra3 import GG,n0,X
def spec_k(lmin):
    k=np.exp(np.linspace(np.log(2*np.pi/LMAX),np.log(2*np.pi/lmin),4000)); k1=2*np.pi*np.fft.rfftfreq(2048,.5); E=k**(-5/3); return np.sqrt(np.array([np.trapezoid(np.where(k>=q,E*(1+q*q/k**2),0),np.log(k)) for q in k1]))
SK=[spec_k(2.),spec_k(14.)]
def kolm(n,rng,s): t10.S1=SK[s]; return t10.kol(n,rng)
def chi2b(P,b0):                                         # as chi2 of noisy_spectra.py, on the channels from b0
    n=n0[b0:]/n0[b0:].sum(); Y=X[b0:]; S=np.clip(1-P[:,b0:],1e-9,1); y=np.log(S); w=n*S; A=np.einsum('sb,bi,bj->sij',w,Y,Y); c=np.linalg.solve(A,np.einsum('sb,bi,sb->si',w,Y,y)[...,None])[...,0]
    for _ in range(3): m=n*np.exp(c@Y.T); r=n*S-m; A=np.einsum('sb,bi,bj->sij',m,Y,Y); c+=np.linalg.solve(A,(r@Y)[...,None])[...,0]
    m=n*np.exp(c@Y.T); return ((n*S-m)**2/m).sum(1)
def go(i):
    if os.path.exists(f'{OUT}/m_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); e=np.exp(np.log(400.)/40*np.arange(43)); c=.5*(e[1:]+e[:-1]); kb=np.digitize(r,e)-1; g=(kb>=0)&(kb<42); wt=np.bincount(kb[g],V[g],42); ok1=wt>0
    s2=np.bincount(kb[g],(V*(B*B).sum(1)/3)[g],42)[ok1]/wt[ok1]; nb=np.bincount(kb[g],(V*ne)[g],42)[ok1]/wt[ok1]; cc=c[ok1]; vol=(4*np.pi/3*(e[1:]**3-e[:-1]**3))[ok1]*(cc<400); s2d=nb*(s2*vol).sum()/(nb*vol).sum(); prof=[np.sqrt(s2),np.sqrt(s2d)]; sig=lambda q,m:np.interp(q,cc,prof[m])
    S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne=P[ok],B[ok],ne[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]
    t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); F=[];N=[]
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); F+=[np.einsum('kij,ik->ij',v[:3],w).astype('f') for w in (e_,h)]; N.append(v[3][:NQ])
    del P,B,ne,tr; t1=time.time(); Q=np.empty((2,len(GG),5,3,NQ),'f'); QK=np.empty((2,len(GK),3,3,NQ),'f'); rc=2*np.arange(200)+1.
    for c_ in range(3):
        rng=np.random.default_rng([616,i,c_]); B=np.concatenate([F[2*c_],F[2*c_+1]],1); g0=field(params(B,rg,x,y,rng),rg,x,y,rng); K=[B[:NQ],*gauss(B.astype(float),rg,rng,2),g0[:NQ],gauss(g0.astype(float),rg,rng,1)[0]]
        r2=np.random.default_rng([111,i,c_]); KK=[np.concatenate([kolm(NQ,r2,s)*sig(rc,m) for _ in (0,1)],1) for s,m in ((0,0),(0,1),(1,0))]
        for j,g_ in enumerate(GG):
            for k,Y in enumerate(K): q=prop3(Y,N[c_],g_); Q[0,j,k,c_]=chi2b(q,0); Q[1,j,k,c_]=chi2b(q,10)
        for j,g_ in enumerate(GK):
            for k,Y in enumerate(KK): q=prop3(Y,N[c_],g_); QK[0,j,k,c_]=chi2b(q,0); QK[1,j,k,c_]=chi2b(q,10)
    np.savez(f'{OUT}/t_m{i}.npz',Q=Q,QK=QK,G=GG,GK=GK); os.rename(f'{OUT}/t_m{i}.npz',f'{OUT}/m_{i}.npz'); print(i,round(t1-t0,1),round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
