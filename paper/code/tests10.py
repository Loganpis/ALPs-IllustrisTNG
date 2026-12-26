"""Tests of the tenth revision, per cluster (k_{i}).
Kolmogorov model, as in searches: isotropic divergence-free Gaussian field with E(k)~k^-5/3 between wavelengths of 2 and 34 kpc (Bonafede et al. 2010), independent on each sightline, times a radial strength: 0 the rms profile of the simulated field, 1 ne(r)^0.5 with the same mean square field in the sphere of 400 kpc.
   main geometry, original field: kol_one, kol_unp, tng_one, tng_unp survival of x, kol_mean, tng_mean mean power; mock spectra: Q[:, 0:2].
Pooled covariance: one correlation matrix along the path from all viewing axes, polarizations and rings, with an rms for each ring and |z|, mean zero. p_tng, p_gauss, p_cal, p_calg survival (one polarization, flattened field), u_* unpolarized light.
   mock spectra: Q[:, 2:4] two Gaussian fields, Q[:, 4] Gaussian input field, Q[:, 5] Gaussian field estimated from it; pooled over the three cones and both components.
Couplings 7, 10, 14, 20 e-13.     Usage: python tests10.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests8 import *
GK=np.array([7,10,14,20])*1e-13; LMIN,LMAX=2.,34.; ND=3
def spec1d():
    k=np.exp(np.linspace(np.log(2*np.pi/LMAX),np.log(2*np.pi/LMIN),4000)); k1=2*np.pi*np.fft.rfftfreq(2048,.5); E=k**(-5/3); o=np.array([np.trapezoid(np.where(k>=q,E*(1+q*q/k**2),0),np.log(k)) for q in k1]); return np.sqrt(o)
S1=spec1d()
def kol(n,rng):                                          # unit variance, averaged over cells of 2 kpc
    c=(rng.standard_normal((n,1025),'f')+1j*rng.standard_normal((n,1025),'f'))*S1.astype('f'); c[:,0]=c[:,0].real*np.sqrt(2); c[:,-1]=c[:,-1].real*np.sqrt(2); w=np.r_[1,np.full(1023,2.),1]; v=(w*S1**2*2).sum()/2048**2
    return np.fft.irfft(c,2048,axis=1)[:,:800].reshape(n,200,4).mean(2)/np.sqrt(v)
def poolfit(Fs,rg,x,y,rng,flip):                         # Fs: list of (NS,200) fields
    v=np.array([[(f[rg==r]**2).mean(0) for r in range(5)] for f in Fs]); v/=v.mean((1,2),keepdims=True); D=v.mean(0)
    if flip: D=.5*(D+D[:,::-1])
    D=np.sqrt(np.array([np.convolve(np.pad(d,10,'edge'),np.ones(21)/21,'valid') for d in D])); R=np.zeros((200,200)); H=[]
    for f in Fs: h=(f/D[rg]).astype(float); h/=np.sqrt((h*h).mean()); H.append(h); R+=h.T@h/len(h)/len(Fs)
    if flip: R=.5*(R+R[::-1,::-1])
    si=sq(R,True); E=np.linalg.eigh(R)[1][:,::-1].astype('f'); GR=groups(200); c=np.zeros((len(GR)-1,len(mid))); cn=0
    for h in H:
        M=(h@si).astype('f')@E; s,a,b,kk=pairs(x,y,rng,700,edges); cn=cn+np.bincount(kk,minlength=len(mid))
        for g in range(len(GR)-1): m=M[s][:,GR[g]:GR[g+1]]; G=m@m.T/m.shape[1]; G/=np.trace(G)/len(G); c[g]+=np.bincount(kk,G[a,b],len(mid))
    rt=sq(R).astype('f'); return np.zeros((5,200),'f'),[rt*D[r][None].astype('f') for r in range(5)],E,GR,[amp(q/np.maximum(cn,1)) for q in c]
def go(i):
    if os.path.exists(f'{OUT}/k_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); e=np.exp(np.log(400.)/40*np.arange(43)); c=.5*(e[1:]+e[:-1]); kb=np.digitize(r,e)-1; g=(kb>=0)&(kb<42); wt=np.bincount(kb[g],V[g],42); ok1=wt>0
    s2=np.bincount(kb[g],(V*(B*B).sum(1)/3)[g],42)[ok1]/wt[ok1]; nb=np.bincount(kb[g],(V*ne)[g],42)[ok1]/wt[ok1]; cc=c[ok1]; vol=(4*np.pi/3*(e[1:]**3-e[:-1]**3))[ok1]*(cc<400); s2d=nb*(s2*vol).sum()/(nb*vol).sum(); prof=[np.sqrt(s2),np.sqrt(s2d)]; sig=lambda q,m:np.interp(q,cc,prof[m])
    S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; z=-199.+2*np.arange(200); Bf=(B*S).astype('f'); F=[];F0=[];N=[]
    for ax in (2,0,1):
        c1,c2=((1,0) if ax==2 else rp.AX[ax]); o1,o2=rp.AX[ax]; p=np.empty((NS,200,3)); p[...,o1]=x[:,None]; p[...,o2]=y[:,None]; p[...,ax]=z; v=at(tr,p,[Bf[:,c1],Bf[:,c2],B[:,c1],B[:,c2],ne]); F+=[v[0],v[1]]; F0+=[v[2],v[3]]; N.append(v[4])
    del Bf; R={}; Z=lambda *s:np.zeros(s+(12,len(T))); PHS=[phases(n,2.,True) for n in N]; rr=np.sqrt((x*x+y*y)[:,None]+z**2); rng=np.random.default_rng([107,i])
    def both(k,Y,a,f): A=[P4(np.ascontiguousarray(q,'f'),PHS[a]) for q in Y]; R.setdefault('p_'+k,Z(3))[a]+=.5*(surv(A[0])+surv(A[1]))*f; R.setdefault('u_'+k,Z(3))[a]+=surv_u(*A)*f; return .5*sum((np.abs(q)**2).mean(0) for q in A)
    tm=np.zeros((3,12)); km=np.zeros((2,3,12))
    for a in range(3):
        tm[a]=both('torig',F0[2*a:2*a+2],a,1.)
        for _ in range(2):
            u=[kol(NS,rng) for _ in (0,1)]
            for m in (0,1): km[m,a]+=.5*both(f'kol{m}',[q*sig(rr,m) for q in u],a,.5)
    pp=poolfit(F,rg,x,y,rng,True); G0=[]
    for a in range(3):
        both('tng',F[2*a:2*a+2],a,1.)
        for _ in range(ND): both('gauss',[field(pp,rg,x,y,rng) for _ in (0,1)],a,1/ND)
        g0=[field(pp,rg,x,y,rng) for _ in (0,1)]; both('cal',g0,a,1.); G0+=g0
    pq=poolfit(G0,rg,x,y,rng,True); del G0,F,F0
    for a in range(3):
        for _ in range(ND): both('calg',[field(pq,rg,x,y,rng) for _ in (0,1)],a,1/ND)
    t1=time.time(); t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); C=[];D=[]
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); C+=[np.einsum('kij,ik->ij',v[:3],w) for w in (e_,h)]; D.append(v[3][:NQ])
    del P,B,ne,tr; amp0=np.sqrt(np.mean([(q.astype(float)**2).mean() for q in C])); pc=poolfit(C,rg,x,y,rng,False); G0=[field(pc,rg,x,y,rng)*amp0 for _ in range(6)]; pd=poolfit(G0,rg,x,y,rng,False); rc=2*np.arange(200)+1.; Q=np.empty((4,6,3,NQ),'f')
    for c_ in range(3):
        fl=lambda p,s:np.concatenate([field(p,rg,x,y,rng)[:NQ]*s for _ in (0,1)],1); K=[np.concatenate([kol(NQ,rng)*sig(rc,m) for _ in (0,1)],1) for m in (0,1)]+[fl(pc,amp0),fl(pc,amp0),np.concatenate([G0[2*c_][:NQ],G0[2*c_+1][:NQ]],1),fl(pd,amp0)]
        for j,g_ in enumerate(GK):
            for k,Y in enumerate(K): Q[j,k,c_]=chi2(prop3(Y,D[c_],g_))
    np.savez(f'{OUT}/t_k{i}.npz',Q=Q,tng_mean=tm,kol_mean=km,**R); os.rename(f'{OUT}/t_k{i}.npz',f'{OUT}/k_{i}.npz'); print(i,round(t1-t0,1),round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
