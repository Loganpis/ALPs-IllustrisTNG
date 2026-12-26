"""Reference fields and calibration of the eleventh revision (j_{i}); main geometry, amplitudes with the plasma phase.
Linked pooled reference (f_ flattened field, o_ original field): one correlation matrix along the path pooled over viewing axes, polarizations and rings, plus for each viewing axis the measured correlation between the two polarizations, the rms along the path and the mean of each ring.
   tng, gauss, cal and calg (Gaussian input field and the field estimated from it), pat (gauss times the strength maps of the patchy fields).
Compact patches (c_, flattened): Gaussian field times a strength that is independent in eight cells of 50 kpc along the path, with the same variance of the path average as in the patchy fields.
   as_tng and its fitted Gaussian fields fit; inp and inpfit the calibration; true_p and true_g the same patchy field and Gaussian fields with its exact covariance.
Plasma frequency (w_): the main comparison with the density scaled by (3.713/3.69)^2: tng, gauss with 3.69 and tng2, gauss2 with 3.713.
Suffixes: p one polarization, pf at fixed strength, u unpolarized, ut at fixed total strength.     Usage: python tests11b.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests8 import *
NSEG=8; SEG=np.arange(200)//25; sm=lambda d:np.sqrt(np.array([np.convolve(np.pad(q,10,'edge'),np.ones(21)/21,'valid') for q in d])); V8=np.log1p(1.12*VR[0]*NSEG)
KS=np.where(SEG[:,None]==SEG[None,:],1.,np.exp(-V8/4)); KX=np.where(SEG[:,None]==SEG[None,:],np.exp(-V8/4*(1-SH)),np.exp(-V8/4)); KM=np.block([[KS,KX],[KX.T,KS]])
def linked(F,rg,x,y,rng):                                # F: three arrays (NS,400); returns one parameter set per viewing axis
    W_=[];DD=[];MU=[]
    for B in F:
        mu=np.array([B[rg==r].mean(0) for r in range(5)]); q=B-mu[rg]; v=np.array([(q[rg==r]**2).mean(0) for r in range(5)]); D=np.concatenate([sm(v[:,:200]),sm(v[:,200:])],1); MU.append(mu); DD.append(D); W_.append((q/D[rg]).astype(float))
    R=sum(w[:,c:c+200].T@w[:,c:c+200] for w in W_ for c in (0,200))/(6*NS); GR=groups(400); o=[]
    for w,D,mu in zip(W_,DD,MU):
        C=np.block([[R,w[:,:200].T@w[:,200:]/NS],[w[:,200:].T@w[:,:200]/NS,R]]); l,u=np.linalg.eigh(C); l=np.maximum(l,l[-1]*1e-7); C=(u*l)@u.T; si=(u*l**-.5)@u.T; rt=((u*l**.5)@u.T).astype('f'); E=u[:,::-1].astype('f')
        M=(w@si).astype('f')@E; s,a,b,kk=pairs(x,y,rng,1100,edges); cn=np.maximum(np.bincount(kk,minlength=len(mid)),1); SQ=[]
        for g in range(len(GR)-1): m=M[s][:,GR[g]:GR[g+1]]; G=m@m.T/m.shape[1]; G/=np.trace(G)/len(G); SQ.append(amp(np.bincount(kk,G[a,b],len(mid))/cn))
        o.append((mu.astype('f'),[rt*D[r][None].astype('f') for r in range(5)],E,GR,SQ))
    return o
def maps(x,y,rng,n): u=[np.log(strength(x,y,rng,float(n)))+.5*np.log1p(1.12*VR[0]*n) for _ in range(3)]; return [np.exp(np.sqrt(SH)*u[2]+np.sqrt(1-SH)*u[k]-.5*np.log1p(1.12*VR[0]*n)) for k in (0,1)]
def patch(p,rg,x,y,rng,n):                               # n = 1: constant strength along the path; n = NSEG: compact cells
    g=field(p,rg,x,y,rng); m=p[0][rg]; h=200//n
    for s in range(n):
        for k,L in enumerate(maps(x,y,rng,n)): q=slice(200*k+h*s,200*k+h*(s+1)); g[:,q]=m[:,q]+(g[:,q]-m[:,q])*np.sqrt(L)[:,None]
    return g
def go(i):
    if os.path.exists(f'{OUT}/j_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; z=-199.+2*np.arange(200); R={}
    F,N=cube(tr,x,y,1.,z,(B*S).astype('f'),ne); O,_=cube(tr,x,y,1.,z,B,ne); del P,B,ne,tr; J2=lambda G:[np.concatenate([G[2*a],G[2*a+1]],1) for a in range(3)]; PHS=[phases(n,2.,True) for n in N]; PH2=[phases(n*(3.713/3.69)**2,2.,True) for n in N]; t1=time.time()
    def add(k,Y,a,f,PH=None):
        PH=PHS[a] if PH is None else PH; Y=np.ascontiguousarray(Y,'f'); A1,A2=P4(Y[:,:200],PH),P4(Y[:,200:],PH); s1,s2=(np.sqrt((Y[:,c:c+200]**2).mean(1))[:,None] for c in (0,200)); st=np.sqrt(.5*(s1**2+s2**2))
        for n_,w_ in ((k+'_p',.5*(surv(A1)+surv(A2))),(k+'_pf',.5*(surv(A1/s1)+surv(A2/s2))),(k+'_u',surv_u(A1,A2)),(k+'_ut',surv_u(A1/st,A2/st))): R.setdefault(n_,np.zeros((3,12,len(T))))[a]+=w_*f
    for tag,Z in (('f',J2(F)),('o',J2(O))):
        rng=np.random.default_rng([112,i,tag=='o']); q=linked(Z,rg,x,y,rng); I=[field(q[a],rg,x,y,rng) for a in range(3)]; q2=linked(I,rg,x,y,rng)
        for a in range(3):
            add(tag+'_tng',Z[a],a,1.); add(tag+'_cal',I[a],a,1.)
            for _ in range(2): add(tag+'_gauss',field(q[a],rg,x,y,rng),a,.5); add(tag+'_calg',field(q2[a],rg,x,y,rng),a,.5); add(tag+'_pat',patch(q[a],rg,x,y,rng,1),a,.5)
    Z=J2(F)
    for a in range(3):
        rng=np.random.default_rng([113,i,a]); p=params(Z[a],rg,x,y,rng); g=[field(p,rg,x,y,rng) for _ in range(2)]
        for h in g: add('w_gauss',h,a,.5); add('w_gauss2',h,a,.5,PH2[a])
        add('w_tng',Z[a],a,1.); add('w_tng2',Z[a],a,1.,PH2[a])
        Y=patch(p,rg,x,y,rng,NSEG); pf=params(Y,rg,x,y,rng); add('c_as_tng',Y,a,1.); add('c_true_p',Y,a,.5); add('c_true_p',patch(p,rg,x,y,rng,NSEG),a,.5); I=field(pf,rg,x,y,rng); pi=params(I,rg,x,y,rng); add('c_inp',I,a,1.); pt=(p[0],[sq((rt.astype(float)@rt)*KM).astype('f') for rt in p[1]],*p[2:])
        for _ in range(2): add('c_fit',field(pf,rg,x,y,rng),a,.5); add('c_inpfit',field(pi,rg,x,y,rng),a,.5); add('c_true_g',field(pt,rg,x,y,rng),a,.5)
    np.savez(f'{OUT}/t_j{i}.npz',**R); os.rename(f'{OUT}/t_j{i}.npz',f'{OUT}/j_{i}.npz'); print('j',i,round(t1-t0,1),round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
