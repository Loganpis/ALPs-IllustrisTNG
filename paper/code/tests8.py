"""Tests of the eighth revision, per cluster.
ctl_{i}: unpolarized light: TNG, TNG with scrambled phases (same shifts for both polarizations), TNG with the gas of the sightline turned by 90 degrees, Gaussian fields; the first two also for a Gaussian input field (calibration).
   _tot: every amplitude divided by the total strength of the sightline; _sep: each polarization divided by its own strength. p_: one polarization, at fixed strength, also with scrambled phases.
   nn: main analysis with nearest-cell sampling (the Voronoi value) instead of 8-neighbor interpolation.  frac: points above twice the rms, rms of the ring or of the ring at the same position along the path.  rho: |<A^2>|/<|A|^2>, constant phase, centered amplitudes.
spk_{i}: known-answer test of the mock spectra: patchy Gaussian fields (original field, three cones) in place of TNG; kinds: patchy x2, Gaussian fields estimated from each (2+2), Gaussian fields with the known covariance x2; couplings 7, 10, 14 e-13.
Usage: python tests8.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests5 import *; import tests5 as t5
from spectra3 import prop3,gauss,chi2,NQ
rp=gf.rp; GS=np.array([7,10,14])*1e-13; SH=.15
def sv(n,i,o): np.savez(f'{OUT}/t_{n}_{i}.npz',**o); os.rename(f'{OUT}/t_{n}_{i}.npz',f'{OUT}/{n}_{i}.npz')
def patchy(p,rg,x,y,rng):
    g=field(p,rg,x,y,rng); m=p[0][rg]; m0=-.5*np.log1p(1.12*VR[0]); u=[np.log(strength(x,y,rng,1.))-m0 for _ in range(3)]
    for k in (0,1): L=np.exp(np.sqrt(SH)*u[2]+np.sqrt(1-SH)*u[k]+m0); q=slice(200*k,200*k+200); g[:,q]=m[:,q]+(g[:,q]-m[:,q])*np.sqrt(L)[:,None]
    return g
def scram(B,rng):
    e=np.exp(2j*np.pi*rng.random(101)); e[0]=1; e[-1]=rng.choice([-1.,1.]); return np.concatenate([np.fft.irfft(np.fft.rfft(b,axis=1)*e,200,axis=1) for b in (B[:,:200],B[:,200:])],1).astype('f')
def one(i):
    if os.path.exists(f'{OUT}/spk_{i}.npz') and os.path.exists(f'{OUT}/ctl_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; nr=np.bincount(rg); z=-199.+2*np.arange(200); Bf=(B*S).astype('f'); R={}
    F,N=cube(tr,x,y,1.,z,Bf,ne); FN=np.empty_like(F); NN=np.empty_like(N); M=np.empty_like(N)
    for a,ax in enumerate((2,0,1)):
        o1,o2=rp.AX[ax]; c1,c2=((1,0) if ax==2 else rp.AX[ax]); q=np.empty((NS,200,3)); q[...,o1]=x[:,None]; q[...,o2]=y[:,None]; q[...,ax]=z; j=tr.query(q.reshape(-1,3),k=1)[1].reshape(NS,200); FN[2*a]=Bf[j,c1]; FN[2*a+1]=Bf[j,c2]; NN[a]=ne[j]
        q[...,o1]=(-y)[:,None]; q[...,o2]=x[:,None]; M[a]=at(tr,q,[ne])[0]
    t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); C=[];D=[]
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True); g=np.cross(n,e)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); C.append(np.concatenate([np.einsum('kij,ik->ij',v[:3],e),np.einsum('kij,ik->ij',v[:3],g)],1)); D.append(v[3])
    del P,B,Bf,tr
    if not os.path.exists(f'{OUT}/ctl_{i}.npz'):
        o=test(FN,NN,P4,x,y,(i,80),2,0); R.update({'nn_'+k:o[k] for k in ('tng','gauss')}); fr=np.zeros((3,2,2)); rho=np.zeros((3,2,2,12)); mm=np.zeros((3,2,2,12,2))
        for a in range(3):
            rng=np.random.default_rng([97,i,a]); BB=np.concatenate([F[2*a],F[2*a+1]],1); PH=phases(N[a],2.,True); PM=phases(M[a],2.,True)
            def add(k,Y,f=1.,Q=PH):
                A1,A2=P4(Y[:,:200],Q),P4(Y[:,200:],Q); s1,s2=(np.sqrt((Y[:,c:c+200]**2).mean(1))[:,None] for c in (0,200)); st=np.sqrt(.5*(s1**2+s2**2))
                for n_,w in ((k,surv_u(A1,A2)),(k+'_tot',surv_u(A1/st,A2/st)),(k+'_sep',surv_u(A1/s1,A2/s2)),('p_'+k,.5*(surv(A1)+surv(A2))),('p_'+k+'_fix',.5*(surv(A1/s1)+surv(A2/s2)))): R.setdefault(n_,np.zeros((3,12,len(T))))[a]+=w*f
            p=params(BB,rg,x,y,rng); G=[field(p,rg,x,y,rng) for _ in range(3)]; add('tng',BB); add('swap',BB,1.,PM)
            for _ in range(2): add('scr',scram(BB,rng),.5)
            for g in G: add('gauss',g,1/3)
            g0=G[0]; add('cal',g0); pp=params(g0,rg,x,y,rng); add('cal_scr',scram(g0,rng))
            for _ in range(2): add('calg',field(pp,rg,x,y,rng),.5)
            for k,Y in enumerate((BB,g0)):
                b2=Y[:,:200]**2+Y[:,200:]**2; r1=np.array([b2[rg==q].mean() for q in range(5)])[rg][:,None]; r2=np.array([b2[rg==q].mean(0) for q in range(5)])[rg]; fr[a,k]=[(b2>4*r1).mean(),(b2>4*r2).mean()]
                for c in (0,1):
                    A=P4(Y[:,200*c:200*c+200],None); A=A-A.mean(0); I=np.abs(A)**2; rho[a,k,c]=np.abs((A*A).mean(0))/I.mean(0); I/=I.mean(0); d=I-1; v=(d*d).mean(0); mm[a,k,c]=np.stack([(d**3).mean(0)/v**1.5,(d**4).mean(0)/v**2],-1)
        sv('ctl',i,dict(fr=fr,rho=rho,mom=mm,**R))
    if not os.path.exists(f'{OUT}/spk_{i}.npz'):
        Q=np.empty((3,8,3,NQ),'f')
        for c in range(3):
            rng=np.random.default_rng([98,i,c]); p=params(C[c].astype('f'),rg,x,y,rng); J=[patchy(p,rg,x,y,rng) for _ in range(2)]; K=[J[0][:NQ],J[1][:NQ],*gauss(J[0].astype(float),rg,rng,2),*gauss(J[1].astype(float),rg,rng,2),field(p,rg,x,y,rng)[:NQ],field(p,rg,x,y,rng)[:NQ]]; nq=D[c][:NQ]
            for j,g in enumerate(GS):
                for k,Y in enumerate(K): Q[j,k,c]=chi2(prop3(Y,nq,g))
        sv('spk',i,dict(Q=Q,G=GS))
    print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])]: one(int(i))
