"""Tests of the sixth revision. Per cluster:
prep: field and density along the 4,000 sightlines (c1_{i}, as cubes.py), correlation of the field strength within and between the two polarizations (strength2_{i}),
      and x of unpolarized light on the 1,800 directions of the mock spectra (conex_{i}).
uinj: patchy Gaussian fields for unpolarized light: both polarizations drawn jointly, multiplied by a random strength (shared part f, the rest independent), analyzed as if they were TNG; true_*: without estimation;
      scr: TNG with scrambled phases, the same shifts for both polarizations.
Usage: python tests6.py OUT CATALOG CUTOUT_PATTERN WHAT START STEP [SHARE]"""
import sys,os; PATT=sys.argv[3]; from tests5 import *
rp=gf.rp; rp.PAT=PATT; CD=OUT+'/../cube'; EV=(0,1,2)
def q16(a): s=float(np.abs(a).max()); return np.round(a/s*32767).astype(np.int16),np.float32(s)
def sv(d,n,i,o): np.savez(f'{d}/t_{n}_{i}.npz',**o); os.rename(f'{d}/t_{n}_{i}.npz',f'{d}/{n}_{i}.npz')
def prep(i):
    if os.path.exists(f'{OUT}/strength2_{i}.npz'): return
    P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i)
    F,N=cube(tr,x,y,1.,-199.+2*np.arange(200),B*S,ne); o={}; o['F'],o['Fs']=q16(F); o['N'],o['Ns']=q16(N); sv(CD,'c1',i,o)
    t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8))[:600]; ph=np.arctan2(y,x)[:600]; X=[]; PT=Path(200,2.,False)
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((600,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True); g=np.cross(n,e)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); PH=phases(v[3],2.,False); X.append(sum(np.abs(PT(np.einsum('kij,ik->ij',v[:3],w).astype('f'),PH))**2 for w in (e,g))[:,:6])
    X=np.array(X); sv(OUT,'conex',i,dict(x=(X/X.mean((0,1))).astype('f'),t=t,ph=ph))
    rg=layout(x,y)[1]; nr=np.bincount(rg); rel=lambda s: s/(np.bincount(rg,s)/nr)[rg]; W2=np.zeros((2,3,4,len(VE)-1)); sd=np.zeros((2,3,3))
    for a in range(3):
        rng=np.random.default_rng([91,i,a]); BB=np.concatenate([F[2*a],F[2*a+1]],1); p=params(BB,rg,x,y,rng); s,i1,j1,k1=pairs(x,y,rng,2000,VE); cv=np.bincount(k1,minlength=len(VE)-1)
        def ms(Z,k,f):
            q=Z*Z; u=[rel(q[:,:200].mean(1)),rel(q[:,200:].mean(1)),rel(q.mean(1))]; c=lambda m,n:np.bincount(k1,(u[m][s][i1]-1)*(u[n][s][j1]-1),len(VE)-1)/cv
            W2[k,a]+=f*np.array([c(0,0),c(1,1),.5*(c(0,1)+c(1,0)),c(2,2)]); sd[k,a]+=f*np.array([np.mean((u[0]-1)**2)+np.mean((u[1]-1)**2),2*np.mean((u[0]-1)*(u[1]-1)),np.mean((u[2]-1)**2)])
        ms(BB,0,1.)
        for _ in range(2): ms(field(p,rg,x,y,rng),1,.5)
    sv(OUT,'strength2',i,dict(xi=W2,sd=sd))
def uinj(i,share):
    f=f'{OUT}/uinj_{i}.npz'
    if os.path.exists(f) or not os.path.exists(f'{CD}/c1_{i}.npz'): return
    z=np.load(f'{CD}/c1_{i}.npz'); F,N=un(z,'F'),un(z,'N'); x,y=xy(i); rg=layout(x,y)[1]; R={}
    def add(k,B,PH,a,f=1.):
        A1,A2=P4(B[:,:200],PH),P4(B[:,200:],PH); s=np.sqrt((B*B).mean(1))[:,None]
        for n,v in ((k,surv_u(A1,A2)),(k+'_fix',surv_u(A1/s,A2/s))): R.setdefault(n,np.zeros((3,12,len(T))))[a]+=v*f
    def patchy(p,rng):                                    # log-normal strengths of the two polarizations with correlation 'share' of their logarithms
        g=field(p,rg,x,y,rng); m=p[0][rg]; w=[np.log(strength(x,y,rng,1.)) for _ in range(3)]; m0=[-.5*np.log1p(1.12*VR[0])]*3; u=[a-b for a,b in zip(w,m0)]
        for k in (0,1): L=np.exp(np.sqrt(share)*u[2]+np.sqrt(1-share)*u[k]+m0[0]); q=slice(200*k,200*k+200); g[:,q]=m[:,q]+(g[:,q]-m[:,q])*np.sqrt(L)[:,None]
        return g
    for a in range(3):
        rng=np.random.default_rng([92,i,a]); B=np.concatenate([F[2*a],F[2*a+1]],1); PH=phases(N[a],2.,True); p=params(B,rg,x,y,rng); J=patchy(p,rng); add('inj',J,PH,a); pj=params(J,rg,x,y,rng)
        for _ in range(2): add('injg',field(pj,rg,x,y,rng),PH,a,.5)
        for _ in range(3): add('true_p',patchy(p,rng),PH,a,1/3); add('true_g',field(p,rg,x,y,rng),PH,a,1/3)
        for _ in range(2):
            e=np.exp(2j*np.pi*rng.random(101)); e[0]=1; e[-1]=rng.choice([-1.,1.]); Bs=np.concatenate([np.fft.irfft(np.fft.rfft(b,axis=1)*e,200,axis=1) for b in (B[:,:200],B[:,200:])],1).astype('f'); add('scr',Bs,PH,a,.5)
    sv(OUT,'uinj',i,R)
if __name__=='__main__':
    os.makedirs(CD,exist_ok=True)
    for i in np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])]:
        t0=time.time(); i=int(i); prep(i) if 'prep' in WHAT else uinj(i,float(AR[7])); print(i,round(time.time()-t0,1),flush=True)
