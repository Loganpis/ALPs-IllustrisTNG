"""Tests of the fifth revision, from the stored cubes (cubes.py). Per cluster:
swap: TNG field with the gas density of the sightline turned by 90 degrees (keeps the radial distribution of both, removes the link between field and gas).
inj1, inj2: a Gaussian field multiplied by a random log-normal strength with the measured correlation (amplitude x1 and x2 in variance) is analyzed as if it were TNG; true_* holds the excess without estimation bias.
unpol: x from the mean of the two polarizations, with Gaussian fields drawn jointly for both components, and its calibration.
cal2: calibration of TNG300-2.    Usage: python tests5.py OUT CATALOG CUBES WHAT START STEP"""
import json
import gaussian_fields as gf; from gaussian_fields import *; from closure_fields import draw
from alp_tail import RR
OUT=gf.OUT; AR=gf.AR; CUB=AR[3]; WHAT=AR[4].split(','); VR=np.array(json.load(open(os.path.dirname(os.path.abspath(__file__))+'/results_fields.json'))['main']['V']['diff']); VR_R=.5*(VE[1:]+VE[:-1])
def xy(i): rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); return (b*np.cos(th))[:NS],(b*np.sin(th))[:NS]
def un(z,k): return z[k].astype('f')*(float(z[k+'s'])/32767)
P4=Path(200,2.,True)
def params(B,rg,x,y,rng):                                # mean, covariance roots, modes and transverse correlation of one field array
    mu=np.array([B[rg==r].mean(0) for r in range(5)]); U=np.empty_like(B); RT=[]; GR=groups(B.shape[1])
    for r in range(5): t=rg==r; Q=B[t]-mu[r]; C=(Q.T@Q/t.sum()).astype(float); U[t]=Q@sq(C,True); RT.append(sq(C).astype('f'))
    Q=(B-mu[rg]).astype(float); E=np.linalg.eigh(Q.T@Q/NS)[1][:,::-1].astype('f'); M=U@E; s,a,b,kk=pairs(x,y,rng,1100,edges); cn=np.maximum(np.bincount(kk,minlength=len(mid)),1); SQ=[]
    for g in range(len(GR)-1): m=M[s][:,GR[g]:GR[g+1]]; G=m@m.T/m.shape[1]; G/=np.trace(G)/len(G); SQ.append(amp(np.bincount(kk,G[a,b],len(mid))/cn))
    return mu,RT,E,GR,SQ
def field(p,rg,x,y,rng,w=None):
    mu,RT,E,GR,SQ=p; g=modes(SQ,GR,x,y,rng)@E.T; O=np.empty_like(g)
    for r in range(5): t=rg==r; O[t]=g[t]@RT[r]
    return mu[rg]+(O if w is None else O*np.sqrt(w)[:,None])
def strength(x,y,rng,f):                                  # log-normal, mean one, relative variance f*V(0), correlation from V(r)
    v0=1.12*VR[0]*f; s2=np.log1p(v0); c=np.log1p(np.clip(VR*f,0,None))/s2; q=amp(np.interp(mid,np.r_[0,VR_R],np.r_[1,c],right=0)); G=np.real(modes([q],[0,1],x,y,rng))[:,0]; G*=1/np.sqrt(1.); return np.exp(np.sqrt(s2)*G-.5*s2)
def surv_u(A,B): I=np.abs(A)**2+np.abs(B)**2; I/=I.mean(0); return np.array([(I>t).mean(0) for t in T]).T
def unpol(F,N,x,y,i):
    rg=layout(x,y)[1]; R={k:np.zeros((3,12,len(T))) for k in ('tng','gauss','cal','calg','tng_fix','gauss_fix','cal_fix','calg_fix')}
    for a in range(3):
        rng=np.random.default_rng([31,i,a]); B=np.concatenate([F[2*a],F[2*a+1]],1); PH=phases(N[a],2.,True)
        def two(B,k,f=1.):
            A1,A2=P4(B[:,:200],PH),P4(B[:,200:],PH); s=np.sqrt((B*B).mean(1))[:,None]; R[k][a]+=surv_u(A1,A2)*f; R[k+'_fix'][a]+=surv_u(A1/s,A2/s)*f
        two(B,'tng'); p=params(B,rg,x,y,rng); G=[field(p,rg,x,y,rng) for _ in range(3)]
        for g in G: two(g,'gauss',1/3)
        for g in G[:2]:
            two(g,'cal',.5); pp=params(g,rg,x,y,rng); two(field(pp,rg,x,y,rng),'calg',.5)
    return R
def save(n,i,o): np.savez(f'{OUT}/t_{n}_{i}.npz',**o); os.rename(f'{OUT}/t_{n}_{i}.npz',f'{OUT}/{n}_{i}.npz')
def one(i):
    todo=[w for w in WHAT if not os.path.exists(f'{OUT}/{w}_{i}.npz')]
    if not todo: return
    t0=time.time(); x,y=xy(i); rg=layout(x,y)[1]; tm=[]
    if set(todo)-{'cal2'}:
        z=np.load(f'{CUB}/c1_{i}.npz'); F,N=un(z,'F'),un(z,'N')
        if 'swap' in todo:
            M=un(z,'M'); S=np.zeros((2,6,12,len(T))); 
            for q in range(6):
                for k,D in enumerate((N,M)): S[k,q]=surv(P4(F[q],phases(D[q//2],2.,True)))
            save('swap',i,dict(tng=S[0],swap=S[1])); tm.append(time.time()-t0)
        if 'inj' in todo:
            r={}
            for f in (1,2):
                J=np.empty_like(F); tg=np.zeros((6,12,len(T))); tp=np.zeros((6,12,len(T)))
                for q in range(6):
                    rng=np.random.default_rng([77,i,q,f]); p=params(F[q],rg,x,y,rng); PH=phases(N[q//2],2.,True); J[q]=field(p,rg,x,y,rng,strength(x,y,rng,f))
                    for _ in range(3): tp[q]+=surv(P4(field(p,rg,x,y,rng,strength(x,y,rng,f)),PH))/3; tg[q]+=surv(P4(field(p,rg,x,y,rng),PH))/3
                o=test(J,N,P4,x,y,(i,50+f),2,0); r.update({f'{k}_{f}':v for k,v in o.items()}); r[f'true_p_{f}']=tp; r[f'true_g_{f}']=tg
            save('inj',i,r); tm.append(time.time()-t0)
        if 'unpol' in todo: save('unpol',i,unpol(F,N,x,y,i)); tm.append(time.time()-t0)
    if 'cal2' in todo and os.path.exists(f'{CUB}/c2_{i}.npz'):
        z=np.load(f'{CUB}/c2_{i}.npz'); F,N=un(z,'F'),un(z,'N'); r=[test(draw(F,x,y,(i,60,k)),N,P4,x,y,(i,60,100+k),2,1) for k in range(2)]; save('cal2',i,{k:np.mean([q[k] for q in r],0) for k in r[0]}); tm.append(time.time()-t0)
    print(i,todo,np.round(tm,1),flush=True)
if __name__=='__main__':
    ids=list(np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])])
    while ids:                                            # wait for cubes that are still being written
        for i in list(ids):
            need=['c1']*bool(set(WHAT)-{'cal2'})+['c2']*('cal2' in WHAT)
            if all(os.path.exists(f'{CUB}/{n}_{i}.npz') for n in need): one(int(i)); ids.remove(i)
        time.sleep(3)
