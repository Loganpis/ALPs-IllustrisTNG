"""Held-out Gaussian fits, correlated Gaussian maps and strength correlations for the projected conversion amplitudes.
Usage: python alp_tail.py main|ring|variants|strength IN OUT START STEP"""
import sys, os, numpy as np, scipy.sparse as sp
from scipy import fft
SET=[(m,e) for m in (1,2) for e in (1,2,3,5,7,10)]; NS=4000; LEV=(5,10)
def un(d,k): return (d[k][0]+1j*d[k][1])/32767.*d[k+'_s']            # (6, 4000, 12) complex amplitudes
def layout(x,y):
    ring=np.minimum((5*(x*x+y*y)/40000).astype(int),4); quad=2*(x>=0).astype(int)+(y>=0); fold=(np.floor(x/50).astype(int)+2*np.floor(y/50).astype(int))%4
    return fold,ring,ring*4+quad
ANG=2*np.pi*(np.arange(384)+.5)/384; DIR=np.stack([np.cos(ANG),np.sin(ANG)])
def bsurv(mu,C,levels):                                              # P(|a|^2 > t) for a batch of bivariate normals
    s,v=np.linalg.eigh(C); O=np.einsum('nij,nj,jk->nik',v,np.sqrt(np.maximum(s,0)),DIR); q=(O**2).sum(1)[:,None,:]; p=np.einsum('ni,nik->nk',mu,O)[:,None,:]; t=np.asarray(levels,float)[None,:,None]
    d=p*p+q*(t-(mu**2).sum(1)[:,None,None]); r=np.sqrt(np.maximum(d,0)); fl=np.finfo(float).tiny; lo=np.maximum(0,(-p-r)/np.maximum(q,fl)); hi=np.maximum(0,(-p+r)/np.maximum(q,fl))
    return np.where(d<=0,1.,-np.expm1(-.5*lo*lo)+np.exp(-.5*hi*hi)).mean(-1)
class Fit:
    """kind: ring (mean and covariance per ring), sector (per ring quadrant), strength (ring shape, one strength per quadrant)"""
    def __init__(s,x,y):
        s.fold,s.ring,s.sec=layout(x,y); n=len(x); s.n=n; s.M={}
        for k,g,ng in(('ring',s.ring,5),('sector',s.sec,20)):
            M=sp.csr_matrix((np.ones(n),(g*4+s.fold,np.arange(n))),shape=(ng*4,n)); s.M[k]=(M,ng,np.asarray(M.sum(1)).ravel().reshape(ng,4))
    def mom(s,A,kind):
        M,ng,c=s.M[kind]; re,im=A.real,A.imag; S=np.stack([(M@f).reshape(ng,4,-1) for f in(re,im,re*re,im*im,re*im)]); return S.sum(2,keepdims=True)-S,(c.sum(1,keepdims=True)-c)[...,None],c
    def __call__(s,A,kind='ring',levels=LEV):
        A=A/np.sqrt((np.abs(A)**2).mean(0)); D=A.shape[1]; T,N,c=s.mom(A,'ring' if kind=='ring' else 'sector')
        if kind=='strength':
            TR,NR,_=s.mom(A,'ring'); r=np.arange(20)//4; s2=np.maximum(((T[2]+T[3])/np.maximum(N,1)),1e-9)/((TR[2]+TR[3])/NR)[r]; q=np.stack([T[0]/np.sqrt(s2),T[1]/np.sqrt(s2),T[2]/s2,T[3]/s2,T[4]/s2]); q=np.where(N>0,q,0)
            m=(q.reshape(5,5,4,4,D).sum(2)/NR)[:,r]; m=np.stack([m[0]*np.sqrt(s2),m[1]*np.sqrt(s2),m[2]*s2,m[3]*s2,m[4]*s2]); ok=(c>0)&(N[...,0]>0)
        else: m=T/np.maximum(N,1); ok=(c>0)&(N[...,0]>0)
        mu=np.stack([m[0],m[1]],-1); C=np.empty(mu.shape+(2,)); C[...,0,0]=m[2]-m[0]**2; C[...,1,1]=m[3]-m[1]**2; C[...,0,1]=C[...,1,0]=m[4]-m[0]*m[1]
        w=c[ok]/c[ok].sum(); P=bsurv(mu[ok].reshape(-1,2),C[ok].reshape(-1,2,2),levels).reshape(ok.sum(),D,len(levels)); X=np.abs(A)**2
        return np.concatenate([np.stack([(X>t).mean(0) for t in levels],1),np.einsum('g,gdl->dl',w,P)],1)     # (D, 2 observed + 2 predicted)
N=256; dx=4.; ax=np.minimum(np.arange(N),N-np.arange(N))*dx; RR=np.hypot(ax[:,None],ax[None,:]); edges=np.r_[0,2.5,np.arange(5,401,5.)]; mid=.5*(edges[1:]+edges[:-1])
def pairs(x,y,rng,n,ed):
    s=rng.permutation(len(x))[:n]; i,j=np.triu_indices(n,1); k=np.digitize(np.hypot(x[s][i]-x[s][j],y[s][i]-y[s][j]),ed)-1; ok=k<len(ed)-1; return s,i[ok],j[ok],k[ok]
def corr(A,P):
    s,i,j,k=P; c=np.maximum(np.bincount(k,minlength=len(mid)),1); out=[]
    for a in A[s].T: a=a-a.mean(); a=a/np.sqrt((np.abs(a)**2).mean()); out.append(np.bincount(k,a[i].real*a[j].real+a[i].imag*a[j].imag,len(mid))/c)
    return np.array(out)
def amp(c):
    f=np.interp(RR,np.r_[0,mid],np.r_[1,c]); t=np.clip((300-RR)/100,0,1); q=np.maximum(fft.fft2(f*(t*t*(3-2*t))).real,0); return np.sqrt(q/(q.sum()/N**2))
def maps(sq,x,y,D,rng):
    X=x/dx+N/2;Y=y/dx+N/2;a=X.astype(int);b=Y.astype(int);u=X-a;v=Y-b; z=fft.ifft2(fft.fft2(rng.standard_normal((D,N,N))+1j*rng.standard_normal((D,N,N)))*sq)/np.sqrt(2)
    return ((z[:,a,b]*(1-u)+z[:,a+1,b]*u)*(1-v)+(z[:,a,b+1]*(1-u)+z[:,a+1,b+1]*u)*v).T
def gfit(a): s=np.stack([a.real,a.imag],1); m=s.mean(0); s=s-m; return m,s.T@s/len(s)
def root(C): s,v=np.linalg.eigh(C); return (v*np.sqrt(np.maximum(s,0)))@v.T
def paint(z,a,g,ng):                                                 # give unit circular maps the mean and covariance of a in each region
    w=np.empty_like(z); Z=np.stack([z.real,z.imag])*np.sqrt(2)
    for r in range(ng):
        t=g==r; m,C=gfit(a[t]); q=np.einsum('ij,jnd->ind',root(C),Z[:,t])+m[:,None,None]; w[t]=q[0]+1j*q[1]
    return w
def strength(a,F):                                                   # power of each quadrant relative to its ring
    p=np.abs(a)**2; pr=np.bincount(F.ring,p)/np.bincount(F.ring); return np.sqrt((np.bincount(F.sec,p)/np.bincount(F.sec)))[F.sec]/np.sqrt(pr[F.ring])
def pos(i,n=NS):
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); return (b*np.cos(th))[:n].astype('f').astype(float),(b*np.sin(th))[:n].astype('f').astype(float)
def run_main(i,d,seed_id=None,draws=40,key='pl4',kinds=('ring','sector','strength')):
    x,y=pos(i); F=Fit(x,y); A=un(d,key); o=np.empty((len(kinds),6,12,4)); nl=np.empty((len(kinds),6,12,draws,4),'f'); rh=np.empty((6,12))
    for q in range(6):
        rng=np.random.default_rng([606,i,q,abs(hash(key))%1 if 0 else sum(map(ord,key))]); P=pairs(x,y,rng,1500,edges); c=corr(A[q],P)
        for k,kd in enumerate(kinds): o[k,q]=F(A[q],kd)
        for s in range(12):
            b=np.flatnonzero(c[s]<.5)[0]; rh[q,s]=mid[b]; z=maps(amp(c[s]),x,y,draws,rng); a=A[q,:,s]/np.sqrt((np.abs(A[q,:,s])**2).mean()); st=None
            for k,kd in enumerate(kinds):
                if kd=='ring': w=paint(z,a,F.ring,5)
                elif kd=='sector': w=paint(z,a,F.sec,20)
                else: st=strength(a,F); w=paint(z,a/st,F.ring,5)*st[:,None]
                nl[k,q,s]=F(w,kd)
    return o,nl,rh
VE=np.r_[np.arange(0,60,10.),np.arange(60,301,20.)]
def run_strength(i,d,sets=(1,3,5,9),draws=4,key='pl4'):              # autocovariance V(r) of the squared field strength
    x,y=pos(i); F=Fit(x,y); A=un(d,key); out=np.empty((6,len(sets),1+draws,len(VE)-1))
    def V(a,P):
        s,i1,j1,k=P; a=a[s]; I=np.abs(a)**2; c=np.bincount(k,minlength=len(VE)-1); f=lambda v:np.bincount(k,v,len(VE)-1)/c; u,v=a[i1],a[j1]; g=f((u*v.conj()).real); g2=f((u*v.conj()).imag); h=f((u*v).real); h2=f((u*v).imag)
        return f(I[i1]*I[j1])/(1+g*g+g2*g2+h*h+h2*h2)-1
    nr=np.bincount(F.ring)
    def norm(a): return a/np.sqrt((np.bincount(F.ring,np.abs(a)**2)/nr)[F.ring])
    for q in range(6):
        rng=np.random.default_rng([707,i,q]); P=pairs(x,y,rng,2000,VE); c=corr(A[q][:,list(sets)],pairs(x,y,rng,1500,edges))
        for k,s in enumerate(sets):
            a=A[q,:,s]; out[q,k,0]=V(norm(a),P); w=paint(maps(amp(c[k]),x,y,draws,rng),a/np.sqrt((np.abs(a)**2).mean()),F.ring,5)
            for j in range(draws): out[q,k,1+j]=V(norm(w[:,j]),P)
    return out
if __name__=='__main__':
    mode,IN,OUT,a,b=sys.argv[1:6]; ids=sorted(int(f[1:-4]) for f in os.listdir(IN) if f.startswith('q'))[int(a)::int(b)]
    for i in ids:
        d=np.load(f'{IN}/q{i}.npz')
        if mode=='main':
            f=f'{OUT}/m{i}.npz'
            if not os.path.exists(f): o,n,r=run_main(i,d); np.savez(f,o=o,n=n,r=r)
        elif mode=='ring':
            f=f'{OUT}/m{i}.npz'
            if not os.path.exists(f): o,n,r=run_main(i,d,draws=20,kinds=('ring',)); np.savez(f,o=o,n=n,r=r)
        elif mode=='variants':
            for key in [k for k in('cp4','pl2','pl8','raw4','dense','clump','sf') if k in d.files]:
                f=f'{OUT}/v_{key}_{i}.npz'
                if not os.path.exists(f): o,n,r=run_main(i,d,draws=20,key=key,kinds=('ring',)); np.savez(f,o=o[0],n=n[0],r=r)
        else:
            f=f'{OUT}/s{i}.npz'
            if not os.path.exists(f): np.savez(f,v=run_strength(i,d))
        print(i,flush=True)
