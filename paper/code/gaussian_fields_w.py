"""TNG sightlines against Gaussian magnetic fields sent through the same gas.
For every cluster, projection and setting: survival of x = |A|^2 / cutout mean for TNG, for three-dimensional Gaussian fields with the mean and covariance of B(z)
in each ring, the same transverse correlation and the simulated electron density, for the same fields rescaled to the RMS of each TNG sightline,
and for TNG sightlines whose Fourier modes along the path are shifted by phases common to the whole cutout. Also the tail at fixed RMS and the correlation of the squared RMS field.
Usage: python gaussian_fields.py OUT CATALOG CUTOUT_PATTERN CASES START STEP   (CASES: comma list of main,L200,L800,orig,nodense,center,scaled)"""
import sys, os, time, numpy as np
AR=list(sys.argv); sys.argv=['x',AR[1],AR[2],AR[3],'-','0','1']; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import reduce_projections as rp
from alp_tail import N as NG,dx,edges,mid,fft,pairs,amp,layout,VE
OUT=AR[1]; CASES=AR[4].split(','); NS=4000; SET=rp.SET; EE=rp.EE; MV=np.array([m for m,e in SET]); UE=(1,2,3,5,7,10); T=np.array([.5,1,2,3,4,5,6,7,8,10,12,14,16,20.])
def at(tr,p,vals):
    sh=p.shape[:-1]; p=p.reshape(-1,3); out=np.empty((len(vals),len(p)),'f')
    for k in range(0,len(p),100000):
        d,j=tr.query(p[k:k+100000],k=8); w=1/np.maximum(d,1e-12)**2; w/=w.sum(1,keepdims=True)
        for q,f in enumerate(vals): out[q,k:k+100000]=(w*f[j]).sum(1)
    return out.reshape((len(vals),)+sh)
def phases(N,dz,mid0):                                   # plasma phase measured from the middle of the path (mid0) or from its start
    c=np.cumsum(N,1,dtype=float)*dz-.5*N*dz; n=N.shape[1]//2
    if mid0: c-=.5*(c[:,n-1:n]+c[:,n:n+1])
    return [np.exp(1j*c*(rp.WP/(2e3*e)*rp.KPC)).astype('c8') for e in UE]
class Path:
    def __init__(s,nz,dz,mid0): z=(np.arange(nz)+.5)*dz-(nz*dz/2 if mid0 else 0); s.K=np.array([np.exp(-1j*z*((m*1e-12)**2/(2e3*e)*rp.KPC))*dz for m,e in SET]).astype('c8'); s.nz,s.dz,s.mid0=nz,dz,mid0
    def __call__(s,F,PH):
        o=np.empty((len(F),12),'c8')
        for k,e in enumerate(UE):
            q=np.flatnonzero(EE==e); o[:,q]=((F*PH[k]) if PH is not None else F.astype('c8'))@s.K[q].T
        return o
def sq(C,inv=False): w,u=np.linalg.eigh(C); w=np.maximum(w,w[-1]*1e-7); return (u*w**(-.5 if inv else .5))@u.T
def groups(nz): g=[0,1,2,3,5,8,12,20,32,50,80,120]; return g+[nz] if nz>120 else [q for q in g if q<nz]+[nz]
def modes(sqs,GR,x,y,rng):
    X=x/dx+NG/2;Y=y/dx+NG/2;a=X.astype(int);b=Y.astype(int);u=(X-a).astype('f');v=(Y-b).astype('f'); out=np.empty((len(x),GR[-1]),'f')
    for g in range(len(GR)-1):
        n=GR[g+1]-GR[g]; m=(n+1)//2; z=fft.ifft2(fft.fft2(rng.standard_normal((m,NG,NG),'f')+1j*rng.standard_normal((m,NG,NG),'f'))*sqs[g].astype('f'))
        t=((z[:,a,b]*(1-u)+z[:,a+1,b]*u)*(1-v)+(z[:,a,b+1]*(1-u)+z[:,a+1,b+1]*u)*v); out[:,GR[g]:GR[g+1]]=np.concatenate([t.real,t.imag])[:n].T
    return out
def surv(A): I=np.abs(A)**2; I/=I.mean(0); return np.array([(I>t).mean(0) for t in T]).T
def test(F,N,path,x,y,seed,D,both):
    """F: (6,NS,nz) field, N: (3 or 6,NS,nz) density"""
    rg=layout(x,y)[1]; nr=np.bincount(rg); np_=1+both; K=('tng','gauss','gauss_rms','scrambled','tng_fix','gauss_fix'); S={k:np.zeros((np_,6,12,len(T))) for k in K}; V=np.zeros((6,2,len(VE)-1)); st=np.zeros((6,2,2)); hi=np.zeros((np_,6,12,2,2)); GR=groups(path.nz)
    rel=lambda s: s/(np.bincount(rg,s)/nr)[rg]
    for q in range(6):
        rng=np.random.default_rng([2424,*seed,q]); B=F[q].astype('f'); PH=[phases(N[q*len(N)//6],path.dz,path.mid0)]+[None]*both; s2=(B*B).mean(1); u=rel(s2); s_,i1,j1,k1=pairs(x,y,rng,2000,VE); cv=np.bincount(k1,minlength=len(VE)-1)
        cor=lambda w:np.bincount(k1,(w[s_][i1]-1)*(w[s_][j1]-1),len(VE)-1)/cv
        V[q,0]=cor(u); st[q,0]=u.std(),0
        mu=np.array([B[rg==r].mean(0) for r in range(5)]); U=np.empty_like(B); RT=[]
        for r in range(5): t=rg==r; Q=B[t]-mu[r]; C=(Q.T@Q/t.sum()).astype(float); U[t]=Q@sq(C,True); RT.append(sq(C).astype('f'))
        Q=(B-mu[rg]).astype(float); E=np.linalg.eigh(Q.T@Q/NS)[1][:,::-1].astype('f'); M=U@E; s,a,b,kk=pairs(x,y,rng,1100,edges); cn=np.maximum(np.bincount(kk,minlength=len(mid)),1); SQ=[]
        for g in range(len(GR)-1): m=M[s][:,GR[g]:GR[g+1]]; G=m@m.T/m.shape[1]; G/=np.trace(G)/len(G); SQ.append(amp(np.bincount(kk,G[a,b],len(mid))/cn))
        c=np.fft.rfft(B,axis=1); nk=c.shape[1]
        def high(A,w,p,k,f):
            I=np.abs(A)**2; h=I>10*I.mean(0); hi[p,q,:,k,0]+=(w[:,None]*h).sum(0)*f; hi[p,q,:,k,1]+=h.sum(0)*f
        for p in range(np_): A=path(B,PH[p]); S['tng'][p,q]=surv(A); S['tng_fix'][p,q]=surv(A/np.sqrt(s2)[:,None]); high(A,u,p,0,1)
        for k in range(D):
            g=modes(SQ,GR,x,y,rng)@E.T; Bg=np.empty_like(B)
            for r in range(5): t=rg==r; Bg[t]=mu[r]+g[t]@RT[r]
            sc=(Bg*Bg).mean(1); ug=rel(sc); V[q,1]+=cor(ug)/D; st[q,1,0]+=ug.std()/D
            e=np.exp(2j*np.pi*rng.random(nk)); e[0]=1; e[-1]=rng.choice([-1.,1.]); Bs=np.fft.irfft(c*e,path.nz,axis=1).astype('f')
            for p in range(np_):
                Ac=path(Bg,PH[p]); high(Ac,ug,p,1,1/D); S['gauss'][p,q]+=surv(Ac)/D; S['gauss_fix'][p,q]+=surv(Ac/np.sqrt(sc)[:,None])/D; S['gauss_rms'][p,q]+=surv(Ac*np.sqrt(s2/sc)[:,None])/D; S['scrambled'][p,q]+=surv(path(Bs,PH[p]))/D
    return dict(V=V,st=st,hi=hi,**{k:v.astype('f') for k,v in S.items()})
def cube(tr,x,y,s,z,f,ne):                               # six projections: flattened or original field components and density
    F=[];N=[]
    for ax in (2,0,1):
        c1,c2=((1,0) if ax==2 else rp.AX[ax]); o1,o2=rp.AX[ax]; p=np.empty((NS,len(z),3)); p[...,o1]=(x*s)[:,None]; p[...,o2]=(y*s)[:,None]; p[...,ax]=z; v=at(tr,p,[f[:,c1],f[:,c2],ne]); F+=[v[0],v[1]]; N.append(v[2])
    return np.array(F),np.array(N)
def run(i,D0=6,D1=4):
    todo=[c for c in CASES if not os.path.exists(f'{OUT}/{c}_{i}.npz')]
    if not todo: return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S,nh=P[ok],B[ok],ne[ok],S[ok],nh[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); Bf=B*S
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); x,y=(b*np.cos(th))[:NS],(b*np.sin(th))[:NS]; z4=-199.+2*np.arange(200); z8=-399.+2*np.arange(400); M=None
    def save(c,o): np.savez(f'{OUT}/t_{c}_{i}.npz',**o); os.rename(f'{OUT}/t_{c}_{i}.npz',f'{OUT}/{c}_{i}.npz')
    if {'main','L200','L800'}&set(todo):
        big='L800' in todo; F,N=cube(tr,x,y,1.,z8 if big else z4,Bf,ne); m=slice(100,300) if big else slice(0,200)
        if 'main' in todo: save('main',test(F[:,:,m],N[:,:,m],Path(200,2.,True),x,y,(i,1),D0,1))
        if 'L200' in todo: q=slice(m.start+50,m.start+150); save('L200',test(F[:,:,q],N[:,:,q],Path(100,2.,True),x,y,(i,2),D1,0))
        if big: save('L800',test(F,N,Path(400,2.,True),x,y,(i,3),D1,0))
        del F,N
    if 'orig' in todo: save('orig',test(*cube(tr,x,y,1.,z4,B,ne),Path(200,2.,True),x,y,(i,4),D1,0))
    if 'scaled' in todo: s=.15*dg['r200']/200; save('scaled',test(*cube(tr,x,y,s,z4*s,Bf,ne),Path(200,2.*s,True),x,y,(i,5),D1,0))
    if 'nodense' in todo: k=nh<.1; save('nodense',test(*cube(rp.cKDTree(P[k],balanced_tree=False,compact_nodes=False),x,y,1.,z4,Bf[k],ne[k]),Path(200,2.,True),x,y,(i,6),D1,0))
    if 'center' in todo:                                  # six 45-degree caps, 4,000 directions each, one tangential component
        t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); F=[];N=[]
        for c in range(6):
            ax,sg=c//2,1-2*(c%2); u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=sg*np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True)
            v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*Bf.T,ne]); F.append(np.einsum('kij,ik->ij',v[:3],e)); N.append(v[3])
        save('center',test(np.array(F),np.array(N),Path(200,2.,False),x,y,(i,7),D1,0))
    print(i,todo,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    ids=list(range(99,-1,-1))[int(AR[5])::int(AR[6])]; t0=time.time()
    while ids and time.time()-t0<float(os.environ.get('GF_WAIT','1')):      # files that are still in cloud storage are tried again
        for i in list(ids):
            try: run(i); ids.remove(i)
            except OSError as e: pass
        time.sleep(3)
    print('left',ids)
