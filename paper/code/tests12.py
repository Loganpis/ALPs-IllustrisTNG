"""Tests of the twelfth revision, per cluster (p_{i}): the original field throughout.
Origin tests for the headline case (o4_): the 400 kpc path of the main analysis. tng, scr (scrambled phases), swap (gas of the sightline turned by 90 degrees), gauss, pat (patchy Gaussian fields) and patg (Gaussian fields estimated from them),
   cal, calg, cal_scr: calibration with Gaussian input fields.   Suffixes: p one polarization, pf at fixed strength, u unpolarized light, ut at fixed total strength.
Long paths (o8_, o16_): paths of 800 and 1,600 kpc on a grid of 4 kpc: tng, gauss, cal, calg.
Mock spectra (the TNG and Kolmogorov fields, sightlines and random numbers of tests11.py; couplings 7, 10, 14, 20 e-13):
   Q[band, coupling, kind, cone, sightline]: expected chi-square per count after a power-law refit, Q0: with the source spectrum known, Q1: with a free normalization only.  Bands: 1-10 and 2-10 keV.
   kinds: 0 TNG, 1 Kolmogorov 2-34 kpc with the rms profile, 2 the same with ne^0.5, 3 Kolmogorov 14-34 kpc.  PB: mean conversion probability per count in the band; PE: P(E) at the lowest coupling, mean and median over the sightlines.
Usage: python tests12.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; import tests11 as t11; from tests11 import *; import tests5 as t5; from tests8 import patchy,scram; import h5py,math
_g=t5.groups; t5.groups=lambda nz:_g(nz) if nz<=400 else [0,1,2,3,5,8,12,20,32,50,80,120,200,300,400,500,600,700,800]
def cells(i):                                            # gas inside three cylinders along the axes (radius 260 kpc, half length 850 kpc)
    c=np.array(rp.CAT[str(i)]['GroupPos'],float); O=[]
    with h5py.File(rp.PAT%i) as f:
        H=f['Header'].attrs; g=f['PartType0']; box=float(H['BoxSize']); h=float(H['HubbleParam']); a=1/(1+float(H['Redshift'])); conv=h/a**2*float(H['UnitVelocity_in_cm_per_s'])*math.sqrt(float(H['UnitMass_in_g']))/float(H['UnitLength_in_cm'])**1.5; u=1e10*h**2/a**3*rp.MSUN/rp.KPC_CM**3/rp.MP*.76
        for k in range(0,len(g['Density']),1000000):
            s=slice(k,k+1000000); d=g['Coordinates'][s].astype(float)-c; d-=box*np.round(d/box); d*=a/h; q=d*d; r2=q.sum(1); t=(r2<850.**2)&((r2[:,None]-q).min(1)<260.**2)|(r2<540.**2)
            if t.any(): rho=g['Density'][s][t].astype(float); O.append((d[t],g['MagneticField'][s][t].astype(float)*conv,rho*u*g['ElectronAbundance'][s][t],g['Masses'][s][t].astype(float)/rho))
    return [np.concatenate(v) for v in zip(*O)]
def part_fields(R,B,N,M,path,tag,x,y,rg,rng,full):
    nz=path.nz
    for a in range(3):
        PH=phases(N[a],path.dz,True)
        def add(k,Y,f=1.,Q=PH):
            A1,A2=path(np.ascontiguousarray(Y[:,:nz],'f'),Q),path(np.ascontiguousarray(Y[:,nz:],'f'),Q); s1,s2=(np.sqrt((Y[:,c:c+nz]**2).mean(1))[:,None] for c in (0,nz)); st=np.sqrt(.5*(s1**2+s2**2))
            for n_,w_ in (('_p',.5*(surv(A1)+surv(A2))),('_pf',.5*(surv(A1/s1)+surv(A2/s2))),('_u',surv_u(A1,A2)),('_ut',surv_u(A1/st,A2/st))): R.setdefault(tag+k+n_,np.zeros((3,12,len(T))))[a]+=w_*f
        Y=B[a]; p=params(Y,rg,x,y,rng); add('tng',Y); G=[field(p,rg,x,y,rng) for _ in range(3 if full else 2)]
        for g in G: add('gauss',g,1/len(G))
        for g in G[:2]: add('cal',g,.5); add('calg',field(params(g,rg,x,y,rng),rg,x,y,rng),.5)
        if full:
            add('swap',Y,1.,phases(M[a],path.dz,True))
            for _ in range(2): add('scr',scram(Y,rng),.5)
            for g in G[:2]: add('cal_scr',scram(g,rng),.5)
            for _ in range(2): J=patchy(p,rg,x,y,rng); add('pat',J,.5); add('patg',field(params(J,rg,x,y,rng),rg,x,y,rng),.5)
def chis(P,b0):
    n=n0[b0:]/n0[b0:].sum(); q=P[:,b0:]; m=(q@n)[:,None]; return chi2b(P,b0),(q*q)@n,((q-m)**2)@n/(1-m[:,0]),m[:,0]
def go(i):
    if os.path.exists(f'{OUT}/p_{i}.npz'): return
    t0=time.time(); P,B,ne,V=cells(i); r=np.linalg.norm(P,axis=1); e=np.exp(np.log(400.)/40*np.arange(43)); c=.5*(e[1:]+e[:-1]); kb=np.digitize(r,e)-1; g=(kb>=0)&(kb<42); wt=np.bincount(kb[g],V[g],42); ok1=wt>0
    s2=np.bincount(kb[g],(V*(B*B).sum(1)/3)[g],42)[ok1]/wt[ok1]; nb=np.bincount(kb[g],(V*ne)[g],42)[ok1]/wt[ok1]; cc=c[ok1]; vol=(4*np.pi/3*(e[1:]**3-e[:-1]**3))[ok1]*(cc<400); s2d=nb*(s2*vol).sum()/(nb*vol).sum(); prof=[np.sqrt(s2),np.sqrt(s2d)]; sig=lambda q,m:np.interp(q,cc,prof[m])
    ok=r>=cc[0]; P,B,ne=P[ok],B[ok],ne[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; R={}; t1=time.time()
    # mock spectra
    t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8))[:NQ]; ph=np.arctan2(y,x)[:NQ]; Q=np.empty((4,2,len(GK),4,3,NQ),'f'); PE=np.empty((2,4,3,90),'f'); rc=2*np.arange(200)+1.
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NQ,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); r2=np.random.default_rng([111,i,ax]); K=[np.concatenate([np.einsum('kij,ik->ij',v[:3],w) for w in (e_,h)],1)]+[np.concatenate([kolm(NQ,r2,s)*sig(rc,m) for _ in (0,1)],1) for s,m in ((0,0),(0,1),(1,0))]
        for j,g_ in enumerate(GK):
            for k,Y in enumerate(K):
                q=prop3(Y,v[3],g_)
                for b,b0 in enumerate((0,10)): Q[:,b,j,k,ax]=chis(q,b0)
                if j==0: PE[:,k,ax]=q.mean(0),np.median(q,0)
    t2=time.time()
    def lines(z,turn=False):
        F=[];N=[];M=[]
        for ax in (2,0,1):
            c1,c2=((1,0) if ax==2 else rp.AX[ax]); o1,o2=rp.AX[ax]; p=np.empty((NS,len(z),3)); p[...,o1]=x[:,None]; p[...,o2]=y[:,None]; p[...,ax]=z; v=at(tr,p,[B[:,c1],B[:,c2],ne]); F.append(np.concatenate([v[0],v[1]],1)); N.append(v[2])
            if turn: p[...,o1]=(-y)[:,None]; p[...,o2]=x[:,None]; M.append(at(tr,p,[ne])[0])
        return F,N,M
    F,N,M=lines(-199.+2*np.arange(200),True); L=lines(-798.+4*np.arange(400)); del P,B,ne,tr; t3=time.time()
    part_fields(R,F,N,M,Path(200,2.,True),'o4_',x,y,rg,np.random.default_rng([121,i]),True); del F,N,M; t4=time.time()
    s=slice(100,300); part_fields(R,[np.concatenate([f[:,s],f[:,400:][:,s]],1) for f in L[0]],[n[:,s] for n in L[1]],None,Path(200,4.,True),'o8_',x,y,rg,np.random.default_rng([122,i]),False); t5_=time.time()
    part_fields(R,L[0],L[1],None,Path(400,4.,True),'o16_',x,y,rg,np.random.default_rng([123,i]),False)
    np.savez(f'{OUT}/t_p{i}.npz',Q=Q[0],Q0=Q[1],Q1=Q[2],PB=Q[3],PE=PE,GK=GK,**R); os.rename(f'{OUT}/t_p{i}.npz',f'{OUT}/p_{i}.npz'); print(i,*[round(b-a,1) for a,b in zip((t0,t1,t2,t3,t4,t5_),(t1,t2,t3,t4,t5_,time.time()))],flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
