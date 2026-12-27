"""Tests of the thirteenth revision, per cluster (r_{i}): unpolarized light in the original field as the main case. Coefficient of the plasma frequency as in all other scripts.
Changed setups, each with its own Gaussian fields and calibration (tng, gauss, cal, calg):
   main_ (400 kpc path, plasma phase), const_ (same fields, constant phase), L200_, center_ (outward from the center), nodense_ (without gas above n_H = 0.1), scaled_ (aperture and path scaled with R200c), res2_ (TNG300-2).
Origin of the excess of unpolarized light (main_): scr (phases along the path scrambled, same shifts for both polarizations), sci (independent shifts for the two polarizations), cal_scr, cal_sci: the same for Gaussian input fields; pat, patg: patchy Gaussian fields and the Gaussian fields estimated from them.
   Suffixes: p one polarization, u unpolarized, pf and ut at fixed field strength, pe and ue at fixed converting power (the mean of |A|^2 over random phases of the Fourier modes of the sightline, that is its power on the scales that convert).
   co_*: mean product of the deviations of |A1|^2 and |A2|^2 from one, each relative to its own converting power.
Smooth reference (sf_ flattened, so_ original field): one correlation matrix for the cluster as in tests11b.py, zero mean, and an rms that depends only on ring and |z| (the same for all viewing axes and polarizations).
Known answer (k_): Gaussian field with the pooled covariance times compact patches, original field. true_p, true_g: truth; r_*: analyzed with ring covariances; l_*: with the pooled covariance.
Usage: python tests13.py OUT CATALOG CUTOUT_PATTERN CATALOG2,CUTOUT_PATTERN2 START STEP"""
import sys,os,json; from tests11b import *
CAT2,PAT2=AR[4].split(','); CAT2=json.load(open(CAT2)); CAT1,PAT1=rp.CAT,rp.PAT; ZZ=-199.+2*np.arange(200)
def load(i,two=False):
    rp.CAT,rp.PAT=(CAT2,PAT2) if two else (CAT1,PAT1); P,B,ne,nh,V,sf,dg=rp.cells(i); rp.CAT,rp.PAT=CAT1,PAT1; r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); return P[ok],B[ok].astype('f'),ne[ok],S[ok],nh[ok],dg
tree=lambda P:rp.cKDTree(P,balanced_tree=False,compact_nodes=False)
J2=lambda G:[np.concatenate([G[2*a],G[2*a+1]],1) for a in range(3)]
def scr2(B,rng): return np.concatenate([np.fft.irfft(np.fft.rfft(b,axis=1)*np.r_[1,np.exp(2j*np.pi*rng.random(99)),rng.choice([-1.,1.])],200,axis=1) for b in (B[:,:200],B[:,200:])],1).astype('f')
class Acc:
    def __init__(s): s.R={}
    def add(s,tag,Y,a,f,path,PH,W=None,co=None):
        nz=path.nz; Y=np.ascontiguousarray(Y,'f'); Y1,Y2=np.ascontiguousarray(Y[:,:nz]),np.ascontiguousarray(Y[:,nz:]); A1,A2=path(Y1,PH),path(Y2,PH); s1,s2=(np.sqrt((q**2).mean(1))[:,None] for q in (Y1,Y2)); st=np.sqrt(.5*(s1**2+s2**2))
        o=[('_p',.5*(surv(A1)+surv(A2))),('_pf',.5*(surv(A1/s1)+surv(A2/s2))),('_u',surv_u(A1,A2)),('_ut',surv_u(A1/st,A2/st))]
        if W is not None:
            E1,E2=(np.einsum('sk,qsk->sq',(np.abs(np.fft.fft(q,axis=1))**2).astype('f'),W,optimize=True) for q in (Y1,Y2)); E=.5*(E1+E2); o+=[('_pe',.5*(surv(A1/np.sqrt(E1))+surv(A2/np.sqrt(E2)))),('_ue',surv_u(A1/np.sqrt(E),A2/np.sqrt(E)))]
            if co: s.R.setdefault('co_'+co,np.zeros((3,12)))[a]+=((np.abs(A1)**2/E1-1)*(np.abs(A2)**2/E2-1)).mean(0)*f
        for n_,w_ in o: s.R.setdefault(tag+n_,np.zeros((3,12,len(T))))[a]+=w_*f
def weight(path,PH):                                      # |inverse transform of the phase factor|^2 for each setting
    W=np.empty((12,NS,path.nz),'f')
    for k,e in enumerate(UE):
        for q in np.flatnonzero(EE==e): W[q]=np.abs(np.fft.ifft(PH[k]*path.K[q][None],axis=1))**2
    return W
def simple(R,tag,Y,N,path,x,y,rg,seed,ng=2,const=False):
    for a in range(3):
        rng=np.random.default_rng([131,*seed,a]); PH=phases(N[a],path.dz,path.mid0); p=params(Y[a],rg,x,y,rng); G=[field(p,rg,x,y,rng) for _ in range(ng)]; L=[('tng',Y[a],1.)]+[('gauss',g,1/ng) for g in G]+[('cal',g,.5) for g in G[:2]]+[('calg',field(params(g,rg,x,y,rng),rg,x,y,rng),.5) for g in G[:2]]
        for k,q,f in L:
            R.add(tag+k,q,a,f,path,PH)
            if const: R.add('const_'+k,q,a,f,path,None)
def origin(R,Y,N,x,y,rg,i):
    for a in range(3):
        rng=np.random.default_rng([132,i,a]); PH=phases(N[a],2.,True); W=weight(P4,PH); p=params(Y[a],rg,x,y,rng); G=[field(p,rg,x,y,rng) for _ in range(3)]; ad=lambda k,q,f:(R.add('main_'+k,q,a,f,P4,PH,W,k),R.add('const_'+k,q,a,f,P4,None) if k in ('tng','gauss','cal','calg') else 0)
        ad('tng',Y[a],1.); [ad('gauss',g,1/3) for g in G]
        for g in G[:2]: ad('cal',g,.5); ad('calg',field(params(g,rg,x,y,rng),rg,x,y,rng),.5); ad('cal_scr',scram(g,rng),.5); ad('cal_sci',scr2(g,rng),.5); ad('scr',scram(Y[a],rng),.5); ad('sci',scr2(Y[a],rng),.5); q=patchy(p,rg,x,y,rng); ad('pat',q,.5); ad('patg',field(params(q,rg,x,y,rng),rg,x,y,rng),.5)
def smooth(F,rg,x,y,rng):                                 # as linked() of tests11b.py, with zero mean and one rms profile in ring and |z|
    v=np.array([[(B[rg==r][:,c:c+200]**2).mean(0) for r in range(5)] for B in F for c in (0,200)]).mean(0); D=sm(.5*(v+v[:,::-1])); DD=np.concatenate([D,D],1); w=[(B/DD[rg]).astype(float) for B in F]; R=sum(q[:,c:c+200].T@q[:,c:c+200] for q in w for c in (0,200))/(6*NS); R=.5*(R+R[::-1,::-1]); O=np.zeros_like(R); GR=groups(400); o=[]
    C=np.block([[R,O],[O,R]]); l,u=np.linalg.eigh(C); l=np.maximum(l,l[-1]*1e-7); si=(u*l**-.5)@u.T; rt=((u*l**.5)@u.T).astype('f'); E=u[:,::-1].astype('f')
    for q in w:
        M=(q@si).astype('f')@E; s,a,b,kk=pairs(x,y,rng,1100,edges); cn=np.maximum(np.bincount(kk,minlength=len(mid)),1); SQ=[]
        for g in range(len(GR)-1): m=M[s][:,GR[g]:GR[g+1]]; G=m@m.T/m.shape[1]; G/=np.trace(G)/len(G); SQ.append(amp(np.bincount(kk,G[a,b],len(mid))/cn))
        o.append((np.zeros((5,400),'f'),[rt*DD[r][None].astype('f') for r in range(5)],E,GR,SQ))
    return o
def go(i):
    if os.path.exists(f'{OUT}/r_{i}.npz'): return
    t=[time.time()]; tick=lambda:t.append(time.time()); x,y=xy(i); rg=layout(x,y)[1]; R=Acc(); P,B,ne,S,nh,dg=load(i); tr=tree(P); O,N=cube(tr,x,y,1.,ZZ,B,ne); F,_=cube(tr,x,y,1.,ZZ,(B*S).astype('f'),ne); s=.15*dg['r200']/200; Os,Ns=cube(tr,x,y,s,ZZ*s,B,ne)
    th=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); C=[];Nc=[]
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(th); n[:,u1]=np.sin(th)*np.cos(ph); n[:,u2]=np.sin(th)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); C.append(np.concatenate([np.einsum('kij,ik->ij',v[:3],w) for w in (e_,h)],1).astype('f')); Nc.append(v[3])
    k=nh<.1; Od,Nd=cube(tree(P[k]),x,y,1.,ZZ,B[k],ne[k]); del P,B,ne,S,nh,tr; P,B,ne,S,nh,_=load(i,True); O2,N2=cube(tree(P),x,y,1.,ZZ,B,ne); del P,B,ne,S,nh; tick()
    Y=J2(O); origin(R,Y,N,x,y,rg,i); tick(); q=slice(50,150)
    simple(R,'L200_',[np.concatenate([b[:,q],b[:,200:][:,q]],1) for b in Y],[n[:,q] for n in N],Path(100,2.,True),x,y,rg,(i,1)); simple(R,'center_',C,Nc,Path(200,2.,False),x,y,rg,(i,2)); simple(R,'nodense_',J2(Od),Nd,P4,x,y,rg,(i,3)); simple(R,'scaled_',J2(Os),Ns,Path(200,2.*s,True),x,y,rg,(i,4)); simple(R,'res2_',J2(O2),N2,P4,x,y,rg,(i,5)); del C,Nc,Od,Nd,Os,Ns,O2,N2; tick()
    PH=[phases(n,2.,True) for n in N]; ad=lambda k,Q,a,f:R.add(k,Q,a,f,P4,PH[a])
    for tag,Z in (('sf_',J2(F)),('so_',Y)):
        rng=np.random.default_rng([133,i,tag=='so_']); g=smooth(Z,rg,x,y,rng); I=[field(g[a],rg,x,y,rng) for a in range(3)]; g2=smooth(I,rg,x,y,rng)
        for a in range(3):
            ad(tag+'tng',Z[a],a,1.); ad(tag+'cal',I[a],a,1.)
            for _ in range(2): ad(tag+'gauss',field(g[a],rg,x,y,rng),a,.5); ad(tag+'calg',field(g2[a],rg,x,y,rng),a,.5)
    tick(); rng=np.random.default_rng([134,i]); g=linked(Y,rg,x,y,rng); K=[patch(g[a],rg,x,y,rng,NSEG) for a in range(3)]; gl=linked(K,rg,x,y,rng); I=[field(gl[a],rg,x,y,rng) for a in range(3)]; gi=linked(I,rg,x,y,rng)
    for a in range(3):
        p=g[a]; pt=(p[0],[None]*5,*p[2:])          # exact covariance of the patchy field
        for r in range(5): rt=p[1][r].astype(float); CO=(rt.T@rt)*KM; l,u=np.linalg.eigh(CO); l=np.maximum(l,l[-1]*1e-9); pt[1][r]=((u*l**.5)@u.T).astype('f')
        ad('k_true_p',K[a],a,.5); ad('k_true_p',patch(p,rg,x,y,rng,NSEG),a,.5); ad('k_tng',K[a],a,1.); ad('k_l_cal',I[a],a,1.); pr=params(K[a],rg,x,y,rng); Ir=field(pr,rg,x,y,rng); pi=params(Ir,rg,x,y,rng); ad('k_r_cal',Ir,a,1.)
        for _ in range(2): ad('k_true_g',field(pt,rg,x,y,rng),a,.5); ad('k_l_gauss',field(gl[a],rg,x,y,rng),a,.5); ad('k_l_calg',field(gi[a],rg,x,y,rng),a,.5); ad('k_r_gauss',field(pr,rg,x,y,rng),a,.5); ad('k_r_calg',field(pi,rg,x,y,rng),a,.5)
    tick(); np.savez(f'{OUT}/t_r{i}.npz',**R.R); os.rename(f'{OUT}/t_r{i}.npz',f'{OUT}/r_{i}.npz'); print(i,*[round(b-a,1) for a,b in zip(t,t[1:])],flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
