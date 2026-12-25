"""Fourth reduction (TNG300-1): field and density profiles for the RMS, phase-randomization and spectra tests,
amplitudes for sightlines that start at the cluster center, and for an aperture scaled to R200c.
Usage: python reduce_profiles.py OUT CATALOG CUTOUT_PATTERN START STEP"""
import sys, os, time, numpy as np
A=list(sys.argv); sys.argv=['x',A[1],A[2],A[3],'-','0','1']; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import reduce_projections as rp
OUT=A[1]; NS=4000; EE=rp.EE; MV=np.array([m for m,e in rp.SET]); zm=np.arange(200)
def q16(a): s=float(np.abs(a).max()); return np.round(a/s*32767).astype(np.int16),s
def at(T,p,vals):
    sh=p.shape[:-1]; p=p.reshape(-1,3); out=np.empty((len(vals),len(p)),'f')
    for k in range(0,len(p),100000):
        d,j=T.query(p[k:k+100000],k=8); w=1/np.maximum(d,1e-12)**2; w/=w.sum(1,keepdims=True)
        for q,f in enumerate(vals): out[q,k:k+100000]=(w*f[j]).sum(1)
    return out.reshape((len(vals),)+sh)
def amp(F,N,dz,z0):                                      # amplitudes for the 12 settings; dz per cell, phase measured from path position z0
    z=(zm+.5)*dz-z0; c=np.cumsum(N,1)*dz-.5*N*dz; c0=np.array([np.interp(z0,(zm+.5)*dz,q) for q in c]) if z0>0 else np.zeros(len(c)); c=c-c0[:,None]; out=np.empty((len(F),12),complex)
    for e in np.unique(EE):
        g=F*np.exp(1j*c*(rp.WP/(2e3*e)*rp.KPC))
        for s in np.flatnonzero(EE==e): out[:,s]=(g@np.exp(-1j*z*((MV[s]*1e-12)**2/(2e3*e)*rp.KPC)))*dz
    return out
def run(i):
    f=f'{OUT}/p{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; T=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); Bf=B*S
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); x,y=(b*np.cos(th))[:NS],(b*np.sin(th))[:NS]; sv={}; F=[];N=[];raw=None
    z=-199.+2*zm; fz=.15*dg['r200']/200.; Sc=np.empty((6,NS,12),complex)
    for a,ax in enumerate((2,0,1)):
        c1,c2=((1,0) if ax==2 else rp.AX[ax]); o1,o2=rp.AX[ax]
        for k,s in ((0,1.),(1,fz)):                      # fixed 200 kpc aperture, then 0.15 R200c with a 0.30 R200c path
            p=np.empty((NS,200,3)); p[...,o1]=(x*s)[:,None]; p[...,o2]=(y*s)[:,None]; p[...,ax]=z*s
            v=at(T,p,[Bf[:,c1],Bf[:,c2],ne]+([B[:,1]] if k==0 and ax==2 else []))
            if k==0: F+=[v[0],v[1]]; N.append(v[2]); raw=v[3] if ax==2 else raw
            else:
                for q in (0,1): Sc[2*a+q]=amp(v[q].astype(float),v[2].astype(float),2*s,200*s)
    for nm,a in (('F',np.array(F)),('N',np.array(N)),('raw',raw)): sv[nm],sv[nm+'_s']=q16(a)
    # sightlines from the center: six 45-degree caps, 4,000 directions each, 400 kpc, one tangential component per cap
    rho=np.hypot(x,y); t=2*np.arcsin(rho/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); Ce=np.empty((6,NS,12),complex); CB=[];CN=[]
    for c in range(6):
        ax,sg=c//2,1-2*(c%2); u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=sg*np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True)
        v=at(T,n[:,None,:]*(2*zm+1.)[None,:,None],[*Bf.T,ne]+([*B.T] if c%2==0 else [])).astype(float); Ce[c]=amp(np.einsum('kij,ik->ij',v[:3],e),v[3],2.,0.)
        if c%2==0: CB.append(np.einsum('kij,ik->ij',v[4:],e)); CN.append(v[3])
    sv['CB'],sv['CB_s']=q16(np.array(CB)); sv['CN'],sv['CN_s']=q16(np.array(CN))
    for nm,a in (('sc',Sc),('ce',Ce)): sv[nm],sv[nm+'_s']=rp.pack(a)
    np.savez(f'{OUT}/t{i}.npz',**sv); os.rename(f'{OUT}/t{i}.npz',f); print(i,len(P),round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in list(range(99,-1,-1))[int(A[4])::int(A[5])]: run(i)
