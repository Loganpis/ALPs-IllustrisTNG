"""Third reduction: six projections (4,000 sightlines each) with the plasma phase at L = 200, 400 and 800 kpc, dense-gas masks,
the unflattened field, ring covariances for the mock spectra, the most extreme sightlines, and halo diagnostics.
Same positions, seeds, center, envelope and interpolation as reduce_cutouts.py.
Usage: python reduce_projections.py OUT CATALOG CUTOUT_PATTERN TOP_JSON START STEP   (TOP_JSON: extra sightline indices per halo, or - to skip)"""
import sys, os, math, json, time, numpy as np, h5py
from scipy.spatial import cKDTree
OUT,CATF,PAT,RED=sys.argv[1:5]; CAT=json.load(open(CATF))
KPC=1.5637e26; KPC_CM=3.08567758e21; MSUN=1.98847e33; MP=1.6726219e-24; WP=(3.69e-11)**2; RM=540.
FULL=len(sys.argv)<8                                   # an eighth argument keeps only the main case (pl4)
SET=[(m,e) for m in (1,2) for e in (1,2,3,5,7,10)]; EE=np.array([e for m,e in SET]); NS=4000
Z=-399.+2.*np.arange(400); kv=np.array([(m*1e-12)**2/(2e3*e)*KPC for m,e in SET]); K=np.exp(-1j*Z[:,None]*kv)*2.
def cells(i):
    c=np.array(CAT[str(i)]['GroupPos'],float); r2=CAT[str(i)].get('Group_R_Crit200',np.nan)
    j=CAT[str(i)].get('TNG300_2_ID',i)
    with h5py.File(PAT%j) as f:
        H=f['Header'].attrs; assert int(H['CutoutID'])==j and int(H['SnapshotNumber'])==99
        g=f['PartType0']; box=float(H['BoxSize']); h=float(H['HubbleParam']); a=1/(1+float(H['Redshift']))
        conv=h/a**2*float(H['UnitVelocity_in_cm_per_s'])*math.sqrt(float(H['UnitMass_in_g']))/float(H['UnitLength_in_cm'])**1.5
        sf='StarFormationRate' in g; P=[];B=[];Q=[];M=[];X=[];S=[]; com=np.zeros(3); mt=0.; mx=(0.,None); n=len(g['Density']); nc=0
        for k in range(0,n,1000000):
            s=slice(k,k+1000000); d=g['Coordinates'][s].astype(float)-c; d-=box*np.round(d/box); d*=a/h; q=g['Density'][s].astype(float); m=g['Masses'][s].astype(float)
            com+=m@d; mt+=m.sum(); w=q.argmax()
            if q[w]>mx[0]: mx=(q[w],np.sqrt((d[w]**2).sum()))
            t=np.einsum('ij,ij->i',d,d)<=RM**2
            if not t.any(): continue
            P.append(d[t]);B.append(g['MagneticField'][s][t].astype(float)*conv);Q.append(q[t]);M.append(m[t]);X.append(g['ElectronAbundance'][s][t].astype(float))
            S.append(g['StarFormationRate'][s][t]>0 if sf else np.zeros(t.sum(),bool))
    P,B,Q,M,X,S=map(np.concatenate,(P,B,Q,M,X,S)); u=1e10*h**2/a**3*MSUN/KPC_CM**3/MP*.76; nh=Q*u; V=M/Q
    diag=dict(com=np.sqrt((com/mt)@(com/mt)),r200=r2*a/h,nh_max=mx[0]*u,d_max=mx[1],n=n)
    return P,B,nh*X,nh,V,S,diag
def scale(r,b,V):
    w=math.log(400.)/40; e=np.exp(w*np.arange(43)); c=.5*(e[1:]+e[:-1]); k=np.digitize(r,e)-1; ok=(k>=0)&(k<42)&(V>0)
    wt=np.bincount(k[ok],V[ok],42); s=np.bincount(k[ok],V[ok]*b[ok]**2,42); g=(wt>0)&(s>0); env=np.sqrt(s[g]/wt[g])
    q=np.interp(r,c[g],env,left=np.nan,right=np.nan); return float(np.interp(24.,c[g],env))/q
def project(F,N,sl):                                    # phase from the aperture plane
    c=np.cumsum(N,1)*2.; c=c-N; c-=.5*(c[:,199:200]+c[:,200:201]); out=np.empty((len(F),12),complex); f=F[:,sl]
    for e in (1,2,3,5,7,10): s=np.flatnonzero(EE==e); out[:,s]=(f*np.exp(1j*c[:,sl]*(WP/(2e3*e)*KPC)))@K[sl][:,s]
    return out
def pack(A): s=np.abs(A).max(-2,keepdims=True); return np.round(np.stack([A.real,A.imag])/s*32767).astype(np.int16),s.astype('f')
AX={2:(0,1),0:(1,2),1:(2,0)}; S4=slice(100,300); S2=slice(150,250); S8=slice(0,400)
def interp(T,u,v,ax,z,vals):
    o1,o2=AX[ax]; out=np.empty((len(vals),len(u),len(z)))
    for k in range(0,len(u),500):
        m=len(u[k:k+500]); p=np.empty((m,len(z),3)); p[:,:,o1]=u[k:k+500,None]; p[:,:,o2]=v[k:k+500,None]; p[:,:,ax]=z
        d,j=T.query(p.reshape(-1,3),k=8); w=1/np.maximum(d,1e-12)**2; w/=w.sum(1,keepdims=True)
        for q,f in enumerate(vals): out[q,k:k+500]=np.einsum('ij,ij->i',w,f[j]).reshape(m,len(z))
    return out
def six(P,B,ne,V,x,y,full):
    r=np.linalg.norm(P,axis=1); S=[scale(r,B[:,j],V) for j in range(3)]; ok=np.isfinite(S[1])&np.isfinite(S[0])&np.isfinite(S[2])
    T=cKDTree(P[ok],balanced_tree=False,compact_nodes=False); b=B[ok]; S=[s[ok] for s in S]; n=ne[ok]; A={k:np.empty((6,NS,12),complex) for k in(('pl4','pl8','pl2','raw4','cp4') if full else ('pl4',))}; ex={}
    z=Z if full else Z[S4]; ring=np.minimum((5*(x**2+y**2)/4e4).astype(int),4)
    for a,ax in enumerate((2,0,1)):
        c1,c2=((1,0) if ax==2 else AX[ax])                # z-axis: B_y then B_x; x: B_y, B_z; y: B_z, B_x
        v=interp(T,x,y,ax,z,[b[:,c1]*S[c1],b[:,c2]*S[c2],n]+([b[:,c1],b[:,c2]] if full else []))
        if not full: v=np.concatenate([np.zeros(v.shape[:2]+(100,)),v,np.zeros(v.shape[:2]+(100,))],2)
        for p in (0,1):
            q=2*a+p; A['pl4'][q]=project(v[p],v[2],S4)
            if full: A['pl8'][q]=project(v[p],v[2],S8); A['pl2'][q]=project(v[p],v[2],S2); A['raw4'][q]=project(v[3+p],v[2],S4); A['cp4'][q]=v[p][:,S4]@K[S4]
        if full and ax==2:
            for nm,f in (('R',v[3][:,S4]),('F',v[0][:,S4])):
                ex['mu'+nm]=np.array([f[ring==k].mean(0) for k in range(5)]).astype('f'); ex['cov'+nm]=np.array([np.cov(f[ring==k].T,bias=True) for k in range(5)]).astype('f')
        if full:                                          # local phase wavelength against 70 kpc, and w_pl > m_a
            w=v[2][:,S4]*WP; ex.setdefault('lam',[]).append([[np.mean(np.abs((m*1e-12)**2-w)<4*np.pi*1e3*e/(L*KPC)) for m,e in SET] for L in (35.,70.)]); ex.setdefault('wm',[]).append([np.mean(w>(m*1e-12)**2) for m in (1,2)])
    return A,ex,T,b,S,n
def run(i):
    f=f'{OUT}/q{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); P,B,ne,nh,V,sf,diag=cells(i); rng=np.random.default_rng([12345,i]); b0=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); X,Y=b0*np.cos(th),b0*np.sin(th); x,y=X[:NS],Y[:NS]
    A,ex,T,b,S,n=six(P,B,ne,V,x,y,FULL); sv={}
    if RED!='-':                                          # most extreme constant-phase sightlines of the published projection
        I=np.abs(A['cp4'][0])**2; I=I/I.mean(0); top=np.unique(np.concatenate([np.argsort(I[:,s])[::-1][:4] for s in (0,5,7)])); more=json.load(open(RED))
        if i<len(more): top=np.unique(np.r_[top,more[i]])
        v=interp(T,X[top],Y[top],2,Z[S4],[b[:,1]*S[1],n]); sv.update(top=top,topF=v[0],topN=v[1])
    del T; r=np.linalg.norm(P,axis=1); e=np.logspace(0,math.log10(RM),41); k=np.clip(np.digitize(r,e)-1,0,39); med=np.full(40,np.nan)
    for s in range(40):
        q=k==s
        if q.any(): o=np.argsort(nh[q]); c=np.cumsum(V[q][o]); med[s]=nh[q][o][np.searchsorted(c,.5*c[-1])]
    masks={'dense':nh>=.1,'clump':nh>5*med[k]}
    if sf.any(): masks['sf']=sf
    if not FULL: masks={}
    inn=r<283.; core=r<50.; diag.update(ne_core=(ne*V)[core].sum()/V[core].sum(),ncell=int((r<=400).sum()))
    for m,q in masks.items(): AM=six(P[~q],B[~q],ne[~q],V[~q],x,y,False)[0]; A[m]=AM['pl4']; diag['n_'+m]=int((q&inn).sum()); diag['v_'+m]=float(V[q&inn].sum()/V[inn].sum()); diag['m_'+m]=float((V*nh)[q&inn].sum()/(V*nh)[inn].sum())
    for n_,q in A.items(): sv[n_],sv[n_+'_s']=pack(q)
    np.savez(f'{OUT}/t{i}.npz',diag=json.dumps(diag),**sv,**{k:np.array(v) for k,v in ex.items()}); os.rename(f'{OUT}/t{i}.npz',f); print(i,len(r),round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in sorted(map(int,CAT),reverse=True)[int(sys.argv[5])::int(sys.argv[6])]:
        try: run(i)
        except OSError as e: print('SKIP',i,e,flush=True)
