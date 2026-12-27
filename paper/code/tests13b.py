"""Mock spectra with the pooled covariance of tests11b.py (one correlation matrix along the path for all rings, cones and field components, with the mean and the rms of each ring and the correlation between the two components of each cone), evaluated for 1-10 keV and 2-10 keV.
Same TNG sightlines, density and refit as in tests11.py and tests12.py.  Q[band, coupling, kind, cone, sightline]; kinds: 0 TNG, 1 and 2 Gaussian fields, 3 Gaussian input field, 4 Gaussian field estimated from the input fields. Couplings 7, 10, 14, 20 e-13.
Usage: python tests13b.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests11b import linked; from tests11 import *
def go(i):
    if os.path.exists(f'{OUT}/s_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne=P[ok],B[ok],ne[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); C=[];N=[]
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); C.append(np.concatenate([np.einsum('kij,ik->ij',v[:3],w) for w in (e_,h)],1).astype('f')); N.append(v[3][:NQ])
    del P,B,ne,tr; rng=np.random.default_rng([135,i]); g=linked(C,rg,x,y,rng); I=[field(g[a],rg,x,y,rng) for a in range(3)]; g2=linked(I,rg,x,y,rng); Q=np.empty((2,len(GK),5,3,NQ),'f')
    for a in range(3):
        K=[C[a][:NQ],field(g[a],rg,x,y,rng)[:NQ],field(g[a],rg,x,y,rng)[:NQ],I[a][:NQ],field(g2[a],rg,x,y,rng)[:NQ]]
        for j,c in enumerate(GK):
            for k,Y in enumerate(K): q=prop3(Y,N[a],c); Q[0,j,k,a]=chi2b(q,0); Q[1,j,k,a]=chi2b(q,10)
    np.savez(f'{OUT}/t_s{i}.npz',Q=Q,GK=GK); os.rename(f'{OUT}/t_s{i}.npz',f'{OUT}/s_{i}.npz'); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for i in range(100)[int(AR[5])::int(AR[6])]: go(i)
