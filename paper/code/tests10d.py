"""Mock spectra with the pooled covariance of tests10.py, with exact normalization (kd_{i}). Original field, three cones, couplings 7, 10, 14 e-13. Q[coupling, kind, cone, sightline]:
0 Gaussian field with the pooled covariance and the total power of the cluster, 1 the same with the power of each cone, 2 Gaussian input field (cluster power), 3 and 4 Gaussian fields estimated from it, normalized like 0 and 1.
pow: mean square field per cone of TNG, of the draws of kind 0 and of the input field.     Usage: python tests10d.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests10 import *; G3=GK[:3]
def go4(i):
    if os.path.exists(f'{OUT}/kd_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne=P[ok],B[ok],ne[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; fr=np.bincount(rg)/NS; rng=np.random.default_rng([110,i])
    t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); C=[];D=[]
    for ax in range(3):
        u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e_=-n*n[:,[u1]]; e_[:,u1]+=1; e_/=np.linalg.norm(e_,axis=1,keepdims=True); h=np.cross(n,e_)
        v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); C+=[np.einsum('kij,ik->ij',v[:3],w).astype('f') for w in (e_,h)]; D.append(v[3][:NQ])
    del P,B,ne,tr
    def fit(Y): p=poolfit(Y,rg,x,y,rng,False); m=sum(fr[r]*(p[1][r].astype(float)**2).sum()/200 for r in range(5)); q=np.array([(f.astype(float)**2).mean() for f in Y]).reshape(3,2).mean(1); return p,np.sqrt(q.mean()/m),np.sqrt(q/m),q      # expected mean square of the model; scale for the cluster, scales for the cones, power per cone
    pc,sc,sk,q0=fit(C); g=[field(pc,rg,x,y,rng) for _ in range(6)]; G0=[field(pc,rg,x,y,rng)*sc for _ in range(6)]; pd,dc,dk,q2=fit(G0); u=[field(pd,rg,x,y,rng) for _ in range(6)]; Q=np.empty((3,5,3,NQ),'f')
    for c in range(3):
        J=lambda a,s:np.concatenate([a[2*c][:NQ]*s,a[2*c+1][:NQ]*s],1).astype('f'); K=[J(g,sc),J(g,sk[c]),J(G0,1.),J(u,dc),J(u,dk[c])]
        for j,g_ in enumerate(G3):
            for k,Y in enumerate(K): Q[j,k,c]=chi2(prop3(Y,D[c],g_))
    pw=np.array([q0,[(np.array(g[2*c:2*c+2],float)**2).mean()*sc**2 for c in range(3)],q2]); np.savez(f'{OUT}/t_kd{i}.npz',Q=Q,pow=pw); os.rename(f'{OUT}/t_kd{i}.npz',f'{OUT}/kd_{i}.npz'); print('d',i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in range(100)[int(AR[5])::int(AR[6])]: go4(i)
