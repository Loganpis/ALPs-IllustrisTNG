"""Origin tests against the pooled Gaussian fields of tests10.py (kc_{i}): flattened field, main geometry.
tng, gauss (pooled covariance), cal and calg (Gaussian input field and its control), pat (pooled Gaussian field times the log-normal strength map of the patchy fields, with the correlation measured in the main analysis).
p_: one polarization, p_*_fix: every amplitude divided by the strength of its sightline; u_: unpolarized, u_*_tot: divided by the total strength.     Usage: python tests10c.py OUT CATALOG CUTOUT_PATTERN x START STEP"""
import sys,os; from tests10 import *
def go3(i):
    if os.path.exists(f'{OUT}/kc_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; z=-199.+2*np.arange(200); Bf=(B*S).astype('f'); F=[];N=[]
    for ax in (2,0,1):
        c1,c2=((1,0) if ax==2 else rp.AX[ax]); o1,o2=rp.AX[ax]; p=np.empty((NS,200,3)); p[...,o1]=x[:,None]; p[...,o2]=y[:,None]; p[...,ax]=z; v=at(tr,p,[Bf[:,c1],Bf[:,c2],ne]); F+=[v[0],v[1]]; N.append(v[2])
    del P,B,ne,tr,Bf; PHS=[phases(n,2.,True) for n in N]; rng=np.random.default_rng([109,i]); R={}
    def add(k,Y,a,f):
        A=[P4(np.ascontiguousarray(q,'f'),PHS[a]) for q in Y]; s=[np.sqrt((q**2).mean(1))[:,None] for q in Y]; st=np.sqrt(.5*(s[0]**2+s[1]**2))
        for n_,w_ in (('p_'+k,.5*(surv(A[0])+surv(A[1]))),(f'p_{k}_fix',.5*(surv(A[0]/s[0])+surv(A[1]/s[1]))),('u_'+k,surv_u(*A)),(f'u_{k}_tot',surv_u(A[0]/st,A[1]/st))): R.setdefault(n_,np.zeros((3,12,len(T))))[a]+=w_*f
    pp=poolfit(F,rg,x,y,rng,True); G0=[]
    for a in range(3):
        add('tng',F[2*a:2*a+2],a,1.)
        for _ in range(3):
            add('gauss',[field(pp,rg,x,y,rng) for _ in (0,1)],a,1/3); add('pat',[field(pp,rg,x,y,rng,strength(x,y,rng,1.)) for _ in (0,1)],a,1/3)
        g0=[field(pp,rg,x,y,rng) for _ in (0,1)]; add('cal',g0,a,1.); G0+=g0
    pq=poolfit(G0,rg,x,y,rng,True)
    for a in range(3):
        for _ in range(3): add('calg',[field(pq,rg,x,y,rng) for _ in (0,1)],a,1/3)
    np.savez(f'{OUT}/t_kc{i}.npz',**R); os.rename(f'{OUT}/t_kc{i}.npz',f'{OUT}/kc_{i}.npz'); print('c',i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in range(100)[int(AR[5])::int(AR[6])]: go3(i)
