"""Two numerical checks quoted in the appendix, in the setup of the main analysis (flattened field, 400 kpc path).
grid: 512 sightlines per cluster for each viewing axis and polarization, sampled every 2, 1 and 0.5 kpc. Mean conversion power and survival of x for each grid.
path: mean and covariance of B_y along the z-axis from 4,000 sightlines, 16,384 Gaussian profiles drawn from them, constant phase. Survival of the centered, normalized power against the formula for a finite path.
Usage: python numerical_checks.py OUT CATALOG CUTOUT_PATTERN x START STEP          Collect: python numerical_checks.py collect OUT results_numerical.json"""
import sys, os, json, time, numpy as np
TH=(1,3,5,10); DZ=(2.,1.,.5); NG=512; ND=16384
def finite(rho,t):                                       # survival function of [(1+rho) Z1^2 + (1-rho) Z2^2]/2
    from scipy.special import erfc
    z=(np.arange(4000)+.5)*.002; w=np.exp(-.5*z*z)*np.sqrt(2/np.pi)*.002
    return np.array([[(w*erfc(np.sqrt(np.maximum(u-.5*(1-r)*z*z,0)/(1+r)))).sum() for u in t] for r in rho])
def one(i):
    if os.path.exists(f'{OUT}/n_{i}.npz'): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); Bf=B*S
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); x,y=b*np.cos(th),b*np.sin(th); pw=np.empty((3,2,6,12)); sv=np.empty((3,2,6,12,len(gf.T))); gf.NS=NG
    for g,dz in enumerate(DZ):
        n=int(400/dz); z=(np.arange(n)+.5)*dz-200; F,N=gf.cube(tr,x[:NG],y[:NG],1.,z,Bf,ne); path=gf.Path(n,dz,True)
        for q in range(6):
            for p,PH in enumerate((gf.phases(N[q//2],dz,True),None)): A=path(F[q],PH); pw[g,p,q]=(np.abs(A)**2).mean(0); sv[g,p,q]=gf.surv(A)
    q=np.empty((4000,200,3)); q[...,0]=x[:4000,None]; q[...,1]=y[:4000,None]; q[...,2]=-199.+2*np.arange(200); F=gf.at(tr,q,[Bf[:,1]])[0].astype(float); mu=F.mean(0); C=np.cov(F.T,bias=True); w,u=np.linalg.eigh(C); K=np.exp(-1j*(-199.+2*np.arange(200))[:,None]*rp.kv)*2.
    R=np.sqrt(np.maximum(w,0))[:,None]*u.T; A=(mu+np.random.default_rng([555,i]).standard_normal((ND,200))@R)@K; A-=A.mean(0); I=np.abs(A)**2; I/=I.mean(0)
    rho=np.abs(np.einsum('ik,ij,jk->k',K,C,K))/np.einsum('ik,ij,jk->k',K.conj(),C,K).real
    np.savez(f'{OUT}/t_{i}.npz',power=pw,surv=sv,rho=rho,drawn=np.array([(I>t).mean(0) for t in TH]).T,formula=finite(rho,TH)); os.rename(f'{OUT}/t_{i}.npz',f'{OUT}/n_{i}.npz'); print(i,round(time.time()-t0,1),flush=True)
def collect(d,f):
    ids=[i for i in range(1000) if os.path.exists(f'{d}/n_{i}.npz')]; Z=[np.load(f'{d}/n_{i}.npz') for i in ids]; pw=np.array([z['power'] for z in Z]); sv=np.array([z['surv'] for z in Z]).mean((0,3)); L=lambda a:np.round(a,5).tolist(); o={'n':len(ids),'grids_kpc':DZ,'thresholds':TH,'grid':{}}
    m=pw.mean(3)                                         # mean over the six projections of each cluster
    for p,k in enumerate(('plasma','constant')):
        r=[m[:,g,p]/m[:,2,p] for g in (0,1)]; o['grid'][k]={'power_2_over_0.5':{'median':L(np.median(r[0],0)),'min':L(r[0].min(0)),'max':L(r[0].max(0))},'power_1_over_0.5':{'median':L(np.median(r[1],0))},'survival_2_over_0.5_x>5':L(sv[0,p,:,5]/sv[2,p,:,5]),'survival_2_over_0.5_x>10':L(sv[0,p,:,9]/sv[2,p,:,9])}
    a=np.array([z['drawn'] for z in Z]); b=np.array([z['formula'] for z in Z]); se=np.sqrt((b*(1-b)).sum(0)/ND)/len(ids); z=(a-b)/np.sqrt(b*(1-b)/ND)
    o['path']={'rho_median':L(np.median([q['rho'] for q in Z],0)),'drawn':a.mean(0).tolist(),'formula':b.mean(0).tolist(),'z_all_clusters':L((a-b).mean(0)/se),'share_of_clusters_within_2_se':L((np.abs(z)<2).mean(0)),'rms_z':L(np.sqrt((z**2).mean(0)))}
    json.dump(o,open(f,'w'),indent=1); return o
if __name__=='__main__':
    if sys.argv[1]=='collect': collect(sys.argv[2],sys.argv[3])
    else:
        AR=list(sys.argv); OUT=AR[1]; os.makedirs(OUT,exist_ok=True); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import gaussian_fields as gf; rp=gf.rp
        for i in range(100)[int(AR[5])::int(AR[6])]: one(i)
