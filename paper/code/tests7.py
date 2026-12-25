"""Tests of the seventh revision, per cluster, after the masks of Carenza et al. 2023 (App. D). For each viewing axis, both transverse components together:
masks (masked points are set to zero field): spikes: |B| > 2 rms (transverse field, rms of the ring); coherent: L_B = |B|/|dB/dz| in the longest quarter of the cutout's TNG points; both.
   The masked field is analyzed as if it were TNG: Gaussian fields with ITS mean, covariance and transverse correlation. cal: the same for a Gaussian input field with the same masks.  Survival for one polarization (_p) and unpolarized light (_u).
seg: covariance of the squared strength (one component, relative to the ring mean) between the four 100 kpc quarters of the path, TNG and Gaussian.
win: share of the squared field in the strongest 40 kpc window, for all sightlines and for those with x>10 (one polarization, 2-10 keV).
origu: unpolarized light in the original field.   injmed: patchy Gaussian fields (one polarization) with the median instead of the mean strength correlation.
Usage: python tests7.py OUT CATALOG CUTOUT_PATTERN WHAT START STEP"""
import sys,os; from tests5 import *; import tests5 as t5
rp=gf.rp; US=[1,2,3,4,5,7,8,9,10,11]; MED=np.array(json.load(open(os.path.dirname(os.path.abspath(__file__))+'/results_tests.json'))['xi1']['median'])
def both(B,PH,R,k,a,f):
    A=[P4(B[:,:200],PH),P4(B[:,200:],PH)]; R.setdefault(k+'_u',np.zeros((3,12,len(T))))[a]+=f*surv_u(*A); R.setdefault(k+'_p',np.zeros((3,12,len(T))))[a]+=f*.5*(surv(A[0])+surv(A[1])); return A
def norm(B): return np.sqrt(B[:,:200]**2+B[:,200:]**2)
def LB(B): b=norm(B); d=np.abs(np.gradient(b,2.,axis=1)); return b/np.maximum(d,1e-30)
def masked(B,rg,kind,thr):
    b=norm(B); m=np.zeros(b.shape,bool)
    if kind in ('spikes','bothm'): r=np.sqrt(np.array([(b[rg==k]**2).mean() for k in range(5)]))[rg]; m|=b>2*r[:,None]
    if kind in ('coherent','bothm'): m|=LB(B)>thr
    return np.where(np.concatenate([m,m],1),0,B).astype('f'),m.mean()
def segwin(B,A,rg,O,k,a,f):
    nr=np.bincount(rg)
    for c in (0,1):
        q=B[:,200*c:200*c+200]**2; s=q.reshape(len(q),4,50).mean(2); u=s/np.array([s[rg==r].mean(0) for r in range(5)])[rg]-1; O['seg_'+k][a]+=.5*f*(u.T@u)/len(u)
        cs=np.cumsum(np.concatenate([np.zeros((len(q),1)),q],1),1); w=(cs[:,20:]-cs[:,:-20]).max(1)/cs[:,-1]; I=np.abs(A[c])**2; I/=I.mean(0); h=I[:,US]>10; O['win_'+k][a]+=f*np.array([w.sum(),len(w),(w[:,None]*h).sum(),h.sum()])
def one(i):
    f=f'{OUT}/m7_{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); rg=layout(x,y)[1]; z=-199.+2*np.arange(200); R={}
    F,N=cube(tr,x,y,1.,z,B*S,ne); FO,_=cube(tr,x,y,1.,z,B,ne); del P,B,tr
    o=unpol(FO,N,x,y,i+1000); R.update({'origu_'+k:v for k,v in o.items()}); del FO
    sv0=t5.VR.copy(); t5.VR=MED.copy(); J=np.empty_like(F)
    for q in range(6): rng=np.random.default_rng([95,i,q]); p=params(F[q],rg,x,y,rng); J[q]=field(p,rg,x,y,rng,t5.strength(x,y,rng,1.))
    t5.VR=sv0; o=test(J,N,P4,x,y,(i,70),2,0); R.update({'injmed_'+k:o[k] for k in ('tng','gauss')})
    O={k+q:np.zeros((3,)+s) for k,s in (('seg_',(4,4)),('win_',(4,))) for q in ('tng','gauss')}; fr=np.zeros((3,3,2)); th=np.zeros(3)
    for a in range(3):
        rng=np.random.default_rng([96,i,a]); C=np.concatenate([F[2*a],F[2*a+1]],1); PH=phases(N[a],2.,True); p=params(C,rg,x,y,rng); G=[field(p,rg,x,y,rng) for _ in range(2)]; th[a]=np.quantile(LB(C),.75); segwin(C,both(C,PH,R,'raw',a,1.),rg,O,'tng',a,1.)
        for g in G: segwin(g,both(g,PH,R,'rawg',a,.5),rg,O,'gauss',a,.5)
        for m,k in enumerate(('spikes','coherent','bothm')):
            for n,(nm,X) in enumerate((('',C),('cal_',G[0]))):
                Y,fr[a,m,n]=masked(X,rg,k,th[a]); both(Y,PH,R,nm+k,a,1.); pp=params(Y,rg,x,y,rng)
                for _ in range(2): both(field(pp,rg,x,y,rng),PH,R,nm+k+'_g',a,.5)
    np.savez(f'{OUT}/t_m7_{i}.npz',fr=fr,th=th,**R,**O); os.rename(f'{OUT}/t_m7_{i}.npz',f); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])]: one(int(i))
