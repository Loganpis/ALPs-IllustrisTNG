"""Collect tests8.py. Output: results_tests8.json. Ratios of cluster means, cluster bootstrap; averages over 2-10 keV and both masses."""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; C=W+'/.cache/'; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; USE=[1,2,3,4,5,7,8,9,10,11]
ids=[i for i in range(100) if os.path.exists(C+f't8/ctl_{i}.npz')]; Z=[np.load(C+f't8/ctl_{i}.npz') for i in ids]; g=[np.load(C+f'gf/main_{i}.npz') for i in ids]; cm=[np.load(C+f'gc/c_main_{i}.npz') for i in ids]; cl=[np.load(C+f'gf/closure_{i}.npz') for i in ids]
B0=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float); BW=B0[:,ids]; L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)]; q=lambda b:np.nanquantile(b,[.025,.975],axis=0)
def S(G,k,j,p=None): return BW@np.array([(z[k] if p is None else z[k][p])[...,j].mean(0) for z in G])
def ci(b): m=b[:,USE].mean(1); return dict(X=L(b[0]),ci=[L(x) for x in q(b[1:])],mean=[float(m[0]),*q(m[1:]).tolist()])
out={'n':len(ids)}
for t in (3,5,10):
    j=T.index(t); o={}
    for n,pre,suf in (('unpolarized','',''),('unpolarized_fixed_total','','_tot'),('unpolarized_fixed_each','','_sep'),('one','p_',''),('one_fixed','p_','_fix')):
        s=lambda k:S(Z,pre+k+suf,j); G,K=s('gauss'),s('calg'); c=s('tng')/G/(s('cal')/K); cs=s('scr')/G/(s('cal_scr')/K); o[n]=dict(tng=ci(c),scrambled=ci(cs),gas_swap=ci(s('swap')/G/(s('cal')/K)),scrambled_over_tng=ci(cs/c),swap_over_tng=ci(s('swap')/s('tng')))
    R0=(2*S(cm,'tng',j,0)+S(cl,'tng',j,0))/(2*S(cm,'gauss',j,0)+S(cl,'gauss',j,0)); a=S(Z,'nn_tng',j,0)/S(Z,'nn_gauss',j,0)/R0; b=S(g,'tng',j,0)/S(g,'gauss',j,0)/R0; o['nearest_cell']=ci(a); o['nearest_over_main']=ci(a/b); out[str(t)]=o
out['above_twice_rms']=np.mean([z['fr'] for z in Z],(0,1)).tolist(); r=np.array([z['rho'].mean((0,2)) for z in Z]); m=np.array([z['mom'].mean((0,2)) for z in Z]); out['rho_median']=np.median(r,0).tolist(); out['skew_median']=np.median(m[...,0],0).tolist(); out['kurt_median']=np.median(m[...,1],0).tolist()
sp=[i for i in range(100) if os.path.exists(C+f't8/spk_{i}.npz') and os.path.exists(C+f't5/spec_{i}.npz')]; Q=np.array([np.load(C+f't8/spk_{i}.npz')['Q'] for i in sp]).astype(float); Q0=np.array([np.load(C+f't5/spec_{i}.npz')['Q'][2:5] for i in sp]).astype(float); w=B0[:,sp]; w=w/w.sum(1,keepdims=True)
crit=chi2.isf(.0027,88); lam=np.r_[0,np.logspace(-2,5,300)]; pd=np.r_[.0027,ncx2.sf(crit,88,lam[1:])]; G=np.array([7,10,14])*1e-13; gg=np.linspace(7e-13,14e-13,29); lQ,l0=np.log(np.maximum(Q,1e-30)),np.log(np.maximum(Q0,1e-30)); N=1e6; F=[]
for x in gg:
    k=0 if x<=G[1] else 1; f=np.log(x/G[k])/np.log(G[k+1]/G[k]); d=np.interp(N*np.exp(lQ[:,k]*(1-f)+lQ[:,k+1]*f),lam,pd); e=np.interp(N*np.exp(l0[:,k]*(1-f)+l0[:,k+1]*f),lam,pd); F.append([d[:,0:2].mean((1,2,3)),d[:,2:6].mean((1,2,3)),d[:,6:8].mean((1,2,3)),e[:,3].mean((1,2)),e[:,4].mean((1,2)),e[:,0].mean((1,2)),e[:,1:3].mean((1,2,3))])
F=np.array(F); A=[100*(w@F[:,k].T) for k in range(7)]; bias=A[3]-A[4]; tr=A[0]-A[2]; raw=A[0]-A[1]; rec=raw-bias; tn=A[5]-A[6]-bias; k=int(np.argmin(tr[0])); c=lambda a:[float(a[0]),*q(a[1:]).tolist()]
pk=lambda a:c(a[:,k]); av=lambda a:c(a.mean(1)); out['spectra_known_answer']=dict(n=len(sp),counts=N,g_at_peak=float(gg[k]),true=pk(tr),raw=pk(raw),bias=pk(bias),recovered=pk(rec),recovered_minus_true=pk(rec-tr),tng=pk(tn),mean_true=av(tr),mean_raw=av(raw),mean_bias=av(bias),mean_recovered=av(rec),mean_recovered_minus_true=av(rec-tr),mean_tng=av(tn))
json.dump(out,open(W+'/results_tests8.json','w'))
