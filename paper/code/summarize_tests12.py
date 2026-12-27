"""Collect tests12.py. Output: results_tests12.json. Ratios of cluster means, cluster bootstrap (clusters resampled together); averages over 2-10 keV and both masses.
o4: headline case (original field, 400 kpc path); o8, o16: paths of 800 and 1,600 kpc.   share: percent of sightlines above the threshold.
kol: coupling needed for half of the sightlines, Kolmogorov fields over TNG, with a power-law refit (refit), a free normalization only (norm) and a known source spectrum (known)."""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; D=W+'/.cache/p12/'; ids=[i for i in range(100) if os.path.exists(D+f'p_{i}.npz')]; Z=[np.load(D+f'p_{i}.npz') for i in ids]; n=len(ids); T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; USE=[1,2,3,4,5,7,8,9,10,11]
B=np.vstack([np.ones(n),np.random.default_rng(20261224).multinomial(n,np.full(n,1/n),size=4000)]).astype(float); B/=B.sum(1,keepdims=True); q=lambda b:np.nanquantile(b,[.025,.975],axis=0); L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)]
A={k:(B@np.array([z[k].mean(0) for z in Z]).reshape(n,-1)).reshape(-1,12,14) for k in Z[0].files if k[0]=='o'}
def ci(b): m=b[:,USE].mean(1); return dict(X=L(b[0]),ci=[L(x) for x in q(b[1:])],mean=[float(m[0]),*q(m[1:]).tolist()])
av=lambda b:[float(b[0]),*q(b[1:]).tolist()]
o={'n':n}
for g in ('o4','o8','o16'):
    for s,t in (('p',10),('p',5),('pf',5),('u',5),('ut',5),('u',3),('ut',3),('u',10)):
        j=T.index(t); S=lambda k:A[f'{g}_{k}_{s}'][:,:,j]; R0=S('cal')/S('calg'); e=dict(tng=ci(S('tng')/S('gauss')/R0),R0=ci(R0),raw=ci(S('tng')/S('gauss')),share={k:av(100*S(k)[:,USE].mean(1)) for k in ('tng','gauss','cal','calg')}); e['excess_share']=av(100*(S('tng')-S('gauss')*R0)[:,USE].mean(1))
        if g=='o4':
            e['swap']=ci(S('swap')/S('gauss')/R0); e['scr']=ci(S('scr')/S('gauss')/(S('cal_scr')/S('calg'))); e['pat']=ci(S('pat')/S('patg')/R0); e['pat_over_tng']=ci(S('pat')/S('patg')/(S('tng')/S('gauss'))); e['share'].update({k:av(100*S(k)[:,USE].mean(1)) for k in ('pat','patg')})
        o[f'{g}_{s}{t}']=e
    j=T.index(5); a=np.array([z[f'{g}_tng_u'].mean(0)[USE,j].mean() for z in Z]); b=np.array([z[f'{g}_gauss_u'].mean(0)[USE,j].mean() for z in Z]); o[g+'_clusters_above']=int((a>b).sum())
o['T']=T; o['surv']={k:[L(A[f'o4_{k}_u'][0,s]) for s in range(12)] for k in ('tng','gauss')}; o['surv_ci']=[[L(x) for x in v] for v in q(A['o4_tng_u'][1:])]
GK=Z[0]['GK']; o['kol']={}; gg=np.logspace(np.log10(3e-13),np.log10(2e-12),60)
def curve(Q,N,nu):                                       # Q: cluster, coupling, cone, sightline
    crit=chi2.isf(.0027,nu); lam=np.r_[0,np.logspace(-3,5,400)]; p=np.r_[.0027,ncx2.sf(crit,nu,lam[1:])]; l=np.log(np.maximum(Q,1e-30)); f=[]
    for x in gg:
        if x<GK[0]: u=l[:,0]+4*np.log(x/GK[0])
        else: j=min(np.searchsorted(GK,x*(1+1e-9),side='right')-1,2); w=np.log(x/GK[j])/np.log(GK[j+1]/GK[j]); u=l[:,j]*(1-w)+l[:,j+1]*w
        f.append(np.interp(N*np.exp(u),lam,p).mean((1,2)))
    return B@np.array(f).T
half=lambda F:np.array([np.interp(.5,v,np.log10(gg)) if v[0]<.5<v[-1] else np.nan for v in F])
for b,band in enumerate(('1-10','2-10')):
    for nm,key,k0 in (('refit','Q',2),('norm','Q1',1),('known','Q0',0)):
        Q=np.array([z[key][b] for z in Z]).astype(float); nu=(90,80)[b]-k0; e={}
        for N in ((1e6,) if nm=='refit' else (1e4,1e5)):
            F=[curve(Q[:,:,k],N,nu) for k in range(4)]; r=[half(f) for f in F]; e['%g'%N]={'g50':[float(10**x[0]) for x in r],**{m:av(10**(r[k]-r[0])) for k,m in ((1,'kol'),(2,'kol_density'),(3,'kol_large'))}}
            if nm=='refit' and b==0: o['curves']=dict(g=gg.tolist(),**{m:(100*F[k][0]).tolist() for k,m in enumerate(('tng','kol','kol_density','kol_large'))},**{m+'_ci':(100*q(F[k][1:])).tolist() for k,m in ((0,'tng'),(1,'kol'),(3,'kol_large'))})
        md=np.median(Q[:,0].reshape(n,4,-1),2); e['median_chi2_ratio']={m:float(np.exp(np.median(np.log(md[:,k]/md[:,0])))) for k,m in ((1,'kol'),(3,'kol_large'))}; o['kol'][f'{band}_{nm}']=e
    P=np.array([z['PB'][b,0] for z in Z]).astype(float).reshape(n,4,-1); lr=np.log(P.mean(2)/P.mean(2)[:,:1]); lm=np.log(np.median(P,2)/np.median(P,2)[:,:1]); o['kol'][f'{band}_P']={m:dict(mean=av(np.exp(B@lr[:,k])),median=av(np.exp(B@lm[:,k]))) for k,m in ((1,'kol'),(3,'kol_large'))}
PE=np.array([z['PE'].mean(2) for z in Z]).astype(float); o['PE_ratio']={m:[np.exp(np.log(PE[:,s,k]/PE[:,s,0]).mean(0)).round(4).tolist()[::5] for s in (0,1)] for k,m in ((1,'kol'),(3,'kol_large'))}
json.dump(o,open(W+'/results_tests12.json','w'))
