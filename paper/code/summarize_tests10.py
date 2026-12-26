"""Summary of tests10.py: Kolmogorov fields and the pooled covariance, original field and unpolarized light. Output: results_tests10.json"""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
W=os.environ['CS_WORKDIR']; ids=[i for i in range(100) if os.path.exists(f'{W}/.cache/k10/k_{i}.npz')]; Z=[np.load(f'{W}/.cache/k10/k_{i}.npz') for i in ids]; S5=[np.load(f'{W}/.cache/t5/spec_{i}.npz') for i in ids]; n=len(ids)
BW=np.vstack([np.ones(n),np.random.default_rng(20261224).multinomial(n,np.full(n,1/n),size=4000)]).astype(float); BW/=BW.sum(1,keepdims=True); USE=[1,2,3,4,5,7,8,9,10,11]; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20]; ci=lambda v:[float(v[0]),*map(float,np.quantile(v[1:],[.025,.975]))]
A={k:BW@np.array([z[k].mean(0) for z in Z]).reshape(n,-1) for k in Z[0].files if k[:2] in('p_','u_')}; A={k:v.reshape(-1,12,14) for k,v in A.items()}; o={'n':n}
def rat(a,b,t,c=None):
    j=T.index(t); r=A[a][:,USE,j]/A[b][:,USE,j]
    if c: r=r/(A[c[0]][:,USE,j]/A[c[1]][:,USE,j])
    return ci(r.mean(1)),r[0].round(3).tolist()
for q in 'pu':
    for t in (5,10):
        try:
            for m in (0,1): o[f'tng_over_kol{m}_{q}{t}']=rat(f'{q}_torig',f'{q}_kol{m}',t)
            o[f'pooled_R_{q}{t}']=rat(f'{q}_tng',f'{q}_gauss',t); o[f'pooled_R0_{q}{t}']=rat(f'{q}_cal',f'{q}_calg',t); o[f'pooled_C_{q}{t}']=rat(f'{q}_tng',f'{q}_gauss',t,(f'{q}_cal',f'{q}_calg'))
        except ZeroDivisionError: pass
        o[f'fraction_torig_{q}{t}']=A[f'{q}_torig'][0,USE,T.index(t)].tolist(); o[f'fraction_kol_{q}{t}']=A[f'{q}_kol0'][0,USE,T.index(t)].tolist()
L=np.log(np.array([(z['kol_mean']/z['tng_mean'][None]).mean(1) for z in Z]))          # cluster, scaling, setting: ratio of the mean conversion probabilities
o['mean_ratio_median']=np.exp(np.median(L,0)).tolist(); o['mean_ratio_16_84']=np.exp(np.quantile(L,[.16,.84],0)).tolist(); o['mean_ratio_all']={str(m):ci(np.exp((BW@L[:,m][:,USE]).mean(1))) for m in (0,1)}
GI=[2,3,4,5]; G=S5[0]['G'][GI]; QT=np.array([s['Q'][GI] for s in S5]).astype(float); QK=np.array([z['Q'] for z in Z]).astype(float); K={'tng':QT[:,:,:1],'gauss':QT[:,:,1:3],'calin':QT[:,:,3:4],'calg':QT[:,:,4:5],'kol0':QK[:,:,:1],'kol1':QK[:,:,1:2],'pgauss':QK[:,:,2:4],'pcal':QK[:,:,4:5],'pcalg':QK[:,:,5:6]}
gg=np.logspace(np.log10(7e-13),np.log10(2e-12),43); o['G']=G.tolist(); o['g']=gg.tolist()
for nu in (88,1):                                        # 88: goodness of fit; 1: ideal template with free amplitude
    crit=chi2.isf(.0027,nu); lam=np.r_[0,np.logspace(-3,5,400)]; pdl=np.r_[.0027,ncx2.sf(crit,nu,lam[1:])]
    for N in ((1e6,) if nu==88 else (1e5,)):
        F={}
        for k,q in K.items():
            l=np.log(np.maximum(q,1e-30)); f=[]
            for g in gg: j=min(np.searchsorted(G,g*(1+1e-9),side='right')-1,2); w=np.log(g/G[j])/np.log(G[j+1]/G[j]); f.append(np.interp(N*np.exp(l[:,j]*(1-w)+l[:,j+1]*w),lam,pdl).mean((1,2,3)))
            F[k]=BW@np.array(f).T
        e={'%s_curve'%k:(100*F[k][0]).tolist() for k in F}; d=lambda a,b:100*(F[a]-F[b])
        for k,v in {'tng-kol0':d('tng','kol0'),'tng-kol1':d('tng','kol1'),'main_raw':d('tng','gauss'),'main_bias':d('calin','calg'),'main':d('tng','gauss')-d('calin','calg'),'pooled_raw':d('tng','pgauss'),'pooled_bias':d('pcal','pcalg'),'pooled':d('tng','pgauss')-d('pcal','pcalg')}.items(): j=int(np.abs(v[0]).argmax()); e[k]=dict(at=float(gg[j]),max=ci(v[:,j]))
        r=lambda k:np.array([np.interp(.5,a,np.log10(gg),left=np.nan,right=np.nan) for a in F[k]]); e['reach']={k:ci(10**(r(a)-r(b))) for k,a,b in (('kol0/tng','kol0','tng'),('kol1/tng','kol1','tng'),('tng/gauss','tng','gauss'),('tng/pgauss','tng','pgauss'),('pcal/pcalg','pcal','pcalg'))}; e['reach']['pooled']=ci(10**(r('tng')-r('pgauss')-r('pcal')+r('pcalg'))); e['g50']={k:float(10**r(k)[0]) for k in F}
        # cluster by cluster: coupling for half of the sightlines, Kolmogorov against TNG
        o[f'nu{nu}_{N:g}']=e
# origin tests against the pooled covariance (tests10c.py) and the exactly normalized spectra (tests10d.py)
ZC=[np.load(f'{W}/.cache/k10/kc_{i}.npz') for i in ids if os.path.exists(f'{W}/.cache/k10/kc_{i}.npz')]
if len(ZC)==n:
    AC={k:(BW@np.array([z[k].mean(0) for z in ZC]).reshape(n,-1)).reshape(-1,12,14) for k in ZC[0].files}; o['origin']={}
    for q,t,s in (('p',10,''),('p',5,''),('p',5,'_fix'),('u',5,''),('u',5,'_tot')):
        j=T.index(t); f=lambda a,b:(AC[f'{q}_{a}{s}'][:,USE,j]/AC[f'{q}_{b}{s}'][:,USE,j]).mean(1); o['origin'][f'{q}{t}{s}']=dict(tng=ci(f('tng','gauss')),R0=ci(f('cal','calg')),patchy=ci(f('pat','gauss')),tng_over_patchy=ci(f('tng','pat')))
ZB=[(np.load(f'{W}/.cache/k10/kb_{i}.npz')) for i in ids if os.path.exists(f'{W}/.cache/k10/kb_{i}.npz')]; o['partial']={'n':len(ZB)}
for q,t in (('p',10),('p',5),('u',5)): j=T.index(t); S={k:np.array([z[f'{q}_{k}'].mean(0) for z in ZB]).mean(0)[USE,j] for k in ('tng','a','b','c')}; o['partial'][f'{q}{t}']={k:float((S['tng']/S[k]).mean()) for k in 'abc'}
ZD=[np.load(f'{W}/.cache/k10/kd_{i}.npz') for i in ids if os.path.exists(f'{W}/.cache/k10/kd_{i}.npz')]
if len(ZD)==n:
    QD=np.array([z['Q'] for z in ZD]).astype(float); K={'tng':QT[:,:3,:1],'gauss':QT[:,:3,1:3],**{k:QD[:,:,j:j+1] for j,k in enumerate(('p','pc','in','q','qc'))}}; g3=np.logspace(np.log10(7e-13),np.log10(1.4e-12),30); crit=chi2.isf(.0027,88); lam=np.r_[0,np.logspace(-3,5,400)]; pdl=np.r_[.0027,ncx2.sf(crit,88,lam[1:])]; F={}
    for k,q in K.items():
        l=np.log(np.maximum(q,1e-30)); f=[]
        for g in g3: j=min(np.searchsorted(G[:3],g*(1+1e-9),side='right')-1,1); w=np.log(g/G[j])/np.log(G[j+1]/G[j]); f.append(np.interp(1e6*np.exp(l[:,j]*(1-w)+l[:,j+1]*w),lam,pdl).mean((1,2,3)))
        F[k]=BW@np.array(f).T
    r={k:np.array([np.interp(.5,a,np.log10(g3)) for a in F[k]]) for k in F}; d=lambda a,b:100*(F[a]-F[b]); mx=lambda v:(lambda j:[float(g3[j]),*ci(v[:,j])])(int(np.abs(v[0]).argmax()))
    o['spectra_pooled']={'reach_cluster_power':ci(10**(r['tng']-r['p'])),'reach_cone_power':ci(10**(r['tng']-r['pc'])),'bias_cluster_power':ci(10**(r['in']-r['q'])),'bias_cone_power':ci(10**(r['in']-r['qc'])),'cal_cluster':ci(10**(r['tng']-r['p']-r['in']+r['q'])),'cal_cone':ci(10**(r['tng']-r['pc']-r['in']+r['qc'])),'diff_cluster':mx(d('tng','p')),'diff_cone':mx(d('tng','pc')),'bias_diff_cluster':mx(d('in','q')),'bias_diff_cone':mx(d('in','qc')),'cone_power_scatter':float(np.mean([np.std(z['pow'][0]/z['pow'][0].mean()) for z in ZD])),'cone_power_scatter_input':float(np.mean([np.std(z['pow'][2]/z['pow'][2].mean()) for z in ZD]))}
json.dump(o,open(W+'/results_tests10.json','w'))
