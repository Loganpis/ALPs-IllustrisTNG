"""Collect tests7.py and the per-cluster survival arrays of the main analysis. Output: results_tests7.json. Ratios of cluster means, cluster bootstrap; averages over 2-10 keV and both masses."""
import os, json, numpy as np
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; C=W+'/.cache/'; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; USE=[1,2,3,4,5,7,8,9,10,11]
ids=[i for i in range(100) if os.path.exists(C+f't7/m7_{i}.npz')]; Z=[np.load(C+f't7/m7_{i}.npz') for i in ids]; g=[np.load(C+f'gf/main_{i}.npz') for i in ids]; un=[np.load(C+f't5/unpol_{i}.npz') for i in ids]; cm=[np.load(C+f'gc/c_main_{i}.npz') for i in ids]; cl=[np.load(C+f'gf/closure_{i}.npz') for i in ids]
BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float)[:,ids]; L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)] if np.ndim(v)<2 else [L(x) for x in v]; q=lambda b:np.nanquantile(b,[.025,.975],axis=0)
def S(G,k,j,p=None): return BW@np.array([(z[k] if p is None else z[k][p])[...,j].mean(0) for z in G])
def ci(b): m=b[:,USE].mean(1); return dict(X=L(b[0]),ci=L(q(b[1:])),mean=[float(m[0]),*q(m[1:]).tolist()])
out={'n':len(ids)}
for t in (5,10):
    j=T.index(t); o={}
    for s in 'pu':
        R0=S(un,'cal',j)/S(un,'calg',j) if s=='u' else (2*S(cm,'tng',j,0)+S(cl,'tng',j,0))/(2*S(cm,'gauss',j,0)+S(cl,'gauss',j,0)); base=(S(un,'tng',j)/S(un,'gauss',j) if s=='u' else S(g,'tng',j,0)/S(g,'gauss',j,0))/R0; o[s+'_none']=ci(base)
        for k in ('spikes','coherent','bothm'):
            a=S(Z,f'{k}_{s}',j)/S(Z,f'{k}_g_{s}',j); b=S(Z,f'cal_{k}_{s}',j)/S(Z,f'cal_{k}_g_{s}',j); o[f'{s}_{k}']=dict(raw=ci(a),gauss_input=ci(b),excess=ci(a/R0),relative_to_masked_gauss=ci(a/b),tail_over_masked_gauss=ci(S(Z,f'{k}_{s}',j)/S(Z,f'cal_{k}_{s}',j)),change=ci(a/R0/base))
    o['origu']=ci(S(Z,'origu_tng',j)/S(Z,'origu_gauss',j)/(S(Z,'origu_cal',j)/S(Z,'origu_calg',j))); o['origu_P']=ci(100*S(Z,'origu_tng',j)); R0=(2*S(cm,'tng',j,0)+S(cl,'tng',j,0))/(2*S(cm,'gauss',j,0)+S(cl,'gauss',j,0)); o['patchy_median']=ci(S(Z,'injmed_tng',j,0)/S(Z,'injmed_gauss',j,0)/R0); out[str(t)]=o
out['masked_fraction']=np.mean([z['fr'] for z in Z],(0,1)).tolist(); out['LB_threshold_kpc']=np.quantile([z['th'] for z in Z],[0,.5,1]).tolist()
sg=np.array([(z['seg_tng']-z['seg_gauss']).mean(0) for z in Z]); st=np.array([z['seg_tng'].mean(0) for z in Z]); gs=np.array([z['seg_gauss'].mean(0) for z in Z]); dg=lambda a,k:np.array([np.diagonal(x,k).mean() for x in a]); B=BW/BW.sum(1,keepdims=True)
for n,a in (('tng',st),('gauss',gs),('excess',sg)): out['segments_'+n]=[[float((B@dg(a,k))[0]),*q((B@dg(a,k))[1:]).tolist()] for k in range(4)]
for n in ('tng','gauss'): w=np.array([z['win_'+n].sum(0) for z in Z]); v=BW@w; out['window_'+n]={'all':[float((v[:,0]/v[:,1])[0]),*q((v[:,0]/v[:,1])[1:]).tolist()],'x>10':[float((v[:,2]/v[:,3])[0]),*q((v[:,2]/v[:,3])[1:]).tolist()]}
c={}
for nm,G in (('one_polarization',g),('unpolarized',un)):
    for t in (5,10):
        j=T.index(t); A,Gs=(np.array([(z[k][0] if z[k].ndim==4 else z[k])[...,j].mean(0) for z in G]) for k in ('tng','gauss')); a,b=A[:,USE].mean(1),Gs[:,USE].mean(1); o=np.argsort(a)[::-1]; c[f'{nm}_{t}']=dict(clusters_contributing=(A>0).sum(0).tolist(),top_ten_share_percent=[float(100*np.sort(A[:,s])[-10:].sum()/A[:,s].sum()) for s in range(12)],clusters_above_their_gaussian=int((a>b).sum()),uncalibrated_ratio=float(a.mean()/b.mean()),without_top_ten=float(a[o[10:]].mean()/b[o[10:]].mean()))
sw=[np.load(C+f't5/swap_{i}.npz') for i in ids]; tb={}
for t in (5,10):
    j=T.index(t); R0=lambda k,m:(2*S(cm,k,j,0)+S(cl,k,j,0))/(2*S(cm,m,j,0)+S(cl,m,j,0)); tb[str(t)]=dict(swap=ci(S(sw,'swap',j)/S(g,'gauss',j,0)/R0('tng','gauss')),scrambled=ci(S(g,'scrambled',j,0)/S(g,'gauss',j,0)/R0('tng','gauss')),fixed=ci(S(g,'tng_fix',j,0)/S(g,'gauss_fix',j,0)/R0('tng_fix','gauss_fix')))
out['origin_table']=tb; out['clusters']=c; json.dump(out,open(W+'/results_tests7.json','w'))
