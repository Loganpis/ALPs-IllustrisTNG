"""Calibrated excess of TNG over Gaussian fields. R = survival(TNG)/survival(Gaussian fields); R0 = the same ratio with a Gaussian field in place of TNG; C = R/R0.
Inputs: .cache/gf (gaussian_fields.py, closure_fields.py), .cache/gf2 (TNG300-2), .cache/gc (closure_cases.py). Intervals: cluster bootstrap. Output: results_fields.json"""
import os, json, numpy as np
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; C=f'{W}/.cache'; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; IT={'3':T.index(3),'5':T.index(5),'8':T.index(8),'10':T.index(10)}; KB=4000
L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)] if np.ndim(v)<2 else [L(x) for x in v]; q=lambda b:L(np.nanquantile(b,[.025,.975],axis=0)); K6=('tng','gauss','gauss_rms','scrambled','tng_fix','gauss_fix')
BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=KB)]).astype(float)   # first row: the sample itself
def load(d,c):
    ids=[i for i in range(100) if os.path.exists(f'{C}/{d}/{c}_{i}.npz')]; return ids,[np.load(f'{C}/{d}/{c}_{i}.npz') for i in ids]
def arr(ids,g,k,p,j): return np.array([x[k][p][:,:,j] for x in g]).mean(1)                                               # cluster, setting
def rat(ids,a,b): w=BW[:,ids]; return (w@a)/(w@b)                                                                     # bootstrap, setting
def ci(b): return dict(X=L(b[0]),ci=q(b[1:]))
CAL={}
def cal(c):
    if c in CAL: return CAL[c]
    ids,g=load('gc','c_'+c); o={'n':len(ids)}; use=[(ids,g,2.)]
    if c=='main': use.append((*load('gf','closure'),1.))
    for p in range(g[0]['tng'].shape[0]):
        for t,j in IT.items():
            S={k:sum(f*(BW[:,i]@arr(i,z,k,p,j)) for i,z,f in use) for k in K6}; o[p,t]=dict(R0=S['tng']/S['gauss'],rms=S['tng']/S['gauss_rms'],scr=S['scrambled']/S['gauss'],fix=S['tng_fix']/S['gauss_fix'])
        o['surv',p]=[sum(f*np.array([x[k][p] for x in z]).mean((0,1))*len(i) for i,z,f in use) for k in ('tng','gauss')]
    v=np.array([x['V'] for x in g]).mean(1); o['V']=(v[:,0]-v[:,1]).mean(0); CAL[c]=o; return o
out={'T':T}; USE=[1,2,3,4,5,7,8,9,10,11]
for c,cc in (('main','main'),('L200','L200'),('L800','L800'),('orig','orig'),('nodense','main'),('center','center'),('scaled','scaled')):
    ids,g=load('gf',c); k0=cal(cc); o={'n':len(ids),'n_cal':k0['n']}
    for p,pn in enumerate(('plasma','constant')[:g[0]['tng'].shape[0]]):
        e={}
        for t,j in IT.items():
            A={k:arr(ids,g,k,p,j) for k in K6}; z=k0[p,t]; R=rat(ids,A['tng'],A['gauss']); e['P'+t]=L(100*A['tng'].mean(0)); e['Pg'+t]=L(100*A['gauss'].mean(0)); e['R'+t]=ci(R); e['R0'+t]=ci(z['R0']); e['C'+t]=ci(R/z['R0'])
            e['rms'+t]=ci(rat(ids,A['tng'],A['gauss_rms'])/z['rms']); e['rawrms'+t]=ci(rat(ids,A['tng'],A['gauss_rms'])); e['scr'+t]=ci(rat(ids,A['scrambled'],A['gauss'])/z['scr']); e['fix'+t]=ci(rat(ids,A['tng_fix'],A['gauss_fix'])/z['fix']); m=(R/z['R0'])[:,USE].mean(1); e['mean'+t]=[float(m[0]),*q(m[1:])]
        if c=='main':
            S=np.array([x['tng'][p] for x in g]).mean(1); Z=np.array([x['gauss'][p] for x in g]).mean(1).mean(0); w=BW[1:,ids]; w=w/w.sum(1,keepdims=True); sc=k0['surv',p]; e['surv']=L(S.mean(0)); e['surv_gauss']=L(Z); e['surv_gauss_cal']=L(Z*np.where(sc[1]>0,sc[0]/sc[1],1)); e['surv_ci']=[L(x) for x in np.quantile(np.einsum('kh,hsl->ksl',w,S),[.025,.975],axis=0)]
            o['clusters_with_tail_'+pn]=[int((arr(ids,g,'tng',p,IT['10'])[:,s]>0).sum()) for s in range(12)]
        o[pn]=e
    V=np.array([x['V'] for x in g]).mean(1); d=V[:,0]-V[:,1]-k0['V']; w=BW[:,ids]; b=(w@d)/w.sum(1,keepdims=True); o['V']={'diff':L(b[0]),'ci':q(b[1:]),'bias':L(k0['V'])}; o['rel_std']=L(np.array([x['st'] for x in g]).mean((0,1))[:,0]); out[c]=o
i2,g2=load('gf2','main'); i1,g1=load('gf','main'); ids=[i for i in i1 if i in i2]; a1=[g1[i1.index(i)] for i in ids]; a2=[g2[i2.index(i)] for i in ids]; o={'n':len(ids)}; k0=cal('main')
for p,pn in enumerate(('plasma','constant')):
    for t in ('5','10'):
        j=IT[t]; r1=rat(ids,arr(ids,a1,'tng',p,j),arr(ids,a1,'gauss',p,j)); r2=rat(ids,arr(ids,a2,'tng',p,j),arr(ids,a2,'gauss',p,j)); o[f'{pn}_1_{t}']=ci(r1/k0[p,t]['R0']); o[f'{pn}_2_{t}']=ci(r2/k0[p,t]['R0']); o[f'{pn}_2over1_{t}']=ci(r2/r1); m=(r2/r1)[:,USE].mean(1); o[f'{pn}_mean_{t}']=[float(m[0]),*q(m[1:])]
w=BW[:,ids]
for n,a in (('1',a1),('2',a2)): V=np.array([x['V'] for x in a]).mean(1); d=V[:,0]-V[:,1]-k0['V']; b=(w@d)/w.sum(1,keepdims=True); o['V'+n]=L(b[0]); o[f'V{n}ci']=q(b[1:])
out['tng2']=o; VE=np.r_[np.arange(0,60,10.),np.arange(60,301,20.)]; out['r']=L(.5*(VE[1:]+VE[:-1]))
D=json.load(open(f'{W}/halo_diagnostics.json')); g_=lambda k:np.array([x[k] for x in D],float); R2=g_('r200'); M=np.log10(100*(67.74e-3)**2/4.30091e-6*R2**3); PR={'mass':M,'offset':g_('com')/R2,'core':g_('ne_core')}; out['trend']={}; use=[1,2,3,4,5,7,8,9,10,11]
for c in ('main','scaled'):
    ids,g=load('gf',c); ids=np.array(ids); k0=cal(c)
    for nm,v in PR.items():
        w=v[ids]; Tt=np.digitize(w,np.quantile(w,[1/3,2/3])); e={'med':L([np.median(w[Tt==k]) for k in range(3)])}
        for t in ('5','10'):
            j=IT[t]; A=arr(ids,g,'tng',0,j)[:,use].mean(1); G=arr(ids,g,'gauss',0,j)[:,use].mean(1); r0=float(k0[0,t]['R0'][0,use].mean()); rg=np.random.default_rng(5); bs=[];r=[]
            for k in range(3): i=np.flatnonzero(Tt==k); b=np.array([A[z].mean()/G[z].mean() for z in (rg.choice(i,len(i)) for _ in range(KB))])/r0; bs.append(b); r.append([A[i].mean()/G[i].mean()/r0,*np.quantile(b,[.025,.975])])
            e[t]=L(r); e[t+'_hi_lo']=L([r[2][0]/r[0][0],*np.quantile(bs[2]/bs[0],[.025,.975])])
        out['trend'][c+'_'+nm]=e
json.dump(out,open(f'{W}/results_fields.json','w'))
