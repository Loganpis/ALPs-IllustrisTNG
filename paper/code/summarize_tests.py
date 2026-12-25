"""Collect tests5.py, spectra3.py and strong.py. Output: results_tests.json. All ratios are ratios of cluster means; intervals: cluster bootstrap (numerators, denominators and calibration resampled together)."""
import os, json, numpy as np
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; C=W+'/.cache'; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; IT={'3':T.index(3),'5':T.index(5),'6':T.index(6),'8':T.index(8),'10':T.index(10)}; USE=[1,2,3,4,5,7,8,9,10,11]
BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float); L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)] if np.ndim(v)<2 else [L(x) for x in v]
def load(d,c): ids=[i for i in range(100) if os.path.exists(f'{C}/{d}/{c}_{i}.npz')]; return ids,[np.load(f'{C}/{d}/{c}_{i}.npz') for i in ids]
def S(q,k,j,p=None):                                     # bootstrap sum over clusters of one survival array (projection axis averaged)
    ids,g=q; a=np.array([(x[k] if p is None else x[k][p])[...,j] for x in g]); a=a.mean(1); return BW[:,ids]@a/BW[:,ids].sum(1,keepdims=True)
def ci(b): m=b[:,USE].mean(1); return dict(X=L(b[0]),ci=L(np.nanquantile(b[1:],[.025,.975],axis=0)),mean=[float(m[0]),*np.nanquantile(m[1:],[.025,.975]).tolist()])
g1,g2,cm,cl=load('gf','main'),load('gf2','main'),load('gc','c_main'),load('gf','closure'); c2=load('t5','cal2'); out={'T':T,'n_cal2':len(c2[0])}
for p,pn in enumerate(('plasma','constant')):
    for t in ('5','10'):
        j=IT[t]; A={k:S(g1,k,j,p) for k in ('tng','gauss','gauss_rms','scrambled')}; K={k:(2*S(cm,k,j,p)+S(cl,k,j,p))/3 for k in A}; A2={k:S(g2,k,j,p) for k in A}; K2={k:S(c2,k,j,p) for k in A}
        q=lambda Z,Q,a,b:(Z[a]/Z[b])/(Q[a]/Q[b]); o={}
        for n,Z,Q in (('1',A,K),('2',A2,K2)):
            o['C'+n]=ci(q(Z,Q,'tng','gauss')); o['strength'+n]=ci(q(Z,Q,'gauss_rms','gauss')); o['shape'+n]=ci(q(Z,Q,'tng','gauss_rms')); o['scr'+n]=ci(q(Z,Q,'scrambled','gauss')); o['scr_shape'+n]=ci(q(Z,Q,'scrambled','gauss_rms')); o['scr_tng'+n]=ci(q(Z,Q,'scrambled','tng')); o['R0'+n]=ci(Q['tng']/Q['gauss'])
        for k,a,b in (('C','tng','gauss'),('strength','gauss_rms','gauss'),('shape','tng','gauss_rms')): o[k+'_2over1']=ci(q(A2,K2,a,b)/q(A,K,a,b))
        out[f'{pn}_{t}']=o
sw=load('t5','swap'); out['swap']={'n':len(sw[0]),**{t:ci(S(sw,'swap',IT[t])/S(sw,'tng',IT[t])) for t in ('5','10')}}
ij=load('t5','inj'); out['inj']={'n':len(ij[0])}
for f in ('1','2'):
    for t in ('5','10'):
        j=IT[t]; tr=S(ij,'true_p_'+f,j)/S(ij,'true_g_'+f,j); raw=S(ij,'tng_'+f,j,0)/S(ij,'gauss_'+f,j,0); r0=(2*S(cm,'tng',j,0)+S(cl,'tng',j,0))/(2*S(cm,'gauss',j,0)+S(cl,'gauss',j,0)); fx=S(ij,'tng_fix_'+f,j,0)/S(ij,'gauss_fix_'+f,j,0)/((2*S(cm,'tng_fix',j,0)+S(cl,'tng_fix',j,0))/(2*S(cm,'gauss_fix',j,0)+S(cl,'gauss_fix',j,0)))
        kg=lambda k:(2*S(cm,k,j,0)+S(cl,k,j,0))/3; q3=lambda a,b:ci(S(ij,a+'_'+f,j,0)/S(ij,b+'_'+f,j,0)/(kg(a)/kg(b)))
        out['inj'][f+'_'+t]=dict(shape=q3('tng','gauss_rms'),strength=q3('gauss_rms','gauss'),scr_shape=q3('scrambled','gauss_rms'),scr_tng=q3('scrambled','tng'),true=ci(tr),raw=ci(raw),recovered=ci(raw/r0),ratio=ci(raw/r0/tr),fixed=ci(fx))
un=load('t5','unpol'); o={'n':len(un[0])}
for t in ('3','5','6','8','10'):
    j=IT[t]; o[t]=dict(P=ci(100*S(un,'tng',j)),Pg=ci(100*S(un,'gauss',j)),C=ci(S(un,'tng',j)/S(un,'gauss',j)/(S(un,'cal',j)/S(un,'calg',j))),R0=ci(S(un,'cal',j)/S(un,'calg',j)),fix=ci(S(un,'tng_fix',j)/S(un,'gauss_fix',j)/(S(un,'cal_fix',j)/S(un,'calg_fix',j))))
out['unpol']=o
VE=np.r_[np.arange(0,60,10.),np.arange(60,301,20.)]; out['r']=L(.5*(VE[1:]+VE[:-1])); rg=np.random.default_rng(1)
for n,q in (('1',g1),('2',g2)):
    kb=cm if n=='1' else c2; V=np.array([x['V'] for x in q[1]]).mean(1); d=V[:,0]-V[:,1]; b=np.array([x['V'] for x in kb[1]]).mean(1); d=d-(b[:,0]-b[:,1]).mean(0); bs=np.array([np.median(d[rg.integers(0,len(d),len(d))],0) for _ in range(4000)]); out['xi'+n]=dict(median=L(np.median(d,0)),ci=L(np.quantile(bs,[.025,.975],axis=0)),mean=L(d.mean(0)),max=float(d[:,0].max()))
    h=[np.interp(-x[0]/2,-x[:11],np.array(out['r'])[:11]) for x in np.vstack([np.median(d,0),bs])]; out['xi'+n]['half']=[float(h[0]),*np.quantile(h[1:],[.025,.975]).tolist()]
st=load('t5','strong')
if st[0]:
    o={'n':len(st[0])}
    for k in ('c1','c1g','c2','c2g'):
        u=np.array([x[k+'_u'] for x in st[1]]).mean(1); r=np.array([x[k+'_r'] for x in st[1]]).mean(3); w=BW[:,st[0]]; w=w/w.sum(1,keepdims=True); z=w@u; o[k+'_u']=dict(X=L(100*z[0]),ci=L(100*np.quantile(z[1:],[.025,.975],axis=0))); o[k+'_r']=[[ci(w@r[:,p,m]) for m in (0,1)] for p in (0,1)]
    zz={k:BW[:,st[0]]@np.array([x[k+'_u'] for x in st[1]]).mean(1) for k in ('c1','c1g','c2','c2g')}; o['u3ratio']={n:[float((zz[n]/zz[n+'g'])[0,3]),*np.quantile((zz[n]/zz[n+'g'])[1:,3],[.025,.975]).tolist()] for n in ('c1','c2')}
    out['strong']=o
json.dump(out,open(W+'/results_tests.json','w'))
