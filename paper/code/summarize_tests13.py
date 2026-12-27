"""Collect tests13.py, tests13b.py and, for the main case, tests12.py. Output: results_tests13.json. Ratios of cluster means, cluster bootstrap (clusters resampled together), averages over 2-10 keV and both masses.
cases: excess of unpolarized light in the original field for the changed setups;  origin: scrambled phases and fixed converting power;  smooth: smooth reference;  known: recovery of a known excess;  trend: thirds of the sample;
pooled_spectra: coupling shift with the pooled covariance;  curves: detected fraction in 2-10 keV."""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; C=W+'/.cache/'; ids=[i for i in range(100) if os.path.exists(C+f'r13/r_{i}.npz')]; Z=[np.load(C+f'r13/r_{i}.npz') for i in ids]; Y=[np.load(C+f'p12/p_{i}.npz') for i in ids]; n=len(ids); T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; USE=[1,2,3,4,5,7,8,9,10,11]
def boot(n): b=np.vstack([np.ones(n),np.random.default_rng(20261224).multinomial(n,np.full(n,1/n),size=4000)]).astype(float); return b/b.sum(1,keepdims=True)
B=boot(n); av=lambda b:[float(b[0]),*np.nanquantile(b[1:],[.025,.975]).tolist()]; m=lambda b:b[:,USE].mean(1)
X_={k:np.array([z[k].mean(0) for z in Z]) for k in Z[0].files if k[:3]!='co_'}; X_.update({k:np.array([z[k].mean(0) for z in Y]) for k in Y[0].files if k[:3]=='o4_'})
G=lambda k,t:B@X_[k][:,:,T.index(t)]                      # bootstrap sample, setting
def ex(tag,s,t):
    S=lambda k:G(f'{tag}{k}_{s}',t); r=S('tng')/S('gauss'); r0=S('cal')/S('calg'); c=r/r0; return dict(tng=av(m(c)),raw=av(m(r)),R0=av(m(r0)),range=[float(c[0,USE].min()),float(c[0,USE].max())],share=av(100*m(S('tng')))),c
o={'n':n,'cases':{},'origin':{},'smooth':{},'known':{}}
for tag in ('o4_','main_','L200_','center_','nodense_','scaled_','res2_','const_'):
    for s,t in (('u',5),('u',3),('p',10),('p',5)): o['cases'][f'{tag}{s}{t}']=ex(tag,s,t)[0]
for s,t in (('u',5),('u',3),('p',10),('p',5)): a,b=ex('res2_',s,t)[1],ex('main_',s,t)[1]; o['cases'][f'res2_over_main_{s}{t}']=dict(all=av(m(a/b)),low=av((a/b)[:,[1,2,3,7,8,9]].mean(1)),high=av((a/b)[:,[4,5,10,11]].mean(1)))
for s,t in (('u',5),('u',3),('ut',5),('ut',4),('ut',3),('ue',5),('ue',4),('ue',3),('p',5),('p',10),('pf',5),('pf',3),('pe',5),('pe',3)):
    S=lambda k:G(f'main_{k}_{s}',t); r0=S('cal')/S('calg'); e=dict(tng=av(m(S('tng')/S('gauss')/r0)),scr=av(m(S('scr')/S('gauss')/(S('cal_scr')/S('calg')))),sci=av(m(S('sci')/S('gauss')/(S('cal_sci')/S('calg')))),pat=av(m(S('pat')/S('patg')/r0)),R0=av(m(r0)),share={k:av(100*m(S(k))) for k in ('tng','gauss','scr','sci')},sci_over_scr=av(m(S('sci')/S('cal_sci')/(S('scr')/S('cal_scr'))))); o['origin'][f'{s}{t}']=e
# share of the excess above one that the patchy fields reproduce, main case and single polarization in the original field (tests12.py)
o['patchy_share']={}
# main case with the draws of tests12.py and tests13.py together: six Gaussian fields, four input fields
def H(k,s,t):
    a,b=(G(f'{q}{k}_{s}',t) for q in ('o4_','main_')) if k!='swap' else (G(f'o4_swap_{s}',t),)*2; return .5*(a+b)
o['main']={}
for s,t in (('u',5),('u',3),('ut',5),('ut',4),('ut',3),('p',10),('p',5),('pf',5)):
    r0=H('cal',s,t)/H('calg',s,t); g=H('gauss',s,t); c=H('tng',s,t)/g/r0; e=dict(X=c[0].tolist(),ci=np.nanquantile(c[1:],[.025,.975],axis=0).tolist(),tng=av(m(c)),raw=av(m(H('tng',s,t)/g)),R0=av(m(r0)),swap=av(m(H('swap',s,t)/g/r0)),scr=av(m(H('scr',s,t)/g/(H('cal_scr',s,t)/H('calg',s,t)))),pat=av(m(H('pat',s,t)/H('patg',s,t)/r0)),share=av(100*m(H('tng',s,t))),excess_share=av(100*m(H('tng',s,t)-g*r0))); q=m(H('pat',s,t)/H('patg',s,t)/r0); e['patchy_share']=av((q-1)/(m(c)-1)); o['main'][f'{s}{t}']=e
o['T']=T; o['surv']={k:[(100*0+B[0]@(.5*(X_[f'o4_{k}_u']+X_[f'main_{k}_u'])[:,q])).tolist() for q in range(12)] for k in ('tng','gauss')}; o['surv_ci']=[[np.nanquantile(B[1:]@X_['o4_tng_u'][:,q],p,axis=0).tolist() for q in range(12)] for p in (.025,.975)]
for s,t in (('u',5),('p',10),('p',5)):
    S=lambda k:G(f'o4_{k}_{s}',t); r0=S('cal')/S('calg'); a_,b_=m(S('tng')/S('gauss')/r0),m(S('pat')/S('patg')/r0); o['patchy_share'][f'{s}{t}']=av((b_-1)/(a_-1))
co={k:B@np.array([z[k].mean(0) for z in Z])[:,USE].mean(1) for k in Z[0].files if k[:3]=='co_'}; o['co']={k[3:]:av(v) for k,v in co.items()}
for g in ('sf_','so_'):
    for s,t in (('u',5),('p',10),('p',5),('ut',5)): o['smooth'][f'{g}{s}{t}']=ex(g,s,t)[0]
for s,t in (('u',5),('p',10),('p',5)):
    S=lambda k:G(f'k_{k}_{s}',t); tr=m(S('true_p')/S('true_g')); e=dict(true=av(tr))
    for k in 'rl': c=m(S('tng')/S(k+'_gauss')/(S(k+'_cal')/S(k+'_calg'))); e[k]=av(c); e[k+'_fraction']=av(c/tr); e[k+'_R0']=av(m(S(k+'_cal')/S(k+'_calg')))
    o['known'][f'{s}{t}']=e
# thirds of the sample, main case
D=json.load(open(W+'/halo_diagnostics.json')); g_=lambda k:np.array([x[k] for x in D],float)[ids]; j=T.index(5); a=np.array([z['o4_tng_u'].mean(0)[USE,j].mean() for z in Y]); b=np.array([z['o4_gauss_u'].mean(0)[USE,j].mean() for z in Y]); o['clusters_above']=int((a>b).sum()); o['trend']={}
for nm,v in (('mass',g_('r200')),('offset',g_('com')/g_('r200'))):
    k=np.digitize(v,np.quantile(v,[1/3,2/3])); rg=np.random.default_rng(5); f=lambda q:a[q].mean()/b[q].mean(); lo,hi=np.flatnonzero(k==0),np.flatnonzero(k==2); bs=[f(rg.choice(hi,len(hi)))/f(rg.choice(lo,len(lo))) for _ in range(4000)]; o['trend'][nm]=[float(f(hi)/f(lo)),*np.quantile(bs,[.025,.975]).tolist()]
# spectra
gg=np.logspace(np.log10(5e-13),np.log10(2e-12),60)
def curve(Q,N,nu,GK,B,g=gg):
    crit=chi2.isf(.0027,nu); lam=np.r_[0,np.logspace(-3,5,400)]; p=np.r_[.0027,ncx2.sf(crit,nu,lam[1:])]; l=np.log(np.maximum(Q,1e-30)); f=[]
    for x in g:
        if x<GK[0]: u=l[:,0]+4*np.log(x/GK[0])
        else: j=min(np.searchsorted(GK,x*(1+1e-9),side='right')-1,2); w=np.log(x/GK[j])/np.log(GK[j+1]/GK[j]); u=l[:,j]*(1-w)+l[:,j+1]*w
        f.append(np.interp(N*np.exp(u),lam,p).reshape(len(Q),-1).mean(1))
    return B@np.array(f).T
half=lambda F:np.array([np.interp(.5,v,np.log10(gg)) if v[0]<.5<v[-1] else np.nan for v in F])
Q=np.array([z['Q'][1] for z in Y]).astype(float); GK=Y[0]['GK']; F=[curve(Q[:,:,k],1e6,78,GK,B) for k in range(4)]; q=lambda f:(100*np.nanquantile(f[1:],[.025,.975],axis=0)).tolist(); o['curves']=dict(g=gg.tolist(),**{k:(100*F[c][0]).tolist() for c,k in enumerate(('tng','kol','kol_density','kol_large'))},**{k+'_ci':q(F[c]) for c,k in ((0,'tng'),(1,'kol'),(3,'kol_large'))}); r=[half(f) for f in F]; o['g50_2_10']=float(10**r[0][0]); o['kol_2_10']={k:av(10**(r[c]-r[0])) for c,k in ((1,'kol'),(2,'kol_density'),(3,'kol_large'))}
I=[i for i in range(100) if os.path.exists(C+f'r13b/s_{i}.npz')]
if I:
    X=[np.load(C+f'r13b/s_{i}.npz') for i in I]; Q=np.array([z['Q'] for z in X]).astype(float); BB=boot(len(I)); o['pooled_spectra']={'n':len(I)}
    for b_,(band,nu) in enumerate((('1-10',88),('2-10',78))):
        F={k:sum(curve(Q[:,b_][:,:,c],1e6,nu,GK,BB) for c in v)/len(v) for k,v in dict(tng=(0,),gauss=(1,2),inp=(3,),ctl=(4,)).items()}; r={k:half(f) for k,f in F.items()}; d=100*(F['tng']-F['gauss']-F['inp']+F['ctl']); jj=int(np.abs(d[0]).argmax()); o['pooled_spectra'][band]=dict(shift=av(10**(r['tng']-r['gauss']-r['inp']+r['ctl'])),raw=av(10**(r['tng']-r['gauss'])),bias=av(10**(r['inp']-r['ctl'])),largest=av(d[:,jj]))
json.dump(o,open(W+'/results_tests13.json','w'))
