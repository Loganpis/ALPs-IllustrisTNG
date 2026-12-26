"""Summary of tests11.py and tests11b.py. Output: results_tests11.json"""
import os, json, numpy as np
from scipy.stats import chi2, ncx2
W=os.environ['CS_WORKDIR']; D=W+'/.cache/k11/'; I1=[i for i in range(100) if os.path.exists(f'{D}m_{i}.npz')]; I2=[i for i in range(100) if os.path.exists(f'{D}j_{i}.npz')]; USE=[1,2,3,4,5,7,8,9,10,11]; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20]
def boot(n): b=np.vstack([np.ones(n),np.random.default_rng(20261224).multinomial(n,np.full(n,1/n),size=4000)]).astype(float); return b/b.sum(1,keepdims=True)
ci=lambda v:[float(v[0]),*map(float,np.nanquantile(v[1:],[.025,.975]))]; o={'n_spectra':len(I1),'n_fields':len(I2)}
if I1:
    Z=[np.load(f'{D}m_{i}.npz') for i in I1]; Q=np.array([z['Q'] for z in Z]).astype(float); QK=np.array([z['QK'] for z in Z]).astype(float); G,GK=Z[0]['G'],Z[0]['GK']; B=boot(len(I1)); gg=np.logspace(-13,np.log10(3e-12),30)
    for b,band in enumerate(('1-10','2-10')):
        for nu in (88,1):
            nu_=nu if nu==1 else (88 if b==0 else 78); crit=chi2.isf(.0027,nu_); lam=np.r_[0,np.logspace(-3,5,400)]; pdl=np.r_[.0027,ncx2.sf(crit,nu_,lam[1:])]
            for N in (1e5,1e6,1e7):
                def curve(q,H,g):
                    l=np.log(np.maximum(q,1e-30)); f=[]
                    for x in g:
                        if x<H[0]: u=l[:,0]+4*np.log(x/H[0])
                        else: j=min(np.searchsorted(H,x*(1+1e-9),side='right')-1,len(H)-2); w=np.log(x/H[j])/np.log(H[j+1]/H[j]); u=l[:,j]*(1-w)+l[:,j+1]*w
                        f.append(np.interp(N*np.exp(u),lam,pdl).mean((1,2,3)))
                    return B@np.array(f).T
                F={k:curve(Q[:,b][:,:,s],G,gg) for k,s in (('tng',slice(0,1)),('gauss',slice(1,3)),('inp',slice(3,4)),('ctl',slice(4,5)))}; r={k:np.array([np.interp(.5,a,np.log10(gg)) if a[-1]>.5 else np.nan for a in v]) for k,v in F.items()}
                d=100*(F['tng']-F['gauss']-F['inp']+F['ctl']); raw=100*(F['tng']-F['gauss']); j=int(np.abs(d[0]).argmax()); jr=int(np.abs(raw[0]).argmax()); e=dict(shift=ci(10**(r['tng']-r['gauss']-r['inp']+r['ctl'])),g50=float(10**r['tng'][0]),largest=ci(d[:,j]),at=float(gg[j]),largest_raw=ci(raw[:,jr]),max_excess=float(d[0].max()),g=gg.tolist(),tng=(100*F['tng'][0]).tolist(),gauss=(100*F['gauss'][0]).tolist(),diff=d[0].tolist())
                hk=np.logspace(np.log10(7e-13),np.log10(2e-12),40); ft=curve(Q[:,b][:,2+0:7][:,:,:1] if False else Q[:,b][:,[2,3,4,5],:1],G[[2,3,4,5]],hk)
                for k,nm in enumerate(('kol_rms','kol_density','kol_resolved')):
                    fk=curve(QK[:,b][:,:,k:k+1],GK,hk); rr=lambda a:np.array([np.interp(.5,v,np.log10(hk)) if v[0]<.5<v[-1] else np.nan for v in a]); e[nm]=ci(10**(rr(fk)-rr(ft))); jj=int(np.abs((ft-fk)[0]).argmax()); e[nm+'_points']=ci(100*(fk-ft)[:,jj])
                o[f'{band}_nu{nu}_{N:g}']=e
if I2:
    Z=[np.load(f'{D}j_{i}.npz') for i in I2]; n=len(I2); B=boot(n); A={k:(B@np.array([z[k].mean(0) for z in Z]).reshape(n,-1)).reshape(-1,12,14) for k in Z[0].files}
    def rat(a,b,s,t,c=None,d=None):
        j=T.index(t); q=A[f'{a}_{s}'][:,USE,j]/A[f'{b}_{s}'][:,USE,j]
        if c: q=q/(A[f'{c}_{s}'][:,USE,j]/A[f'{d}_{s}'][:,USE,j])
        return q.mean(1)
    for s,t in (('p',10),('p',5),('pf',5),('u',5),('ut',5)):
        for g in 'fo':
            o[f'linked_{g}_{s}{t}']=dict(tng_raw=ci(rat(g+'_tng',g+'_gauss',s,t)),R0=ci(rat(g+'_cal',g+'_calg',s,t)),tng=ci(rat(g+'_tng',g+'_gauss',s,t,g+'_cal',g+'_calg')),patchy=ci(rat(g+'_pat',g+'_gauss',s,t)))
        tr=rat('c_true_p','c_true_g',s,t); rc=rat('c_as_tng','c_fit',s,t,'c_inp','c_inpfit'); o[f'compact_{s}{t}']=dict(true=ci(tr),recovered=ci(rc),raw=ci(rat('c_as_tng','c_fit',s,t)),R0=ci(rat('c_inp','c_inpfit',s,t)),fraction=ci(rc/tr),fraction_of_excess=ci((rc-1)/(tr-1)))
        o[f'plasma_{s}{t}']=dict(old=ci(rat('w_tng','w_gauss',s,t)),new=ci(rat('w_tng2','w_gauss2',s,t)),change=ci(rat('w_tng2','w_gauss2',s,t)/rat('w_tng','w_gauss',s,t)))
json.dump(o,open(W+'/results_tests11.json','w'))
