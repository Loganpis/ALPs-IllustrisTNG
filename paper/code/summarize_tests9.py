"""Collect tests9.py and tests9b.py, and Table 1 with one set of Gaussian fields for all rows based on TNG. Output: results_tests9.json. Ratios of cluster means, cluster bootstrap; averages over 2-10 keV and both masses.
table1: one polarization from gaussian_fields.py, unpolarized light from the unpol part of tests5.py; scrambled phases and other gas from tests5.py and tests8.py, divided by the same Gaussian fields. Patchy fields have their own Gaussian fields by construction."""
import os, json, numpy as np
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; C=W+'/.cache/'; T=[.5,1,2,3,4,5,6,7,8,10,12,14,16,20.]; USE=[1,2,3,4,5,7,8,9,10,11]; BW=np.vstack([np.ones(100),np.random.default_rng(20261224).multinomial(100,np.full(100,.01),size=4000)]).astype(float)
def ld(f): return [np.load(C+f%i) for i in range(100)]
def S(G,k,j,p=None): return BW@np.array([(g[k] if p is None else g[k][p])[...,j].mean(0) for g in G])/100
L=lambda v:[float(f'{x:.5g}') for x in np.ravel(v)]
def ci(b): m=b[:,USE].mean(1); return dict(X=L(b[0]),mean=[float(m[0]),*np.nanquantile(m[1:],[.025,.975]).tolist()])
M,cm,cl,U,sw,ij,u6,c8,r9,pr=(ld(f) for f in ('gf/main_%d.npz','gc/c_main_%d.npz','gf/closure_%d.npz','t5/unpol_%d.npz','t5/swap_%d.npz','t5/inj_%d.npz','t6/uinj_%d.npz','t8/ctl_%d.npz','r9t/r9_%d.npz','r9t/pr_%d.npz'))
K=lambda k,j:(2*S(cm,k,j,0)+S(cl,k,j,0))/3; out={'table1':{}}
for t in (5,10):
    j=T.index(t); o={}; R0=K('tng',j)/K('gauss',j); F0=K('tng_fix',j)/K('gauss_fix',j); g,gf=S(M,'gauss',j,0),S(M,'gauss_fix',j,0); tn=S(M,'tng',j,0)/g/R0
    o['one']=dict(tng=ci(tn),scrambled=ci(S(M,'scrambled',j,0)/g/(K('scrambled',j)/K('gauss',j))),gas=ci(tn*S(sw,'swap',j)/S(sw,'tng',j)),patchy=ci(S(ij,'tng_1',j,0)/S(ij,'gauss_1',j,0)/R0))
    if t==5: o['one'].update(tng_fixed=ci(S(M,'tng_fix',j,0)/gf/F0),scrambled_fixed=ci(S(c8,'p_scr_fix',j)/gf/F0/(S(c8,'p_cal_scr_fix',j)/S(c8,'p_cal_fix',j))),patchy_fixed=ci(S(ij,'tng_fix_1',j,0)/S(ij,'gauss_fix_1',j,0)/F0))
    r0=S(U,'cal',j)/S(U,'calg',j); f0=S(U,'cal_fix',j)/S(U,'calg_fix',j); G,GF=S(U,'gauss',j),S(U,'gauss_fix',j); a=S(U,'tng',j)/G/r0; b=(S(u6,'inj',j)+S(r9,'pat',j))/(S(u6,'injg',j)+S(r9,'patg',j))/r0
    o['unpolarized']=dict(tng=ci(a),scrambled=ci(S(c8,'scr',j)/G/r0/(S(c8,'cal_scr',j)/S(c8,'cal',j))),gas=ci(S(c8,'swap',j)/G/r0),patchy=ci(b),patchy_over_tng=ci(b/a),patchy_known=ci((S(u6,'true_p',j)+S(r9,'true_p',j))/(S(u6,'true_g',j)+S(r9,'true_g',j))),patchy_over_known=ci(b/((S(u6,'true_p',j)+S(r9,'true_p',j))/(S(u6,'true_g',j)+S(r9,'true_g',j)))),scrambled_over_tng=ci(S(c8,'scr',j)/S(U,'tng',j)/(S(c8,'cal_scr',j)/S(c8,'cal',j))),gas_over_tng=ci(S(c8,'swap',j)/S(U,'tng',j)),same_tng=float(abs(S(U,'tng',j)[0]/S(c8,'tng',j)[0]-1).max()))
    if t==5:
        a=S(U,'tng_fix',j)/GF/f0; b=(S(u6,'inj_fix',j)+S(r9,'pat_tot',j))/(S(u6,'injg_fix',j)+S(r9,'patg_tot',j))/f0; e=lambda Z,p,q,s:S(Z,p+s,j)/S(Z,q+s,j); k=e(c8,'cal','calg','_sep'); d=e(c8,'tng','gauss','_sep')/k; h=e(r9,'pat','patg','_sep')/k
        o['unpolarized'].update(tng_fixed=ci(a),scrambled_fixed=ci(S(c8,'scr_tot',j)/GF/f0/(S(c8,'cal_scr_tot',j)/S(c8,'cal_tot',j))),patchy_fixed=ci(b),tng_over_patchy_fixed=ci(a/b),patchy_fixed_known=ci(e(r9,'true_p','true_g','_tot')),tng_each=ci(d),patchy_each=ci(h),patchy_each_known=ci(e(r9,'true_p','true_g','_sep')),tng_over_patchy_each=ci(d/h))
    out['table1'][str(t)]=o
for t in (3,5):
    j=T.index(t); q=lambda k,s,m:S(pr,f'{k}_{m}{s}',j); out[f'pairing_{t}']={s or 'plain':{**{k+'_own_over_mix':ci(q(k,s,'own')/q(k,s,'mix')) for k in ('tng','scr','gauss')},'excess_own_uncalibrated':ci(q('tng',s,'own')/q('gauss',s,'own')),'excess_mix_uncalibrated':ci(q('tng',s,'mix')/q('gauss',s,'mix')),**{k+'_correlation':ci(BW@np.array([g[k+'_cor'+s].mean(0) for g in pr])/100) for k in ('tng','scr','gauss')}} for s in ('','_sep')}
P=np.array([z['prof'] for z in r9]); A=np.array([z['acf'].mean(0) for z in r9]); w=A/A[:,:,:1]; RM=np.array([np.sqrt((z['rm']**2).mean(0)) for z in r9]); Q=lambda a:L(np.quantile(a,[.5,.16,.84])); ln=lambda k:np.array([(lambda v:2*(v[:(np.argmax(v<0) if (v<0).any() else 100)].sum()-.5))(w[c,k]) for c in range(100)])
out['field']=dict(shells_kpc=[0,25,50,100,150,200,300,400],mean_B_muG=[Q(P[:,0,k]*1e6) for k in range(7)],rms_B_muG=[Q(P[:,1,k]*1e6) for k in range(7)],ne=[Q(P[:,2,k]) for k in range(7)],faraday_rms_rings_kpc=[0,25,50,100,150,200],faraday_rms=[Q(RM[:,k]) for k in range(5)],autocorrelation_length_along_kpc=Q(ln(0)),autocorrelation_length_across_kpc=Q(ln(1)))
json.dump(out,open(W+'/results_tests9.json','w'),indent=1)
