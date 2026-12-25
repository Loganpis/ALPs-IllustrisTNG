"""Two checks from stored per-cluster files. Output: results_checks.json.
resolution: excess in TNG300-2 over that in TNG300-1 at 2-5 and 7-10 keV (each with its own calibration).   pooling: percent of sightlines with x>10 if each cluster and projection has its own mean, or if all clusters share one mean; mean power by ring."""
import os, json, numpy as np
np.seterr(all='ignore'); W=os.environ['CS_WORKDIR']; s=open(W+'/summarize_tests.py').read(); n={}; exec(s[:s.index("for p,pn in enumerate(('plasma'")],n); S,g1,g2,cm,cl,c2,T=[n[k] for k in ('S','g1','g2','cm','cl','c2','T')]; out={'resolution':{},'pooling':{}}
for t in (5,10):
    j=T.index(t); a=S(g1,'tng',j,0)/S(g1,'gauss',j,0)/((2*S(cm,'tng',j,0)+S(cl,'tng',j,0))/(2*S(cm,'gauss',j,0)+S(cl,'gauss',j,0))); r=S(g2,'tng',j,0)/S(g2,'gauss',j,0)/(S(c2,'tng',j,0)/S(c2,'gauss',j,0))/a
    for k,u in (('2-5 keV',[1,2,3,7,8,9]),('7-10 keV',[4,5,10,11])): m=r[:,u].mean(1); out['resolution'][f'x>{t}, {k}']=[float(m[0]),*np.quantile(m[1:],[.025,.975]).tolist()]
def power(i): z=np.load(W+f'/.cache/r3/q{i}.npz'); a=z['pl4'].astype('f')*z['pl4_s']/32767; return a[0]**2+a[1]**2
X=np.array([power(i) for i in range(100)]); out['pooling']['separate_percent']=((X/X.mean(2,keepdims=True)>10).mean((0,1,2))*100).tolist(); out['pooling']['pooled_percent']=((X/X.mean((0,2),keepdims=True)>10).mean((0,1,2))*100).tolist(); q=[]
for i in range(100): b=200*np.sqrt(np.random.default_rng([12345,i]).random(10000))[:4000]; k=np.minimum((5*b*b/4e4).astype(int),4); q.append([(X[i][:,k==r].mean(1)/X[i].mean(1)).mean(0)[[1,2,3,4,5,7,8,9,10,11]].mean() for r in range(5)])
out['pooling']['ring_power_median']=np.median(q,0).tolist(); json.dump(out,open(W+'/results_checks.json','w'),indent=1); print(json.dumps(out)[:900])
