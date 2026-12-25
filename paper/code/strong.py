"""What the strongest sightlines are like, in TNG300-1, TNG300-2 and one Gaussian field per cluster: distribution of the squared strength u relative to its ring, and the share of
their magnetic power that converts (|A|^2/sigma^2 of the strongest 2 per cent and 5 per cent of the sightlines, relative to all). Usage: python strong.py OUT CATALOG CUBES - START STEP"""
from tests5 import *
UT=[1.5,2,2.5,3,4,5,6]
def one(i):
    if os.path.exists(f'{OUT}/strong_{i}.npz') or not os.path.exists(f'{CUB}/c2_{i}.npz'): return
    x,y=xy(i); rg=layout(x,y)[1]; nr=np.bincount(rg); o={}
    for n in ('c1','c2'):
        z=np.load(f'{CUB}/{n}_{i}.npz'); F,N=un(z,'F'),un(z,'N')
        for k,X in ((n,F),(n+'g',draw(F,x,y,(i,70)))):
            S=np.zeros((6,len(UT))); R=np.zeros((2,2,6,12)); W_=np.zeros(6)
            for q in range(6):
                s2=(X[q]*X[q]).mean(1); u=s2/(np.bincount(rg,s2)/nr)[rg]; S[q]=[(u>t).mean() for t in UT]; W_[q]=u.var()
                for p,PH in enumerate((phases(N[q//2],2.,True),None)):
                    e=np.abs(P4(X[q],PH))**2/s2[:,None]
                    for m,f in enumerate((.02,.05)): R[p,m,q]=e[u>=np.quantile(u,1-f)].mean(0)/e.mean(0)
            o[k+'_u']=S; o[k+'_r']=R; o[k+'_v']=W_
    np.savez(f'{OUT}/strong_{i}.npz',**o)
for i in range(100)[int(AR[5])::int(AR[6])]: one(i)
