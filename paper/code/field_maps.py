"""Maps for the field figure: mean squared strength of one projection across the aperture, relative to its ring mean, for TNG and for one Gaussian field, and B(z) of a typical and an extreme sightline.
Usage: python field_maps.py OUT CATALOG CUTOUT_PATTERN CLUSTER   (view along z, B_y, flattened field; grid of 10 kpc)"""
import sys; C0=int(sys.argv[4]); sys.argv=sys.argv[:4]+['map','0','1']
from tests5 import *
rp=gf.rp; i=C0; P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); x,y=xy(i); z=-199.+2*np.arange(200)
def line(a,b): p=np.empty((len(a),200,3)); p[...,0]=a[:,None]; p[...,1]=b[:,None]; p[...,2]=z; return at(tr,p,[(B*S)[:,1],ne])
F,N=line(x,y); rg=layout(x,y)[1]; g=np.arange(-200,201,10.); X,Y=(q.ravel() for q in np.meshgrid(g,g)); D,_=line(X,Y); R2=X**2+Y**2; rgg=np.minimum((5*R2/4e4).astype(int),4)
rng=np.random.default_rng([93,i]); p=params(F,rg,x,y,rng); xa=np.r_[x,X]; ya=np.r_[y,Y]; G=field(p,np.r_[rg,rgg],xa,ya,rng); s2=(F*F).mean(1); mt=np.array([s2[rg==k].mean() for k in range(5)]); g2=(G*G).mean(1); mg=np.array([g2[:4000][rg==k].mean() for k in range(5)])
I=np.abs(P4(F,phases(N,2.,True)))**2; I/=I.mean(0); IG=np.abs(P4(G[:4000],phases(N,2.,True)))**2; IG/=IG.mean(0)
np.savez(f'{OUT}/map_{i}.npz',g=g,tng=(D*D).mean(1)/mt[rgg],gauss=g2[4000:]/mg[rgg],R=np.sqrt(R2),x=x,y=y,I=I,IG=IG,u=s2/mt[rg],ug=g2[:4000]/mg[rg],F=F*1e6,G=G[:4000]*1e6,z=z,env=0)
print(i,'max x',np.round(I.max(0),1),'n>10',(I>10).sum(0),'gauss',(IG>10).sum(0),'rms',np.sqrt((F*F).mean())*1e6)
A='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'; n=len(g); r2=np.sqrt(R2).reshape(n,n); u=s2/mt[rg]; J=I[:,3]; top=int(J.argmax()); med=np.flatnonzero((np.abs(J-np.median(J))<.02)&(np.abs(u-np.median(u))<.03)); o=dict(halo=i,grid_kpc=g.tolist(),step=.06,alphabet=A)
for k,m in (('tng',(D*D).mean(1)/mt[rgg]),('gauss',g2[4000:]/mg[rgg])): v=np.minimum(np.round(m.reshape(n,n)/.06).astype(int),61); o[k]=[''.join(A[a] if b<=214 else '.' for a,b in zip(p_,q_)) for p_,q_ in zip(v,r2)]
for k,s_ in (('extreme',top),('typical',int(med[0]))): o[k]=dict(index=s_,x=float(x[s_]),y=float(y[s_]),conv=float(J[s_]),u=float(u[s_]),B10=np.round(F[s_]*1e7).astype(int).tolist())
json.dump(o,open(f'{OUT}/field_maps.json','w'))
