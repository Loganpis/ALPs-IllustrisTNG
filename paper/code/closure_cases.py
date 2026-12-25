"""Calibration of every case of gaussian_fields.py: Gaussian fields with the statistics of the TNG field are analyzed as if they were TNG.
Two such fields per projection and case; for the main case all diagnostics and both phases. Usage: python closure_cases.py OUT CATALOG CUTOUT_PATTERN - START STEP"""
import sys, os, time, numpy as np
import closure_fields as cf; from closure_fields import draw; from gaussian_fields import *; import gaussian_fields as gf; rp=gf.rp; OUT=gf.OUT; AR=gf.AR
def one(i):
    todo=[c for c in ('main','L800','center','L200','orig','scaled') if not os.path.exists(f'{OUT}/c_{c}_{i}.npz')]
    if not todo: return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False); Bf=B*S
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); x,y=(b*np.cos(th))[:NS],(b*np.sin(th))[:NS]; z4=-199.+2*np.arange(200); z8=-399.+2*np.arange(400)
    def go(c,F,N,path,K=2,D=1,both=0):
        if c not in todo: return
        r=[test(draw(F,x,y,(i,hash_[c],k)),N,path,x,y,(i,hash_[c],100+k),D,both) for k in range(K)]; o={k:np.mean([q[k] for q in r],0) for k in r[0]}
        np.savez(f'{OUT}/t_c_{c}_{i}.npz',**o); os.rename(f'{OUT}/t_c_{c}_{i}.npz',f'{OUT}/c_{c}_{i}.npz')
    hash_=dict(main=11,L800=12,center=13,L200=14,orig=15,scaled=16)
    F,N=cube(tr,x,y,1.,z8,Bf,ne); m=slice(100,300); go('main',F[:,:,m],N[:,:,m],Path(200,2.,True),2,2,1); m=slice(150,250); go('L200',F[:,:,m],N[:,:,m],Path(100,2.,True)); go('L800',F,N,Path(400,2.,True)); del F,N
    if 'orig' in todo: go('orig',*cube(tr,x,y,1.,z4,B,ne),Path(200,2.,True))
    if 'scaled' in todo: s=.15*dg['r200']/200; go('scaled',*cube(tr,x,y,s,z4*s,Bf,ne),Path(200,2.*s,True))
    if 'center' in todo:
        t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); F=[];N=[]
        for c in range(6):
            ax,sg=c//2,1-2*(c%2); u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=sg*np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True)
            v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*Bf.T,ne]); F.append(np.einsum('kij,ik->ij',v[:3],e)); N.append(v[3])
        go('center',np.array(F),np.array(N),Path(200,2.,False))
    print(i,todo,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    for i in np.random.default_rng(3).permutation(100)[int(AR[5])::int(AR[6])]: one(int(i))
