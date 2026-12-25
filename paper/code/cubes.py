"""Interpolate field and density once per cluster and store them (16-bit), for the tests of the fifth revision.
c1_{i}: flattened field (6 projections) and density (3 axes) along the 4,000 sightlines, and the density along the same sightlines turned by 90 degrees about the axis.
s_{i}: original field, two tangential components, and density along 3 cones of 4,000 directions from the cluster center.
c2_{i}: as c1 without the turned density, TNG300-2.   Usage: python cubes.py OUT CATALOG CUTOUT_PATTERN WHICH START STEP   (WHICH: 1 or 2)"""
from gaussian_fields import *; import gaussian_fields as gf; rp=gf.rp; OUT=gf.OUT; AR=gf.AR; WH=AR[4]
def q16(a): s=float(np.abs(a).max()); return np.round(a/s*32767).astype(np.int16),np.float32(s)
def one(i):
    f=f'{OUT}/c{WH}_{i}.npz'
    if os.path.exists(f): return
    t0=time.time(); P,B,ne,nh,V,sf,dg=rp.cells(i); r=np.linalg.norm(P,axis=1); S=np.array([rp.scale(r,B[:,j],V) for j in range(3)]).T; ok=np.isfinite(S).all(1); P,B,ne,S=P[ok],B[ok],ne[ok],S[ok]; tr=rp.cKDTree(P,balanced_tree=False,compact_nodes=False)
    rng=np.random.default_rng([12345,i]); b=200*np.sqrt(rng.random(10000)); th=2*np.pi*rng.random(10000); x,y=(b*np.cos(th))[:NS],(b*np.sin(th))[:NS]; z=-199.+2*np.arange(200); o={}
    F,N=cube(tr,x,y,1.,z,B*S,ne); o['F'],o['Fs']=q16(F); o['N'],o['Ns']=q16(N)
    if WH=='1':
        M=[]
        for ax in (2,0,1): o1,o2=rp.AX[ax]; p=np.empty((NS,200,3)); p[...,o1]=(-y)[:,None]; p[...,o2]=x[:,None]; p[...,ax]=z; M.append(at(tr,p,[ne])[0])
        o['M'],o['Ms']=q16(np.array(M)); t=2*np.arcsin(np.hypot(x,y)/200*np.sin(np.pi/8)); ph=np.arctan2(y,x); C=[];D=[]
        for ax in range(3):
            u1,u2=rp.AX[ax]; n=np.zeros((NS,3)); n[:,ax]=np.cos(t); n[:,u1]=np.sin(t)*np.cos(ph); n[:,u2]=np.sin(t)*np.sin(ph); e=-n*n[:,[u1]]; e[:,u1]+=1; e/=np.linalg.norm(e,axis=1,keepdims=True); g=np.cross(n,e)
            v=at(tr,n[:,None,:]*(2*np.arange(200)+1.)[None,:,None],[*B.T,ne]); C+=[np.einsum('kij,ik->ij',v[:3],e),np.einsum('kij,ik->ij',v[:3],g)]; D.append(v[3])
        s={}; s['F'],s['Fs']=q16(np.array(C)); s['N'],s['Ns']=q16(np.array(D)); np.savez(f'{OUT}/ts_{i}.npz',**s); os.rename(f'{OUT}/ts_{i}.npz',f'{OUT}/s_{i}.npz')
    np.savez(f'{OUT}/t{WH}_{i}.npz',**o); os.rename(f'{OUT}/t{WH}_{i}.npz',f); print(i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    ids=list(range(99,-1,-1))[int(AR[5])::int(AR[6])]; t0=time.time()
    while ids and time.time()-t0<float(os.environ.get('GF_WAIT','1')):
        for i in list(ids):
            try: one(i); ids.remove(i)
            except OSError as e: pass
        time.sleep(3)
    print('left',ids)
