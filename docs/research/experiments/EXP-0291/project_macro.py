import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

s=json.loads(Path('source.json').read_text())
r=np.fromfile('macro.f32','<f4').reshape(-1,16)[:s['count']]
w=r.view('<u4')
c=s['camera']; side=c['width']; size=side
R=np.asarray(s['rotation']).reshape(3,3)
scale=s['scale']
xy=(np.asarray(r[:,:3],float)-s['origin'])@R[:2].T*scale+size/2-.5
rot=Rotation.from_quat(r[:,8:12]).as_matrix()
base=R[:2]@rot
sigma=np.maximum(np.asarray(r[:,4:7],float),1e-4)*scale
cov=(base*sigma[:,None,:]**2)@np.transpose(base,(0,2,1))
cov+=(.30**2)*np.eye(2)
L=np.fromfile('lut.f32','<f4').astype('float64')
ell=(w[:,3]>>8)&15
flags=w[:,3]>>14
arch=(flags>>6)&7
dust=(flags&1)>0
dust_ext=(flags&4)>0
h=np.stack((w[:,13]&65535,w[:,13]>>16,w[:,14]&65535,w[:,14]>>16),axis=1).astype('<u2').view('<f2').astype(float)
boost=np.clip(r[:,7],0,1)
amp=np.logaddexp(0,r[:,12])
amp[r[:,12]<-16]=0.

def lookup(x0, x1, a1, a2, off):
    grid0=L[a1[0]:a1[1]]
    grid1=L[a2[0]:a2[1]]
    def bracket(grid,x):
        lo=np.searchsorted(grid,x,side='left').clip(1,len(grid)-1)-1
        w=((x-grid[lo])/(grid[lo+1]-grid[lo])).clip(0,1)
        return lo,w
    i,di=bracket(grid0,x0);j,dj=bracket(grid1,x1)
    table=L[off:off+4*len(grid0)*len(grid1)].reshape(len(grid0),len(grid1),4)
    return ((1-di)*(1-dj))[:,None]*table[i,j,:3]+((1-di)*dj)[:,None]*table[i,j+1,:3] \
        +(di*(1-dj))[:,None]*table[i+1,j,:3]+(di*dj)[:,None]*table[i+1,j+1,:3]
continuum=amp[:,None]*lookup(h[:,1],h[:,0],(0,5),(5,27),44)
nebular=amp[:,None]*boost[:,None]*lookup(h[:,1],h[:,0],(0,5),(5,27),484)
dd=lookup(h[:,0],h[:,1],(27,32),(32,42),924)
dp=lookup(h[:,0],h[:,1],(27,32),(32,42),1124)
dust_b=amp[:,None]*((1-boost[:,None])*dd+boost[:,None]*dp)
sp=np.where(dust[:,None],dust_b,continuum+nebular)
groups={
 'stellar_disc': ((arch==0)&(ell==4),sp),
 'stellar_core': ((arch==0)&(ell==0),sp),
 'hii_total': (arch==2,sp),
 'hii_nebular': (arch==2,nebular),
 'clusters': (arch==3,sp),
 'dust_tau_proxy': (dust_ext,np.maximum(h[:,2],0)[:,None]*np.full((1,3),1.)),
}
outputs={}
for name,(use,flux) in groups.items():
    out=np.zeros((3,size,size))
    for i in np.flatnonzero(use):
        if np.all(flux[i]==0):continue
        x,y=xy[i]
        sigx,sigy=4.5*np.sqrt(np.diag(cov[i]))
        x0=max(0,int(np.ceil(x-sigx))); x1=min(side,int(np.floor(x+sigx))+1)
        y0=max(0,int(np.ceil(y-sigy))); y1=min(side,int(np.floor(y+sigy))+1)
        if x1<=x0 or y1<=y0:continue
        u=np.arange(x0,x1)[None,:]-x; v=np.arange(y0,y1)[:,None]-y
        inv=np.linalg.inv(cov[i])
        arg=inv[0,0]*u*u+2*inv[0,1]*u*v+inv[1,1]*v*v
        g=np.exp(-.5*arg)*(arg<=4.5**2)
        if name!='dust_tau_proxy':g/=2*np.pi*np.sqrt(np.linalg.det(cov[i]))
        out[:,y0:y1,x0:x1]+=flux[i,:,None,None]*g
    outputs[name]=out
    print(name,int(use.sum()),float(out.sum()))
np.savez('proxies.npz',**outputs)
xyz=np.asarray(r[:,:3],float)
g=s['gals'][0]
B=np.asarray([g['e1'],g['e2']])
r0=np.asarray(s['cores'][0])
rad=np.linalg.norm((xyz-r0)@B.T,axis=1)*scale
pix_center=(r0-s['origin'])@R[:2].T*scale+size/2-.5
xband=(xy[:,1]>164)&(xy[:,1]<447)&(rad>=15)&(rad<=224)
gas=np.array([[r[k] for k in ('x','y','z')] for r in s['gasTracers'] if r['gal']==0])
rr=np.linalg.norm((gas-r0)@B.T,axis=1)*scale
radii=np.median(rr.reshape(-1,40),axis=1)
radial_distance=np.min(np.abs(rad[:,None]-radii[None,:]),axis=1)
record={}
for name,(use,flux) in groups.items():
    take=use&xband
    w0=flux[take,1]
    record[name]={'selected_centres':int(take.sum()),'within_3px_count_fraction':float((radial_distance[take]<=3).mean()),
        'within_3px_flux_weight_fraction':float(w0[radial_distance[take]<=3].sum()/w0.sum()) if w0.sum()>0 else None}
m={'screen_core':[float(x) for x in pix_center],'radii_eq_px':radii.tolist(),
   'ring_width_by_group_eq_px':np.ptp(rr.reshape(-1,40),axis=1).tolist(),'component_ring_association':record}
Path('macro-projection.json').write_text(json.dumps(m,indent=2)+'\n')
