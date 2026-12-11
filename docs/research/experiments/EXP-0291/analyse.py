from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d,map_coordinates

native=Path(sys.argv[1])
data=json.loads((native/'result.json').read_text())
state=json.loads(Path('source.json').read_text())
proj=json.loads(Path('macro-projection.json').read_text())
size=state['camera']['width']
fields={}
for rec in data['stages']:
    path=native/rec['file']
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==rec['rasterSha256']
    fields[rec['stage']]=np.frombuffer(raw,'<f4').reshape(3,size,size)
assert np.array_equal(fields['selected'],fields['selected-repeat'])
grid_mask=np.ones((size,size),bool)
for n in (41,71,713):
    x=(n%28)*16;y=(n//28)*16
    grid_mask[y:y+16,x:x+16]=False
for name,f in fields.items():
    assert np.array_equal(f[:,grid_mask],fields['selected'][:,grid_mask])
proxy=dict(np.load('proxies.npz'))
g=state['gals'][0]
M=np.array(state['rotation']).reshape(3,3)[:2]@np.array([g['e1'],g['e2']]).T
focus=np.array(proj['screen_core'])
ring=np.array(proj['radii_eq_px'])[1:9]
r=np.arange(16.,225)
angles=np.linspace(0,2*np.pi,720,endpoint=False)
arr=np.stack([np.cos(angles),np.sin(angles)],axis=1)@M.T
p=focus[None,None,:]+r[:,None,None]*arr[None,:,:]
valid=map_coordinates(grid_mask.astype(float),[p[:,:,1],p[:,:,0]],order=1,cval=0.)>.99999
valid &= p[:,:,1]>=164
used=valid.all(axis=0)
assert used.sum()>230
theta=angles[used]
p=p[:,used,:]
sectors=[np.flatnonzero(((theta*8/(2*np.pi)).astype(int))==i) for i in range(8)]
sectors={i:v for i,v in enumerate(sectors) if len(v)>=12}

def sample(field):
    return map_coordinates(field,[p[:,:,1],p[:,:,0]],order=1,cval=0.).astype(float)

def log_profile(arr):
    floor=max(np.quantile(arr[arr>0],.5)*1e-6,1e-30)
    return np.log(np.maximum(arr,floor))

def profile(base):
    sector={i:np.median(base[:,sector],axis=1) for i,sector in sectors.items()}
    global_profile=np.median(base,axis=1)
    return global_profile, sector

def detrend(profile):
    return profile-gaussian_filter1d(profile,8.,mode='reflect')

def contrast(x,loc):
    v=lambda shift:np.interp(loc+np.asarray(shift),r,x)
    return float(v([-1,0,1]).mean()-.5*(v(range(-9,-4)).mean()+v(range(5,10)).mean()))

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1])

def winding(log_samples):
    D=np.column_stack((np.ones_like(theta),np.cos(theta),np.sin(theta),np.cos(2*theta),np.sin(2*theta)))
    beta=np.linalg.lstsq(D,log_samples.T,rcond=None)[0].T
    amp=np.hypot(beta[:,3],beta[:,4])
    scatter=np.std(log_samples,axis=1)
    reliability=(amp/(scatter+1e-14))
    z=(beta[:,3]+1j*beta[:,4])
    phase=np.unwrap(np.angle(z))*.5
    keep=(r>=21)&(r<=202)&(reliability>=.30)&(scatter>=1.e-7)
    if keep.sum()<15:
        return {'reliable_radius_count':int(keep.sum()),'condition_number':float(np.linalg.cond(D)),
                'phase_amplitude_when_present':None}
    x=np.log(r[keep]);z=z[keep]/amp[keep]
    expected=1/g['pitch']
    coh_fixed=float(abs(np.mean(z*np.exp(-2j*expected*x))))
    folds=[]
    for held in (0,1):
        select=np.arange(len(x))%2==held
        slope,intercept=np.polyfit(x[~select],phase[keep][~select],1)
        fit=np.exp(2j*(slope*x[select]+intercept))
        coh=float(abs(np.mean(z[select]/fit)))
        folds.append({'slope_rad_per_log_r':float(slope),'phase_coherence':coh})
    return {'reliable_radius_count':int(keep.sum()),'condition_number':float(np.linalg.cond(D)),
       'fixed_inherited_winding_coherence':coh_fixed,'cross_validated_free_log_winding':folds,
       'note':'coherence/fitted slope are partial-field angular diagnostics, not a recovered physical pitch'}

def item(arr):
    raw=log_profile(arr)
    p,pp=profile(raw)
    radial=detrend(p)
    return dict(ring_contrasts=[contrast(p,x) for x in ring], off_ring_contrasts=[contrast(p,x) for x in (ring[:-1]+ring[1:])/2],
      same_negative_sectors=[sum(contrast(v,x)<0 for v in pp.values()) for x in ring],
      same_positive_sectors=[sum(contrast(v,x)>0 for v in pp.values()) for x in ring],
      winding=winding(raw)),radial,p

bands={}
profiles={}
band_names=['F814W','F657N','F555W']
for name,f in fields.items():
    for i,b in enumerate(band_names):
        key=name+'_'+b
        bands[key],profiles[key],_=item(sample(f[i]))
for name,f in proxy.items():
    bands[name],profiles[name],_=item(sample(f[1]))
raw={b:profiles['selected_'+b] for b in band_names}
sector_support={str(k):int(len(v)) for k,v in sectors.items()}
controls={}
ln=np.log(r/30)
angular_2=1.2*np.cos(2*theta[None,:]-2*ln[:,None]/g['pitch'])
base=-.035*r[:,None]
combo=sum(np.exp(-.5*((r-x)/2.5)**2) for x in ring)
controls['radial_comb']=winding(base-combo[:,None]+np.zeros_like(angular_2))
controls['injected_inherited_winding']=winding(base+angular_2)
assert controls['radial_comb']['reliable_radius_count']==0
assert controls['injected_inherited_winding']['fixed_inherited_winding_coherence']>.999
co_variation={b:{m:corr(profiles[m],raw[b]) for m in proxy} | {q:corr(raw[b],raw[q])for q in band_names} for b in band_names}
pressure={'outside_affected_tiles_exact':True,
 'changed_pixels_by_band':[int(x) for x in np.count_nonzero(fields['ordinary-before']!=fields['selected'],axis=(1,2))],
 'all_radial_profiles_exact_after_mask':all(np.array_equal(raw[b],profiles['ordinary-before_'+b]) for b in band_names)}
assert pressure['all_radial_profiles_exact_after_mask']
out=dict(core=focus.tolist(),angular_samples=int(used.sum()),sector_support=sector_support,
         deprojected_radius=[float(r[0]),float(r[-1])],ring_equivalent_pixels=ring.tolist(),
         counts=pressure,radial_correlations=co_variation,
         bands_and_projected_proxies=bands,manufactured_controls=controls)
Path('analysis.json').write_text(json.dumps(out,indent=2)+'\n')
np.savez('profiles.npz',radius=r,**profiles)
