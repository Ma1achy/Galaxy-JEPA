"""Packed point population brightness tails in the fixed primary-arm corridor."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from attribute import band, checked_buffer, label
from compact import exact_distances

base=Path(__file__).resolve().parent
root=Path(sys.argv[1])
inputs=json.loads((base/'inputs.json').read_text())
lut=checked_buffer(base,inputs['compiledLut'])
folder=root/'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles'
p=np.array(inputs['cameraMatrix']).reshape(3,3)[:2]
p[1]/=np.cos(np.deg2rad(22))
hr=inputs['cameraScalePx']*inputs['scenePixelArcsec']
out={}
for seed,meta in inputs['seeds'].items():
    records=checked_buffer(base,meta['paths']['base']).reshape(-1,inputs['stride'])
    _,flags,_=label(records,'base',inputs)
    w,neb=band(records,flags,lut)
    assert (neb==0).all()
    age=(records.view('<u4')[:,13].copy().view('<f2').reshape(-1,2)[:,0]).astype(float)
    path=folder/f'analysis-{seed}'/'continuum_tracks.npz'
    with np.load(path) as t:
        radial=t['radius_arcsec']
        xy=np.stack((radial*np.cos(t['arm_angle_rad']),radial*np.sin(t['arm_angle_rad'])),axis=-1)
    loc=records[:,:3]@p.T*hr
    distances,index=zip(*(exact_distances(loc,line) for line in xy))
    arm=np.argmin(distances,axis=0)
    row=np.rint(np.choose(arm,index)).astype(int)
    keep=(np.choose(arm,distances)<=6)&(radial[row]>=65)&(radial[row]<125)
    z=w[keep]
    group={}
    for tag,low,high in [('young',0,7.5),('intermediate',7.5,8.4),('older',8.4,14)]:
        k=keep&(age>=low)&(age<high)
        group[tag]={'n':int(k.sum()),'flux_fraction':float(w[k].sum()/z.sum()),
                    'flux_q50_q90_q99':np.quantile(w[k],[.5,.9,.99]).tolist()}
    q={}
    for fraction in (.01,.05,.10):
        n=int(np.ceil(len(z)*fraction))
        q[str(fraction)]=float(np.sort(z)[-n:].sum()/z.sum())
    out[seed]={'track_sha256':sha256(path.read_bytes()).hexdigest(),'n':len(z),
               'age_bins_log_yr':group,'fraction_of_flux_in_brightest_count_fraction':q}
print(json.dumps(out,indent=2))
