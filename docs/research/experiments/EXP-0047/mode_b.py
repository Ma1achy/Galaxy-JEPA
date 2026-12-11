"""Cold PSF builds and fixed-input Mode B effects with production band profiles."""
from dataclasses import replace
import hashlib
import json
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np

from phase import candidate, legacy


def no_noise(**options):
    return np.zeros(options['shape'],dtype=np.float32)


def run(module, profile, scene, scale):
    quiet=replace(profile,sky_pedestal=(0.,)*len(profile.band_ids),ccd_full_well=None)
    module._FOURIER_PSF_CACHE.clear()
    with patch.dict(module.SURVEY_PROFILES,{profile.survey_id:quiet}), patch.object(module,'generate_correlated_sky_noise',no_noise):
        begin=perf_counter()
        image=module.apply_mode_b_forward_model(scene,scale,profile.survey_id,rng=29)
        elapsed=perf_counter()-begin
    module._FOURIER_PSF_CACHE.clear()
    return image, elapsed*1000


def metrics(a,b):
    rows=[]
    for old,new in zip(a,b):
        rows.append({
            'sum_legacy':float(old.sum(dtype=np.float64)),
            'sum_candidate':float(new.sum(dtype=np.float64)),
            'peak_legacy':float(old.max()),
            'peak_candidate':float(new.max()),
            'difference_l1_div_legacy_total':float(abs(old-new).sum(dtype=np.float64)/old.sum(dtype=np.float64)),
        })
    return rows


out={}
for n, survey in [(384,'sdss_dr17'),(384,'hst_archival'),(256,'hst_archival')]:
    profile=legacy.SURVEY_PROFILES[survey]
    scale=profile.cutout_px*profile.pixel_scale_arcsec/n
    c=n//2
    x,y=np.meshgrid(np.arange(n)-c,np.arange(n)-c,indexing='xy')
    ext=np.exp(-((x + .26*y)**2/(0.105*n)**2+(y-.1*x)**2/(.045*n)**2))
    ext/=ext.sum()
    point=np.zeros_like(ext)
    point[c+3,c-7]=1.
    hybrid=np.repeat(ext[None,:,:],len(profile.band_ids),axis=0)
    hybrid[:,c+22,c+19]+=.25
    hybrid[:,c-17,c-16]+=.12
    hybrid=hybrid.astype(np.float32)
    isolated=np.repeat(point[None,:,:],len(profile.band_ids),axis=0).astype(np.float32)
    for label, scene in [('point',isolated),('extended_plus_points',hybrid)]:
        timings={'legacy':[],'candidate':[]}
        a,b = None,None
        for i in range(9):
            order=[('legacy',legacy),('candidate',candidate)]
            if i%2: order.reverse()
            results={}
            for key,m in order:
                image,ms=run(m,profile,scene,scale)
                results[key]=image
                if i: timings[key].append(ms)
            a,b=results['legacy'],results['candidate']
        out[f'{survey}_{n}_{label}']={
            'bands':profile.band_ids, 'input_scale_arcsec':scale, 'scene_sha256':hashlib.sha256(scene.tobytes()).hexdigest(),
            'cold_median_ms':{k:statistics.median(v) for k,v in timings.items()},
            'cold_ms':timings,
            'band_measurements':metrics(a,b),
        }
print(json.dumps(out,indent=2))
