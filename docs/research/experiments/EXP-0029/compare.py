from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import inspect
import json
import math

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

from tools.realism_loop import forward_model as model
from tools.realism_loop.detector_psf_reference import integrate_detector_pixels

ACS_PSF = Path("datasets/splat_realism_bench/iteration16_takeover/galaxy-acs-wfc-f814w-sm4.fits")
SCALE = .0125
PIXEL = .05

def to_effective(optical):
    axis = np.arange(-50, 51)
    phase = axis % 4
    pix = axis // 4
    c = len(optical) // 2
    out = np.zeros((101,101))
    for y in range(4):
        iy = np.flatnonzero(phase == y)
        for x in range(4):
            ix = np.flatnonzero(phase == x)
            det = integrate_detector_pixels(optical, PIXEL/SCALE, (x,y))
            out[np.ix_(iy,ix)] = det[np.ix_(c+pix[iy],c+pix[ix])]
    return out

def quantities(field):
    field = np.asarray(field,dtype='f8')
    field = field / field.sum()
    c = len(field)//2
    yy,xx = np.indices(field.shape)
    rad = np.hypot(xx-c,yy-c)*SCALE
    radii = [.075,.10,.15,.25,.35,.50]
    def contrast(radius, angle):
        axis = np.deg2rad(angle + np.arange(4)*90)
        rr = radius/SCALE
        def sample(a):
            return map_coordinates(field,[c+rr*np.sin(a),c+rr*np.cos(a)],order=1)
        return sample(axis).mean()/max(sample(axis+np.pi/4).mean(),1e-18)
    return np.array([field[c,c]*16]+[field[rad<=rr].sum() for rr in radii] + [
        contrast(.35,0),contrast(.35,45),max(contrast(.35,alpha) for alpha in range(0,90,2)),
    ])

band = model.load_band_specs()['hst.acs.f814w']
lam = float(band['effective_wavelength_um'])
base = model.PUPIL_SPECS_BY_SPIDER['4vane_45deg_airy']
cardinal = model.build_instrument_psf_kernel(band,.025,'4vane_0deg',spike_energy_frac=.08)
c=len(cardinal)//2
test_ratio=float(cardinal[c,c+14]/cardinal[c+10,c+10])

# Change only coherent pupil-cell amplitude, preserving aperture dimensions and phase.
namespace=dict(vars(model))
source=inspect.getsource(model.compute_fourier_pupil_psf)
source=source.replace('np.sqrt(np.clip(cov, 0.0, 1.0))','np.clip(cov, 0.0, 1.0)')
source=source.replace('np.sqrt(np.clip(1.0 - overlap / max(aa, 1e-6), 0.0, 1.0))','np.clip(1.0 - overlap / max(aa, 1e-6), 0.0, 1.0)')
exec(compile(source,'<coherent pupil experimental variant>','exec'),namespace)
coherent=namespace['compute_fourier_pupil_psf']

comparison={}
airy=1.028*lam*1e-6/base.aperture_diameter_m*206264.806247
seeing=math.sqrt(max(float(band['typical_psf_fwhm_arcsec'])**2-airy**2,0))
variants={
    'legacy_acs_optical_only': (model.compute_fourier_pupil_psf,replace(base,seeing_fwhm_arcsec=seeing),False),
    'legacy_acs_plus_detector': (model.compute_fourier_pupil_psf,replace(base,seeing_fwhm_arcsec=seeing),True),
    'space_ota_plus_detector': (model.compute_fourier_pupil_psf,base,True),
    'coherent_coverage_plus_detector': (coherent,base,True),
}
with fits.open(ACS_PSF) as hdus:
    empirical=np.stack([quantities(row) for row in hdus[0].data])
for name,(fn,pupil,detector) in variants.items():
    for n in (256,512):
        raw,_,_=fn(pupil,lam,angular_step_arcsec=SCALE,grid_size=n,num_sub_lambdas=5)
        profile=to_effective(raw) if detector else raw[n//2-50:n//2+51,n//2-50:n//2+51]
        comparison[f'{name}_{n}']=quantities(profile).tolist()
names = ['central_native_pixel_equivalent','EE_.075','EE_.10','EE_.15','EE_.25','EE_.35','EE_.50','spike_ratio_35_cardinal','spike_ratio_35_diagonal','spike_ratio_35_best_orientation']
print(json.dumps({
    'order': names,'measured_fields':len(empirical),'frozen_point_ratio':test_ratio,'measured_p05_p50_p95':np.quantile(empirical,[.05,.5,.95],axis=0).tolist(),
    'model_vectors':comparison,'effective_broadening_arcsec':seeing,
},indent=2))
