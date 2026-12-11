"""Adjacent angular sampling values on either side of adaptive FFT oversampling."""
from dataclasses import replace
import json
import math

import numpy as np

from phase import ARCSEC_PER_RAD, candidate, centered_crop, legacy, measure


report = {}
bands = legacy.load_band_specs()
for label, bid, pupil_type in [('sdss','sdss.r','4vane_0deg'),('acs','hst.acs.f814w','4vane_45deg_airy')]:
    wave = bands[bid]['effective_wavelength_um']
    p = legacy.PUPIL_SPECS_BY_SPIDER[pupil_type]
    airy = 1.028 * ARCSEC_PER_RAD * wave * 1e-6 / p.aperture_diameter_m
    seeing = math.sqrt(max(0., bands[bid]['typical_psf_fwhm_arcsec']**2 - airy**2))
    production = replace(p,seeing_fwhm_arcsec=seeing)
    trigger = .46 * ARCSEC_PER_RAD * wave * 1e-6 / p.aperture_diameter_m
    report[label] = []
    for n in [256,512]:
        for w in [1,2,3,8]:
            low = trigger*w*(1-1e-5)
            high = trigger*w*(1+1e-5)
            row={'fft_grid':n,'low_arcsec':low,'high_arcsec':high,'branches':[w,w+1]}
            for criterion, module in [('legacy',legacy),('candidate',candidate)]:
                controls = [module.compute_fourier_pupil_psf(production,wave,step,n) for step in [low,high]]
                first,second=[centered_crop(i[0],20).astype(np.float64) for i in controls]
                row[criterion]={'matched_normalized_psf_l1':float(abs(first/first.sum()-second/second.sum()).sum()),
                                'peak_before_after':[float(k[n//2,n//2]) for k,_,_ in controls],
                                'fwhm_before_after':[f for _,f,_ in controls]}
            report[label].append(row)

print(json.dumps(report,indent=2))
