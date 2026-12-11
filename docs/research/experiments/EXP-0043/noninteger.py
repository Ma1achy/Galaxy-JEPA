import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
from tools.realism_loop.detector_psf_reference import integrate_detector_pixels

parser = argparse.ArgumentParser(description='Compare exact detector overlap on a congruent 1.5× input field')
parser.add_argument('legacy', type=Path, help='Pre-change forward model in its original repository layout')
path = parser.parse_args().legacy
spec = importlib.util.spec_from_file_location('legacy_forward_model', path)
legacy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = legacy
spec.loader.exec_module(legacy)

band_registry = legacy.load_band_specs()
profiles = [('hst_archival', 'hst.acs.f814w'), ('sdss_dr17', 'sdss.r')]
report = {}
for survey, band in profiles:
    profile = legacy.SURVEY_PROFILES[survey]
    n = 384
    input_scale = profile.cutout_px * profile.pixel_scale_arcsec / n
    output_scale = profile.pixel_scale_arcsec
    model = legacy.build_instrument_psf_kernel(
        band_registry[band],input_scale,profile.spider_type,profile.moffat_beta,profile.spike_energy_frac,
    ).astype(np.float64)
    phases = []
    for dy,dx in [(0,0),(0,1),(1,1)]:
        scene = np.zeros((n,n))
        scene[n//2+dy,n//2+dx] = 1
        blurred = fftconvolve(scene,model,mode='same').clip(min=0).astype(np.float32)
        old = legacy._downsample_flux_conserving(blurred,profile.cutout_px)
        width = output_scale / input_scale
        geometric_phase = (width - 1) / 2
        native_full = integrate_detector_pixels(blurred,width,(geometric_phase,geometric_phase))
        start = (n - profile.cutout_px) // 2
        new = native_full[start:start+profile.cutout_px,start:start+profile.cutout_px].astype(np.float32)
        phases.append({
            'input_phase': [dx,dy],
            'l1_full_fraction': float(abs(old-new).sum()),
            'old_peak':float(old.max()),
            'new_peak':float(new.max()),
            'old_sum':float(old.sum()),
            'new_sum':float(new.sum()),
        })
    report[band]=phases
print(json.dumps(report,indent=2))
