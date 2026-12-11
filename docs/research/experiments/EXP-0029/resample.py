"""Measure numerical PSF centering in the coarse camera grids."""
from dataclasses import replace
import inspect
import json

import numpy as np

from tools.realism_loop import forward_model as model
from tools.realism_loop.detector_psf_reference import integrate_detector_pixels

source = inspect.getsource(model.compute_fourier_pupil_psf)
a = source.index("        if oversamp > 1:")
b = source.index("\n        s_m =", a)
variant_source = source[:a] + """        if oversamp > 1:
            psf_m = integrate_detector_pixels(psf_m, float(oversamp))
""" + source[b:]
namespace = dict(vars(model), integrate_detector_pixels=integrate_detector_pixels)
exec(compile(variant_source, "<centred PSF cell-overlap variant>", "exec"), namespace)
centred = namespace["compute_fourier_pupil_psf"]

bands = model.load_band_specs()
configurations = [
    ("sdss_r_effective", "sdss.r", "4vane_0deg", .198, 1.2),
    ("sdss_r_diffraction", "sdss.r", "4vane_0deg", .198, 0.0),
    ("acs_f814w_native", "hst.acs.f814w", "4vane_45deg_airy", .05, 0.0),
    ("acs_f814w_supersampled", "hst.acs.f814w", "4vane_45deg_airy", .025, 0.0),
]

def summarise(psf, step):
    n = len(psf)
    axis = np.arange(n) - n // 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    r = np.hypot(x, y) * step
    return {
        "total": float(psf.sum()),
        "centroid_pixels": [float((psf * axis[:, None]).sum()), float((psf * axis[None, :]).sum())],
        "central_peak": float(psf[n // 2, n // 2]),
        "EE_half_arcsec": float(psf[r <= .5].sum()),
    }

results = {}
for name, band, spider, step, seeing in configurations:
    pupil = replace(model.PUPIL_SPECS_BY_SPIDER[spider], wavefront_rms_nm=0.0, seeing_fwhm_arcsec=seeing)
    lam = bands[band]["effective_wavelength_um"]
    rows = {}
    for label, calculate in [("legacy", model.compute_fourier_pupil_psf), ("overlap", centred)]:
        for n in (256, 512, 1024):
            psf, fwhm, _ = calculate(pupil, lam, angular_step_arcsec=step, grid_size=n, num_sub_lambdas=5)
            row = summarise(psf, step)
            row["fwhm_arcsec"] = fwhm
            rows[f"{label}_{n}"] = row
    results[name] = rows
print(json.dumps(results, indent=2))
