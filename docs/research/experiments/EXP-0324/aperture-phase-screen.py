"""Cheap aperture quadrature trial for the S6 compact star PSF."""
import json
from math import erf, pi, sqrt
from pathlib import Path
import numpy as np

from numpy.polynomial.legendre import leggauss

WIDTH = 256 / 144
RADIUS = 7.5
SOURCES = 12
nodes = (np.arange(SOURCES) + 0.5) / SOURCES - 0.5
phase = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2)
centres = np.arange(-5, 6) * WIDTH
x = (centres[None, :, None] - WIDTH * phase[:, None, None, 0])
y = (centres[None, None, :] - WIDTH * phase[:, None, None, 1])

def sample_kernel(n, rlim):
    abscissa, weight = leggauss(n)
    samples = np.zeros((len(phase), len(centres), len(centres)))
    for dx, wx in zip(abscissa, weight):
        for dy, wy in zip(abscissa, weight):
            r2 = (x + dx * WIDTH / 2)**2 + (y + dy * WIDTH / 2)**2
            r = np.sqrt(r2)
            u = np.clip((rlim-r)/(0.72*rlim), 0, 1)
            taper = (u*u*(3-2*u))**1.35
            psf = (1.82*np.exp(-0.96*r2) + 0.042/(1+0.36*r2)**2)*taper
            samples += psf * (wx * wy / 4)
    return samples

def metrics(estimate, target):
    flux = estimate.sum(axis=(1,2))
    reference_flux = target.sum(axis=(1,2))
    return dict(max_total_flux_fractional_error=float(np.max(np.abs(flux/reference_flux-1))),
                max_image_l1_fractional_error=float(np.max(np.abs(estimate-target).sum(axis=(1,2))/reference_flux)),
                phase_peak_to_peak_fraction=float(np.ptp(flux)/flux.mean()))

output = {}
for radius in [2.5, 4, RADIUS]:
    reference = sample_kernel(48, radius)
    output[str(radius)] = {str(order): metrics(sample_kernel(order, radius),reference)
                           for order in [1, 2, 3, 4, 8, 24]}
print(json.dumps(output, indent=2))
