"""Ground truth from exact area geometry and the analytic Gaussian integral."""
import json

import numpy as np
from scipy.special import ndtr

from tools.realism_loop.detector_psf_reference import integrate_detector_pixels


def overlap_matrix(input_size, stride, shift):
    # Detector pixel centres are at k*stride+shift. Each fine sample stores
    # integrated cell flux, and the two closed intervals intersect geometrically.
    fine = np.arange(input_size, dtype=np.float64) - input_size // 2
    coarse = fine * stride + shift
    right = np.minimum((coarse + stride / 2)[:, None], (fine + .5)[None, :])
    left = np.maximum((coarse - stride / 2)[:, None], (fine - .5)[None, :])
    return np.maximum(right - left, 0)


rng = np.random.default_rng(32078)
rows = []
for ny,nx in [(11,10),(10,11),(13,13)]:
    fine_flux = rng.random((ny,nx))
    fine_flux /= fine_flux.sum()
    for stride in [1.0,1.5,2.0,3.0,8.0]:
        for x,y in [(0.0,0.0),(.117,-.193),(-.499,.377),(4.925,-2.037)]:
            expected = overlap_matrix(ny,stride,y) @ fine_flux @ overlap_matrix(nx,stride,x).T
            actual = integrate_detector_pixels(fine_flux,stride,(x,y))
            error = float(np.max(np.abs(expected-actual)))
            assert error < 3e-15
            rows.append(error)

# Gaussian widths below and above one detector pixel, both phase and
# symmetry, fine cells constructed exactly from Gaussian CDF differences.
gaussian_rows = []
n = 513
coordinate = np.arange(n, dtype=np.float64) - n // 2
for sigma_px in [.3,.7,1.4]:
    for phase_x,phase_y in [(0.,0.),(.1,.25),(-.47,.31)]:
        for stride in [3.,8.,16.,32.]:
            fine_sigma = sigma_px * stride
            def exact_flux(pixel_centers, width, phase):
                edges = (pixel_centers + phase * stride) / fine_sigma
                half = width / (2 * fine_sigma)
                return ndtr(edges + half) - ndtr(edges - half)
            fine = exact_flux(coordinate,1.,0.)
            psf = np.outer(fine,fine)
            actual = integrate_detector_pixels(psf,stride,(phase_x*stride,phase_y*stride))
            # Stamp wraps no flux. Compare the known fraction input grid has
            # integrated, and the exact continuous result within common bounds.
            e_y = exact_flux(coordinate*stride,stride,phase_y)
            e_x = exact_flux(coordinate*stride,stride,phase_x)
            expected = np.outer(e_y,e_x)
            l1 = float(abs(expected-actual).sum())
            assert abs(float(actual.sum()) - float(psf.sum())) < 3e-15
            if phase_x == phase_y == 0:
                np.testing.assert_allclose(actual,actual[::-1,::-1],atol=2e-15,rtol=0)
            gaussian_rows.append({'sigma_px':sigma_px,'phase_xy':[phase_x,phase_y],'stride':stride,'l1':l1})

edge = np.zeros((5,5))
edge[2,2] = 1.
assert integrate_detector_pixels(edge,1.,(2.5,0.)).sum() == 0.5
assert integrate_detector_pixels(edge,2.,(1.,1.))[1:3,1:3].sum() == 1.
print(json.dumps({'interval_oracle_cases':len(rows),'max_abs_error':max(rows),
                  'edge_flux':.5,'gaussian':gaussian_rows},indent=2))
