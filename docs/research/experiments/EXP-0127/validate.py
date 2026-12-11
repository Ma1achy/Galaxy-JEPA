"""Independent constant-emission and linear-profile checks for the candidate rules."""
import numpy as np
from scipy.special import erf
from unittest.mock import patch

import compare

q = np.array([0.0, 0.6, 3.0, 9.2, 11.1])
origin = np.stack((np.sqrt(q), np.zeros_like(q), np.zeros_like(q)), axis=-1)
direction = np.array([0.0, 0.0, 1.0])
zmax = np.sqrt(compare.R_MAX**2 - q)
unit_integral = np.sqrt(2*np.pi) * erf(zmax/np.sqrt(2)) * np.exp(-0.5*q)
constant_bands = np.array([1.1, 2.3])
slopes = np.array([0.09, -0.15])


def samples(table, phase, scale, origins, axis, z):
    return constant_bands + z[..., None] * slopes


with patch.object(compare, 'sample_along', side_effect=samples):
    reference, z, w, shape = compare.evaluate_gl(None, None, None, origin, direction, zmax, 80)
    exact = unit_integral[:, None]*constant_bands
    np.testing.assert_allclose(reference, exact, atol=2e-14, rtol=0)
    for n in (1, 2, 3, 4, 5, 9):
        for cdf in (False, True):
            got, *_ = compare.evaluate_gl(None, None, None, origin, direction, zmax, n, cdf)
            np.testing.assert_allclose(got, exact, atol=2e-14, rtol=0)
    for n in (2, 3, 5, 9):
        got, error = compare.evaluate_linear(None, None, None, origin, direction, zmax, n, z, w, shape)
        np.testing.assert_allclose(got, exact, atol=2e-14, rtol=0)
        np.testing.assert_allclose(error, 0, atol=1e-14, rtol=0)
print('Flat basis and linear profiles close exact transverse-weighted ray integrals.')
