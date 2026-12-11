"""Single-ray HII wall diagnostic, with the production wall shape and a smooth base Gaussian.

The Gaussian's whitened coordinate transverse to the observer is x. Its
longitudinal coordinate is t. The front normal projects to
sqrt(1-mu²) transverse and signed mu longitudinal. Warping, stochastic wisps, other
emission terms, opacity and neighbouring sources are absent.
"""
import itertools
import json
from math import inf, pi, sqrt

import numpy as np
from scipy.special import ndtr


def wall_gate(s):
    t = np.clip((s + .20) / .72, 0, 1)
    return t * t * (3 - 2 * t)


def wall_profile(s):
    return wall_gate(s) * np.exp(-.5 * ((s - .50) / .21) ** 2)


X = np.linspace(-6, 6, 481)
INTEGRATION = np.polynomial.legendre.leggauss(96)
GAUSSIAN_X = np.exp(-.5 * X**2)
FLOOR = 1e-16


def normal_pdf(z):
    return np.exp(-.5 * z**2) / sqrt(2 * pi)


def normal_span(lower, upper):
    return np.where(lower > 0, ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower))


def exact_wall_gate(transverse, mu, centre, sigma, cut):
    if mu == 0:
        return ndtr(-cut) * wall_gate(transverse)
    offset = (transverse + mu * centre + .20) / .72
    slope = mu * sigma / .72
    zero, one = -offset / slope, (1 - offset) / slope
    lo = np.maximum(np.minimum(zero, one), cut)
    hi = np.maximum(lo, np.maximum(zero, one))
    f_lo, f_hi = normal_pdf(lo), normal_pdf(hi)
    m0 = normal_span(lo, hi)
    m1 = f_lo - f_hi
    m2 = m0 + lo * f_lo - hi * f_hi
    m3 = (lo**2 + 2) * f_lo - (hi**2 + 2) * f_hi
    ramp = ((3 * offset**2 - 2 * offset**3) * m0
            + 6 * offset * slope * (1 - offset) * m1
            + 3 * slope**2 * (1 - 2 * offset) * m2
            - 2 * slope**3 * m3)
    saturated = ndtr(-np.maximum(one, cut)) if slope > 0 else normal_span(np.minimum(cut, one), one)
    return np.maximum(ramp + saturated, 0)


def run(mu, lower):
    transverse = X * sqrt(1 - mu**2)
    t_min = -10 if lower == -inf else lower
    node, weight = INTEGRATION
    bounds = [np.full_like(X, t_min), np.full_like(X, 10)]
    if mu != 0:
        low_break = (-.20 - transverse) / mu
        high_break = (.52 - transverse) / mu
        bounds[1:1] = [np.clip(np.minimum(low_break, high_break), t_min, 10),
                       np.clip(np.maximum(low_break, high_break), t_min, 10)]
    analytic = np.zeros_like(X)
    for lo, hi in zip(bounds, bounds[1:]):
        half = (hi - lo)[:, None] / 2
        t = lo[:, None] + half * (node[None, :] + 1)
        integrator = weight[None, :] * half * normal_pdf(t)
        analytic += (wall_profile(transverse[:, None] + mu * t) * integrator).sum(axis=1)
    analytic *= GAUSSIAN_X
    midpoint = GAUSSIAN_X * ndtr(-lower) * wall_profile(transverse)
    sigma = .21 / sqrt(.21**2 + mu**2)
    centre = mu * (.50 - transverse) / (.21**2 + mu**2)
    magnitude = sigma * np.exp(-.5 * (transverse - .50)**2 / (.21**2 + mu**2))
    # Product of two Gaussians gives the exact posterior before the wall gate.
    # Evaluate only the smoothstep at the mean of the clipped posterior.
    cut = (lower - centre) / sigma
    survival = ndtr(-cut)
    pdf = np.exp(-.5 * cut**2) / sqrt(2*pi)
    conditional_mean = centre + sigma * pdf / np.maximum(survival, FLOOR)
    approximation = GAUSSIAN_X * magnitude * survival * wall_gate(transverse + mu * conditional_mean)
    exact = GAUSSIAN_X * magnitude * exact_wall_gate(transverse, mu, centre, sigma, cut)
    np.testing.assert_allclose(exact, analytic, rtol=2e-8, atol=1e-12)
    if mu == 0:
        np.testing.assert_allclose(analytic, midpoint, atol=1e-13)
        np.testing.assert_allclose(analytic, approximation, atol=1e-13)
    weight_x = X[1] - X[0]
    baseline_flux = float(analytic.sum() * weight_x)
    result = {"mu": mu, "start": lower if np.isfinite(lower) else "external", "reference_integrated_x": baseline_flux}
    for label, profile in [("midpoint", midpoint), ("posterior_mean_gate", approximation), ("truncated_moments", exact)]:
        flux = float(profile.sum() * weight_x)
        error = float(np.abs(profile - analytic).sum() * weight_x)
        result[label] = {
            "integrated": flux,
            "absolute_l1": error,
            "integrated_ratio": flux / baseline_flux if baseline_flux > 0 else None,
            "relative_l1": error / baseline_flux if baseline_flux > 0 else None,
            "centroid_sigma": float((profile * X).sum() / profile.sum()) if flux > 0 else None,
        }
    result["reference_centroid_sigma"] = float((analytic * X).sum() / analytic.sum()) if baseline_flux > 0 else None
    return result


rows = [run(mu, start) for mu, start in itertools.product((-1, -.9, -.75, -.5, -.25, 0, .25, .5, .75, .9, 1), (-inf, -1, 0, 1))]
print(json.dumps(rows, indent=2, allow_nan=False))
