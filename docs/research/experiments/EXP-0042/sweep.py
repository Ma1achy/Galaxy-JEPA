"""Analytic attenuation of a Gaussian emitter embedded in a Gaussian dust column."""

import itertools
import json
from math import exp, expm1, inf, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

WIDTH_RATIOS = (0.125, 0.25, 0.5, 1, 2, 4, 8)
DEPTH_OFFSETS = (-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4)
TOTAL_TAUS = (0.1, 1, 3, 10, 30)
OBSERVERS = (-inf, -1, 0)
NODES = {count: np.polynomial.legendre.leggauss(count) for count in (3, 5, 9)}


def transmission(z, observer, total_tau):
    """Transmission from z toward a finite observer, in dust scale lengths."""
    if observer > 0:
        column = ndtr(-observer) - ndtr(-z)
    else:
        column = ndtr(z) - ndtr(observer)
    return np.exp(-total_tau * column)


def reference(width, offset, observer, tau):
    """Integrate ordinary Gaussian emission in its standardised ray coordinate."""
    lower = max(-12, (observer - offset) / width)
    if lower >= 12:
        return float(transmission(max(observer, offset), observer, tau))
    kernel = lambda u: exp(-0.5 * u * u) * float(transmission(offset + width * u, observer, tau)) / sqrt(2 * pi)
    value, _ = quad(kernel, lower, 12, epsabs=2e-14, epsrel=2e-11, limit=120)
    return value / ndtr(-lower)


def quadrature(width, offset, observer, tau, count, split):
    """Integrate in the emitter cumulative tail variable; no inverse outside (0,1)."""
    tail_mass = ndtr((offset - observer) / width)
    breaks = [0., 1.]
    if split and tail_mass > 0:
        # Split around the part of the foreground CDF with a steep gradient.
        breaks += [float(ndtr((offset - z) / width) / tail_mass)
                   for z in (-2.0, 0.0, 2.0) if z > observer]
    if tail_mass == 0:
        return 1.
    knots = sorted({t for t in breaks if 0 <= t <= 1})
    nodes, weights = NODES[count]
    result = 0.
    for lo, hi in zip(knots, knots[1:]):
        half = (hi - lo) / 2
        p = (lo + half + nodes * half) * tail_mass
        z = offset - width * ndtri(p)
        result += half * np.dot(weights, transmission(z, observer, tau))
    return float(result)


records = []
for width, offset, tau, observer in itertools.product(WIDTH_RATIOS, DEPTH_OFFSETS, TOTAL_TAUS, OBSERVERS):
    ray_mass = ndtr((offset - observer) / width)
    if ray_mass < 1e-7:
        continue
    truth = reference(width, offset, observer, tau)
    dust_mass = ndtr(-observer)
    tau_visible = tau * dust_mass
    if width == 1 and offset == 0:
        analytic = -expm1(-tau_visible) / tau_visible
        assert abs(truth - analytic) < 1e-11
    predictions = {
        "centre_order_dust_first_tie": float(exp(-tau_visible) if offset >= 0 else 1),
        "centre_order_light_first_tie": float(exp(-tau_visible) if offset > 0 else 1),
        "emitter_centre": float(transmission(max(observer, offset), observer, tau)),
        "global_gl3": quadrature(width, offset, observer, tau, 3, False),
        "global_gl5": quadrature(width, offset, observer, tau, 5, False),
        "global_gl9": quadrature(width, offset, observer, tau, 9, False),
        "dust_split_gl3": quadrature(width, offset, observer, tau, 3, True),
        "dust_split_gl5": quadrature(width, offset, observer, tau, 5, True),
    }
    records.append({
        "width_ratio": width, "emitter_offset": offset, "tau": tau,
        "observer": observer if np.isfinite(observer) else "external",
        "unattenuated_visible_fraction": float(ray_mass),
        "reference": truth, **predictions,
    })

report = {}
for name in predictions:
    all_errors = [abs(r[name] - r["reference"]) for r in records]
    worst = records[int(np.argmax(all_errors))]
    report[name] = {
        "mean_abs": float(np.mean(all_errors)),
        "p95_abs": float(np.percentile(all_errors, 95)),
        "max_abs": max(all_errors),
        "worst": {key: worst[key] for key in ("width_ratio", "emitter_offset", "tau", "observer")},
    }
print(json.dumps({"cases": len(records), "summary": report, "records": records}, indent=2, allow_nan=False))
