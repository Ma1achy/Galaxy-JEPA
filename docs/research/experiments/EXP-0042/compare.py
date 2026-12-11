"""Audit centre-order and test finite standardized-ray quadrature on the paired matrix."""
import argparse
from pathlib import Path
import json
import math
import time

import numpy as np
from scipy.special import ndtr

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('sweep_results', type=Path, help='Full output from sweep.py')
parser.add_argument('audit_output', type=Path)
args = parser.parse_args()
rows = json.loads(args.sweep_results.read_text())["records"]
rules = {n: np.polynomial.legendre.leggauss(n) for n in (3, 5, 9)}


def span_fraction(lo, hi):
    if lo >= 0:
        return ndtr(-lo) - ndtr(-hi)
    return ndtr(hi) - ndtr(lo)


def direct_rule(row, count, emitter_breaks, dust_breaks, exact_mass, adaptive_tail=False):
    obs = -math.inf if row["observer"] == "external" else row["observer"]
    width, offset, tau = row["width_ratio"], row["emitter_offset"], row["tau"]
    u_lo = max(-8.0, (obs - offset) / width)
    u_hi = 8.0
    knots = [u_lo, u_hi]
    knots.extend(u for u in emitter_breaks if u_lo < u < u_hi)
    knots.extend((z - offset) / width for z in dust_breaks if u_lo < (z - offset) / width < u_hi)
    if adaptive_tail and u_lo > 1.0:
        knots.extend(u_lo + shift / u_lo for shift in (1., 3., 6.) if u_lo + shift / u_lo < u_hi)
    knots = sorted(set(knots))
    nodes, weights = rules[count]
    numerator = 0.
    denominator = 0.
    for lo, hi in zip(knots, knots[1:]):
        half = (hi - lo) / 2
        u = (hi + lo) / 2 + nodes * half
        z = offset + width * u
        column = ndtr(-obs) - ndtr(-z) if obs > 0 else ndtr(z) - ndtr(obs)
        cloudy = np.exp(-tau * column)
        w = weights * np.exp(-0.5 * u * u)
        normal = w.sum()
        q = w @ cloudy
        if exact_mass:
            mass = span_fraction(lo, hi)
            numerator += q / normal * mass
            denominator += mass
        else:
            numerator += q * half
            denominator += normal * half
    return numerator / denominator, (len(knots) - 1) * count


def summarize(label, preds, count=None):
    truth = np.array([r["reference"] for r in rows])
    mass = np.array([r["unattenuated_visible_fraction"] for r in rows])
    x = np.array(preds)
    err = abs(x - truth)
    werr = err * mass
    result = dict(
        conditional_abs_mean=float(np.mean(err)), conditional_abs_p95=float(np.percentile(err, 95)),
        conditional_abs_max=float(np.max(err)), absolute_flux_p95_per_emitter=float(np.percentile(werr, 95)),
        absolute_flux_max_per_emitter=float(np.max(werr)),
        worst={k: rows[int(np.argmax(err))][k] for k in ("width_ratio", "emitter_offset", "tau", "observer")},
    )
    if count is not None:
        result.update(sample_count_mean=float(np.mean(count)), sample_count_max=int(np.max(count)))
    print(label, result)
    return result


out = {}
for key in ("centre_order_dust_first_tie", "centre_order_light_first_tie", "emitter_centre", "dust_split_gl3", "dust_split_gl5"):
    out[key] = summarize(key, [r[key] for r in rows])
t0 = time.perf_counter()
for name, points, emitter, dust, exact_mass, adaptive_tail in [
    ("zGL3_emitter_2_dust_2", 3, (-2., 0., 2.), (-2., 0., 2.), True, False),
    ("zGL5_emitter_2_dust_2", 5, (-2., 0., 2.), (-2., 0., 2.), True, False),
    ("zGL5_emitter_3_dust_2", 5, (-3., -1., 1., 3.), (-2., 0., 2.), True, False),
    ("zGL5_emitter_2_dust_2_numeric_norm", 5, (-2., 0., 2.), (-2., 0., 2.), False, False),
    ("zGL5_emitter_2_no_dust_split", 5, (-2., 0., 2.), (), True, False),
    ("zGL9_emitter_2_no_dust_split", 9, (-2., 0., 2.), (), True, False),
    ("zGL5_emitter_3_dust_2_tail", 5, (-3., -1., 1., 3.), (-2., 0., 2.), True, True),
    ("zGL5_emitter_2_dust_2_tail", 5, (-2., 0., 2.), (-2., 0., 2.), True, True),
]:
    pred, visits = zip(*(direct_rule(r, points, emitter, dust, exact_mass, adaptive_tail) for r in rows), strict=True)
    out[name] = summarize(name, pred, visits)
print("direct rules CPU s", time.perf_counter()-t0)
args.audit_output.write_text(json.dumps(out, indent=2)+"\n")
