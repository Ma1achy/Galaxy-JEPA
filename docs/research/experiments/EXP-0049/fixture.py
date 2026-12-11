"""CPU fixture for the isolated H II wall, mirroring an f32 WGSL path.

The shader's texture-derived normal-direction warp and gate shift are frozen
along each test ray. The nonwall emission is held fixed. There is no opacity,
spectral tint, pillar geometry, SNR branch, or GPU work in this fixture.
"""
from itertools import product
import json
from math import sqrt, pi

import numpy as np
from scipy.special import ndtr

WALL_CENTRE = 0.50
WALL_WIDTH = 0.21
GATE_MIN = -0.20
GATE_WIDTH = 0.72
PDF_SCALE = 1.0 / sqrt(2.0 * pi)
F32_POSTERIOR_LIMIT = 7.0
F32_MIN_SLOPE = 1e-5
F32_FRONT_MIN = 1e-4


def smoothstep(z):
    u = np.clip(z, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def normal_survival_f32(z):
    """Compute the small normal tail directly instead of 1 - rounded erf."""
    z = np.asarray(z, dtype=np.float32)
    a = np.abs(z) * np.float32(1.0 / sqrt(2.0))
    t = np.float32(1.0) / (1.0 + np.float32(0.3275911) * a)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
              - 0.284496736) * t + 0.254829592) * t)
    tail = np.float32(0.5) * poly * np.exp(-np.minimum(a * a, 80.0))
    return np.where(z < 0.0, 1.0 - tail, np.where(z == 0.0, 0.5, tail))


def normal_span(lo, hi, survival):
    return np.where(lo > 0.0, survival(lo) - survival(hi),
                    survival(-hi) - survival(-lo))


def moments(lo, hi, survival):
    f_lo = PDF_SCALE * np.exp(-0.5 * lo**2)
    f_hi = PDF_SCALE * np.exp(-0.5 * hi**2)
    m0 = normal_span(lo, hi, survival)
    m1 = f_lo - f_hi
    m2 = m0 + lo * f_lo - hi * f_hi
    m3 = (lo**2 + 2.0) * f_lo - (hi**2 + 2.0) * f_hi
    return m0, m1, m2, m3


def wall_integral(s0, mu, cut, gate_shift, *, shader_shape=False):
    """Return (wall-weighted visible mass, visible unit-ray Gaussian mass)."""
    dtype = np.float32 if shader_shape else np.float64
    s0, mu, cut, gate_shift = map(lambda v: np.asarray(v, dtype=dtype),
                                  (s0, mu, cut, gate_shift))
    survival = normal_survival_f32 if shader_shape else lambda z: ndtr(-z)
    variance = WALL_WIDTH**2 + mu**2
    sigma = WALL_WIDTH / np.sqrt(variance)
    centre = mu * (WALL_CENTRE - s0) / variance
    posterior_cut = (cut - centre) / sigma
    s_centre = (WALL_WIDTH**2 * s0 + mu**2 * WALL_CENTRE) / variance
    offset = (s_centre + gate_shift - GATE_MIN) / GATE_WIDTH
    slope = mu * sigma / GATE_WIDTH
    use_ramp = np.abs(slope) > (F32_MIN_SLOPE if shader_shape else 0.0)
    safe_slope = np.where(use_ramp, slope, 1.0)
    zero, one = -offset / safe_slope, (1.0 - offset) / safe_slope

    lo = np.maximum(np.minimum(zero, one), posterior_cut)
    hi = np.maximum(lo, np.maximum(zero, one))
    if shader_shape:
        # Beyond this posterior range the omitted Gaussian weight is < 3e-12.
        lo = np.clip(lo, -F32_POSTERIOR_LIMIT, F32_POSTERIOR_LIMIT)
        hi = np.clip(hi, -F32_POSTERIOR_LIMIT, F32_POSTERIOR_LIMIT)
    m0, m1, m2, m3 = moments(lo, hi, survival)
    ramp = ((3.0 * offset**2 - 2.0 * offset**3) * m0
            + 6.0 * offset * slope * (1.0 - offset) * m1
            + 3.0 * slope**2 * (1.0 - 2.0 * offset) * m2
            - 2.0 * slope**3 * m3)
    saturated = np.where(slope > 0.0, survival(np.maximum(one, posterior_cut)),
                         normal_span(np.minimum(posterior_cut, one), one, survival))
    posterior_mass = survival(posterior_cut)
    gated_mass = np.where(use_ramp, ramp + saturated, posterior_mass * smoothstep(offset))
    if shader_shape:
        gated_mass = np.clip(gated_mass, 0.0, posterior_mass)

    wall = sigma * np.exp(-0.5 * (s0 - WALL_CENTRE)**2 / variance) * gated_mass
    front = survival(cut)
    if shader_shape:
        # Widget equivalent: ratio used only when the existing raster path
        # retains the ray. A clamped total also contains tail CDF error.
        wall = np.where(front > F32_FRONT_MIN, np.clip(wall, 0.0, front), 0.0)
    return wall, front


def quad_wall(s0, mu, cut, gate_shift):
    """Independent positive 80-point quadrature per exact gate interval."""
    s0, mu, cut, gate_shift = np.broadcast_arrays(s0, mu, cut, gate_shift)
    lo = np.clip(cut, -12.0, 12.0)
    hi = np.full_like(lo, 12.0)
    safe_mu = np.where(mu != 0.0, mu, 1.0)
    zero = (GATE_MIN - s0 - gate_shift) / safe_mu
    one = (GATE_MIN + GATE_WIDTH - s0 - gate_shift) / safe_mu
    zero, one = np.clip(np.minimum(zero, one), lo, hi), np.clip(np.maximum(zero, one), lo, hi)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    result = np.zeros_like(lo)
    for a, b in ((lo, zero), (zero, one), (one, hi)):
        half = 0.5 * (b - a)
        z = half[..., None] * nodes + 0.5 * (b + a)[..., None]
        s = s0[..., None] + mu[..., None] * z
        density = PDF_SCALE * np.exp(-0.5 * (z**2 + ((s - WALL_CENTRE) / WALL_WIDTH)**2))
        gate = smoothstep((s + gate_shift[..., None] - GATE_MIN) / GATE_WIDTH)
        result += half * np.sum(weights * density * gate, axis=-1)
    return result


def sweep_numerics():
    rng = np.random.default_rng(4454)
    n = 500_000
    mu = rng.uniform(-1.0, 1.0, n)
    # Force difficult near-parallel cases alongside the ordinary orientation mix.
    mu[:10_000] = rng.uniform(-1e-4, 1e-4, 10_000)
    s0 = rng.uniform(-4.5, 4.5, n)
    cut = rng.uniform(-12.0, 5.0, n)
    gate = rng.uniform(-0.21, 0.21, n)
    exact, front = wall_integral(s0, mu, cut, gate)
    f32, f32_front = wall_integral(s0, mu, cut, gate, shader_shape=True)
    keep = (front > F32_FRONT_MIN) & (f32_front > F32_FRONT_MIN)
    oracle = quad_wall(s0[:20_000], mu[:20_000], cut[:20_000], gate[:20_000])
    np.testing.assert_allclose(exact[:20_000], oracle, rtol=3e-8, atol=2e-12)
    errors = np.abs(exact[keep] - f32[keep])
    norm_errors = np.abs(exact[keep] / front[keep] - f32[keep] / f32_front[keep])
    assert np.isfinite(f32).all()
    assert ((f32 <= f32_front) & (f32 >= 0.0)).all()
    significant = keep & (exact > 1e-4)
    return {
        "samples": n,
        "oracle_rows": len(oracle),
        "retained": int(keep.sum()),
        "oracle_max_absolute_error": float(np.max(np.abs(exact[:len(oracle)] - oracle))),
        "maximum_wall_integral_error": float(np.max(errors)),
        "p99_wall_integral_error": float(np.quantile(errors, .99)),
        "maximum_relative_error_for_wall_integral_gt_1e_4":
            float(np.max(np.abs(exact[significant] - f32[significant]) / exact[significant])),
        "maximum_conditional_wall_factor_error": float(np.max(norm_errors)),
        "p99_conditional_wall_factor_error": float(np.quantile(norm_errors, .99)),
        "front_threshold_disagreements": int(count_disagreements(front, f32_front)),
    }


def count_disagreements(front, f32_front):
    return np.count_nonzero((front > F32_FRONT_MIN) != (f32_front > F32_FRONT_MIN))


def scene_sensitivity():
    # With other emission frozen, the isolated nonwall baseline is 0.8
    # of the unit Gaussian and wall gain matches splat-types.wgsl. A single
    # intrinsic normalization sets outward, optically thin emitted flux to 1
    # before any viewport taper/clipping. It is independent of view and is
    # shared by both methods, so projected variation is an integration error.
    gain = 1.02
    pedestal = 0.80
    intrinsic = float(wall_integral(0.0, 1.0, -12.0, 0.0)[0])
    scale = 1.0 / (pedestal + gain * intrinsic)
    grid = np.linspace(-4.5, 4.5, 301)
    y, x = np.meshgrid(grid, grid, indexing="ij")
    q = x*x + y*y
    env = np.exp(-0.5*q) / (2.0*pi)
    pixels_area = (grid[1] - grid[0])**2

    rows = []
    for mu, cut, qmax in product((-1, -.9, -.75, -.5, -.25, 0, .25, .5, .75, .9, 1),
                                 (-12.0, -1.0, 0.0, 1.0, 2.0),
                                 (None, 7.5, 14.0)):
        s0 = x * sqrt(1.0 - mu*mu)
        integ, front = wall_integral(s0, mu, cut, 0.0)
        front = float(front)
        w_mid = np.exp(-0.5 * ((s0 - WALL_CENTRE) / WALL_WIDTH)**2)
        w_mid *= smoothstep((s0 - GATE_MIN) / GATE_WIDTH) * front
        taper = 1.0 if qmax is None else 1.0 - smoothstep((q - 0.72*qmax) / (0.28*qmax))
        weight = env * taper * scale
        exact = weight * (pedestal * front + gain * integ)
        midpoint = weight * (pedestal * front + gain * w_mid)
        flux = exact.sum() * pixels_area
        mid_flux = midpoint.sum() * pixels_area
        dx = np.abs(midpoint - exact).sum() * pixels_area
        cen = float((exact*x).sum() / exact.sum())
        cen_mid = float((midpoint*x).sum() / midpoint.sum())
        rows.append({
            "mu": mu, "z_min": cut, "qmax": qmax,
            "intrinsic_wall_fraction": gain * intrinsic * scale,
            "visible_wall_fraction_of_exact": float(((weight * gain * integ).sum() * pixels_area) / flux),
            "exact_full_emission": float(flux), "midpoint_full_emission": float(mid_flux),
            "full_emission_relative_l1": float(dx / flux),
            "full_emission_absolute_l1_relative_to_unclipped_intrinsic": float(dx),
            "full_emission_centroid_error_transverse_sigma": abs(cen_mid - cen),
        })
    return rows


if __name__ == "__main__":
    print(json.dumps({"numerics": sweep_numerics(), "sensitivity": scene_sensitivity()}, indent=2))
