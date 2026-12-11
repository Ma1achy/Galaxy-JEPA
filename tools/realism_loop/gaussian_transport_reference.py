"""Float64 oracles for Gaussian ray columns and co-spatial pure absorption.

These small analytic cases are independent of the frozen realism evaluation.
Distances and Gaussian scales use the same physical length unit. The peak
extinction coefficient uses its reciprocal, so optical depth is dimensionless.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc, ndtr


def gaussian_ray_optical_depth(
    origin: np.ndarray,
    direction: np.ndarray,
    centre: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    peak_extinction: float,
    start: float = 0.0,
    stop: float = math.inf,
) -> np.ndarray:
    """Integrate one Gaussian along rays with broadcastable origin and direction.

    Rotation maps local Gaussian axes to world coordinates. Ray bounds are
    signed distances from the origin, and the direction is normalised here.
    """
    axes = np.asarray(scale, dtype=np.float64)
    if np.any(axes <= 0.0) or peak_extinction < 0.0 or start > stop:
        raise ValueError("Scales must be positive, with non-negative opacity and ordered bounds")

    rays = np.asarray(direction, dtype=np.float64)
    lengths = np.linalg.norm(rays, axis=-1, keepdims=True)
    if np.any(lengths == 0.0):
        raise ValueError("Ray directions must have nonzero length")

    local_origin = ((np.asarray(origin, dtype=np.float64) - centre) @ rotation) / axes
    local_direction = ((rays / lengths) @ rotation) / axes
    rate = np.linalg.norm(local_direction, axis=-1)
    unit_local = local_direction / rate[..., None]
    along = np.sum(local_origin * unit_local, axis=-1)
    closest = local_origin - along[..., None] * unit_local
    peak = peak_extinction * np.exp(-0.5 * np.sum(closest * closest, axis=-1))

    lo = along + start * rate
    hi = along + stop * rate
    # Use the survival-function difference for positive tails to avoid subtracting
    # two values that both round to one.
    cdf_span = np.where(lo > 0.0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    return (peak * math.sqrt(2.0 * math.pi) / rate) * cdf_span


def mixed_emission_transmission(optical_depth: np.ndarray) -> np.ndarray:
    """Fraction of unattenuated intensity for emissivity proportional to opacity."""
    tau = np.asarray(optical_depth, dtype=np.float64)
    if np.any(tau < 0.0):
        raise ValueError("Optical depths must be non-negative")
    return np.divide(-np.expm1(-tau), tau, out=np.ones_like(tau), where=tau != 0.0)


def first_interaction_fractions(
    optical_depth: np.ndarray, albedo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return direct escape, absorption and scattering along an ordered ray.

    Inputs broadcast to an array with the layer on the last axis. Albedo
    is the scattering fraction of extinction in that layer. Scattered power
    is a separate ledger entry, since its fate requires further transport.
    """
    tau, omega = np.broadcast_arrays(
        np.asarray(optical_depth, dtype=np.float64), np.asarray(albedo, dtype=np.float64),
    )
    if tau.ndim == 0 or tau.shape[-1] == 0:
        raise ValueError("At least one layer is required")
    if not np.isfinite(tau).all() or np.any(tau < 0.0):
        raise ValueError("Layer optical depths must be finite and non-negative")
    if not np.isfinite(omega).all() or np.any((omega < 0.0) | (omega > 1.0)):
        raise ValueError("Layer albedos must belong to [0, 1]")

    cumulative_tau = np.cumsum(tau, axis=-1)
    incident = np.exp(-np.concatenate(
        (np.zeros_like(tau[..., :1]), cumulative_tau[..., :-1]), axis=-1,
    ))
    removed = incident * -np.expm1(-tau)
    return np.exp(-cumulative_tau[..., -1]), removed * (1.0 - omega), removed * omega


def projected_gaussian_taper_moments(q_max: float, inner_fraction: float = 0.72) -> tuple[float, float]:
    """Return mass fraction and normalised radial second moment of a tapered Gaussian.

    The projected Gaussian has unit variance in whitened coordinates and
    q is squared radius there. The smooth taper rolls off from
    inner_fraction * q_max to q_max. The untapered radial moment is 2.
    """
    if not math.isfinite(q_max) or q_max <= 0.0 or not 0.0 <= inner_fraction <= 1.0:
        raise ValueError("Expected positive finite support and a taper fraction in [0, 1]")

    q_inner = inner_fraction * q_max

    def prof(q: float) -> float:
        t = 1.0 if q <= q_inner else (q_max - q) / (q_max - q_inner)
        return 0.5 * math.exp(-0.5 * q) * t * t * (3.0 - 2.0 * t)

    mass = -math.expm1(-0.5 * q_inner)
    second = 2.0 * float(gammainc(2.0, 0.5 * q_inner))
    # Beyond q=160, even the total untapered tail is below 2e-35 of unit flux.
    # Keep the quadrature on the interval that contains the exponential bulk.
    tail_end = min(q_max, 160.0)
    if q_inner < tail_end:
        tail_mass, _ = quad(prof, q_inner, tail_end, epsabs=1e-13)
        tail_second, _ = quad(lambda q: q * prof(q), q_inner, tail_end, epsabs=1e-13)
        mass += tail_mass
        second += tail_second
    return mass, second / mass
