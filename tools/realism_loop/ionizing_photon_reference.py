"""Pure-absorption reference for an ionizing photon budget on ordered 3D rays."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .gaussian_transport_reference import first_interaction_fractions


@dataclass(frozen=True)
class IonizingPhotonBudget:
    """Photon rates in s⁻¹ at the birth cloud, receiving segments and ray exits."""

    birth_gas: float
    birth_dust: float
    diffuse_gas: np.ndarray
    diffuse_dust: np.ndarray
    escaped: np.ndarray


def trace_ionizing_photons(
    photon_rate: float,
    ray_weights: np.ndarray,
    gas_optical_depth: np.ndarray,
    dust_optical_depth: np.ndarray,
    *,
    birth_gas_fraction: float,
    birth_dust_fraction: float,
) -> IonizingPhotonBudget:
    """Trace a single incident photon group through ordered absorbing layers.

    Ray weights partition the photons leaving the birth cloud and must sum
    to one within an absolute tolerance of 1e-12, with each weight at most one. Depth arrays
    have shape (ray, segment), with segments ordered outward from that cloud.
    Gas and dust absorption coefficients may vary between segments, with a
    constant gas-to-dust absorption ratio within each one. The caller owns
    the mapping from ray segments to physical receiver cells. This reference
    uses supplied opacities and stops at absorption or escape.
    """
    if not math.isfinite(photon_rate) or photon_rate < 0:
        raise ValueError("Photon rate must be finite and non-negative")
    birth_total = birth_gas_fraction + birth_dust_fraction
    if not math.isfinite(birth_total) or min(birth_gas_fraction, birth_dust_fraction) < 0 or birth_total > 1:
        raise ValueError("Birth-cloud absorption fractions must be non-negative and sum to at most one")

    if any(np.iscomplexobj(values) for values in (ray_weights, gas_optical_depth, dust_optical_depth)):
        raise ValueError("Weights and optical depths must be real")
    gas = np.asarray(gas_optical_depth, dtype=np.float64)
    dust = np.asarray(dust_optical_depth, dtype=np.float64)
    weights = np.asarray(ray_weights, dtype=np.float64)
    if gas.ndim != 2 or not gas.size or dust.shape != gas.shape or weights.shape != (gas.shape[0],):
        raise ValueError("Expected matching nonempty (ray, segment) depths and one weight per ray")
    if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)) or not math.isclose(
        float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12,
    ):
        raise ValueError("Ray weights must be within [0, 1] and sum to one")
    if not np.isfinite(gas).all() or not np.isfinite(dust).all() or np.any(gas < 0) or np.any(dust < 0):
        raise ValueError("Gas and dust optical depths must be finite and non-negative")

    try:
        with np.errstate(over="raise", under="ignore"):
            tau = gas + dust
            outgoing_fraction, removed_fraction, _ = first_interaction_fractions(tau, 0.0)
    except FloatingPointError as error:
        raise ValueError("Combined optical depth must remain finite along each ray") from error
    with np.errstate(under="ignore"):
        into_rays = photon_rate * (1 - birth_total) * weights
        removed = removed_fraction * into_rays[:, None]
        gas_fraction = np.divide(gas, tau, out=np.zeros_like(tau), where=tau > 0)
        dust_fraction = np.divide(dust, tau, out=np.zeros_like(tau), where=tau > 0)
        return IonizingPhotonBudget(
            birth_gas=photon_rate * birth_gas_fraction,
            birth_dust=photon_rate * birth_dust_fraction,
            diffuse_gas=removed * gas_fraction,
            diffuse_dust=removed * dust_fraction,
            escaped=into_rays * outgoing_fraction,
        )
