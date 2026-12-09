"""Unit & physical invariant tests for multi-wavelength stellar+nebular+dust spectra."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from galaxy_jepa.splats.spectra import (
    DEFAULT_WAVELENGTH_GRID_UM,
    attenuation_curve_k_lambda,
    build_default_spectral_library,
    rbf_optical_depth,
)


@pytest.mark.unit
@pytest.mark.invariant
def test_default_spectral_library_nonnegative_and_miri_pah_active() -> None:
    lib = build_default_spectral_library()
    assert lib.wavelength_um.shape == (256,)
    assert lib.star_pca_basis.shape == (256, 4)
    assert lib.dust_basis.shape == (256, 4)

    log_amp = torch.tensor([2.0, 2.0])
    u_scores = torch.tensor([[1.0, -0.5, 0.0, 0.0], [-1.0, 0.5, 0.0, 0.0]])
    w_neb = torch.tensor([0.3, 0.0])

    e_star = lib.evaluate_star_spectra(log_amp, u_scores, w_neb)
    assert torch.isfinite(e_star).all()
    assert (e_star >= 0.0).all()

    # Dust emission MUST produce strong non-zero JWST MIRI 7.7 um PAH flux (single-MBB bug dead!)
    u_dust_pah = torch.tensor([[2.0, 0.0, -1.0, -2.0], [-2.0, -1.0, 0.0, 2.0]])
    e_dust = lib.evaluate_dust_spectra(log_amp, u_dust_pah)
    assert torch.isfinite(e_dust).all()
    assert (e_dust >= 0.0).all()

    idx_77 = int(np.argmin(np.abs(DEFAULT_WAVELENGTH_GRID_UM - 7.7)))
    idx_250 = int(np.argmin(np.abs(DEFAULT_WAVELENGTH_GRID_UM - 250.0)))
    assert float(e_dust[0, idx_77]) > 1e-3 * float(e_dust[0].max())
    assert float(e_dust[1, idx_250]) > float(e_dust[1, idx_77])


@pytest.mark.unit
@pytest.mark.invariant
def test_extinction_curve_normalised_and_features_present() -> None:
    lam = np.array([0.15, 0.2175, 0.4686, 0.55, 0.7480, 2.0, 9.7, 250.0])
    k = attenuation_curve_k_lambda(lam)
    assert isinstance(k, np.ndarray)
    # Normalised at V = 0.55 um
    assert float(k[3]) == pytest.approx(1.0, abs=1e-4)
    # UV extinction > optical > NIR transparency
    assert float(k[0]) > float(k[2]) > float(k[3]) > float(k[4]) > float(k[5])
    # 2175 A bump exceeds smooth baseline
    k_nobump = attenuation_curve_k_lambda(lam, uv_bump_strength=0.0)
    assert isinstance(k_nobump, np.ndarray)
    assert float(k[1]) > float(k_nobump[1]) + 0.1
    # 9.7 um silicate feature exceeds no-silicate baseline
    k_nosil = attenuation_curve_k_lambda(lam, silicate_strength=0.0)
    assert isinstance(k_nosil, np.ndarray)
    assert float(k[6]) > float(k_nosil[6]) + 0.05


@pytest.mark.unit
def test_galaxygs_rbf_optical_depth_smooth_and_positive() -> None:
    lam = torch.tensor([0.15, 0.47, 0.62, 0.75, 1.6, 3.6])
    v = torch.zeros((3, 6), requires_grad=True)
    tau = rbf_optical_depth(lam, v)
    assert tau.shape == (3, 6)
    assert (tau > 0.0).all()
    tau.sum().backward()
    assert v.grad is not None and torch.isfinite(v.grad).all()
