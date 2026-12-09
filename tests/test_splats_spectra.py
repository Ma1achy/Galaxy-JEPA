"""Unit & physical sanity tests for FSPS v3.2 + Draine & Li (2007) template SED engine."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from galaxy_jepa.splats.spectra import (
    BAND_LUT_TOTAL_VEC4S,
    attenuation_curve_k_lambda,
    build_default_spectral_library,
    rbf_optical_depth,
)


@pytest.mark.unit
@pytest.mark.invariant
def test_baked_fsps_and_dl07_provenance_and_monotone_sdss_colours() -> None:
    lib = build_default_spectral_library()
    assert "FSPS v3.2" in lib.provenance["stellar_library"]
    assert "Draine & Li (2007" in lib.provenance["dust_library"]
    sha = lib.provenance["sha256"]
    assert len(sha["ssp_data_continuum_fsps_v3.2_lgmet_age.h5"]) == 64
    assert len(sha["DL07spec.tgz"]) == 64

    # Sanity check: rest-frame SDSS (g - r)_AB increases with stellar age from 10 Myr to 12 Gyr
    g_z0 = np.asarray(lib.bands["sdss.g"]["star_cont_by_z"][0], dtype=np.float64)
    r_z0 = np.asarray(lib.bands["sdss.r"]["star_cont_by_z"][0], dtype=np.float64)
    # Rest-frame r-band continuum is normalised to 1.0 across all ages and metallicities
    np.testing.assert_allclose(r_z0, 1.0, atol=1e-5)

    g_minus_r = -2.5 * np.log10(np.maximum(g_z0, 1e-12) / np.maximum(r_z0, 1e-12))
    idx_young = int(np.argmin(np.abs(lib.log10_age_yr - 7.0)))  # 10 Myr
    idx_mid = int(np.argmin(np.abs(lib.log10_age_yr - 9.1)))  # 1.25 Gyr
    idx_old = int(np.argmin(np.abs(lib.log10_age_yr - 10.0)))  # 10 Gyr

    for iz in range(len(lib.log10_z_solar)):
        assert g_minus_r[iz, idx_young] < 0.10
        assert g_minus_r[iz, idx_young] < g_minus_r[iz, idx_mid] < g_minus_r[iz, idx_old]
    iz_sol = int(np.argmin(np.abs(lib.log10_z_solar - 0.0)))
    assert 0.70 < float(g_minus_r[iz_sol, idx_old]) < 0.88


@pytest.mark.unit
@pytest.mark.invariant
def test_band_lut_inverse_square_distance_and_dl07_pah_vs_fir() -> None:
    lib = build_default_spectral_library()
    lut_100, _ = lib.compile_band_lut(
        ("sdss.i", "sdss.r", "sdss.g"),
        (0.748, 0.6166, 0.4686),
        distance_mpc=100.0,
        redshift_z=0.0,
    )
    lut_200, _ = lib.compile_band_lut(
        ("sdss.i", "sdss.r", "sdss.g"),
        (0.748, 0.6166, 0.4686),
        distance_mpc=200.0,
        redshift_z=0.0,
    )
    assert lut_100.shape == (BAND_LUT_TOTAL_VEC4S, 4)

    log_amp = torch.tensor([3.0, 3.0])
    u_star = torch.tensor([[6.8, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]])
    f_neb = torch.tensor([0.8, 0.0])
    is_dust = torch.tensor([False, False])

    f100 = lib.evaluate_lut_torch(lut_100, log_amp, u_star, f_neb, is_dust)
    f200 = lib.evaluate_lut_torch(lut_200, log_amp, u_star, f_neb, is_dust)
    torch.testing.assert_close(f100, f200 * 4.0, rtol=1e-5, atol=1e-5)

    # Young star has higher g/i flux ratio than 10 Gyr old star
    assert float(f100[0, 2] / f100[0, 0]) > float(f100[1, 2] / f100[1, 0]) * 2.5

    # DL07 dust: higher q_PAH boosts JWST MIRI 7.7 um relative to 250 um cold continuum
    lut_ir, _ = lib.compile_band_lut(
        ("herschel.spire.psw", "jwst.miri.f2100w", "jwst.miri.f770w"),
        (250.0, 20.795, 7.6393),
        distance_mpc=100.0,
        redshift_z=0.0,
    )
    u_dust = torch.tensor([[0.0458, 0.3, 0.0, 0.0], [0.0047, 0.3, 0.0, 0.0]])
    gamma_pdr = torch.tensor([0.1, 0.1])
    f_ir = lib.evaluate_lut_torch(lut_ir, log_amp, u_dust, gamma_pdr, torch.tensor([True, True]))
    assert (f_ir > 0.0).all()
    ratio_high_pah = float(f_ir[0, 2] / f_ir[0, 0])
    ratio_low_pah = float(f_ir[1, 2] / f_ir[1, 0])
    assert ratio_high_pah > ratio_low_pah * 3.0


@pytest.mark.unit
@pytest.mark.invariant
def test_extinction_curve_normalised_and_features_present() -> None:
    lam = np.array([0.15, 0.2175, 0.4686, 0.55, 0.7480, 2.0, 9.7, 250.0])
    k = attenuation_curve_k_lambda(lam)
    assert isinstance(k, np.ndarray)
    assert float(k[3]) == pytest.approx(1.0, abs=1e-4)
    assert float(k[0]) > float(k[2]) > float(k[3]) > float(k[4]) > float(k[5])
    k_nobump = attenuation_curve_k_lambda(lam, uv_bump_strength=0.0)
    assert isinstance(k_nobump, np.ndarray)
    assert float(k[1]) > float(k_nobump[1]) + 0.1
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
