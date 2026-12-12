"""Template-backed physical SED engine loading ``configs/spectra/default_sed_v2.json``.

Replaces hand-written blackbody/PCA approximations with published **FSPS v3.2** (Conroy,
Gunn & White 2009; Conroy & Gunn 2010; Byler et al. 2017 Cloudy nebular lines; MIT License)
and **Draine & Li (2007)** Milky Way ``MW3.1`` dust emission spectra integrated at native
library wavelength resolution against SVO filter transmission curves.

Each splat carries interpretable physical SED coordinates:
* ``G_star``: ``u_spec[:, 0] = log10(age / yr)``, ``u_spec[:, 1] = log10(Z / Z_sun)``,
  ``dust_or_neb = f_neb in [0, 1]``, and intrinsic rest-frame SDSS r-band luminosity
  ``L_r = softplus(log_amp)`` in units of ``10^6 L_{sun,r}``.
* ``G_dust``: ``u_spec[:, 0] = q_PAH``, ``u_spec[:, 1] = log10(U_min)``,
  ``dust_or_neb = gamma_PDR in [0, 1]``, and intrinsic bolometric IR luminosity
  ``L_IR = softplus(log_amp)`` in units of ``10^6 L_{sun,bol}``.

Conversion from intrinsic luminosity to observed AB flux density in nanomaggies (``nMgy``)
applies luminosity distance ``distance_mpc`` and redshift ``redshift_z`` explicitly:
``F_obs [nMgy] = L_intrinsic * R_band(params; z) * (1 + z) * C_lum / D_L^2``.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ._generated_config import (
    BAND_LUT_HEADER_VEC4S as BAND_LUT_HEADER_VEC4S,
)
from ._generated_config import (
    BAND_LUT_N_AGE as BAND_LUT_N_AGE,
)
from ._generated_config import (
    BAND_LUT_N_DUST as BAND_LUT_N_DUST,
)
from ._generated_config import (
    BAND_LUT_N_QPAH as BAND_LUT_N_QPAH,
)
from ._generated_config import (
    BAND_LUT_N_STAR as BAND_LUT_N_STAR,
)
from ._generated_config import (
    BAND_LUT_N_UMIN as BAND_LUT_N_UMIN,
)
from ._generated_config import (
    BAND_LUT_N_Z as BAND_LUT_N_Z,
)
from ._generated_config import (
    BAND_LUT_TOTAL_VEC4S as BAND_LUT_TOTAL_VEC4S,
)
from ._generated_config import (
    LUT_AGE as LUT_AGE,
)
from ._generated_config import (
    LUT_FLUX as LUT_FLUX,
)
from ._generated_config import (
    LUT_QPAH as LUT_QPAH,
)
from ._generated_config import (
    LUT_UMIN as LUT_UMIN,
)

#: Broadband scrubber grid (256 log-spaced nodes, 0.10 -> 1000 um; broadband continuum only).
DEFAULT_WAVELENGTH_GRID_UM: np.ndarray = np.geomspace(0.10, 1000.0, 256, dtype=np.float64)


def _drude_np(lam_um: np.ndarray, lam0_um: float, fwhm_um: float) -> np.ndarray:
    g = fwhm_um / lam0_um
    r = lam_um / lam0_um
    denom = (r - 1.0 / np.maximum(r, 1e-6)) ** 2 + g * g
    return (g * g) / np.maximum(denom, 1e-12)


def attenuation_curve_k_lambda(
    lam_um: np.ndarray | torch.Tensor,
    *,
    delta_slope: float = 0.0,
    uv_bump_strength: float = 1.0,
    silicate_strength: float = 0.08,
    r_v: float = 3.1,
) -> np.ndarray | torch.Tensor:
    """Continuous rest-frame dust extinction curve ``k(λ) = A(λ) / A(V)`` normalised at 0.55 µm."""
    if isinstance(lam_um, torch.Tensor):
        lam = torch.clamp(lam_um.to(torch.float64), min=0.09, max=2000.0)
        base = (0.55 / lam) ** (1.25 - delta_slope)
        nir_taper = torch.where(lam > 1.2, (1.2 / lam) ** 0.45, torch.ones_like(lam))
        r_uv = lam / 0.2175
        g_uv = 0.035 / 0.2175
        bump = (0.85 * uv_bump_strength / max(r_v, 1.0)) * (
            (g_uv * g_uv) / ((r_uv - 1.0 / r_uv) ** 2 + g_uv * g_uv)
        )
        r_97 = lam / 9.7
        g_97 = 2.2 / 9.7
        sil_97 = silicate_strength * ((g_97 * g_97) / ((r_97 - 1.0 / r_97) ** 2 + g_97 * g_97))
        r_18 = lam / 18.0
        g_18 = 4.5 / 18.0
        sil_18 = (
            0.4 * silicate_strength * ((g_18 * g_18) / ((r_18 - 1.0 / r_18) ** 2 + g_18 * g_18))
        )
        k_raw = base * nir_taper + bump + sil_97 + sil_18
        k_v = 1.0 + (0.85 * uv_bump_strength / max(r_v, 1.0)) * (
            (g_uv * g_uv) / ((0.55 / 0.2175 - 0.2175 / 0.55) ** 2 + g_uv * g_uv)
        )
        return (k_raw / k_v).to(lam_um.dtype)

    lam_np = np.clip(np.asarray(lam_um, dtype=np.float64), 0.09, 2000.0)
    base_np = (0.55 / lam_np) ** (1.25 - delta_slope)
    nir_np = np.where(lam_np > 1.2, (1.2 / lam_np) ** 0.45, 1.0)
    bump_np = (0.85 * uv_bump_strength / max(r_v, 1.0)) * _drude_np(lam_np, 0.2175, 0.035)
    sil_np = silicate_strength * (_drude_np(lam_np, 9.7, 2.2) + 0.4 * _drude_np(lam_np, 18.0, 4.5))
    k_raw_np = base_np * nir_np + bump_np + sil_np
    k_v_np = 1.0 + (0.85 * uv_bump_strength / max(r_v, 1.0)) * float(
        _drude_np(np.array([0.55]), 0.2175, 0.035)[0]
    )
    return k_raw_np / k_v_np


def rbf_optical_depth(
    lam_um: torch.Tensor,
    v_weights: torch.Tensor,
    *,
    centers_um: tuple[float, ...] = (0.18, 0.36, 0.55, 0.90, 1.65, 3.60),
    sigma_log_lam: float = 0.45,
    beta_tau: float = 4.0,
) -> torch.Tensor:
    """GalaxyGS Eqs. 6–7 smooth log-wavelength Gaussian RBF optical depth ``τ(λ)``."""
    log_lam = torch.log(torch.clamp(lam_um.to(v_weights.dtype), min=1e-3))
    centers = torch.log(torch.tensor(centers_um, dtype=v_weights.dtype, device=v_weights.device))
    diff = log_lam[:, None] - centers[None, :]
    basis = torch.exp(-0.5 * (diff / sigma_log_lam) ** 2)
    eta = beta_tau * torch.sigmoid(v_weights)
    return eta @ basis.T


def _find_interval_1d_torch(
    coords: torch.Tensor, knots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable 1D interval locator matching WGSL ``find_interval`` in float32."""
    n = int(knots.shape[0])
    x = torch.clamp(coords, min=float(knots[0].item()), max=float(knots[-1].item()))
    # searchsorted right=True gives first knot > x; clamp to [1, n-1]
    hi = torch.clamp(torch.searchsorted(knots, x, right=True), min=1, max=n - 1)
    lo = hi - 1
    k_lo = knots[lo]
    k_hi = knots[hi]
    frac = (x - k_lo) / torch.clamp(k_hi - k_lo, min=1e-8)
    return lo, hi, torch.clamp(frac, 0.0, 1.0)


@dataclass(frozen=True)
class SpectralLibrary:
    """Loaded ``default_sed_v2.json`` template tables & exact 2D bilinear LUT compiler."""

    provenance: dict[str, Any]
    lum_1e6_lsun_r_to_nmgy_mpc2: float
    lum_1e6_lsun_bol_to_nmgy_mpc2: float
    redshift_grid: np.ndarray  # (N_z,)
    log10_z_solar: np.ndarray  # (5,)
    log10_age_yr: np.ndarray  # (22,)
    q_pah: np.ndarray  # (5,)
    log10_u_min: np.ndarray  # (10,)
    bol_uv_nir_per_lr_cont: np.ndarray  # (5, 22)
    bol_uv_nir_per_lr_neb: np.ndarray  # (5, 22)
    bands: dict[str, dict[str, Any]]
    scrubber_wavelength_um: np.ndarray  # (256,)
    scrubber_k_ext: np.ndarray  # (256,)
    scrubber_star_cont: np.ndarray  # (5, 22, 256)
    scrubber_star_neb_delta: np.ndarray  # (5, 22, 256)
    scrubber_dust_diff: np.ndarray  # (5, 10, 256)
    scrubber_dust_pdr: np.ndarray  # (5, 10, 256)

    def observed_flux_scale(self, distance_mpc: float, redshift_z: float) -> float:
        """Prefactor converting ``10^6 L_{sun,r}`` intrinsic units to observed ``nMgy``."""
        d2 = max(float(distance_mpc) ** 2, 1e-12)
        return float((1.0 + float(redshift_z)) * self.lum_1e6_lsun_r_to_nmgy_mpc2 / d2)

    def _interp_band_z(
        self, band_id: str, redshift_z: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        b = self.bands[band_id]
        zg = self.redshift_grid
        z_clamped = float(np.clip(redshift_z, float(zg[0]), float(zg[-1])))
        hi = int(np.clip(np.searchsorted(zg, z_clamped, side="right"), 1, len(zg) - 1))
        lo = hi - 1
        t = (z_clamped - float(zg[lo])) / max(float(zg[hi] - zg[lo]), 1e-8)

        def _lerp(key: str) -> np.ndarray:
            a0 = np.asarray(b[key][lo], dtype=np.float64)
            a1 = np.asarray(b[key][hi], dtype=np.float64)
            return (1.0 - t) * a0 + t * a1

        k0 = float(b["k_ext_by_z"][lo])
        k1 = float(b["k_ext_by_z"][hi])
        return (
            _lerp("star_cont_by_z"),
            _lerp("star_neb_delta_by_z"),
            _lerp("dust_diff_by_z"),
            _lerp("dust_pdr_by_z"),
            (1.0 - t) * k0 + t * k1,
        )

    def _scrubber_band_tables(
        self,
        lam_obs_um: float,
        redshift_z: float,
        rel_bandwidth: float = 0.14,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        lam_rest_grid = self.scrubber_wavelength_um
        lam_obs_grid = lam_rest_grid * (1.0 + redshift_z)
        sigma = max(rel_bandwidth * lam_obs_um, 0.008)
        w = np.exp(-0.5 * ((lam_obs_grid - lam_obs_um) / sigma) ** 2) / np.maximum(
            lam_obs_grid, 1e-6
        )
        w_sum = float(w.sum())
        if w_sum <= 1e-30:
            w = np.zeros_like(lam_obs_grid)
            w[int(np.argmin(np.abs(lam_obs_grid - lam_obs_um)))] = 1.0
        else:
            w = w / w_sum
        sc = np.tensordot(self.scrubber_star_cont, w, axes=([-1], [0]))
        sn = np.tensordot(self.scrubber_star_neb_delta, w, axes=([-1], [0]))
        dd = np.tensordot(self.scrubber_dust_diff, w, axes=([-1], [0]))
        dp = np.tensordot(self.scrubber_dust_pdr, w, axes=([-1], [0]))
        k_val = float(attenuation_curve_k_lambda(np.array([lam_obs_um / (1.0 + redshift_z)]))[0])
        return sc, sn, dd, dp, k_val

    def compile_band_lut(
        self,
        band_names: tuple[str, str, str],
        band_wavelengths_um: tuple[float, float, float],
        *,
        distance_mpc: float = 100.0,
        redshift_z: float = 0.023,
        custom_band_weights: np.ndarray | None = None,
        halpha_narrowband_weight: float = 0.0,
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Build the ``(331, 4)`` float32 ``BandLutBuffer`` + 3-band ``k_ext`` tuple.

        Matches ``web/src/photometric/spectra.ts:compileBandLut`` float-for-float.
        """
        flux_scale = self.observed_flux_scale(distance_mpc, redshift_z)
        sc_3 = np.zeros((BAND_LUT_N_Z, BAND_LUT_N_AGE, 3), dtype=np.float64)
        sn_3 = np.zeros((BAND_LUT_N_Z, BAND_LUT_N_AGE, 3), dtype=np.float64)
        dd_3 = np.zeros((BAND_LUT_N_QPAH, BAND_LUT_N_UMIN, 3), dtype=np.float64)
        dp_3 = np.zeros((BAND_LUT_N_QPAH, BAND_LUT_N_UMIN, 3), dtype=np.float64)
        k_list: list[float] = []

        # Map concise aliases (e.g. sdss_g -> sdss.g) smoothly to canonical registry IDs
        alias_map = {
            "galex_fuv": "galex.fuv",
            "galex_nuv": "galex.nuv",
            "sdss_g": "sdss.g",
            "sdss_r": "sdss.r",
            "sdss_i": "sdss.i",
            "hst_f438w": "hst.wfc3.f438w",
            "hst_f555w": "hst.wfc3.f555w",
            "hst_f657n": "hst.wfc3.f657n",
            "hst_f814w": "hst.acs.f814w",
            "euclid_vis": "euclid.vis",
            "roman_f158": "roman.wfi.f158",
            "nircam_115": "jwst.nircam.f115w",
            "nircam_150": "roman.wfi.f158",
            "nircam_200": "jwst.nircam.f200w",
            "nircam_335": "jwst.nircam.f335m",
            "miri_770": "jwst.miri.f770w",
            "miri_1130": "jwst.miri.f1130w",
            "miri_2100": "jwst.miri.f2100w",
            "wise_w3": "wise.w3",
            "herschel_250": "herschel.spire.psw",
        }

        for c in range(3):
            if custom_band_weights is not None:
                w = np.asarray(custom_band_weights[c], dtype=np.float64)
                sc_3[:, :, c] = np.tensordot(self.scrubber_star_cont, w, axes=([-1], [0]))
                sn_3[:, :, c] = np.tensordot(self.scrubber_star_neb_delta, w, axes=([-1], [0]))
                dd_3[:, :, c] = np.tensordot(self.scrubber_dust_diff, w, axes=([-1], [0]))
                dp_3[:, :, c] = np.tensordot(self.scrubber_dust_pdr, w, axes=([-1], [0]))
                k_list.append(
                    float(
                        attenuation_curve_k_lambda(
                            np.array([band_wavelengths_um[c] / (1.0 + redshift_z)])
                        )[0]
                    )
                )
                continue

            raw_name = band_names[c]
            canon = raw_name if raw_name in self.bands else alias_map.get(raw_name, "")
            if canon in self.bands:
                sc, sn, dd, dp, kv = self._interp_band_z(canon, redshift_z)
            else:
                sc, sn, dd, dp, kv = self._scrubber_band_tables(band_wavelengths_um[c], redshift_z)
            sc_3[:, :, c] = sc
            sn_3[:, :, c] = sn
            dd_3[:, :, c] = dd
            dp_3[:, :, c] = dp
            k_list.append(kv)

        if halpha_narrowband_weight > 0.0 and "hst.wfc3.f657n" in self.bands:
            _, sn_ha, _, _, _ = self._interp_band_z("hst.wfc3.f657n", 0.0)
            sn_3[:, :, 0] += float(halpha_narrowband_weight) * sn_ha
            sn_3[:, :, 2] += 0.16 * float(halpha_narrowband_weight) * sn_ha

        lut = np.zeros((BAND_LUT_TOTAL_VEC4S, 4), dtype=np.float32)
        header = np.zeros((44,), dtype=np.float32)
        header[0:LUT_AGE] = self.log10_z_solar.astype(np.float32)
        header[LUT_AGE:LUT_QPAH] = self.log10_age_yr.astype(np.float32)
        header[LUT_QPAH:LUT_UMIN] = self.q_pah.astype(np.float32)
        header[LUT_UMIN:LUT_FLUX] = self.log10_u_min.astype(np.float32)
        header[LUT_FLUX] = np.float32(flux_scale)
        header[LUT_FLUX + 1] = np.float32(redshift_z)
        lut[0:11] = header.reshape(11, 4)

        # Stellar continuum & nebular delta tables (pre-multiplied by flux_scale -> observed nMgy)
        off_sc = BAND_LUT_HEADER_VEC4S
        off_sn = off_sc + BAND_LUT_N_STAR
        lut[off_sc:off_sn, 0:3] = (sc_3.reshape(BAND_LUT_N_STAR, 3) * flux_scale).astype(np.float32)
        lut[off_sc:off_sn, 3] = self.bol_uv_nir_per_lr_cont.reshape(BAND_LUT_N_STAR).astype(
            np.float32
        )
        lut[off_sn : off_sn + BAND_LUT_N_STAR, 0:3] = (
            sn_3.reshape(BAND_LUT_N_STAR, 3) * flux_scale
        ).astype(np.float32)
        lut[off_sn : off_sn + BAND_LUT_N_STAR, 3] = self.bol_uv_nir_per_lr_neb.reshape(
            BAND_LUT_N_STAR
        ).astype(np.float32)

        # Dust diffuse & PDR tables (pre-multiplied by flux_scale -> observed nMgy)
        off_dd = off_sn + BAND_LUT_N_STAR
        off_dp = off_dd + BAND_LUT_N_DUST
        lut[off_dd:off_dp, 0:3] = (dd_3.reshape(BAND_LUT_N_DUST, 3) * flux_scale).astype(np.float32)
        lut[off_dp : off_dp + BAND_LUT_N_DUST, 0:3] = (
            dp_3.reshape(BAND_LUT_N_DUST, 3) * flux_scale
        ).astype(np.float32)

        return lut, (float(k_list[0]), float(k_list[1]), float(k_list[2]))

    def evaluate_lut_torch(
        self,
        lut_np: np.ndarray,
        log_amp: torch.Tensor,
        u_spec: torch.Tensor,
        dust_or_neb: torch.Tensor,
        is_dust_emission: torch.Tensor,
        *,
        quantise_fp16_coords: bool = True,
    ) -> torch.Tensor:
        """Evaluate observed 3-band ``nMgy`` fluxes ``(N, 3)`` using exact float32 2D bilinear LUT.

        When ``quantise_fp16_coords=True``, ``u_spec[:, :2]`` is rounded through ``float16``
        just like ``pack2x16float`` / ``unpack2x16float`` in ``RadiativeSplat3D``.
        """
        dev, dt = log_amp.device, log_amp.dtype
        lut = torch.as_tensor(lut_np, dtype=dt, device=dev)
        header = lut[0:11].reshape(-1)
        z_knots = header[0:LUT_AGE]
        age_knots = header[LUT_AGE:LUT_QPAH]
        qpah_knots = header[LUT_QPAH:LUT_UMIN]
        umin_knots = header[LUT_UMIN:LUT_FLUX]

        coords = u_spec[:, :2]
        if quantise_fp16_coords:
            coords = coords + (coords.to(torch.float16).to(dt) - coords).detach()

        # 1. Stellar 2D bilinear: u0 = log10_age_yr, u1 = log10_Z_solar
        ia0, ia1, fa = _find_interval_1d_torch(coords[:, 0], age_knots)
        iz0, iz1, fz = _find_interval_1d_torch(coords[:, 1], z_knots)

        off_sc = BAND_LUT_HEADER_VEC4S
        off_sn = off_sc + BAND_LUT_N_STAR
        sc_tab = lut[off_sc:off_sn, 0:3]
        sn_tab = lut[off_sn : off_sn + BAND_LUT_N_STAR, 0:3]

        idx00 = iz0 * BAND_LUT_N_AGE + ia0
        idx01 = iz0 * BAND_LUT_N_AGE + ia1
        idx10 = iz1 * BAND_LUT_N_AGE + ia0
        idx11 = iz1 * BAND_LUT_N_AGE + ia1

        w00 = ((1.0 - fz) * (1.0 - fa))[:, None]
        w01 = ((1.0 - fz) * fa)[:, None]
        w10 = (fz * (1.0 - fa))[:, None]
        w11 = (fz * fa)[:, None]

        sc_val = (
            w00 * sc_tab[idx00] + w01 * sc_tab[idx01] + w10 * sc_tab[idx10] + w11 * sc_tab[idx11]
        )
        sn_val = (
            w00 * sn_tab[idx00] + w01 * sn_tab[idx01] + w10 * sn_tab[idx10] + w11 * sn_tab[idx11]
        )
        f_neb = torch.clamp(dust_or_neb, 0.0, 1.0)[:, None]
        star_rgb = sc_val + f_neb * sn_val

        # 2. Dust 2D bilinear: u0 = q_pah, u1 = log10_u_min
        iq0, iq1, fq = _find_interval_1d_torch(coords[:, 0], qpah_knots)
        iu0, iu1, fu = _find_interval_1d_torch(coords[:, 1], umin_knots)

        off_dd = off_sn + BAND_LUT_N_STAR
        off_dp = off_dd + BAND_LUT_N_DUST
        dd_tab = lut[off_dd:off_dp, 0:3]
        dp_tab = lut[off_dp : off_dp + BAND_LUT_N_DUST, 0:3]

        d00 = iq0 * BAND_LUT_N_UMIN + iu0
        d01 = iq0 * BAND_LUT_N_UMIN + iu1
        d10 = iq1 * BAND_LUT_N_UMIN + iu0
        d11 = iq1 * BAND_LUT_N_UMIN + iu1

        dw00 = ((1.0 - fq) * (1.0 - fu))[:, None]
        dw01 = ((1.0 - fq) * fu)[:, None]
        dw10 = (fq * (1.0 - fu))[:, None]
        dw11 = (fq * fu)[:, None]

        dd_val = dw00 * dd_tab[d00] + dw01 * dd_tab[d01] + dw10 * dd_tab[d10] + dw11 * dd_tab[d11]
        dp_val = dw00 * dp_tab[d00] + dw01 * dp_tab[d01] + dw10 * dp_tab[d10] + dw11 * dp_tab[d11]
        gamma_pdr = torch.clamp(dust_or_neb, 0.0, 1.0)[:, None]
        dust_rgb = (1.0 - gamma_pdr) * dd_val + gamma_pdr * dp_val

        amp = F.softplus(log_amp)[:, None]
        return amp * torch.where(is_dust_emission[:, None], dust_rgb, star_rgb)

    def bolometric_uv_nir_per_lr(
        self,
        log10_age_yr: np.ndarray,
        log10_z_solar: np.ndarray,
        f_neb: np.ndarray,
    ) -> np.ndarray:
        """Compute UV–NIR (``0.09–3.0 µm``) bolometric ``L_{sun,bol} / L_{sun,r}``."""
        ages = np.clip(log10_age_yr, self.log10_age_yr[0], self.log10_age_yr[-1])
        zs = np.clip(log10_z_solar, self.log10_z_solar[0], self.log10_z_solar[-1])
        ia1 = np.clip(np.searchsorted(self.log10_age_yr, ages, side="right"), 1, BAND_LUT_N_AGE - 1)
        ia0 = ia1 - 1
        fa = (ages - self.log10_age_yr[ia0]) / np.maximum(
            self.log10_age_yr[ia1] - self.log10_age_yr[ia0], 1e-8
        )
        iz1 = np.clip(np.searchsorted(self.log10_z_solar, zs, side="right"), 1, BAND_LUT_N_Z - 1)
        iz0 = iz1 - 1
        fz = (zs - self.log10_z_solar[iz0]) / np.maximum(
            self.log10_z_solar[iz1] - self.log10_z_solar[iz0], 1e-8
        )

        w00 = (1.0 - fz) * (1.0 - fa)
        w01 = (1.0 - fz) * fa
        w10 = fz * (1.0 - fa)
        w11 = fz * fa

        bc = (
            w00 * self.bol_uv_nir_per_lr_cont[iz0, ia0]
            + w01 * self.bol_uv_nir_per_lr_cont[iz0, ia1]
            + w10 * self.bol_uv_nir_per_lr_cont[iz1, ia0]
            + w11 * self.bol_uv_nir_per_lr_cont[iz1, ia1]
        )
        bn = (
            w00 * self.bol_uv_nir_per_lr_neb[iz0, ia0]
            + w01 * self.bol_uv_nir_per_lr_neb[iz0, ia1]
            + w10 * self.bol_uv_nir_per_lr_neb[iz1, ia0]
            + w11 * self.bol_uv_nir_per_lr_neb[iz1, ia1]
        )
        fn_clip = np.clip(f_neb, 0.0, 1.0)
        return (1.0 - fn_clip) * bc + fn_clip * bn


@functools.lru_cache(maxsize=2)
def build_default_spectral_library(
    sed_json_path: Path | None = None,
) -> SpectralLibrary:
    """Load the committed ``configs/spectra/default_sed_v2.json`` template table."""
    if sed_json_path is None:
        sed_json_path = (
            Path(__file__).resolve().parents[3] / "configs" / "spectra" / "default_sed_v2.json"
        )
    raw = json.loads(sed_json_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "sed_table_v2":
        raise ValueError(f"Unexpected SED table version: {raw.get('schema_version')!r}")
    grids = raw["grids"]
    scrub = raw["scrubber"]
    units = raw["units"]
    return SpectralLibrary(
        provenance=raw["provenance"],
        lum_1e6_lsun_r_to_nmgy_mpc2=float(units["lum_1e6_lsun_r_to_nmgy_mpc2"]),
        lum_1e6_lsun_bol_to_nmgy_mpc2=float(units["lum_1e6_lsun_bol_to_nmgy_mpc2"]),
        redshift_grid=np.asarray(grids["redshift_z"], dtype=np.float64),
        log10_z_solar=np.asarray(grids["log10_z_solar"], dtype=np.float64),
        log10_age_yr=np.asarray(grids["log10_age_yr"], dtype=np.float64),
        q_pah=np.asarray(grids["q_pah"], dtype=np.float64),
        log10_u_min=np.asarray(grids["log10_u_min"], dtype=np.float64),
        bol_uv_nir_per_lr_cont=np.asarray(grids["bol_uv_nir_per_lr_cont"], dtype=np.float64),
        bol_uv_nir_per_lr_neb=np.asarray(grids["bol_uv_nir_per_lr_neb"], dtype=np.float64),
        bands=raw["bands"],
        scrubber_wavelength_um=np.asarray(scrub["wavelength_um"], dtype=np.float64),
        scrubber_k_ext=np.asarray(scrub["k_ext"], dtype=np.float64),
        scrubber_star_cont=np.asarray(scrub["star_cont"], dtype=np.float64),
        scrubber_star_neb_delta=np.asarray(scrub["star_neb_delta"], dtype=np.float64),
        scrubber_dust_diff=np.asarray(scrub["dust_diff"], dtype=np.float64),
        scrubber_dust_pdr=np.asarray(scrub["dust_pdr"], dtype=np.float64),
    )
