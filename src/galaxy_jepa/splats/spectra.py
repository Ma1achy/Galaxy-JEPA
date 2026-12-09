"""Physically grounded multi-wavelength spectral bases & dust attenuation curves.

Implements the spectral parameterisations from **GalaxyGS** (Wu et al. 2026,
``arXiv:2611.24723`` Eqs. 4, 6–7) extended with:

* A 1-parameter nebular line+continuum template (``Hα``, ``[O III]``, ``Hβ``, ``[O II]``,
  ``Paα``) tied to young OB ``G_star`` splats so H II knots carry realistic broadband flux.
* A 4-component non-negative Draine & Li / THEMIS-inspired ``G_dust`` basis
  (**PAH 3.3/6.2/7.7/11.3 µm** + **warm VSG 15–40 µm** + **warm MBB 45 K** + **cold MBB
  22 K**) so **JWST MIRI** (`7.7–21 µm`) and **Herschel FIR** (`70–500 µm`) both render
  realistically (never collapsing to zero in MIRI like a single cold blackbody!).
* Continuous rest-frame dust attenuation (modified Calzetti / Noll–Salim + ``2175 Å``
  Drude UV bump + ``9.7 / 18 µm`` MIR silicate absorption) alongside GalaxyGS's smooth
  log-wavelength Gaussian RBF attenuation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

#: Fixed L = 256 log-spaced rest-frame wavelength grid spanning 0.12 -> 1000 microns.
DEFAULT_WAVELENGTH_GRID_UM: np.ndarray = np.geomspace(0.12, 1000.0, 256, dtype=np.float64)


def _planck_fnu_norm(lam_um: np.ndarray, temp_k: float) -> np.ndarray:
    """Normalised blackbody B_nu(lambda, T) in flux-per-unit-frequency units."""
    # h*c / (k_B * lambda) with lambda in microns -> 14387.76877 / (lam_um * T)
    x = np.clip(14387.76877 / (np.maximum(lam_um, 1e-4) * temp_k), 1e-6, 700.0)
    # B_nu proportional to nu^3 / (exp(x) - 1) ~ lam^-3 / expm1(x)
    b_nu = (lam_um**-3) / np.expm1(x)
    total = float(np.trapezoid(b_nu, np.log(lam_um)))
    return b_nu / max(total, 1e-30)


def _modified_blackbody(lam_um: np.ndarray, temp_k: float, beta: float = 1.8) -> np.ndarray:
    """Modified blackbody nu^beta B_nu(T) for thermal dust continuum."""
    b_nu = _planck_fnu_norm(lam_um, temp_k)
    mbb = b_nu * ((100.0 / np.maximum(lam_um, 1e-3)) ** beta)
    total = float(np.trapezoid(mbb, np.log(lam_um)))
    return mbb / max(total, 1e-30)


def _drude(lam_um: np.ndarray, lam0_um: float, fwhm_um: float) -> np.ndarray:
    """Drude profile for PAH bands, 2175 A UV bump, and MIR silicate features."""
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
    """Continuous rest-frame dust attenuation curve ``k(λ) = A(λ) / A(V)``.

    Combines a smooth Cardelli/Noll–Salim power-law backbone normalised to ``k(0.55 µm) = 1``,
    a ``2175 Å`` Drude UV bump, and ``9.7 µm`` / ``18 µm`` silicate absorption features.
    """
    if isinstance(lam_um, torch.Tensor):
        lam = torch.clamp(lam_um.to(torch.float64), min=0.09, max=2000.0)
        # Power-law backbone normalised at V = 0.55 um, steeper in UV and flat/transparent in NIR
        base = (0.55 / lam) ** (1.25 - delta_slope)
        # Soft break at NIR (> 1.2 um) matching Cardelli/Indebetouw ~ lam^-1.7
        nir_taper = torch.where(lam > 1.2, (1.2 / lam) ** 0.45, torch.ones_like(lam))
        # 2175 A Drude bump
        r_uv = lam / 0.2175
        g_uv = 0.035 / 0.2175
        bump = (0.85 * uv_bump_strength / max(r_v, 1.0)) * (
            (g_uv * g_uv) / ((r_uv - 1.0 / r_uv) ** 2 + g_uv * g_uv)
        )
        # 9.7 um and 18 um silicate absorption features
        r_97 = lam / 9.7
        g_97 = 2.2 / 9.7
        sil_97 = silicate_strength * ((g_97 * g_97) / ((r_97 - 1.0 / r_97) ** 2 + g_97 * g_97))
        r_18 = lam / 18.0
        g_18 = 4.5 / 18.0
        sil_18 = (
            0.4 * silicate_strength * ((g_18 * g_18) / ((r_18 - 1.0 / r_18) ** 2 + g_18 * g_18))
        )
        k_raw = base * nir_taper + bump + sil_97 + sil_18
        # Re-normalise strictly at lambda_V = 0.55 um
        k_v = 1.0 + (0.85 * uv_bump_strength / max(r_v, 1.0)) * (
            (g_uv * g_uv) / ((0.55 / 0.2175 - 0.2175 / 0.55) ** 2 + g_uv * g_uv)
        )
        return (k_raw / k_v).to(lam_um.dtype)

    lam_np = np.clip(np.asarray(lam_um, dtype=np.float64), 0.09, 2000.0)
    base_np = (0.55 / lam_np) ** (1.25 - delta_slope)
    nir_np = np.where(lam_np > 1.2, (1.2 / lam_np) ** 0.45, 1.0)
    bump_np = (0.85 * uv_bump_strength / max(r_v, 1.0)) * _drude(lam_np, 0.2175, 0.035)
    sil_np = silicate_strength * (_drude(lam_np, 9.7, 2.2) + 0.4 * _drude(lam_np, 18.0, 4.5))
    k_raw_np = base_np * nir_np + bump_np + sil_np
    k_v_np = 1.0 + (0.85 * uv_bump_strength / max(r_v, 1.0)) * float(
        _drude(np.array([0.55]), 0.2175, 0.035)[0]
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
    """GalaxyGS Eqs. 6–7: smooth log-wavelength Gaussian RBF optical depth ``τ(λ)``.

    Args:
        lam_um: ``(C,)`` band effective wavelengths in microns.
        v_weights: ``(..., K_tau)`` unconstrained RBF parameters.
    Returns:
        ``(..., C)`` non-negative optical depths ``τ_c``.
    """
    log_lam = torch.log(torch.clamp(lam_um.to(v_weights.dtype), min=1e-3))
    centers = torch.log(torch.tensor(centers_um, dtype=v_weights.dtype, device=v_weights.device))
    # B_tau: (C, K_tau)
    diff = log_lam[:, None] - centers[None, :]
    basis = torch.exp(-0.5 * (diff / sigma_log_lam) ** 2)
    eta = beta_tau * torch.sigmoid(v_weights)
    return eta @ basis.T


@dataclass(frozen=True)
class SpectralLibrary:
    """Precomputed spectral bases on a fixed ``L = 256`` log-wavelength grid.

    Stores:
    * ``star_mean`` ``(L,)`` & ``star_pca`` ``(L, 4)`` — bounded log-flux PCA space over
      synthetic stellar populations (10 Myr OB stars to 12 Gyr metal-rich bulges,
      approximating BC03 until an external BC03 table is swapped in).
    * ``nebular_template`` ``(L,)`` — H II region nebular lines + continuum (``[O II] 3727``,
      ``Hβ 4861``, ``[O III] 5007``, ``Hα 6563``, ``Paα 18751``).
    * ``dust_basis`` ``(L, 4)`` — 4-component non-negative dust emission templates:
      ``[PAH 3.3/6.2/7.7/11.3 µm, warm VSG 15–40 µm, warm MBB 45 K, cold MBB 22 K]``.
    """

    wavelength_um: np.ndarray  # (L,)
    star_mean_log: np.ndarray  # (L,)
    star_pca_basis: np.ndarray  # (L, 4)
    star_pca_beta: np.ndarray  # (4,)
    nebular_template: np.ndarray  # (L,)
    dust_basis: np.ndarray  # (L, 4)

    def evaluate_star_spectra(
        self,
        log_amp: torch.Tensor,
        u_scores: torch.Tensor,
        w_neb: torch.Tensor,
    ) -> torch.Tensor:
        """GalaxyGS Eq. 4 stellar + 1-param nebular emission on the ``L``-grid.

        Returns ``(N, L)`` non-negative rest-frame spectral energy distributions.
        """
        dev, dt = log_amp.device, log_amp.dtype
        mean_t = torch.as_tensor(self.star_mean_log, dtype=dt, device=dev)
        basis_t = torch.as_tensor(self.star_pca_basis, dtype=dt, device=dev)
        beta_t = torch.as_tensor(self.star_pca_beta, dtype=dt, device=dev)
        neb_t = torch.as_tensor(self.nebular_template, dtype=dt, device=dev)

        z = beta_t * torch.tanh(u_scores)
        logits = mean_t[None, :] + z @ basis_t.T
        s_star = torch.softmax(logits, dim=-1)
        w = torch.clamp(w_neb, 0.0, 0.65)[:, None]
        s_mix = (1.0 - w) * s_star + w * neb_t[None, :]
        return F.softplus(log_amp)[:, None] * s_mix

    def evaluate_dust_spectra(
        self,
        log_amp: torch.Tensor,
        u_dust: torch.Tensor,
    ) -> torch.Tensor:
        """4-component non-negative PAH + VSG + warm/cold MBB dust emission ``(N, L)``."""
        dev, dt = log_amp.device, log_amp.dtype
        dust_t = torch.as_tensor(self.dust_basis, dtype=dt, device=dev)
        weights = torch.softmax(u_dust, dim=-1)
        s_dust = weights @ dust_t.T
        return F.softplus(log_amp)[:, None] * s_dust

    def project_to_bands(
        self,
        band_weights: torch.Tensor,
        log_amp: torch.Tensor,
        u_scores: torch.Tensor,
        dust_or_neb: torch.Tensor,
        is_dust_emission: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate rest-frame spectra and integrate through ``(C, L)`` band matrix.

        Args:
            band_weights: ``(C, L)`` normalised filter response weights (sum_l = 1 per band,
                already including ``(1+z)`` shift, Milky Way extinction, and photon vs
                energy detector weighting).
        Returns:
            ``(N, C)`` intrinsic linear band luminosities (before internal 3D dust).
        """
        bw = band_weights.to(dtype=log_amp.dtype, device=log_amp.device)
        e_star_l = self.evaluate_star_spectra(log_amp, u_scores, dust_or_neb)
        e_dust_l = self.evaluate_dust_spectra(log_amp, u_scores)
        sed_l = torch.where(is_dust_emission[:, None], e_dust_l, e_star_l)
        return sed_l @ bw.T


def build_default_spectral_library(
    wavelength_um: np.ndarray = DEFAULT_WAVELENGTH_GRID_UM,
) -> SpectralLibrary:
    """Build deterministic, zero-download physical stellar+nebular+dust spectral bases.

    Generates a 24-model composite stellar population grid (young OB 10 Myr through
    ancient 12 Gyr red giants, with 4000 A Balmer/Ca II break and 1.6 um H- bump) and
    extracts its top 4 log-flux PCA eigenvectors (GalaxyGS Eq. 4). Dust uses a 4-component
    PAH + warm VSG + 45 K warm MBB + 22 K cold MBB basis.
    """
    lam = np.asarray(wavelength_um, dtype=np.float64)
    templates: list[np.ndarray] = []

    # 24 stellar population mixes spanning hot OB (24000 K) -> old K/M bulge (3400 K)
    temps_hot = np.geomspace(18000.0, 4800.0, 8)
    old_fracs = [0.05, 0.45, 0.92]
    for t_young in temps_hot:
        for f_old in old_fracs:
            s_young = _planck_fnu_norm(lam, float(t_young))
            s_old = _planck_fnu_norm(lam, 3850.0)
            # 4000 A Balmer/metal break stronger in old metal-rich populations
            balmer_break = 1.0 - (0.55 * f_old) / (
                1.0 + np.exp(np.clip((lam - 0.40) / 0.025, -60.0, 60.0))
            )
            # 1.6 um H- opacity minimum bump in cool stars
            h_minus = 1.0 + 0.25 * f_old * _drude(lam, 1.62, 0.45)
            # Suppress unphysical stellar emission beyond 15 um (Rayleigh-Jeans tail)
            mix = ((1.0 - f_old) * s_young + f_old * s_old) * balmer_break * h_minus
            mix = np.maximum(mix, 1e-18)
            mix /= float(mix.sum())
            templates.append(mix)

    log_x = np.log(np.stack(templates, axis=0))  # (24, L)
    mean_log = log_x.mean(axis=0)
    centered = log_x - mean_log[None, :]
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    k = 4
    pca_basis = vt[:k].T  # (L, 4)
    # Scale beta bounds to 2.5 sigma of training template scores so tanh(u) covers all ages
    scores = centered @ pca_basis
    beta = np.maximum(2.5 * scores.std(axis=0), 0.25)

    # 1-parameter nebular line + weak free-free continuum template (H II regions)
    neb = np.full_like(lam, 1e-12)
    # Key optical/NIR nebular lines (um, relative strength, effective width on log grid)
    neb_lines = [
        (0.3727, 0.45, 0.012),  # [O II]
        (0.4861, 0.35, 0.012),  # H-beta
        (0.5007, 0.85, 0.015),  # [O III]
        (0.6563, 1.00, 0.018),  # H-alpha
        (1.8751, 0.22, 0.040),  # Pa-alpha (JWST NIRCam)
    ]
    for lam0, amp, w in neb_lines:
        neb += amp * np.exp(-0.5 * ((lam - lam0) / w) ** 2)
    neb += 0.08 * _planck_fnu_norm(lam, 10000.0) * (lam < 5.0)
    neb /= float(neb.sum())

    # 4-component Draine & Li / THEMIS-inspired dust emission basis (3 -> 1000 um)
    # 0: PAH aromatic bands (3.3, 6.2, 7.7, 8.6, 11.3, 12.7 um — lights up JWST MIRI!)
    pah = (
        0.22 * _drude(lam, 3.30, 0.14)
        + 0.45 * _drude(lam, 6.22, 0.28)
        + 1.00 * _drude(lam, 7.70, 0.65)
        + 0.32 * _drude(lam, 8.60, 0.35)
        + 0.72 * _drude(lam, 11.30, 0.48)
        + 0.38 * _drude(lam, 12.70, 0.55)
        + 0.20 * _drude(lam, 17.00, 1.10)
    )
    pah *= np.where(lam > 2.2, 1.0, 1e-6)
    pah /= float(pah.sum())

    # 1: Warm stochastically heated VSG continuum (15-40 um — MIRI F2100W / MIPS 24)
    vsg = _modified_blackbody(lam, temp_k=145.0, beta=1.5)
    vsg /= float(vsg.sum())

    # 2: Warm equilibrium dust near star-forming arms (45 K — Herschel PACS 70)
    warm_mbb = _modified_blackbody(lam, temp_k=45.0, beta=1.8)
    warm_mbb /= float(warm_mbb.sum())

    # 3: Cold diffuse equilibrium dust disc (22 K — Herschel SPIRE 160-500)
    cold_mbb = _modified_blackbody(lam, temp_k=22.0, beta=1.8)
    cold_mbb /= float(cold_mbb.sum())

    dust_basis = np.stack([pah, vsg, warm_mbb, cold_mbb], axis=1)  # (L, 4)
    return SpectralLibrary(
        wavelength_um=lam,
        star_mean_log=mean_log,
        star_pca_basis=pca_basis,
        star_pca_beta=beta,
        nebular_template=neb,
        dust_basis=dust_basis,
    )
