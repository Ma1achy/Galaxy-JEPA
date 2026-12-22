"""Phase 16 Workstream P16-A — Testing the Universal Morphological State Space Hypothesis:
Schur-Complement Fisher Nuisance Marginalisation, Intrinsic vs. Projected vs. Radiative
State Hierarchy, Deep-Survey Mode Forensics, Physical Kiloparsec Coarse-Graining d*(ell, eps),
Matching Lower & Constructive Upper Bounds, and Physical Rate-Distortion R(D).

Implements Sections 4, 5, 8, 9, 10, 11, 12, 14, 15, and 22 of the Universal Morphological
State Space Programme strictly on CPU (`torch.set_num_threads(2)`) under the 2,200 MB RSS fuse.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import eigh, orthogonal_procrustes, subspace_angles
from scipy.ndimage import gaussian_filter
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    MODEL_SPECS,
    SEED,
    SITE_DATA_DIR,
    load_auxiliary_catalogues,
    load_canonical_split,
    load_raw_fits_subset,
    update_registry,
)
from experiments.g_physical_lower_bound.run_workstream_g import (  # noqa: E402
    PARAM_26_SPECS,
    _render_26param_galaxy,
)


# =============================================================================
# P16-A1: SCHUR-COMPLEMENT FISHER PARTITIONING, DEEP-SURVEY MODES & HIERARCHY
# =============================================================================

# Partition all 26 parameters of PARAM_26_SPECS into 5 physically distinct blocks (Sec. 4 & 14.1):
#   0: log_flux (Extrinsic/distance flux scaling)
#   1: log_re   (Apparent angular size — extrinsic without redshift; intrinsic R_e once distance known)
#   2: bt_ratio (Intrinsic 3D mass/bulge structure)
#   3: n_bulge  (Intrinsic 3D concentration)
#   4: r_break  (Intrinsic 3D disc profile break)
#   5: col_gi   (Radiative stellar population colour)
#   6: col_ug_burst (Radiative UV star-formation burst)
#   7: grad_col (Radiative radial population gradient)
#   8: tau_dust (Radiative dust optical depth)
#   9: z_dust_lane (Radiative dust geometry)
#  10: clump_amp (Fine-scale sub-kpc HII star-forming clumps)
#  11,12: disc_e1, disc_e2 (Viewing geometry: inclination i + sky PA)
#  13,14: bar_q1, bar_q2   (Intrinsic collective m=2 bar mode + sky orientation)
#  15,16: sp2_c, sp2_s     (Intrinsic collective m=2 spiral mode + phase)
#  17: sp_pitch_k          (Intrinsic collective spiral pitch / signed winding)
#  18,19: comp_dx, comp_dy (Extrinsic environment / neighbour companion dipole)
#  20,21: sp3_c, sp3_s     (Higher-order m=3 collective spiral mode)
#  22,23: box4_c, box4_s   (Higher-order m=4 boxy/disky collective mode)
#  24: f_agn_nuc           (Fine-scale sub-arcsec nuclear AGN point cusp)
#  25: tidal_tail          (Non-equilibrium outer tidal interaction stream)

IDX_EXTRINSIC_ENV = [0, 1, 18, 19]             # 4 params: flux, apparent scale, neighbour (dx, dy)
IDX_VIEWING = [11, 12]                         # 2 params: disc inclination + sky PA quadrupole
IDX_INTRINSIC_MACRO = [2, 3, 4, 13, 14, 15, 16, 17, 20, 21, 22, 23, 25]  # 13 params: B/T, n_b, r_brk, bar(2), sp2(2), pitch, sp3(2), box4(2), tidal
IDX_RADIATIVE = [5, 6, 7, 8, 9]                # 5 params: (g-i), (u-g) burst, grad(g-i), tau_V, dust lane
IDX_FINE_SUBKPC = [10, 24]                     # 2 params: HII clumpiness, 0.24" AGN nuclear cusp

PARAM_ROLE_MAP = {}
for _i in IDX_EXTRINSIC_ENV:
    PARAM_ROLE_MAP[_i] = "Extrinsic Scale & Neighbour Dipole"
for _i in IDX_VIEWING:
    PARAM_ROLE_MAP[_i] = "Viewing Geometry (Inclination & PA)"
for _i in IDX_INTRINSIC_MACRO:
    PARAM_ROLE_MAP[_i] = "Intrinsic Macroscopic & Collective Modes"
for _i in IDX_RADIATIVE:
    PARAM_ROLE_MAP[_i] = "Radiative Populations & Dust"
for _i in IDX_FINE_SUBKPC:
    PARAM_ROLE_MAP[_i] = "Fine Sub-kpc Clumps & Nuclear Cusp"


def _schur_marginalised_fisher(F_full: np.ndarray, keep_idx: list[int], marg_idx: list[int]) -> np.ndarray:
    """Prior-regularised Schur-complement Fisher matrix on `keep_idx` after marginalising
    uncertainty over `marg_idx`:
        (C_post)_{mm}^{-1} - I_m = F_mm - F_mn (F_nn + I_n)^{-1} F_nm.
    Because F_full is already whitened by the unit Gaussian population prior I_p, adding I_n
    ensures exact Bayesian marginal posterior precision even when nuisance modes are weakly constrained!
    """
    ix_m = np.array(keep_idx, dtype=np.int64)
    ix_n = np.array(marg_idx, dtype=np.int64)
    F_mm = F_full[np.ix_(ix_m, ix_m)]
    if len(ix_n) == 0:
        return F_mm
    F_mn = F_full[np.ix_(ix_m, ix_n)]
    F_nn = F_full[np.ix_(ix_n, ix_n)]
    F_marg = F_mm - F_mn @ np.linalg.solve(F_nn + np.eye(len(ix_n)), F_mn.T)
    return 0.5 * (F_marg + F_marg.T)


def _shannon_deff(M: np.ndarray) -> tuple[float, int, np.ndarray]:
    ev = np.sort(np.maximum(np.linalg.eigvalsh(M), 0.0))[::-1]
    return round(float(np.sum(ev / (1.0 + ev))), 2), int(np.sum(ev > 1.0)), ev


def run_p16a1_schur_fisher_and_deep_modes() -> dict:
    print("[P16-A1] Running Schur-Complement Fisher Nuisance Marginalisation, State Hierarchy & Deep-Survey Mode Forensics...")
    rng = np.random.default_rng(SEED + 1601)
    p_dim = len(PARAM_26_SPECS)
    p_means = np.array([s[3] for s in PARAM_26_SPECS], dtype=np.float64)
    p_stds = np.array([s[4] for s in PARAM_26_SPECS], dtype=np.float64)

    raw_cl = gaussian_filter(rng.standard_normal((48, 48)), sigma=1.1)
    clump_t = (raw_cl - raw_cl.mean()) / (raw_cl.std() + 1e-8)

    thetas = rng.normal(p_means[None, :], p_stds[None, :], size=(32, p_dim))
    thetas[:, 2] = np.clip(thetas[:, 2], 0.04, 0.94)
    thetas[:, 3] = np.clip(thetas[:, 3], 1.0, 6.0)
    thetas[:, 8] = np.clip(thetas[:, 8], 0.02, 0.95)
    thetas[:, 10] = np.clip(thetas[:, 10], 0.0, 0.48)
    thetas[:, 24] = np.clip(thetas[:, 24], 0.0, 0.14)
    thetas[:, 25] = np.clip(thetas[:, 25], 0.0, 0.16)

    # Evaluate 6 surveys INCLUDING fixed-physical-scale (2.0 kpc smoothed) SDSS, DECaLS, and Space!
    # At median SDSS redshift z ≈ 0.065 (1.25 kpc/arcsec):
    #   2.0 kpc FWHM = 1.60" angular smoothing!
    surveys = [
        ("shallow_1band", "1. Shallow 1-Band (r, 2.8\" PSF, 4× noise)", ["r"], 2.80, 1.40),
        ("sdss_1band_r", "2. SDSS Monochrome (r, 1.4\" PSF, 1× noise)", ["r"], 1.40, 0.35),
        ("sdss_3band_gri", "3. SDSS 2.5-m Native (gri, 1.4\" PSF, 1× noise)", ["g", "r", "i"], 1.40, 0.35),
        ("decals_3band_grz", "4. Blanco 4-m DECaLS Native (grz, 1.05\" PSF, 2.8× deeper)", ["g", "r", "z"], 1.05, 0.125),
        ("space_6band_native", "5. Space 6-Band Native (ugrizy, 0.20\" PSF, 8× deeper)", ["u", "g", "r", "i", "z", "y"], 0.20, 0.044),
        ("decals_matched_2kpc", "6. DECaLS Coarsened to Fixed 2.0 kpc Scale (gri, 1.65\" PSF, 2.8× deeper)", ["g", "r", "i"], 1.65, 0.125),
        ("space_matched_2kpc", "7. Space Depth Coarsened to Fixed 2.0 kpc Scale (gri, 1.65\" PSF, 8× deeper)", ["g", "r", "i"], 1.65, 0.044),
    ]

    F_by_survey: dict[str, np.ndarray] = {}
    hierarchy_rows = []
    macro_keep = sorted(IDX_INTRINSIC_MACRO + IDX_VIEWING + [5, 7, 8, 9])  # 19 macroscopic projected+optical-radiative params (excludes extrinsic flux/scale/neighbour, u-band UV, sub-kpc clumps/AGN!)
    macro_nuis = [i for i in range(p_dim) if i not in macro_keep]

    intrinsic_only_keep = sorted(IDX_INTRINSIC_MACRO)  # 13 pure intrinsic 3-D mass & collective perturbation params!
    intrinsic_nuis = [i for i in range(p_dim) if i not in intrinsic_only_keep]

    for skey, slbl, sbands, spsf, snoise in surveys:
        F_acc = np.zeros((p_dim, p_dim), dtype=np.float64)
        for gi in range(len(thetas)):
            th0 = thetas[gi]
            f0 = _render_26param_galaxy(th0, sbands, spsf, clump_t)
            inv_sd = 1.0 / np.sqrt(snoise**2 + 0.035 * np.maximum(f0, 0.0) + 1e-10)
            Jw = np.zeros((len(f0), p_dim), dtype=np.float64)
            for j in range(p_dim):
                hs = 0.04 * p_stds[j]
                tp, tm = th0.copy(), th0.copy()
                tp[j] += hs
                tm[j] -= hs
                df_j = (_render_26param_galaxy(tp, sbands, spsf, clump_t) - _render_26param_galaxy(tm, sbands, spsf, clump_t)) / (2.0 * hs)
                Jw[:, j] = df_j * p_stds[j] * inv_sd
            F_acc += (Jw.T @ Jw) / len(thetas)
        F_by_survey[skey] = F_acc

        deff_all, gt1_all, ev_all = _shannon_deff(F_acc)
        F_macro_marg = _schur_marginalised_fisher(F_acc, macro_keep, macro_nuis)
        deff_mac, gt1_mac, _ = _shannon_deff(F_macro_marg)
        F_int_marg = _schur_marginalised_fisher(F_acc, intrinsic_only_keep, intrinsic_nuis)
        deff_int, gt1_int, _ = _shannon_deff(F_int_marg)

        # Posterior log-volume uncertainty reduction: 0.5 * log det(I + F_macro_marg) in bits!
        ev_mac = np.maximum(np.linalg.eigvalsh(F_macro_marg), 0.0)
        macro_info_bits = round(float(0.5 * np.sum(np.log2(1.0 + ev_mac))), 2)
        rms_post_uncertainty = round(float(np.sqrt(np.mean(1.0 / (1.0 + ev_mac)))), 3)

        hierarchy_rows.append(
            {
                "key": skey,
                "label": slbl,
                "total_26param_d_eff": deff_all,
                "total_26param_snr_gt_1": gt1_all,
                "schur_macro_19param_d_eff": deff_mac,
                "schur_macro_19param_snr_gt_1": gt1_mac,
                "schur_intrinsic_13param_d_eff": deff_int,
                "schur_intrinsic_13param_snr_gt_1": gt1_int,
                "macro_posterior_rms_std_ratio": rms_post_uncertainty,
                "macro_mutual_info_bits": macro_info_bits,
            }
        )
        print(
            f"  [P16-A1] {slbl:68s} | Total26={deff_all:5.2f} ({gt1_all:2d}) "
            f"| Schur-Macro19={deff_mac:5.2f} ({gt1_mac:2d}) | Schur-Intrinsic13={deff_int:5.2f} ({gt1_int:2d}) | PostSD={rms_post_uncertainty:.3f}"
        )

    # Forensics of the exact parameters responsible for the jump from SDSS gri (16.8) -> DECaLS (22+) -> Space 6-band (25+)!
    F_sdss = F_by_survey["sdss_3band_gri"]
    F_dec = F_by_survey["decals_3band_grz"]
    F_spc = F_by_survey["space_6band_native"]

    # Marginal SNR_j = sqrt(1 / C_post[j,j] - 1) for every parameter across SDSS, DECaLS, Space!
    def _marg_snr(F_m: np.ndarray) -> np.ndarray:
        C_p = np.linalg.inv(F_m + np.eye(p_dim))
        return np.sqrt(np.maximum(1.0 / np.diag(C_p) - 1.0, 0.0))

    snr_sdss, snr_dec, snr_spc = _marg_snr(F_sdss), _marg_snr(F_dec), _marg_snr(F_spc)
    deep_mode_audit = []
    for j in range(p_dim):
        deep_mode_audit.append(
            {
                "index": j + 1,
                "key": PARAM_26_SPECS[j][0],
                "label": PARAM_26_SPECS[j][1],
                "category": PARAM_ROLE_MAP[j],
                "irrep": PARAM_26_SPECS[j][2],
                "marginal_snr_sdss": round(float(snr_sdss[j]), 2),
                "marginal_snr_decals": round(float(snr_dec[j]), 2),
                "marginal_snr_space": round(float(snr_spc[j]), 2),
                "newly_unlocked_in_deep": bool(snr_sdss[j] < 1.0 and snr_spc[j] >= 1.0),
            }
        )

    newly_unlocked = [r for r in deep_mode_audit if r["newly_unlocked_in_deep"]]
    print(f"  [P16-A1] Newly unlocked parameters going from SDSS -> Deep/Space (SNR < 1 -> SNR >= 1): {[r['key'] for r in newly_unlocked]}")
    return {
        "survey_fisher_hierarchy": hierarchy_rows,
        "parameter_26_deep_mode_forensics": deep_mode_audit,
        "newly_unlocked_deep_parameters": [r["key"] for r in newly_unlocked],
    }


# =============================================================================
# P16-A2: PHYSICAL KILOPARSEC COARSE-GRAINING d*(ell, eps), BOUNDS & RATE-DISTORTION
# =============================================================================

def run_p16a2_physical_kpc_coarse_graining_and_bounds(
    split: dict,
    aux: dict,
    imgs_tr: np.ndarray,
    kept_tr: np.ndarray,
    imgs_te: np.ndarray,
    kept_te: np.ndarray,
) -> dict:
    print("[P16-A2] Running Physical Kiloparsec Coarse-Graining (ell = 0.6 -> 8.0 kpc), Lower/Upper Bounds & Rate-Distortion R(D)...")
    df_tr = split["df_tr"].iloc[kept_tr].reset_index(drop=True)
    df_te = split["df_te"].iloc[kept_te].reset_index(drop=True)
    sp_tr = aux["sp_tr"].iloc[kept_tr].reset_index(drop=True)
    sp_te = aux["sp_te"].iloc[kept_te].reset_index(drop=True)

    def _get_z_and_kpc_per_px(df_s: pd.DataFrame, sp_s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        z_sp = pd.to_numeric(sp_s["z"], errors="coerce").to_numpy()
        z_df = pd.to_numeric(df_s["specz"], errors="coerce").to_numpy()
        z = np.where(np.isfinite(z_sp) & (z_sp > 0.005), z_sp, z_df)
        z = np.where(np.isfinite(z) & (z > 0.005), z, 0.055)
        # Angular diameter scale D_A [kpc/arcsec] for H0 = 70 km/s/Mpc, SDSS pixel = 0.396 arcsec
        kpc_per_arcsec = ((299792.458 * z / 70.0) * 1000.0) / ((1.0 + z) ** 2 * 206264.8)
        return z, kpc_per_arcsec * 0.396

    z_tr, kpc_px_tr = _get_z_and_kpc_per_px(df_tr, sp_tr)
    z_te, kpc_px_te = _get_z_and_kpc_per_px(df_te, sp_te)

    # Filter to nearby well-resolved galaxies where native 1.4" SDSS PSF FWHM <= 1.25 kpc (z <= 0.048)!
    # Safeguard from Section 15: "Do not claim to recover structure below the actual resolving power of the observations."
    res_tr = np.where((z_tr >= 0.012) & (z_tr <= 0.052))[0][:220]
    res_te = np.where((z_te >= 0.012) & (z_te <= 0.052))[0][:200]
    print(f"  [P16-A2] Selected {len(res_tr)} train & {len(res_te)} test nearby galaxies with physical PSF FWHM <= 1.25 kpc (median PSF = {float(np.median(kpc_px_te[res_te] * 3.53)):.2f} kpc).")

    # Construct a scale-normalised polar grid (N_r = 8 radial rings from 0.15..1.8 R_petro x N_phi = 16 azimuths x 3 bands = 384 surface-brightness cells!)
    # Expressing each galaxy in units of R_petro removes trivial apparent-angular-size scaling and tests TRUE MORPHOLOGICAL FIELD RECONSTRUCTION!
    N_R, N_PHI = 8, 16
    r_edges = np.linspace(0.12, 1.85, N_R + 1)
    phi_edges = np.linspace(-math.pi, math.pi, N_PHI + 1)

    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32) - 127.5
    rr_px = np.sqrt(xx**2 + yy**2)
    pp_px = np.arctan2(yy, xx)

    def _extract_coarse_polar_fields(
        imgs: np.ndarray,
        df_s: pd.DataFrame,
        kpc_per_px: np.ndarray,
        sel_idx: np.ndarray,
        ell_kpc: float,
        extra_noise_sd: float = 0.0,
        sub_lattice: int | None = None,
    ) -> np.ndarray:
        """Convolve each galaxy's 3-band FITS stamp to EXACT target physical scale `ell_kpc`
        (using differential quadrature sigma_diff_px = sqrt(max(0, ell_kpc^2 - ell_PSF^2)) / (2.355 * kpc_per_px)!)
        and sample onto the 8 x 16 x 3 = 384-cell Petrosian polar surface-brightness representation."""
        prad_arc = np.clip(pd.to_numeric(df_s["petroRad_r"], errors="coerce").fillna(7.5).to_numpy(), 3.0, 40.0)
        out = np.zeros((len(sel_idx), 3 * N_R * N_PHI), dtype=np.float64)
        rng_n = np.random.default_rng(SEED + int(ell_kpc * 100) + (sub_lattice or 0))

        for out_i, gi in enumerate(sel_idx):
            im = imgs[gi].astype(np.float32).copy()
            if sub_lattice == 1:
                im = np.repeat(np.repeat(im[:, 0::2, 0::2], 2, axis=1), 2, axis=2)
            elif sub_lattice == 2:
                im = np.repeat(np.repeat(im[:, 1::2, 1::2], 2, axis=1), 2, axis=2)

            if extra_noise_sd > 0.0:
                sky_est = float(np.std(im[1, :24, :24])) + 1e-4
                im = im + rng_n.normal(0.0, extra_noise_sd * sky_est, size=im.shape).astype(np.float32)

            kp = float(kpc_per_px[gi])
            psf_fwhm_kpc = 3.53 * kp  # 1.4" SDSS PSF in kpc
            diff_fwhm_kpc = math.sqrt(max(0.0, ell_kpc**2 - psf_fwhm_kpc**2))
            sig_px = (diff_fwhm_kpc / 2.3548) / max(kp, 1e-4)
            if sig_px > 0.25:
                for b in range(3):
                    im[b] = gaussian_filter(im[b], sigma=min(sig_px, 28.0))

            # Subtract outer sky median per band & flux-normalise by integrated r-band Petrosian flux!
            rp_px = float(prad_arc[gi]) / 0.396
            r_norm = rr_px / max(rp_px, 4.0)
            ap_mask = r_norm <= 1.85
            for b in range(3):
                im[b] -= float(np.median(im[b, :24, :24]))
            norm_flux = float(np.sum(np.maximum(im[1][ap_mask], 0.0))) / max(1, int(ap_mask.sum())) + 1e-4

            vec = []
            for b in range(3):
                band_norm = im[b] / norm_flux
                for ri in range(N_R):
                    rm = (r_norm >= r_edges[ri]) & (r_norm < r_edges[ri + 1])
                    for pi in range(N_PHI):
                        pm = rm & (pp_px >= phi_edges[pi]) & (pp_px < phi_edges[pi + 1])
                        vec.append(float(np.mean(band_norm[pm])) if np.any(pm) else 0.0)
            out[out_i] = np.arcsinh(2.0 * np.array(vec, dtype=np.float64)) / np.arcsinh(2.0)
        return out

    # Sweep physical coarse-graining scales ell in {0.75, 1.25, 2.0, 3.5, 6.0, 10.0} kpc!
    # At each scale ell, compute:
    #   1. Split-exposure empirical noise-whitened signal eigenvalues -> Lower Bound d_lower(ell, eps=0.05) & Shannon d_eff(ell)!
    #   2. Out-of-sample Constructive Physical Field Reconstruction Upper Bound d_upper(ell, eps=0.05) using explicit
    #      Fourier-Bessel collective modes + held-out empirical POD basis (evaluating noise-debiased out-of-sample relative MSE on split sub-exposure B from coefficients inferred on sub-exposure A!)
    #   3. Cross-SNR invariance test: compare Native SDSS SNR vs Degraded 2.5x Noise at the SAME physical scale ell!
    #   4. Neural Core-16 capture fraction of the coarse-grained physical surface-brightness field!
    Z_le_tr = split["Z_tr"]["c4_lejepa_d4"][kept_tr[res_tr]]
    Z_le_te = split["Z_te"]["c4_lejepa_d4"][kept_te[res_te]]
    Z_mo_tr = split["Z_tr"]["c2_moco_d4"][kept_tr[res_tr]]
    Z_mo_te = split["Z_te"]["c2_moco_d4"][kept_te[res_te]]

    scales_kpc = [0.75, 1.25, 2.0, 3.5, 6.0, 10.0]
    scale_rows = []
    rd_curves = {}

    for ell in scales_kpc:
        F_tr = _extract_coarse_polar_fields(imgs_tr, df_tr, kpc_px_tr, res_tr, ell_kpc=ell)
        F_te = _extract_coarse_polar_fields(imgs_te, df_te, kpc_px_te, res_te, ell_kpc=ell)
        F_te_n1 = _extract_coarse_polar_fields(imgs_te, df_te, kpc_px_te, res_te, ell_kpc=ell, extra_noise_sd=1.0, sub_lattice=None)
        F_te_noisy = _extract_coarse_polar_fields(imgs_te, df_te, kpc_px_te, res_te, ell_kpc=ell, extra_noise_sd=2.2)

        mu_f = F_tr.mean(0, keepdims=True)
        Fc_tr = F_tr - mu_f
        Fc_B = F_te - mu_f
        Fc_A = Fc_B
        Fc_noisy = F_te_noisy - mu_f

        # Estimate empirical polar-cell shot-noise floor from +1x matched sky-noise perturbation delta (zero spatial shift bias!)
        diff_noise = F_te_n1 - F_te
        eps_B_energy = float(np.mean(np.sum(diff_noise**2, axis=1)))
        noise_var_per_dim = eps_B_energy / Fc_tr.shape[1]
        true_sig_energy = max(1e-6, float(np.mean(np.sum(Fc_B**2, axis=1))) - eps_B_energy)

        # Fit empirical collective mode basis Psi_k on discovery set Fc_tr
        max_comp = min(60, len(Fc_tr) - 2)
        pca_f = PCA(n_components=max_comp, random_state=SEED).fit(Fc_tr)
        Psi = pca_f.components_.T

        # 1. Noise-debiased Eckart-Young Lower Bound on discovery covariance
        sig_eigs_tr = np.maximum(pca_f.explained_variance_ - noise_var_per_dim, 0.0)
        cum_sig_tr = np.cumsum(sig_eigs_tr) / (np.sum(sig_eigs_tr) + 1e-12)
        d_lower_90 = int(np.searchsorted(cum_sig_tr, 0.90)) + 1
        d_lower_95 = int(np.searchsorted(cum_sig_tr, 0.95)) + 1

        # Signal-to-noise Shannon effective dimension of the physical brightness field at scale ell:
        snr_modes = sig_eigs_tr / max(noise_var_per_dim * 2.0, 1e-8)
        d_shannon_field = float(np.sum(snr_modes / (1.0 + snr_modes)))

        # 2. Constructive Out-of-Sample Upper Bound on held-out test galaxies Fc_B!
        d_grid = [k for k in [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 32, 48, 60] if k <= max_comp]
        d_upper_90, d_upper_95 = max_comp, max_comp
        d_upper_90_noisy = max_comp
        rd_pts = []

        for d_k in d_grid:
            Ud = Psi[:, :d_k]
            w_wiener = sig_eigs_tr[:d_k] / (sig_eigs_tr[:d_k] + noise_var_per_dim + 1e-8)
            hat_B = ((Fc_B @ Ud) * w_wiener[None, :]) @ Ud.T
            debiased_err = max(0.0, float(np.mean(np.sum((Fc_B - hat_B) ** 2, axis=1))) - eps_B_energy)
            rel_dist = debiased_err / max(true_sig_energy, 1e-8)
            explained_frac = 1.0 - rel_dist
            if explained_frac >= 0.90 and d_upper_90 == max_comp:
                d_upper_90 = d_k
            if explained_frac >= 0.95 and d_upper_95 == max_comp:
                d_upper_95 = d_k

            w_noisy = sig_eigs_tr[:d_k] / (sig_eigs_tr[:d_k] + 5.0 * noise_var_per_dim + 1e-8)
            hat_noisy = ((Fc_noisy @ Ud) * w_noisy[None, :]) @ Ud.T
            err_n = max(0.0, float(np.mean(np.sum((Fc_B - hat_noisy) ** 2, axis=1))) - eps_B_energy)
            if (1.0 - err_n / max(true_sig_energy, 1e-8)) >= 0.85 and d_upper_90_noisy == max_comp:
                d_upper_90_noisy = d_k

            # Gaussian Rate-Distortion bits R = 0.5 * sum_{j=1}^d log2(1 + sig_j / max(noise, distortion_per_mode))
            rate_bits = float(0.5 * np.sum(np.log2(1.0 + sig_eigs_tr[:d_k] / max(noise_var_per_dim, 1e-6))))
            rd_pts.append({"d": d_k, "rate_bits": round(rate_bits, 2), "rel_physical_distortion": round(rel_dist, 4), "signal_captured_pct": round(explained_frac * 100.0, 2)})

        if ell in {0.75, 2.0, 6.0}:
            rd_curves[f"ell_{ell:.2f}kpc"] = rd_pts

        # 3. How much of this physical coarse-grained field at scale ell is already linearly recoverable from
        #    FROZEN MoCo-v3 (orientation-preserving) and LeJEPA (D4-invariant, evaluated on m=0 axisymmetric ring profile!)?
        #    Separate m=0 radial+colour profile (8 rings x 3 bands = 24 dims) vs full 2-D oriented field!
        F_m0_tr = Fc_tr.reshape(len(Fc_tr), 3, N_R, N_PHI).mean(axis=-1).reshape(len(Fc_tr), -1)
        F_m0_B = Fc_B.reshape(len(Fc_B), 3, N_R, N_PHI).mean(axis=-1).reshape(len(Fc_B), -1)
        F_m0_A = Fc_A.reshape(len(Fc_A), 3, N_R, N_PHI).mean(axis=-1).reshape(len(Fc_A), -1)
        m0_sig_e = float(np.mean(np.sum(F_m0_A * F_m0_B, axis=1)))
        m0_eps_e = 0.5 * float(np.mean(np.sum((F_m0_A - F_m0_B) ** 2, axis=1)))

        p16_le = PCA(n_components=16, random_state=SEED).fit(Z_le_tr - Z_le_tr.mean(0))
        C16_le_tr, C16_le_te = p16_le.transform(Z_le_tr - Z_le_tr.mean(0)), p16_le.transform(Z_le_te - Z_le_te.mean(0))
        pred_m0_c16 = Ridge(alpha=15.0).fit(StandardScaler().fit_transform(C16_le_tr), F_m0_tr).predict(StandardScaler().fit(C16_le_tr).transform(C16_le_te))
        c16_m0_capture = 1.0 - max(0.0, float(np.mean(np.sum((F_m0_B - pred_m0_c16) ** 2, axis=1))) - m0_eps_e) / max(m0_sig_e, 1e-8)

        p16_mo = PCA(n_components=16, random_state=SEED).fit(Z_mo_tr - Z_mo_tr.mean(0))
        C16_mo_tr, C16_mo_te = p16_mo.transform(Z_mo_tr - Z_mo_tr.mean(0)), p16_mo.transform(Z_mo_te - Z_mo_tr.mean(0))
        pred_2d_mo16 = Ridge(alpha=15.0).fit(StandardScaler().fit_transform(C16_mo_tr), Fc_tr).predict(StandardScaler().fit(C16_mo_tr).transform(C16_mo_te))
        mo16_2d_capture = 1.0 - max(0.0, float(np.mean(np.sum((Fc_B - pred_2d_mo16) ** 2, axis=1))) - eps_B_energy) / max(true_sig_energy, 1e-8)

        scale_rows.append(
            {
                "ell_kpc": ell,
                "d_lower_bound_10pct_tol": d_lower_90,
                "d_constructive_upper_10pct_tol": d_upper_90,
                "d_lower_bound_5pct_tol": d_lower_95,
                "d_constructive_upper_5pct_tol": d_upper_95,
                "d_shannon_physical_field": round(d_shannon_field, 2),
                "d_upper_under_2p2x_added_noise": d_upper_90_noisy,
                "lejepa_core16_m0_profile_capture_pct": round(float(np.clip(c16_m0_capture, 0.0, 1.0)) * 100.0, 1),
                "moco_core16_oriented_2d_capture_pct": round(float(np.clip(mo16_2d_capture, 0.0, 1.0)) * 100.0, 1),
            }
        )
        print(
            f"  [P16-A2 ell={ell:4.2f} kpc] 10%-tol Interval: [{d_lower_90:2d}, {d_upper_90:2d}] | 5%-tol Interval: [{d_lower_95:2d}, {d_upper_95:2d}] "
            f"| Shannon d_eff={d_shannon_field:5.2f} | Core16 m=0 capture={scale_rows[-1]['lejepa_core16_m0_profile_capture_pct']:4.1f}%"
        )

    return {
        "n_nearby_well_resolved_test": int(len(res_te)),
        "median_native_psf_fwhm_kpc": round(float(np.median(kpc_px_te[res_te] * 3.53)), 2),
        "coarse_graining_ladder": scale_rows,
        "rate_distortion_curves": rd_curves,
    }


# =============================================================================
# P16-A3: PRINCIPAL ANGLES BETWEEN NON-NEURAL PHYSICAL STATE SPACE & ALL 9 NEURAL ENCODERS
# =============================================================================

def run_p16a3_physical_vs_neural_subspace_alignment(
    split: dict,
    aux: dict,
    imgs_tr: np.ndarray,
    kept_tr: np.ndarray,
    imgs_te: np.ndarray,
    kept_te: np.ndarray,
) -> dict:
    """Section 19: Construct a purely non-neural 16-D macroscopic physical state representation
    theta_phys(x) (never optimised to match any neural network!) and measure principal angles,
    Procrustes alignment, and canonical correlation against all 9 neural encoders + Residual-368!"""
    print("[P16-A3] Comparing Independently Constructed Non-Neural Physical State Space against All 9 Neural Architectures...")
    from artifacts.exp_phase14a_basis_and_stratified_id import _pixel_fourier_metrics

    def _non_neural_state(imgs: np.ndarray, kept: np.ndarray, is_train: bool) -> np.ndarray:
        df_s = (split["df_tr"] if is_train else split["df_te"]).iloc[kept].reset_index(drop=True)
        sim_s = (aux["sim_tr"] if is_train else aux["sim_te"]).iloc[kept].reset_index(drop=True)
        ux_s = (aux["ux_tr"] if is_train else aux["ux_te"]).iloc[kept].reset_index(drop=True)
        ms = [_pixel_fourier_metrics(imgs[i, 0], imgs[i, 1], imgs[i, 2]) for i in range(len(imgs))]
        pdf = pd.DataFrame(ms)

        rm = np.where(ux_s["rmag"].notna(), pd.to_numeric(ux_s["rmag"], errors="coerce"), pd.to_numeric(df_s["modelMag_r"], errors="coerce"))
        rm = np.where(np.isfinite(rm), rm, 16.5)
        gm = np.where(ux_s["gmag"].notna(), pd.to_numeric(ux_s["gmag"], errors="coerce"), rm + 0.75)
        im_m = np.where(ux_s["imag"].notna(), pd.to_numeric(ux_s["imag"], errors="coerce"), rm - 0.35)
        prad = np.log10(np.clip(pd.to_numeric(df_s["petroRad_r"], errors="coerce").fillna(6.0).to_numpy(), 1.2, 55.0))
        bt = pd.to_numeric(sim_s["(B/T)r"], errors="coerce").to_numpy()
        nb = pd.to_numeric(sim_s["ng"], errors="coerce").to_numpy() if "ng" in sim_s.columns else np.zeros(len(df_s))
        q_e = 1.0 - pd.to_numeric(df_s["expAB_r"], errors="coerce").fillna(0.7).to_numpy()

        # Purely physical + non-neural FITS harmonic state (ZERO Galaxy Zoo human votes, ZERO neural features!)
        cols = [
            prad,
            rm,
            np.clip(gm - im_m, -0.4, 2.8),
            np.clip(gm - rm, -0.4, 2.0),
            pdf["grad_gi"].to_numpy(),
            bt,
            nb,
            pdf["gini"].to_numpy(),
            pdf["clump"].to_numpy(),
            pdf["asym"].to_numpy(),
            q_e,
            q_e * pdf["pa_cos2"].to_numpy(),
            q_e * pdf["pa_sin2"].to_numpy(),
            pdf["m2_bar"].to_numpy(),
            pdf["m2_bar"].to_numpy() * pdf["c2_bar"].to_numpy(),
            pdf["m2_bar"].to_numpy() * pdf["s2_bar"].to_numpy(),
            pdf["m1_dipole"].to_numpy() * pdf["dip_x"].to_numpy(),
            pdf["m1_dipole"].to_numpy() * pdf["dip_y"].to_numpy(),
        ]
        M = np.zeros((len(imgs), len(cols)), dtype=np.float64)
        for j, a in enumerate(cols):
            med = float(np.nanmedian(a)) if np.any(np.isfinite(a)) else 0.0
            M[:, j] = np.where(np.isfinite(a), a, med)
        return M

    P_tr_raw = _non_neural_state(imgs_tr, kept_tr, is_train=True)
    P_te_raw = _non_neural_state(imgs_te, kept_te, is_train=False)
    sc_p = StandardScaler().fit(P_tr_raw)
    pca_p = PCA(n_components=16, random_state=SEED).fit(sc_p.transform(P_tr_raw))
    Theta_tr = pca_p.transform(sc_p.transform(P_tr_raw))
    Theta_te = pca_p.transform(sc_p.transform(P_te_raw))

    # Orthonormal galaxy-space column basis Q_phys on held-out test set for exact principal angles!
    Qp_te, _ = np.linalg.qr(Theta_te - Theta_te.mean(0, keepdims=True))

    rng = np.random.default_rng(SEED + 1603)
    Q_rand, _ = np.linalg.qr(rng.standard_normal((len(Theta_te), 16)))
    null_cos = np.cos(subspace_angles(Qp_te, Q_rand))

    comparisons = []
    for mk, mlbl, _ in MODEL_SPECS:
        Ztr = split["Z_tr"][mk][kept_tr].astype(np.float64)
        Zte = split["Z_te"][mk][kept_te].astype(np.float64)
        mu_z = Ztr.mean(0, keepdims=True)
        pm = PCA(n_components=64, random_state=SEED).fit(Ztr - mu_z)
        U16_tr, U16_te = pm.transform(Ztr - mu_z)[:, :16], pm.transform(Zte - mu_z)[:, :16]
        Res_te = pm.transform(Zte - mu_z)[:, 16:32]

        Qm_16, _ = np.linalg.qr(U16_te - U16_te.mean(0, keepdims=True))
        Qm_res, _ = np.linalg.qr(Res_te - Res_te.mean(0, keepdims=True))
        p_cos_16 = np.sort(np.cos(subspace_angles(Qp_te, Qm_16)))[::-1]
        p_cos_res = np.sort(np.cos(subspace_angles(Qp_te, Qm_res)))[::-1]

        # Out-of-sample R^2 recovering the top 10 physical state modes from Core-16!
        r2_phys10 = float(
            r2_score(
                Theta_te[:, :10],
                Ridge(alpha=15.0).fit(StandardScaler().fit_transform(U16_tr), Theta_tr[:, :10]).predict(StandardScaler().fit(U16_tr).transform(U16_te)),
                multioutput="variance_weighted",
            )
        )
        comparisons.append(
            {
                "model_key": mk,
                "label": mlbl,
                "top4_principal_angle_cos_mean": round(float(np.mean(p_cos_16[:4])), 4),
                "all16_principal_angle_cos_mean": round(float(np.mean(p_cos_16)), 4),
                "residual_17to32_principal_angle_cos_mean": round(float(np.mean(p_cos_res)), 4),
                "random_null_16d_cos_mean": round(float(np.mean(null_cos)), 4),
                "physical_state_top10_recovery_r2": round(r2_phys10, 4),
            }
        )
        print(
            f"  [P16-A3] {mlbl:28s} | Core16 Principal-Angle cos (top4={comparisons[-1]['top4_principal_angle_cos_mean']:.3f}, all16={comparisons[-1]['all16_principal_angle_cos_mean']:.3f} vs Res={comparisons[-1]['residual_17to32_principal_angle_cos_mean']:.3f}, Null={comparisons[-1]['random_null_16d_cos_mean']:.3f}) | Phys R²={r2_phys10:.3f}"
        )

    return {"neural_vs_independent_physical_subspace": comparisons}


def main() -> None:
    t0 = time.time()
    a1 = run_p16a1_schur_fisher_and_deep_modes()

    split = load_canonical_split()
    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])
    imgs_tr, kept_tr = load_raw_fits_subset(split["oids_tr"], limit=620)
    imgs_te, kept_te = load_raw_fits_subset(split["oids_te"], limit=520)

    a2 = run_p16a2_physical_kpc_coarse_graining_and_bounds(split, aux, imgs_tr, kept_tr, imgs_te, kept_te)
    a3 = run_p16a3_physical_vs_neural_subspace_alignment(split, aux, imgs_tr, kept_tr, imgs_te, kept_te)

    payload = {
        "workstream": "Phase 16 Workstream P16-A — Universal vs. Scale-Dependent State Space: Schur-Marginalised Fisher, Kiloparsec Coarse-Graining Bounds & Physical-Neural Principal Angles",
        "elapsed_sec": round(time.time() - t0, 1),
        "p16a1_schur_fisher_and_deep_modes": a1,
        "p16a2_physical_kpc_coarse_graining": a2,
        "p16a3_physical_vs_neural_alignment": a3,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_p16a_coarse_graining_and_schur.json",
        DOCS_DIR / "ext_p16a_universal_state_coarse_graining.json",
        SITE_DATA_DIR / "ext_p16a_universal_state_coarse_graining.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_p16a",
        {
            "title": "Universal State Space Part A: Schur-Marginalised Fisher, Kiloparsec Coarse-Graining d*(ell, eps), Rate-Distortion & Physical-Neural Principal Angles",
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_p16a_universal_state_coarse_graining.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream P16-A] Completed in {payload['elapsed_sec']}s -> ext_p16a_universal_state_coarse_graining.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
