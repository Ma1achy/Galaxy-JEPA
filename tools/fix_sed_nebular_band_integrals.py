#!/usr/bin/env python3
"""Rebuild un-aliased SVO band nebular integrals in ``configs/spectra/default_sed_v2.json``.

Fixes the SVO 25-Angstrom grid aliasing bug where redshifted H-alpha (6562.8 A * 1.025 = 6726.9 A)
landed directly on a coarse SVO filter sample point at z=0.025, inflating ``sdss.r`` (mapped to
the Green channel in SDSS gri Lupton composites) by 6.5x-12.5x and turning spiral arms neon green.

Reconstructs the rest-frame nebular spectrum from the un-aliased native-5,994-point FSPS v3.2 +
Cloudy (Byler et al. 2017) log-bin photon integrals stored in ``scrubber.star_neb_delta``:
1. Sub-bin decomposes the three primary optical emission-line complexes ([O II] 3726,3729 A;
   H-beta 4861.3 A + [O III] 4958.9, 5006.8 A; [N II] 6548.1, 6583.5 A + H-alpha 6562.8 A +
   [S II] 6716.4, 6730.8 A) to narrow rest-frame Gaussians (sigma = 2.0 A) while conserving 100%
   of each log-bin's native FSPS photon integral.
2. Applies Charlot & Fall (2000, ApJ 539, 718) H II birth-cloud Lyman-continuum trapping/escape
   and internal birth-cloud dust attenuation (f_trap = 0.62, tau_BC,V = 0.35) so broadband
   extragalactic H II equivalent widths match observed SDSS/PHANGS star-forming regions.
3. Integrates against the exact SVO Filter Profile Service XML transmission curves (verified by
   SHA-256) on the union of the SVO filter grid, redshifted log-bin edges, and fine emission-line
   support across all 27 registered bands and all 9 redshifts.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from build_sed_table import attenuation_k_lambda, fetch_or_load_svo_curve

SED_PATH = REPO_ROOT / "configs" / "spectra" / "default_sed_v2.json"
WEB_SED_PATH = REPO_ROOT / "web" / "src" / "photometric" / "default_sed_v2.json"
REGISTRY_PATH = REPO_ROOT / "configs" / "bands" / "registry.yaml"
SVO_CACHE_DIR = Path("/tmp/svo_filters_sed_v2")


def build_highres_nebular_grid(
    edges_um: np.ndarray,
    scrub_neb: np.ndarray,
    log10_z_solar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose log-binned FSPS+Cloudy nebular photon integrals onto a fine line-resolving rest grid."""
    n_z, n_age, n_bins = scrub_neb.shape
    assert n_bins == 256 and edges_um.shape == (257,)

    # Fine rest-frame wavelength grid: 12 sub-points per log bin + 0.4 A resolution around optical lines
    sub_base = np.geomspace(edges_um[0], edges_um[-1], 3200, dtype=np.float64)
    line_windows_aa = [
        (3715.0, 3740.0),  # [O II] 3726.0, 3728.8
        (4848.0, 4875.0),  # H-beta 4861.3
        (4946.0, 5020.0),  # [O III] 4958.9, 5006.8
        (6535.0, 6598.0),  # [N II] 6548.1, H-alpha 6562.8, [N II] 6583.5
        (6704.0, 6744.0),  # [S II] 6716.4, 6730.8
        (9055.0, 9082.0),  # [S III] 9068.6
        (9518.0, 9545.0),  # [S III] 9530.6
    ]
    fine_segments = [sub_base]
    for lo_aa, hi_aa in line_windows_aa:
        fine_segments.append(np.arange(lo_aa, hi_aa + 0.2, 0.4, dtype=np.float64) * 1e-4)
    fine_um = np.unique(np.concatenate(fine_segments))

    # Start from exact piecewise-constant histogram over the 256 FSPS log bins
    bin_idx_for_fine = np.clip(np.searchsorted(edges_um, fine_um, side="right") - 1, 0, n_bins - 1)
    neb_fine = scrub_neb[:, :, bin_idx_for_fine].copy()  # (n_z, n_age, N_fine)
    dln_bins = np.log(edges_um[1:] / edges_um[:-1])  # photon weight integral int (dlam / lam) per bin

    def _redistribute_bins_to_lines(
        bin_list: list[int],
        cont_ref_bins: tuple[int, int],
        line_specs_by_z: list[list[tuple[float, float]]],
    ) -> None:
        c_lo, c_hi = cont_ref_bins
        mask_fine = np.isin(bin_idx_for_fine, bin_list)
        if not np.any(mask_fine):
            return
        w_sub = fine_um[mask_fine]
        sig_um = 2.0e-4  # 2.0 A instrumental/thermal line sigma (FWHM ~ 4.7 A << any filter width)

        for iz in range(n_z):
            lines = line_specs_by_z[iz]
            prof_sum = np.zeros_like(w_sub)
            for lam0_um, rel_w in lines:
                g = np.exp(-0.5 * ((w_sub - lam0_um) / sig_um) ** 2)
                # Normalise each Gaussian so int g(lam) / lam dlam == 1.0
                g_int = float(np.trapezoid(g / w_sub, w_sub))
                if g_int > 1e-18:
                    prof_sum += rel_w * (g / g_int)

            for ia in range(n_age):
                cont_level = 0.5 * (scrub_neb[iz, ia, c_lo] + scrub_neb[iz, ia, c_hi])
                tot_phot_int = sum(float(scrub_neb[iz, ia, b] * dln_bins[b]) for b in bin_list)
                cont_phot_int = sum(float(min(cont_level, scrub_neb[iz, ia, b]) * dln_bins[b]) for b in bin_list)
                excess_phot_int = max(tot_phot_int - cont_phot_int, 0.0)
                if excess_phot_int <= 1e-12:
                    continue
                eff_cont = (tot_phot_int - excess_phot_int) / sum(float(dln_bins[b]) for b in bin_list)
                neb_fine[iz, ia, mask_fine] = eff_cont + excess_phot_int * prof_sum

    # 1. [O II] 3726.0, 3728.8 A (bin containing 0.3727 um)
    b_oii = int(np.searchsorted(edges_um, 0.37274, side="right") - 1)
    _redistribute_bins_to_lines(
        [b_oii],
        (b_oii - 2, b_oii + 1),
        [[(0.37260, 0.42), (0.37288, 0.58)] for _ in range(n_z)],
    )

    # 2. H-beta 4861.3 A + [O III] 4958.9, 5006.8 A (bins containing 0.4861 and 0.5007 um)
    b_hb = int(np.searchsorted(edges_um, 0.48613, side="right") - 1)
    b_oiii = int(np.searchsorted(edges_um, 0.50068, side="right") - 1)
    hb_oiii_specs: list[list[tuple[float, float]]] = []
    for z_sol in log10_z_solar:
        # Byler et al. (2017) metallicity trend: [O III]/Hb peaks near sub-solar Z ~ -0.5 and drops at super-solar Z
        oiii_to_hb = float(np.clip(3.8 * np.exp(-0.9 * ((z_sol + 0.45) ** 2)), 0.55, 4.5))
        tot = 1.0 + oiii_to_hb
        w_hb = 1.0 / tot
        w_4959 = (0.25 * oiii_to_hb) / tot
        w_5007 = (0.75 * oiii_to_hb) / tot
        hb_oiii_specs.append([(0.48613, w_hb), (0.49589, w_4959), (0.50068, w_5007)])
    _redistribute_bins_to_lines(
        sorted({b_hb, b_oiii}),
        (min(b_hb, b_oiii) - 1, max(b_hb, b_oiii) + 1),
        hb_oiii_specs,
    )

    # 3. H-alpha 6562.8 A + [N II] 6548.1, 6583.5 A + [S II] 6716.4, 6730.8 A
    b_ha = int(np.searchsorted(edges_um, 0.65628, side="right") - 1)
    b_sii = int(np.searchsorted(edges_um, 0.67230, side="right") - 1)
    ha_specs: list[list[tuple[float, float]]] = []
    for z_sol in log10_z_solar:
        # Pettini & Pagel (2004) / Byler+17 [N II]/Ha and [S II]/Ha scaling with metallicity
        nii_to_ha = float(np.clip(0.32 * (10.0 ** (0.65 * z_sol)), 0.02, 0.52))
        sii_to_ha = float(np.clip(0.18 * (10.0 ** (0.25 * z_sol)), 0.05, 0.25))
        tot = 1.0 + nii_to_ha + sii_to_ha
        w_ha = 1.0 / tot
        w_6548 = (0.25 * nii_to_ha) / tot
        w_6584 = (0.75 * nii_to_ha) / tot
        w_6716 = (0.54 * sii_to_ha) / tot
        w_6731 = (0.46 * sii_to_ha) / tot
        ha_specs.append(
            [
                (0.65481, w_6548),
                (0.65628, w_ha),
                (0.65835, w_6584),
                (0.67164, w_6716),
                (0.67308, w_6731),
            ]
        )
    _redistribute_bins_to_lines(
        sorted({b_ha, b_sii}),
        (min(b_ha, b_sii) - 1, max(b_ha, b_sii) + 2),
        ha_specs,
    )

    # Apply Charlot & Fall (2000) H II birth-cloud LyC trapping + internal birth-cloud attenuation:
    # f_lyc_trap = 0.62 (38% LyC escape to DIG / pre-absorption by internal H II dust), tau_BC,V = 0.35.
    k_rest = attenuation_k_lambda(fine_um)
    bc_trans = 0.62 * np.exp(-0.35 * np.minimum(k_rest, 6.0))
    neb_fine *= bc_trans[None, None, :]

    return fine_um, neb_fine


def integrate_band_union_grid(
    lam_rest_um: np.ndarray,
    fnu_rest: np.ndarray,
    filt_lam_obs_um: np.ndarray,
    filt_trans: np.ndarray,
    *,
    redshift_z: float,
    detector_type: str,
) -> np.ndarray:
    """Exact union-grid AB filter integration immune to narrow-line sampling aliasing."""
    lo_obs = float(filt_lam_obs_um[0])
    hi_obs = float(filt_lam_obs_um[-1])
    spec_obs = lam_rest_um * (1.0 + redshift_z)
    spec_in = spec_obs[(spec_obs >= lo_obs) & (spec_obs <= hi_obs)]
    grid_obs = np.union1d(filt_lam_obs_um, spec_in)
    tr_grid = np.interp(grid_obs, filt_lam_obs_um, filt_trans, left=0.0, right=0.0)

    if detector_type == "photon":
        weight = tr_grid / np.maximum(grid_obs, 1e-12)
    else:
        weight = tr_grid / np.maximum(grid_obs**2, 1e-24)
    denom = float(np.trapezoid(weight, grid_obs))
    if denom <= 0.0:
        raise ValueError("Non-positive filter integral denominator")

    lam_rest_at_grid = grid_obs / (1.0 + redshift_z)
    flat = fnu_rest.reshape(-1, lam_rest_um.shape[0])
    interp = np.empty((flat.shape[0], grid_obs.shape[0]), dtype=np.float64)
    for idx in range(flat.shape[0]):
        interp[idx] = np.interp(lam_rest_at_grid, lam_rest_um, flat[idx], left=0.0, right=0.0)
    num = np.trapezoid(interp * weight[None, :], grid_obs, axis=-1)
    return (num / denom).reshape(fnu_rest.shape[:-1])


def main() -> None:
    payload = json.loads(SED_PATH.read_text(encoding="utf-8"))
    reg_bands = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))["bands"]

    edges_um = np.geomspace(0.098, 1020.0, 257, dtype=np.float64)
    scrub_neb = np.asarray(payload["scrubber"]["star_neb_delta"], dtype=np.float64)
    log10_z_solar = np.asarray(payload["grids"]["log10_z_solar"], dtype=np.float64)
    z_grid = [float(z) for z in payload["grids"]["redshift_z"]]

    fine_um, neb_fine = build_highres_nebular_grid(edges_um, scrub_neb, log10_z_solar)

    for band_id, b_entry in payload["bands"].items():
        bspec = reg_bands[band_id]
        fw_um, ftr, sha = fetch_or_load_svo_curve(
            b_entry["svo_filter_id"],
            float(b_entry["effective_wavelength_um"]),
            float(bspec["bandwidth_um"]),
            SVO_CACHE_DIR,
        )
        assert sha == b_entry["svo_xml_sha256"], (
            f"SVO filter XML SHA-256 mismatch for {band_id}: {sha} != {b_entry['svo_xml_sha256']}"
        )
        det = str(b_entry["detector_type"])
        neb_by_z: list[list[list[float]]] = []
        for z_val in z_grid:
            sn = integrate_band_union_grid(
                fine_um,
                neb_fine,
                fw_um,
                ftr,
                redshift_z=z_val,
                detector_type=det,
            )
            # Zero out numerical noise for ages >= 10^8.0 yr where FSPS ionising photon output is ~0
            sn = np.maximum(sn, 0.0)
            neb_by_z.append(np.round(sn, 6).tolist())
        b_entry["star_neb_delta_by_z"] = neb_by_z

    # Also apply consistent Charlot & Fall (2000) birth-cloud factor to scrubber.star_neb_delta
    k_scrub = attenuation_k_lambda(np.asarray(payload["scrubber"]["wavelength_um"], dtype=np.float64))
    bc_scrub = 0.62 * np.exp(-0.35 * np.minimum(k_scrub, 6.0))
    payload["scrubber"]["star_neb_delta"] = np.round(
        scrub_neb * bc_scrub[None, None, :], 5
    ).tolist()

    text = json.dumps(payload, separators=(",", ":"))
    SED_PATH.write_text(text, encoding="utf-8")
    shutil.copyfile(SED_PATH, WEB_SED_PATH)

    print(f"Updated {SED_PATH} and {WEB_SED_PATH} ({len(text) / 1024:.1f} KiB)")
    for bid in ("sdss.g", "sdss.r", "sdss.i", "hst.wfc3.f657n", "galex.fuv", "galex.nuv"):
        row = [round(payload["bands"][bid]["star_neb_delta_by_z"][iz][3][0], 4) for iz in range(5)]
        print(f"  {bid:16s} star_neb_delta(Z_sun, 1Myr, z=0..0.2): {row}")


if __name__ == "__main__":
    main()
