"""Offline builder for ``configs/spectra/default_sed_v2.json`` from published templates.

Ingests:
1. **FSPS v3.2** (Conroy, Gunn & White 2009; Conroy & Gunn 2010; MIT License) simple stellar
   population (SSP) spectra and **FSPS / Cloudy** nebular continuum + emission lines
   (Byler et al. 2017), via the pre-tabulated DSPS HDF5 archives
   (``ssp_data_continuum_fsps_v3.2_lgmet_age.h5`` and ``ssp_data_fsps_v3.2_lgmet_age.h5``,
   BSD-3-Clause, Hearin et al. 2023).
2. **Draine & Li (2007)** Milky Way (``MW3.1_00 .. MW3.1_60``) silicate-graphite-PAH infrared
   dust emission spectra (``DL07spec.tgz``).
3. **SVO Filter Profile Service** measured filter transmission curves for every band registered
   in ``configs/bands/registry.yaml``.

Integrates all registered bands at the native spectral resolution of FSPS (5,994 wavelengths,
91 Å – 1 cm) and Draine & Li 2007 (1,001 wavelengths, 1 µm – 1 cm) across a redshift K-correction
grid ``z in [0.0, 0.025, 0.05, 0.10, 0.20]``. Also exports a coarse broadband scrubber continuum
grid (documented explicitly as broadband-only; narrow stellar absorption features such as Mg b
or TiO are not resolved on the scrubber grid) plus discrete nebular emission line luminosities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

C_LIGHT_UM_HZ = 2.99792458e14  # speed of light in um * Hz
C_LIGHT_AA_HZ = 2.99792458e18  # speed of light in Angstrom * Hz
LSUN_ERG_S = 3.828e33  # IAU nominal solar luminosity (erg / s)
MPC_TO_CM = 3.085677581491367e24
NMGY_TO_ERG_S_CM2_HZ = 3.631e-29  # 1 nanomaggy = 3.631e-6 Jy = 3.631e-29 erg/s/cm^2/Hz

# Sun SDSS r-band AB absolute magnitude M_{r,sun} = 4.65 (Willmer 2018, ApJS, 236, 47).
# 1e6 * L_{sun,r} placed at D_L = 1 Mpc (z -> 0) yields:
#   F_nMgy = 1e6 * 10^((22.5 - 4.65)/2.5) * (10 pc / 1 Mpc)^2 = 10^3.14 = 1380.3842646 nMgy.
LUM_1E6_LSUN_R_TO_NMGY_MPC2 = float(10.0 ** (6.0 + (22.5 - 4.65) / 2.5 - 10.0))

# 1e6 * L_{sun,bol} bolometric IR luminosity per unit Hz^-1 template integral at D_L = 1 Mpc:
LUM_1E6_LSUN_BOL_TO_NMGY_MPC2 = float(
    (1.0e6 * LSUN_ERG_S) / (4.0 * math.pi * (MPC_TO_CM**2) * NMGY_TO_ERG_S_CM2_HZ)
)

# Selected 22 ages in log10(age / yr) spanning 1 Myr -> 14.1 Gyr
TARGET_LOG10_AGE_YR = [
    6.00,
    6.20,
    6.40,
    6.55,
    6.70,
    6.85,
    7.00,
    7.20,
    7.40,
    7.60,
    7.85,
    8.10,
    8.35,
    8.60,
    8.85,
    9.10,
    9.30,
    9.50,
    9.70,
    9.85,
    10.00,
    10.15,
]

# Selected 5 metallicities in log10(Z / Z_sun) where log10(Z_sun) = -1.84771165 (Z_sun = 0.0142)
FSPS_LOG10_Z_SUN = -1.84771165
TARGET_LOG10_Z_SOLAR = [-1.50, -1.00, -0.50, 0.00, 0.25]

# Selected 5 Draine & Li (2007) Milky Way R_V=3.1 grain models and 10 U_min values
DL07_MODELS: list[tuple[str, float]] = [
    ("MW3.1_00", 0.0047),
    ("MW3.1_10", 0.0112),
    ("MW3.1_20", 0.0177),
    ("MW3.1_40", 0.0319),
    ("MW3.1_60", 0.0458),
]
DL07_UMIN_STRS: list[tuple[str, float]] = [
    ("0.10", 0.10),
    ("0.20", 0.20),
    ("0.40", 0.40),
    ("0.70", 0.70),
    ("1.00", 1.00),
    ("2.00", 2.00),
    ("4.00", 4.00),
    ("8.00", 8.00),
    ("15.0", 15.0),
    ("25.0", 25.0),
]

REDSHIFT_GRID = [0.0, 0.025, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 4.00]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_or_load_svo_curve(
    svo_id: str,
    eff_um: float,
    bw_um: float,
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load or download an SVO Filter Profile Service transmission curve (wavelength in um)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = svo_id.replace("/", "__") + ".xml"
    xml_path = cache_dir / safe_name
    if not xml_path.exists():
        url = "http://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=" + urllib.parse.quote(svo_id)
        urllib.request.urlretrieve(url, xml_path)

    text = xml_path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(text)
    waves_aa: list[float] = []
    trans: list[float] = []
    for tr in root.iter("TR"):
        tds = list(tr.iter("TD"))
        if len(tds) >= 2 and tds[0].text and tds[1].text:
            w = float(tds[0].text.strip())
            t = float(tds[1].text.strip())
            if t >= 0.0 and math.isfinite(w) and math.isfinite(t):
                waves_aa.append(w)
                trans.append(t)

    if len(waves_aa) < 4 or max(trans) <= 0.0:
        raise RuntimeError(f"Failed to parse valid SVO curve for {svo_id} from {xml_path}")

    w_um = np.asarray(waves_aa, dtype=np.float64) * 1e-4
    tr_arr = np.asarray(trans, dtype=np.float64)
    order = np.argsort(w_um)
    return w_um[order], tr_arr[order], sha256_file(xml_path)


def ab_band_average_fnu(
    lam_rest_um: np.ndarray,
    fnu_rest: np.ndarray,
    filt_lam_obs_um: np.ndarray,
    filt_trans: np.ndarray,
    *,
    redshift_z: float,
    detector_type: str,
) -> np.ndarray:
    """Integrate rest-frame ``fnu_rest(..., N_lam)`` through an observed-frame filter in AB units.

    Integrates on the exact union of ``filt_lam_obs_um`` and redshifted ``lam_rest_um * (1 + z)``
    inside the filter support so narrow nebular emission lines are never aliased or inflated by
    coarse SVO filter grid spacing.
    """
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


def parse_dl07_spectrum(path: Path) -> tuple[float, np.ndarray, np.ndarray]:
    """Parse a Draine & Li (2007) ASCII file.

    Returns ``(power_per_H_erg_s, lam_um_ascending, unit_bol_fnu_hz_inv)`` where
    ``integral unit_bol_fnu dnu == 1`` across the tabulated IR range.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    power_per_h: float | None = None
    lam_list: list[float] = []
    nu_dp_dnu_list: list[float] = []

    in_spec = False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if "power/H" in s:
            power_per_h = float(s.split("=")[0].strip().split()[0])
            continue
        if s.startswith("(um)") and "sr-1" in s and len(lam_list) == 0:
            # Header has two '(um)' lines: one for band summary, one after 'lambda'
            continue
        if s.startswith("lambda") and "nu*dP/dnu" in s:
            in_spec = True
            continue
        if in_spec:
            if s.startswith("("):
                continue
            parts = s.split()
            if len(parts) >= 3:
                lam_list.append(float(parts[0]))
                nu_dp_dnu_list.append(float(parts[1]))

    if power_per_h is None or len(lam_list) < 500:
        raise RuntimeError(f"Malformed DL07 file {path}: power={power_per_h}, n={len(lam_list)}")

    lam_um = np.asarray(lam_list, dtype=np.float64)
    nu_dp_dnu = np.asarray(nu_dp_dnu_list, dtype=np.float64)
    order = np.argsort(lam_um)
    lam_um = lam_um[order]
    nu_dp_dnu = nu_dp_dnu[order]

    nu_hz = C_LIGHT_UM_HZ / lam_um
    # dP/dnu / P_tot has units Hz^-1 and integrates over dnu to 1.0
    dp_dnu_norm = (nu_dp_dnu / nu_hz) / power_per_h
    # Renormalise numerically over tabulated d(ln lam) so integral (nu * dp_dnu_norm) d(ln lam) == 1
    bol_check = float(np.trapezoid(dp_dnu_norm * nu_hz, np.log(lam_um)))
    dp_dnu_norm = dp_dnu_norm / max(bol_check, 1e-30)
    return power_per_h, lam_um, dp_dnu_norm


def attenuation_k_lambda(lam_um: np.ndarray, r_v: float = 3.1) -> np.ndarray:
    """Smooth Milky Way-like extinction curve ``k(λ) = A(λ) / A(V)`` normalised at 0.55 µm."""

    def _drude(lam: np.ndarray, lam0: float, fwhm: float) -> np.ndarray:
        g = fwhm / lam0
        r = lam / lam0
        return (g * g) / ((r - 1.0 / np.maximum(r, 1e-6)) ** 2 + g * g)

    lam = np.clip(lam_um, 0.09, 2000.0)
    base = (0.55 / lam) ** 1.25
    nir = np.where(lam > 1.2, (1.2 / lam) ** 0.45, 1.0)
    bump = (0.85 / r_v) * _drude(lam, 0.2175, 0.035)
    sil = 0.08 * (_drude(lam, 9.7, 2.2) + 0.4 * _drude(lam, 18.0, 4.5))
    k_raw = base * nir + bump + sil
    k_v = 1.0 + (0.85 / r_v) * float(_drude(np.array([0.55]), 0.2175, 0.035)[0])
    return k_raw / k_v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources-dir",
        type=Path,
        required=True,
        help="Directory containing FSPS v3.2 HDF5 archives and extracted DL07 directories.",
    )
    parser.add_argument(
        "--extra-pydeps",
        type=Path,
        default=None,
        help="Optional isolated target directory containing h5py.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/bands/registry.yaml"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("configs/spectra/default_sed_v2.json"),
    )
    parser.add_argument(
        "--web-mirror",
        type=Path,
        default=Path("web/src/photometric/default_sed_v2.json"),
    )
    args = parser.parse_args()

    if args.extra_pydeps is not None:
        sys.path.append(str(args.extra_pydeps))
    import h5py  # type: ignore[import-not-found]

    src_dir: Path = args.sources_dir
    cont_h5 = src_dir / "ssp_data_continuum_fsps_v3.2_lgmet_age.h5"
    neb_h5 = src_dir / "ssp_data_fsps_v3.2_lgmet_age.h5"
    em_h5 = src_dir / "ssp_data_fsps_v3.2_emlines.sparse.hdf5"
    dl07_tgz = src_dir / "DL07spec.tgz"

    # 1. Load Band Registry & SVO transmission curves
    reg_raw = yaml.safe_load(args.registry.read_text(encoding="utf-8"))
    bands_cfg: dict[str, dict[str, Any]] = reg_raw["bands"]
    svo_cache = src_dir / "svo_filters"
    band_curves: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    for band_id, bspec in bands_cfg.items():
        w_um, tr, sha = fetch_or_load_svo_curve(
            bspec["svo_filter_id"],
            float(bspec["effective_wavelength_um"]),
            float(bspec["bandwidth_um"]),
            svo_cache,
        )
        band_curves[band_id] = (w_um, tr, sha)

    # 2. Load FSPS v3.2 pure continuum & continuum+nebular grids at native 5,994-point resolution
    with h5py.File(cont_h5, "r") as fc, h5py.File(neb_h5, "r") as fn:
        fsps_lgmet = np.asarray(fc["ssp_lgmet"][:], dtype=np.float64)
        fsps_lg_age_yr = np.asarray(fc["ssp_lg_age_gyr"][:], dtype=np.float64) + 9.0
        fsps_wave_um = np.asarray(fc["ssp_wave"][:], dtype=np.float64) * 1e-4
        flux_cont_all = np.asarray(fc["ssp_flux"][:], dtype=np.float64)  # Lsun / Hz / Msun
        flux_neb_all = np.asarray(fn["ssp_flux"][:], dtype=np.float64)

    # Snap requested metallicity & age nodes to exact FSPS grid indices (zero pre-smoothing!)
    z_indices = [
        int(np.argmin(np.abs((fsps_lgmet - FSPS_LOG10_Z_SUN) - z_rel)))
        for z_rel in TARGET_LOG10_Z_SOLAR
    ]
    age_indices = [int(np.argmin(np.abs(fsps_lg_age_yr - a))) for a in TARGET_LOG10_AGE_YR]
    # Deduplicate while preserving strict monotonic order
    z_indices = sorted(set(z_indices))
    age_indices = sorted(set(age_indices))

    grid_log10_z_solar = [round(float(fsps_lgmet[i] - FSPS_LOG10_Z_SUN), 5) for i in z_indices]
    grid_log10_age_yr = [round(float(fsps_lg_age_yr[i]), 5) for i in age_indices]

    # Slice shape: (N_Z, N_age, 5994)
    f_cont = np.maximum(flux_cont_all[np.ix_(z_indices, age_indices)], 1e-40)
    f_neb_tot = np.maximum(flux_neb_all[np.ix_(z_indices, age_indices)], f_cont)

    # Rest-frame SDSS r-band continuum reference <L_nu,cont>_{r,rest} (in Lsun / Hz / Msun)
    sdss_r_w, sdss_r_t, _ = band_curves["sdss.r"]
    ref_r_cont = ab_band_average_fnu(
        fsps_wave_um, f_cont, sdss_r_w, sdss_r_t, redshift_z=0.0, detector_type="photon"
    )  # (N_Z, N_age)

    # Bolometric luminosity integral per unit rest-frame r-band luminosity:
    # Int L_nu dnu = Int (nu * L_nu) d(ln lam). Compare against Sun's r-band L_{nu,sun,r}:
    # Sun has M_{r,AB} = 4.65 -> L_{nu,sun,r} = 4*pi*(10 pc)^2 * 3631 Jy * 10^(-0.4*4.65) / L_sun
    pc10_cm = 10.0 * 1e-6 * MPC_TO_CM
    fnu_sun_10pc = 3631.0e-23 * (10.0 ** (-0.4 * 4.65))
    lnu_sun_r_in_lsun_per_hz = (4.0 * math.pi * (pc10_cm**2) * fnu_sun_10pc) / LSUN_ERG_S

    nu_fsps = C_LIGHT_UM_HZ / fsps_wave_um
    # Integrate UV-NIR (0.09 - 3.0 um) luminosity that can be absorbed by dust, in L_sun / M_sun
    uv_nir_mask = (fsps_wave_um >= 0.091) & (fsps_wave_um <= 3.0)
    lbol_uv_nir_cont = np.trapezoid(
        f_cont[:, :, uv_nir_mask] * nu_fsps[None, None, uv_nir_mask],
        np.log(fsps_wave_um[uv_nir_mask]),
        axis=-1,
    )
    lbol_uv_nir_neb = np.trapezoid(
        f_neb_tot[:, :, uv_nir_mask] * nu_fsps[None, None, uv_nir_mask],
        np.log(fsps_wave_um[uv_nir_mask]),
        axis=-1,
    )
    # Ratio: L_bol_uv_nir (in L_{sun,bol}) per 1 L_{sun,r} of rest-frame r-band continuum
    r_band_lsun_r_per_msun = ref_r_cont / lnu_sun_r_in_lsun_per_hz
    bol_uv_nir_per_lr_cont = lbol_uv_nir_cont / np.maximum(r_band_lsun_r_per_msun, 1e-30)
    bol_uv_nir_per_lr_neb = lbol_uv_nir_neb / np.maximum(r_band_lsun_r_per_msun, 1e-30)

    # Normalise FSPS spectra by rest-frame SDSS r-band continuum so sdss.r(z=0, f_neb=0) == 1.0!
    f_cont_norm = f_cont / ref_r_cont[:, :, None]
    f_neb_delta_norm = (f_neb_tot - f_cont) / ref_r_cont[:, :, None]

    # 3. Load Draine & Li (2007) MW3.1 diffuse (Umin, Umin) and PDR (Umin, 1e6) grids
    dl_lam_um: np.ndarray | None = None
    n_q = len(DL07_MODELS)
    n_u = len(DL07_UMIN_STRS)
    dl_diff_list: list[list[np.ndarray]] = []
    dl_pdr_list: list[list[np.ndarray]] = []
    for mod_name, _qpah in DL07_MODELS:
        row_d: list[np.ndarray] = []
        row_p: list[np.ndarray] = []
        for u_str, _u_val in DL07_UMIN_STRS:
            p_diff = src_dir / f"U{u_str}" / f"U{u_str}_{u_str}_{mod_name}.txt"
            p_pdr = src_dir / f"U{u_str}" / f"U{u_str}_1e6_{mod_name}.txt"
            _, lam_d, spec_d = parse_dl07_spectrum(p_diff)
            _, lam_p, spec_p = parse_dl07_spectrum(p_pdr)
            if dl_lam_um is None:
                dl_lam_um = lam_d
            row_d.append(spec_d)
            row_p.append(np.interp(dl_lam_um, lam_p, spec_p))
        dl_diff_list.append(row_d)
        dl_pdr_list.append(row_p)

    assert dl_lam_um is not None
    dl_diff = np.asarray(dl_diff_list, dtype=np.float64)  # (N_q, N_u, 1001) in Hz^-1
    dl_pdr = np.asarray(dl_pdr_list, dtype=np.float64)

    # 4. Pre-integrate every registered BandSpec at native FSPS & DL07 resolution over REDSHIFT_GRID
    bands_baked: dict[str, dict[str, Any]] = {}
    for band_id, bspec in bands_cfg.items():
        fw_um, ftr, svo_sha = band_curves[band_id]
        det = str(bspec["detector_type"])
        eff_um = float(bspec["effective_wavelength_um"])

        star_cont_z: list[list[list[float]]] = []
        star_neb_delta_z: list[list[list[float]]] = []
        dust_diff_z: list[list[list[float]]] = []
        dust_pdr_z: list[list[list[float]]] = []

        for z_val in REDSHIFT_GRID:
            sc = ab_band_average_fnu(
                fsps_wave_um, f_cont_norm, fw_um, ftr, redshift_z=z_val, detector_type=det
            )
            sn = ab_band_average_fnu(
                fsps_wave_um, f_neb_delta_norm, fw_um, ftr, redshift_z=z_val, detector_type=det
            )
            # Scale DL07 Hz^-1 integral by C_bol / C_r so dust & stellar share outer flux_scale
            dl_scale = LUM_1E6_LSUN_BOL_TO_NMGY_MPC2 / LUM_1E6_LSUN_R_TO_NMGY_MPC2
            dd = (
                ab_band_average_fnu(
                    dl_lam_um, dl_diff, fw_um, ftr, redshift_z=z_val, detector_type=det
                )
                * dl_scale
            )
            dp = (
                ab_band_average_fnu(
                    dl_lam_um, dl_pdr, fw_um, ftr, redshift_z=z_val, detector_type=det
                )
                * dl_scale
            )
            star_cont_z.append(np.round(sc, 6).tolist())
            star_neb_delta_z.append(np.round(sn, 6).tolist())
            dust_diff_z.append(np.round(dd, 6).tolist())
            dust_pdr_z.append(np.round(dp, 6).tolist())

        # Effective rest-frame k(lambda) across REDSHIFT_GRID
        k_ext_z = [
            round(float(attenuation_k_lambda(np.array([eff_um / (1.0 + z_val)]))[0]), 5)
            for z_val in REDSHIFT_GRID
        ]
        bands_baked[band_id] = {
            "svo_filter_id": bspec["svo_filter_id"],
            "svo_xml_sha256": svo_sha,
            "effective_wavelength_um": eff_um,
            "detector_type": det,
            "k_ext_by_z": k_ext_z,
            "star_cont_by_z": star_cont_z,  # [N_z][N_Z][N_age]
            "star_neb_delta_by_z": star_neb_delta_z,  # [N_z][N_Z][N_age]
            "dust_diff_by_z": dust_diff_z,  # [N_z][N_qpah][N_umin]
            "dust_pdr_by_z": dust_pdr_z,  # [N_z][N_qpah][N_umin]
        }

    # 5. Broadband scrubber continuum grid (L = 256 over 0.10 .. 1000 um; broadband only!)
    scrub_lam_um = np.geomspace(0.10, 1000.0, 256, dtype=np.float64)
    dl_scale = LUM_1E6_LSUN_BOL_TO_NMGY_MPC2 / LUM_1E6_LSUN_R_TO_NMGY_MPC2

    scrub_star_cont = np.zeros((len(z_indices), len(age_indices), 256), dtype=np.float64)
    scrub_star_neb = np.zeros((len(z_indices), len(age_indices), 256), dtype=np.float64)
    # Smooth FSPS mildly onto the broadband log-lambda grid using local log-bin trapezoid averages
    edges = np.geomspace(0.098, 1020.0, 257, dtype=np.float64)
    for l_idx in range(256):
        lo, hi = edges[l_idx], edges[l_idx + 1]
        m = (fsps_wave_um >= lo) & (fsps_wave_um <= hi)
        if np.count_nonzero(m) >= 2:
            w_sub = fsps_wave_um[m]
            denom = float(np.trapezoid(1.0 / w_sub, w_sub))
            scrub_star_cont[:, :, l_idx] = (
                np.trapezoid(f_cont_norm[:, :, m] / w_sub[None, None, :], w_sub, axis=-1) / denom
            )
            scrub_star_neb[:, :, l_idx] = (
                np.trapezoid(f_neb_delta_norm[:, :, m] / w_sub[None, None, :], w_sub, axis=-1)
                / denom
            )
        else:
            lam_c = scrub_lam_um[l_idx]
            for iz in range(len(z_indices)):
                for ia in range(len(age_indices)):
                    scrub_star_cont[iz, ia, l_idx] = float(
                        np.interp(lam_c, fsps_wave_um, f_cont_norm[iz, ia])
                    )
                    scrub_star_neb[iz, ia, l_idx] = float(
                        np.interp(lam_c, fsps_wave_um, f_neb_delta_norm[iz, ia])
                    )

    scrub_dust_diff = np.zeros((n_q, n_u, 256), dtype=np.float64)
    scrub_dust_pdr = np.zeros((n_q, n_u, 256), dtype=np.float64)
    for iq in range(n_q):
        for iu in range(n_u):
            scrub_dust_diff[iq, iu] = (
                np.interp(scrub_lam_um, dl_lam_um, dl_diff[iq, iu], left=0.0, right=0.0) * dl_scale
            )
            scrub_dust_pdr[iq, iu] = (
                np.interp(scrub_lam_um, dl_lam_um, dl_pdr[iq, iu], left=0.0, right=0.0) * dl_scale
            )

    payload: dict[str, Any] = {
        "schema_version": "sed_table_v2",
        "provenance": {
            "stellar_library": (
                "FSPS v3.2 (Conroy, Gunn & White 2009; Conroy & Gunn 2010) "
                "+ Cloudy Nebular (Byler et al. 2017)"
            ),
            "stellar_distribution": (
                "ArgonneCPAC/dsps pre-tabulated FSPS v3.2 HDF5 (BSD-3-Clause; FSPS MIT License)"
            ),
            "dust_library": (
                "Draine & Li (2007, ApJ, 657, 810) MW3.1 Silicate-Graphite-PAH ASCII archive"
            ),
            "filter_service": (
                "SVO Filter Profile Service (Rodrigo, Solano & Bayo 2012; Rodrigo & Solano 2020)"
            ),
            "sha256": {
                "ssp_data_continuum_fsps_v3.2_lgmet_age.h5": sha256_file(cont_h5),
                "ssp_data_fsps_v3.2_lgmet_age.h5": sha256_file(neb_h5),
                "ssp_data_fsps_v3.2_emlines.sparse.hdf5": (
                    sha256_file(em_h5) if em_h5.exists() else None
                ),
                "DL07spec.tgz": sha256_file(dl07_tgz),
            },
            "broadband_scrubber_note": (
                "Registered bands use native-resolution (5,994-point FSPS and 1,001-point DL07) "
                "SVO filter integrations. The L=256 scrubber grid is log-bin averaged for smooth "
                "continuous wavelength scrubbing only and does not resolve narrow absorption lines."
            ),
        },
        "units": {
            "intrinsic_stellar_unit": (
                "1e6 L_{sun,r} (rest-frame SDSS r-band AB solar luminosities, M_{r,sun} = 4.65)"
            ),
            "intrinsic_dust_unit": (
                "1e6 L_{sun,bol} (absorbed/re-radiated bolometric solar "
                "luminosities, 3.828e33 erg/s)"
            ),
            "lum_1e6_lsun_r_to_nmgy_mpc2": round(LUM_1E6_LSUN_R_TO_NMGY_MPC2, 6),
            "lum_1e6_lsun_bol_to_nmgy_mpc2": round(LUM_1E6_LSUN_BOL_TO_NMGY_MPC2, 6),
        },
        "grids": {
            "redshift_z": REDSHIFT_GRID,
            "log10_z_solar": grid_log10_z_solar,
            "log10_age_yr": grid_log10_age_yr,
            "q_pah": [q for _, q in DL07_MODELS],
            "log10_u_min": [round(math.log10(u), 5) for _, u in DL07_UMIN_STRS],
            "mass_to_light_r_solar": np.round(
                1.0 / np.maximum(r_band_lsun_r_per_msun, 1e-12), 5
            ).tolist(),
            "bol_uv_nir_per_lr_cont": np.round(bol_uv_nir_per_lr_cont, 5).tolist(),
            "bol_uv_nir_per_lr_neb": np.round(bol_uv_nir_per_lr_neb, 5).tolist(),
        },
        "bands": bands_baked,
        "scrubber": {
            "wavelength_um": np.round(scrub_lam_um, 6).tolist(),
            "k_ext": np.round(attenuation_k_lambda(scrub_lam_um), 5).tolist(),
            "star_cont": np.round(scrub_star_cont, 5).tolist(),
            "star_neb_delta": np.round(scrub_star_neb, 5).tolist(),
            "dust_diff": np.round(scrub_dust_diff, 5).tolist(),
            "dust_pdr": np.round(scrub_dust_pdr, 5).tolist(),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    args.out.write_text(text, encoding="utf-8")
    if args.web_mirror is not None:
        args.web_mirror.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out, args.web_mirror)

    # Print sanity-check diagnostics on real FSPS SDSS (g - r) colours!
    g_z0 = np.asarray(bands_baked["sdss.g"]["star_cont_by_z"][0])
    r_z0 = np.asarray(bands_baked["sdss.r"]["star_cont_by_z"][0])
    i_z0 = np.asarray(bands_baked["sdss.i"]["star_cont_by_z"][0])
    g_minus_r = -2.5 * np.log10(np.maximum(g_z0, 1e-12) / np.maximum(r_z0, 1e-12))
    r_minus_i = -2.5 * np.log10(np.maximum(r_z0, 1e-12) / np.maximum(i_z0, 1e-12))
    iz_sol = grid_log10_z_solar.index(0.0)
    print(f"Wrote {args.out} ({len(text) / 1024:.1f} KiB) and mirrored to {args.web_mirror}")
    print(
        f"Solar Z FSPS v3.2 rest-frame SDSS (g-r)_AB: "
        f"age=10^{grid_log10_age_yr[3]:.2f} yr -> {g_minus_r[iz_sol, 3]:+.3f} mag, "
        f"age=10^{grid_log10_age_yr[15]:.2f} yr -> {g_minus_r[iz_sol, 15]:+.3f} mag, "
        f"age=10^{grid_log10_age_yr[-2]:.2f} yr -> {g_minus_r[iz_sol, -2]:+.3f} mag "
        f"(r-i = {r_minus_i[iz_sol, -2]:+.3f} mag)"
    )


if __name__ == "__main__":
    main()
