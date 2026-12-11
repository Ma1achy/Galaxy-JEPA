"""Compute a Q(H)/rest-frame SDSS r lookup for the frozen renderer SSP nodes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

H_CGS = 6.62607015e-27
C_AA_HZ = 2.99792458e18
EV_CGS = 1.602176634e-12
L_SUN_CGS = 3.828e33
PC_CGS = 3.085677581491367e18
H_EDGE_AA = H_CGS * C_AA_HZ / (13.598434599702 * EV_CGS)
L_SUN_R_CGS_HZ = 4 * math.pi * (10 * PC_CGS) ** 2 * 3631e-23 * 10 ** (-0.4 * 4.65)
FSPS_Z_SUN_LOG10 = -1.84771165
CONT_FILENAME = "ssp_data_continuum_fsps_v3.2_lgmet_age.h5"
trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def sha256(filename):
    with filename.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_sha256(filename, expected):
    actual = sha256(filename)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {filename}: {actual} != {expected}")
    return actual


def q_per_initial_mass(wave, lnu, edge_aa=H_EDGE_AA, blue_only=False, short_wave_min=None):
    """Integrate a piecewise-linear Lnu/λ on its tabulated ionizing support."""
    wave = np.asarray(wave, dtype=float)
    lnu = np.asarray(lnu, dtype=float)
    if wave.ndim != 1 or len(wave) < 2 or np.any(np.diff(wave) <= 0) or not 0 < wave[0] < edge_aa < wave[-1]:
        raise ValueError("Increasing positive wavelength grid must bracket the ionization edge")
    if lnu.shape[-1] != len(wave) or np.any(~np.isfinite(lnu)) or np.any(lnu < 0):
        raise ValueError("Lnu must be finite, nonnegative, and match the wavelength axis")
    lower = wave[0] if short_wave_min is None else short_wave_min
    if not wave[0] <= lower < edge_aa:
        raise ValueError("Invalid short-wave integration limit")
    lower_index = np.searchsorted(wave, lower, side="right") - 1
    upper_index = np.searchsorted(wave, edge_aa, side="left")
    if blue_only and upper_index < 2:
        raise ValueError("Blue-only endpoint mode needs two samples shortward of the edge")

    def between(x, i, j):
        return lnu[..., i] + (lnu[..., j] - lnu[..., i]) * ((x - wave[i]) / (wave[j] - wave[i]))

    x = np.r_[lower, wave[(wave > lower) & (wave < edge_aa)], edge_aa]
    start = between(lower, lower_index, lower_index + 1)
    if blue_only:
        end = np.maximum(between(edge_aa, upper_index - 2, upper_index - 1), 0)
    else:
        end = between(edge_aa, upper_index - 1, upper_index)
    samples = np.concatenate([start[..., None], lnu[..., (wave > lower) & (wave < edge_aa)], end[..., None]], axis=-1)

    # On a linear segment integrate weighted endpoints exactly. For short
    # segments use the Taylor series of (t - log1p(t)) / t for the right weight.
    t = np.diff(x) / x[:-1]
    log = np.log1p(t)
    right = np.where(
        t < 1e-4,
        t * (0.5 + t * (-1 / 3 + t * (0.25 + t * (-0.2 + t / 6)))),
        (t - log) / t,
    )
    left = log - right
    return (L_SUN_CGS / H_CGS) * np.sum(left * samples[..., :-1] + right * samples[..., 1:], axis=-1)


def rederive_solar_r_lnu(wave, lnu, filter_xml, union_grid=False):
    root = ET.parse(filter_xml)
    points = sorted((float(row[0].text), float(row[1].text)) for row in root.iter("TR") if len(row) >= 2)
    fx, fy = np.asarray(points).T
    grid = np.union1d(fx, wave[(wave >= fx[0]) & (wave <= fx[-1])]) if union_grid else fx
    weight = np.interp(grid, fx, fy) / grid
    numerator = np.asarray([trapezoid(np.interp(grid, wave, spectrum) * weight, grid)
                            for spectrum in lnu.reshape(-1, len(wave))])
    mean_lnu = (numerator / trapezoid(weight, grid)).reshape(lnu.shape[:-1])
    return mean_lnu * L_SUN_CGS / L_SUN_R_CGS_HZ


def manufactured():
    wave = np.array([150., 300., 500., 723., 900., 930., 1300.])
    results = {}
    for label, constant, slope in [("constant", 1e-12, 0), ("affine", 1.7e-12, 4e-16)]:
        lnu = constant + slope * wave
        expected = L_SUN_CGS / H_CGS * (
            constant * math.log(H_EDGE_AA / wave[0]) + slope * (H_EDGE_AA - wave[0])
        )
        result = q_per_initial_mass(wave, lnu)
        for computed in [result, q_per_initial_mass(wave, lnu, blue_only=True)]:
            np.testing.assert_allclose(computed, expected, rtol=2e-15)
        results[label] = {"expected_q": expected, "measured_q": float(result)}
    np.testing.assert_allclose(q_per_initial_mass(wave, np.zeros_like(wave)), 0)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path)
    parser.add_argument("--sed", type=Path, default=Path(__file__).with_name("renderer-sed.json"))
    parser.add_argument("--r-xml", type=Path, default=Path(__file__).with_name("sdss-r.xml"))
    args = parser.parse_args()
    tests = manufactured()
    if args.library is None:
        print(json.dumps(tests, indent=2))
        return

    sed = json.loads(args.sed.read_text())
    h5sha = require_sha256(args.library, sed["provenance"]["sha256"][CONT_FILENAME])
    rsha = require_sha256(args.r_xml, sed["bands"]["sdss.r"]["svo_xml_sha256"])
    with h5py.File(args.library, "r") as library:
        inventory = {key: {"shape": list(ds.shape), "dtype": str(ds.dtype), "attributes": repr(dict(ds.attrs))}
                     for key, ds in library.items()}
        file_metadata = repr(dict(library.attrs))
        wave = library["ssp_wave"][:].astype(float)
        log_z_native = library["ssp_lgmet"][:].astype(float) - FSPS_Z_SUN_LOG10
        log_age_native = library["ssp_lg_age_gyr"][:].astype(float) + 9
        flux = library["ssp_flux"][:].astype(float)
    assert flux.shape == (len(log_z_native), len(log_age_native), len(wave))
    assert np.all(np.isfinite(flux))
    assert np.all(flux >= 0)
    grid = sed["grids"]
    zi = [int(np.argmin(np.abs(log_z_native - z))) for z in grid["log10_z_solar"]]
    ai = [int(np.argmin(np.abs(log_age_native - age))) for age in grid["log10_age_yr"]]
    np.testing.assert_array_equal(np.round(log_z_native[zi], 5), grid["log10_z_solar"])
    np.testing.assert_array_equal(np.round(log_age_native[ai], 5), grid["log10_age_yr"])
    q = q_per_initial_mass(wave, flux, blue_only=True)
    selected_flux = flux[np.ix_(zi, ai)]
    q_selected = q[np.ix_(zi, ai)]
    lr = rederive_solar_r_lnu(wave, np.maximum(selected_flux, 1e-40), args.r_xml)
    ml = np.asarray(grid["mass_to_light_r_solar"])
    np.testing.assert_array_equal(np.round(1 / lr, 5), ml)
    lr_union = rederive_solar_r_lnu(wave, np.maximum(selected_flux, 1e-40), args.r_xml, union_grid=True)
    q_per_lr = q_selected / lr
    two_sided_q = q_per_initial_mass(wave, selected_flux)
    round_edge = q_per_initial_mass(wave, selected_flux, edge_aa=912, blue_only=True)
    halpha_max = 1.36e-12 * q_per_lr * 1e6
    assert np.all(q_per_lr > 0)
    short_edge = q_per_initial_mass(wave, selected_flux, blue_only=True, short_wave_min=100) if wave[0] < 100 else q_selected
    native_lr = rederive_solar_r_lnu(wave, np.maximum(flux, 1e-40), args.r_xml)
    native_ratio = q / native_lr
    def lerp_samples(z_row, age_row, values):
        bracket = [np.interp(age_row, log_age_native[ai], value) for value in values]
        return float(np.interp(z_row, log_z_native[zi], bracket))
    interpolated = np.asarray([[lerp_samples(z, age, q_per_lr) for age in log_age_native]
                               for z in log_z_native])
    between = ((log_age_native >= log_age_native[ai[0]]) & (log_age_native <= log_age_native[ai[-1]])
               & ~np.isin(np.arange(len(log_age_native)), ai))
    interp_rel = interpolated[np.ix_(zi, between)] / native_ratio[np.ix_(zi, between)] - 1
    interp_log_values = np.asarray([[10**lerp_samples(z, age, np.log10(q_per_lr)) for age in log_age_native]
                                    for z in log_z_native])
    interp_log_rel = interp_log_values[np.ix_(zi, between)] / native_ratio[np.ix_(zi, between)] - 1
    edge_index = np.searchsorted(wave, H_EDGE_AA)
    result = {
        "hdf5_sha256": h5sha, "sdss_r_sha256": rsha,
        "hdf5_inventory": inventory, "hdf5_attributes": file_metadata,
        "native_axes": {"wave_A": [float(wave[0]), float(wave[-1])], "wave_count": len(wave),
                        "wave_below_H_edge_count": int(edge_index),
                        "edge_neighbours_A": wave[edge_index - 3:edge_index + 3].tolist(),
                        "log10_z_solar": log_z_native.tolist(), "log10_age_yr": log_age_native.tolist()},
        "hydrogen_edge_A": H_EDGE_AA, "sdss_r_solar_lnu_erg_s_Hz": L_SUN_R_CGS_HZ,
        "max_relative_change_from_union_grid_r_normalisation": float(np.max(np.abs(lr / lr_union - 1))),
        "max_abs_mass_to_light_r_delta_unrounded": float(np.max(abs(1 / lr - ml))),
        "manufactured": tests, "renderer_log10_z_solar": grid["log10_z_solar"],
        "renderer_log10_age_yr": grid["log10_age_yr"],
        "renderer_lsun_r_per_initial_msun": lr.tolist(),
        "renderer_Q_H_per_s_per_initial_msun": q_selected.tolist(),
        "renderer_Q_H_per_s_per_lsun_r": q_per_lr.tolist(),
        "case_B_ceiling_erg_s_per_1e6_lsun_r": halpha_max.tolist(),
        "native_age_linear_interp_relative_error": interp_rel.tolist(),
        "native_age_log_interp_relative_error": interp_log_rel.tolist(),
        "native_interp_test_log10_age_yr": log_age_native[between].tolist(),
        "edge_two_sided_relative_error": (two_sided_q / q_selected - 1).tolist(),
        "edge_red_to_blue_spectral_ratio": (selected_flux[..., edge_index] / selected_flux[..., edge_index - 1]).tolist(),
        "native_Q_H_per_s_per_initial_msun": q.tolist(),
        "native_Q_H_per_s_per_lsun_r": native_ratio.tolist(),
        "edge_912A_relative_error": (round_edge / q_selected - 1).tolist(),
        "flux_shorter_than_100A_fraction": (1 - short_edge / q_selected).tolist(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
