"""Fold the measured R2 lines through the previously audited F657N profile."""
import argparse
import importlib.util
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILTER_AUDIT = HERE.parent / "EXP-0326"
BAND = "hst.wfc3.f657n"
# Planck constant times c with wavelengths in Angstrom and energy in erg.
HC = 6.62607015e-27 * 2.99792458e18


def vacuum(air_angstrom):
    # Greisen et al. (2006), FITS spectral coordinate equations 64 and 65.
    inverse_um_sq = (1e4 / air_angstrom) ** 2
    index = 1.0 + 1e-6 * (287.6155 + 1.62887 * inverse_um_sq + .01360 * inverse_um_sq**2)
    return air_angstrom * index


def response(profile_dir):
    spec = importlib.util.spec_from_file_location("f657n_filter_audit", FILTER_AUDIT / "audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    bands = json.loads((FILTER_AUDIT / "results.json").read_bytes())["bands"]
    pinned = bands[BAND]["profile_sha256"]
    return audit.response(profile_dir, {
        "svo_filter_id": "HST/WFC3_UVIS2.F657N", "svo_xml_sha256": pinned,
    }), pinned


def fold(flux, centres, sigma, wavelength, efficiency, shift, order):
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    samples = vacuum(centres[:, None] + np.sqrt(2) * sigma * nodes) + shift
    transmission = np.interp(samples, wavelength, efficiency, left=0, right=0)
    photon_response = (samples * transmission) @ weights / (HC * np.sqrt(np.pi))
    transmitted = flux * photon_response
    return {
        "transmitted_photons_cm2_s": transmitted.tolist(),
        "nitrogen_fraction": float((transmitted[0] + transmitted[2]) / transmitted.sum()),
        "sum_over_halpha_only": float(transmitted.sum() / transmitted[1]),
    }


def run(profile_dir):
    measurement = (HERE / "measurement.json").read_bytes()
    sensitivity = (HERE / "direct-windows.json").read_bytes()
    record = json.loads(measurement)
    if record["wavelength_convention"] != "barycentric air" or record["primary_aperture_radius_arcsec"] != 1.5:
        raise ValueError("Unexpected source wavelength convention or aperture")
    fit = record["radius_sensitivity"]["1.5"]
    centres = np.asarray(fit["line_centres_air_A"])
    sigma = fit["gaussian_sigma_A"]
    wave_eff, profile_sha = response(profile_dir)
    nominal_flux = np.asarray(fit["observed_line_flux_erg_cm2_s"])
    direct_flux = json.loads(sensitivity)["observed_direct_windows"]["0.0"]["windows"]
    cases = {"gaussian": nominal_flux, **{
        name: np.asarray(row["line_flux_erg_cm2_s"]) for name, row in direct_flux.items()
    }}
    results = {}
    for name, flux in cases.items():
        results[name] = {}
        for shift in (-1.0, 0.0, 1.0):
            coarse = fold(flux, centres, sigma, *wave_eff, shift, 32)
            fine = fold(flux, centres, sigma, *wave_eff, shift, 64)
            np.testing.assert_allclose(coarse["transmitted_photons_cm2_s"],
                                       fine["transmitted_photons_cm2_s"], rtol=2e-4)
            results[name][str(shift)] = fine
    return {
        "measurement_sha256": sha256(measurement).hexdigest(),
        "sensitivity_sha256": sha256(sensitivity).hexdigest(),
        "filter_profile_sha256": profile_sha,
        "aperture_radius_arcsec": 1.5,
        "line_order": record["line_order"],
        "barycentric_vacuum_centres_angstrom": vacuum(centres).tolist(),
        "nominal_gaussian_sigma_air_angstrom": sigma,
        "by_flux_estimator_and_wavelength_shift_angstrom": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path)
    print(json.dumps(run(parser.parse_args().profile_dir), indent=2, allow_nan=False))
