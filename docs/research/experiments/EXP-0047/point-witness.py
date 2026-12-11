"""Measure the committed SDSS point operator using manufactured sources only."""
import json
from copy import deepcopy
from dataclasses import replace

import numpy as np

from tools.realism_loop import forward_model as model

profile = model.SURVEY_PROFILES["sdss_dr17"]
model.SURVEY_PROFILES["sdss_dr17"] = replace(profile, sky_pedestal=(0., 0., 0.))
model.generate_correlated_sky_noise = lambda rng, shape, sigma, target_lag1_r: np.zeros(
    shape, dtype=np.float32
)
bands = model.load_band_specs()
scales = tuple((bands[band]["effective_wavelength_um"] / bands["sdss.r"]["effective_wavelength_um"]) ** -.2
               for band in profile.band_ids)
targets = (1.11227, 1.496218)
native = np.zeros((3, 1024, 1024), dtype=np.float32)
angle_axis = (np.arange(256) - 127.5) * .396


def xy_centroid(plane, axis):
    norm = plane.sum(dtype=np.float64)
    return [float(plane.sum(axis=0, dtype=np.float64) @ axis / norm),
            float(plane.sum(axis=1, dtype=np.float64) @ axis / norm)]


def symmetric_detector_centroid(phase, seeing):
    axis = (np.arange(1024) - phase) * .099
    sigma = seeing / (2 * np.sqrt(2 * np.log(2)))
    shape = np.exp(-.5 * (axis / sigma) ** 2)
    control = np.outer(shape, shape)
    response = model._integrate_detector_image(control, 256, .099, .396)
    expected = (phase - 511.5) * .099
    return [value - expected for value in xy_centroid(response, angle_axis)]


def profile_fwhm(line):
    peak = int(np.argmax(line))
    half = line[peak] / 2
    left = np.interp(half, line[:peak + 1], angle_axis[:peak + 1])
    right = np.interp(half, line[peak:][::-1], angle_axis[peak:][::-1])
    return float(right - left)


def measurements(plane, position):
    flux = plane.sum(dtype=np.float64)
    marginals = plane.sum(axis=0), plane.sum(axis=1)
    centre = [float(axis @ angle_axis / flux) for axis in marginals]
    return {
        "flux_retained": float(flux),
        "fwhm_x_y_arcsec_interpolated_marginal": [profile_fwhm(axis) for axis in marginals],
        "centroid_error_xy_arcsec": [c - position for c in centre],
    }


records = []
for seeing in targets:
    configured = deepcopy(bands)
    for band, scale in zip(profile.band_ids, scales, strict=True):
        configured[band]["typical_psf_fwhm_arcsec"] = seeing * scale
    kernel = model.build_instrument_psf_kernel(
        configured["sdss.r"], .099, profile.spider_type, profile.moffat_beta, profile.spike_energy_frac
    )
    kernel_axis = (np.arange(kernel.shape[0]) - kernel.shape[0] // 2) * .099
    kernel_centroid = xy_centroid(kernel, kernel_axis)
    for phase in (511, 512, 514):
        native.fill(0.)
        native[:, phase, phase] = 1.
        output = model.apply_mode_b_forward_model(native, 0.099, "sdss_dr17", rng=0, registry_bands=configured)
        records.append({
            "field_target_r_seeing_arcsec": seeing,
            "native_source_pixel_xy": [phase, phase],
            "stock_r_kernel_centre_before_detector_xy_arcsec": kernel_centroid,
            "symmetric_detector_only_control_error_xy_arcsec": symmetric_detector_centroid(phase, seeing),
            "measurements": {
                band: measurements(plane, (phase - 511.5) * .099)
                for plane, band in zip(output, profile.band_ids, strict=True)
            },
        })
assert all(abs(m["flux_retained"]-1) < 1e-6 for row in records for m in row["measurements"].values())
assert max(abs(v) for row in records for v in row["symmetric_detector_only_control_error_xy_arcsec"]) < 1e-8
assert min(abs(v) for row in records for v in row["stock_r_kernel_centre_before_detector_xy_arcsec"]) > .08
print(json.dumps({"scope": "Synthetic impulse, fixed production optics and pixel integration, zero noise and pedestal. FWHM uses marginal profiles.", "records": records}, indent=2))
