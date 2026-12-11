"""Measure the local DEV MUSE H-alpha and continuum cutout using native bins."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS


CUTOUT_HASH = "376dcca7c6389b11792e11d3d0768ac7bf08949c25cf0f68223e302fe1d6d5f0"
OBJECT = "ADP.2020-12-21T13:41:59.340.fits"
CENTER = SkyCoord(100.74375, -74.24574722222222, unit="deg")
POINTING = SkyCoord(100.770875, -74.24122222222222, unit="deg")
APERTURE = 1.162
LINE_CENTER = 6562.80 * (1 + 0.02203)
WINDOW = 8.8
STEP = 1.25


def band_weights(wavelength, center):
    low = np.maximum(wavelength - STEP / 2, center - WINDOW / 2)
    high = np.minimum(wavelength + STEP / 2, center + WINDOW / 2)
    weights = np.maximum(0.0, high - low)
    if not np.isclose(weights.sum(), WINDOW, rtol=0, atol=1e-9):
        raise ValueError("Incomplete fixed spectral window")
    return weights


def aperture_weights(wcs, shape, samples):
    y, x = np.indices(shape, dtype=float)
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    sky_centers = wcs.pixel_to_world(x, y)
    candidate = sky_centers.separation(CENTER).arcsec <= APERTURE + 0.2
    sub_x = x[candidate, None, None] + offsets[:, None]
    sub_y = y[candidate, None, None] + offsets[None, :]
    sky = wcs.pixel_to_world(*np.broadcast_arrays(sub_x, sub_y))
    weights = np.zeros(shape)
    weights[candidate] = np.mean(
        sky.separation(CENTER).arcsec <= APERTURE, axis=(-2, -1)
    )
    return weights


def estimate(data, variance, wavelength):
    center = band_weights(wavelength, LINE_CENTER)
    side = (band_weights(wavelength, LINE_CENTER - 44.0)
            + band_weights(wavelength, LINE_CENTER + 44.0)) / 2
    keep = (center + side) > 0
    common = np.all(
        np.isfinite(data[keep]) & np.isfinite(variance[keep]) & (variance[keep] >= 0),
        axis=0,
    )
    signal = data[keep]
    var = variance[keep]
    line_weight = (center - side)[keep]
    continuum_weight = side[keep] / WINDOW

    def project(weights, values):
        return np.einsum("k,kyx->yx", weights, values)

    return (project(line_weight, signal), project(continuum_weight, signal),
            project(line_weight**2, var), common)


def measure(path):
    observed_hash = sha256(path.read_bytes()).hexdigest()
    if observed_hash != CUTOUT_HASH:
        raise ValueError("Unregistered MUSE cutout digest")
    with fits.open(path, memmap=True) as hdus:
        hdus.verify("exception")
        if [h.name for h in hdus] != ["PRIMARY", "DATA", "STAT"]:
            raise ValueError("Unexpected FITS extensions")
        if any(h.verify_checksum() != 1 or h.verify_datasum() != 1 for h in hdus):
            raise ValueError("FITS checksum verification failed")
        primary, signal, noise = hdus
        if primary.header["ARCFILE"] != OBJECT or primary.header["SPECSYS"] != "BARYCENT":
            raise ValueError("Unregistered archive product or spectral frame")
        coords, noise_coords = WCS(signal.header), WCS(noise.header)
        if not coords.wcs.compare(noise_coords.wcs):
            raise ValueError("DATA and STAT WCS differ")
        if signal.header["CTYPE3"] != "AWAV" or signal.shape != noise.shape:
            raise ValueError("Air wavelength WCS and aligned variance required")
        shape = signal.shape
        wavelength = (coords.spectral.pixel_to_world_values(np.arange(shape[0]))
                      * u.Unit(coords.spectral.world_axis_units[0])).to_value(u.AA)
        if not np.allclose(np.diff(wavelength), STEP, rtol=0, atol=1e-9):
            raise ValueError("Unregistered spectral sample spacing")
        spatial = coords.celestial
        pixel_scale = spatial.proj_plane_pixel_scales()
        if any(not np.isclose(scale.to_value(u.arcsec), 0.2) for scale in pixel_scale):
            raise ValueError("Unregistered spatial sampling")
        corners = spatial.pixel_to_world(
            [-0.5, shape[2]-0.5, shape[2]-0.5, -0.5],
            [-0.5, -0.5, shape[1]-0.5, shape[1]-0.5],
        )
        registered_distance = corners.separation(POINTING).arcsec
        if registered_distance.max() >= 130.0:
            raise ValueError("Returned cutout extends outside screened pointing cap")
        # Cutout footprint is a native WCS bounding rectangle, not a masked sky circle.
        center_x, center_y = spatial.world_to_pixel(CENTER)
        if min(center_x + 0.5, center_y + 0.5, shape[2]-0.5-center_x,
               shape[1]-0.5-center_y) * 0.2 < APERTURE:
            raise ValueError("Photometric aperture extends outside the cutout")
        line, continuum, line_variance, common = estimate(
            signal.data, noise.data, wavelength
        )
        factor = aperture_weights(spatial, shape[1:], 32)
        high_factor = aperture_weights(spatial, shape[1:], 64)
        central = high_factor > 0
        if not np.all(common[central]):
            raise ValueError("Incomplete common data and variance in source aperture")
        validation = np.all(np.isfinite(signal.data[:, central]), axis=1)
        if not validation.all():
            raise ValueError("Non-finite aperture spectrum")
        aperture_spectrum = signal.data[:, central] @ high_factor[central]
        peak_indices = np.flatnonzero(np.abs(wavelength - LINE_CENTER) <= WINDOW / 2)
        peak_index = peak_indices[np.argmax(aperture_spectrum[peak_indices])]
        aperture_line = float(line[central] @ high_factor[central])
        diagonal_sigma = np.sqrt(line_variance[central] @ high_factor[central]**2)
        aperture_continuum = float(continuum[central] @ high_factor[central])
        line_peak_index = np.unravel_index(np.argmax(np.where(common, line, -np.inf)), line.shape)
        peak_position = spatial.pixel_to_world(line_peak_index[1], line_peak_index[0])
        result = {
            "cutout_sha256": observed_hash,
            "archive_file": primary.header["ARCFILE"],
            "program_id": primary.header["PROG_ID"],
            "origin_file": primary.header["ORIGFILE"],
            "pipeline": primary.header["ESO PRO REC1 PIPE ID"],
            "exposure_s": primary.header["EXPTIME"],
            "shape_lambda_y_x": list(shape),
            "air_barycentric_wavelength_angstrom": wavelength[[0, -1]].tolist(),
            "native_step_angstrom": STEP,
            "pixel_scale_arcsec": (spatial.proj_plane_pixel_scales()[0]).to_value(u.arcsec),
            "published_muse_fwhm_arcsec": 1.162,
            "cutout_hdu_checksums_verified": 3,
            "fits_flux_density_unit": signal.header["BUNIT"],
            "fits_variance_unit": noise.header["BUNIT"],
            "cutout_corner_degrees": list(zip(corners.ra.deg.tolist(), corners.dec.deg.tolist())),
            "max_corner_to_screened_pointing_arcsec": float(max(registered_distance)),
            "registered_hii_center_in_cutout_pixel_xy": [float(center_x), float(center_y)],
            "common_valid_spaxels": int(common.sum()),
            "total_spaxels": int(common.size),
            "aperture_spaxels_touched_at_64x64": int(central.sum()),
            "aperture_pixel_area_at_64x64": float(high_factor.sum()),
            "fixed_h_alpha_center_angstrom": LINE_CENTER,
            "peak_channel_angstrom": float(wavelength[peak_index]),
            "brightest_cutout_line_spaxel_xy": [int(line_peak_index[1]), int(line_peak_index[0])],
            "brightest_cutout_line_spaxel_distance_arcsec": peak_position.separation(CENTER).arcsec,
            "line_window_angstrom": WINDOW,
            "continuum_offset_angstrom": 44.0,
            "aperture_line_1e_20_erg_s_cm2": aperture_line,
            "aperture_diagonal_sigma_1e_20_erg_s_cm2": float(diagonal_sigma),
            "aperture_continuum_1e_20_erg_s_cm2_angstrom": aperture_continuum,
            "fixed_window_rest_equivalent_width_angstrom": aperture_line / aperture_continuum / (1 + 0.02203),
            "aperture_line_delta_32_vs_64_subpixels_1e_20_erg_s_cm2":
                float(line[factor > 0] @ factor[factor > 0]) - aperture_line,
        }
    return result, (line, continuum, common, spatial, aperture_spectrum, wavelength)


def plot(path, maps):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    line, continuum, valid, wcs, spectrum, wavelength = maps
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    x, y = wcs.world_to_pixel(CENTER)
    left, right = axes[:2]
    for ax, label, image, unit in (
        (left, "Continuum-subtracted Hα", line, r"$10^{-20}$ erg s$^{-1}$ cm$^{-2}$ per spaxel"),
        (right, "Local continuum", continuum, r"$10^{-20}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$ per spaxel"),
    ):
        high = np.quantile(image[valid], 0.995)
        shown = ax.imshow(np.ma.masked_where(~valid, image), origin="lower",
                          cmap="inferno", vmin=0.0, vmax=high, interpolation="none")
        ax.add_patch(Circle((x, y), APERTURE / 0.2, fill=False, edgecolor="#50d3ff"))
        ax.set(title=label, xlabel="Native spaxel x", ylabel="Native spaxel y")
        fig.colorbar(shown, ax=ax, shrink=0.74, label=unit)
    ax = axes[2]
    ax.plot(wavelength, spectrum, lw=1, color="#333549")
    for center in (LINE_CENTER - 44, LINE_CENTER, LINE_CENTER + 44):
        ax.axvspan(center - WINDOW / 2, center + WINDOW / 2, color="#d49330", alpha=0.33)
    ax.set(title="Aperture spectrum", xlabel="Observed air wavelength (Å)",
           ylabel=r"$10^{-20}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$")
    fig.suptitle("AM 0644-741 · published H II region 39 · public ESO MUSE")
    fig.savefig(path, dpi=144)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cutout", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result, maps = measure(args.cutout)
    if args.figure:
        plot(args.figure, maps)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
