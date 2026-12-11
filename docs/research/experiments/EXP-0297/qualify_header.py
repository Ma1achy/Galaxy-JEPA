"""Inspect only exact FITS primary header blocks. No sample decoding."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re

from astropy.io import fits
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
import numpy as np

from contract import BYTES, require, scope

BLOCK = 2880
IMAGE_BYTES = 500 * 500 * 4
PADDED_IMAGE_BYTES = (IMAGE_BYTES + BLOCK - 1) // BLOCK * BLOCK
HEADER_BYTES = BYTES - PADDED_IMAGE_BYTES


def read_primary_header(stream):
    content = bytearray()
    for _ in range(HEADER_BYTES // BLOCK):
        block = stream.read(BLOCK)
        require(len(block) == BLOCK, "short primary header")
        content.extend(block)
        for offset in range(0, BLOCK, 80):
            if block[offset:offset+80] == b"END".ljust(80):
                require(not block[offset+80:].strip(b" "), "invalid END padding")
                raw = content.decode("ascii")
                require(raw.startswith("SIMPLE  "), "missing primary FITS signature")
                return fits.Header.fromstring(raw), len(content)
    raise ValueError("primary END missing within the exact 38-block budget")


def verify_storage(header, header_size):
    counts = Counter(card.keyword for card in header.cards if card.keyword not in ("", "COMMENT", "HISTORY"))
    require(bool(counts) and max(counts.values()) == 1, "ambiguous duplicate FITS keywords")
    require(header["SIMPLE"] is True and header["BITPIX"] == -32 and header["NAXIS"] == 4
            and [header[f"NAXIS{i}"] for i in range(1, 5)] == [500, 500, 1, 1]
            and header.get("WCSAXES", 4) == 4 and not any(key in header for key in ("XTENSION", "ZIMAGE", "BLANK")),
            "primary FITS dimensions, sample representation or layout changed")
    require(header_size == HEADER_BYTES and header.get("GROUPS", False) is False
            and header.get("NEXTEND", 0) == 0 and header.get("PCOUNT", 0) == 0 and header.get("GCOUNT", 1) == 1,
            "byte accounting does not establish one single primary HDU")
    require(header.get("BSCALE", 1) == 1 and header.get("BZERO", 0) == 0,
            "nonidentity floating-point value scaling")
    require(not any(re.match(r"(?:NAXIS(?:[5-9]|[1-9]\d+)|WCSAXES[A-Z]|(?:CTYPE|CUNIT|CRVAL|CRPIX|CDELT)\d+[A-Z]|"
                             r"(?:CD|PC)\d+_\d+[A-Z]|(?:SPECSYS|RADESYS|EQUINOX)[A-Z])$", key)
                    for key in header.keys()), "unsupported alternate WCS or storage axis")


def verify_provenance(header):
    # Generic Antennae is caller-identified only in combination with exact North WCS and product ID.
    allowed = {
        "OBJECT": {"antennae", "antennaegalaxies", "antennaenorth", "ngc4038", "ngc4038antennaenorth"},
        "TELESCOP": {"alma"},
    }
    for field, values in allowed.items():
        if field in header:
            text = re.sub(r"[^a-z0-9]", "", str(header[field]).lower())
            require(text in values, f"incompatible {field} provenance")
    return {field: header.get(field) for field in allowed}


def verify_wcs(header):
    axes = tuple(header[f"CTYPE{i}"].strip() for i in range(1, 5))
    require(axes in (("RA---SIN", "DEC--SIN", "FREQ", "STOKES"), ("RA---TAN", "DEC--TAN", "FREQ", "STOKES")),
            "unexpected axis order or representation")
    require(header.get("SPECSYS", "").strip() == "LSRK"
            and header.get("SSYSOBS", "TOPO").strip() in ("TOPO", "LSRK"),
            "spectral coordinate frame missing or incompatible")
    has_pc = any(re.fullmatch(r"PC\d+_\d+", item) for item in header)
    has_cd = any(re.fullmatch(r"CD\d+_\d+", item) for item in header)
    require(not (has_pc and has_cd), "ambiguous simultaneous PC and CD WCS matrices")
    model = WCS(header, fix=False)
    require(not model.has_distortion and model.wcs.radesys in ("ICRS", "FK5")
            and (model.wcs.radesys == "ICRS" or model.wcs.equinox == 2000),
            "unexpected celestial reference frame or distortion")
    matrix = np.asarray(model.pixel_scale_matrix)
    require(matrix.shape == (4, 4) and np.all(np.isfinite(matrix))
            and not np.any(matrix[:2, 2:]) and not np.any(matrix[2:, :2])
            and matrix[2, 3] == 0 and matrix[3, 2] == 0, "nonseparable or invalid signed WCS transform")
    direction = matrix[:2, :2]
    require(np.linalg.det(direction) < 0 and direction[0, 0] < 0 and direction[1, 1] > 0
            and np.allclose(np.linalg.svd(direction, compute_uv=False) * 3600, .13, atol=.002, rtol=0),
            "celestial axis sign, handedness, shear or pitch mismatch")
    require(np.isclose(float(matrix[3, 3]), 1, atol=1e-12, rtol=0), "Stokes step is not +1")
    physical = model.all_pix2world([[249.5, 249.5, 0, 0]], 0)[0]
    require(np.isclose(physical[3], 1, atol=1e-12, rtol=0)
            and header["CRVAL4"] == 1 and header["CRPIX4"] == 1,
            "singleton is not Stokes I")
    freq_hz = u.Unit(model.world_axis_units[2]).to(u.Hz, physical[2])
    ref_hz = u.Unit(model.world_axis_units[2]).to(u.Hz, model.wcs.crval[2])
    width_hz = abs(u.Unit(model.world_axis_units[2]).to(u.Hz, matrix[2, 2]))
    require(header["CRPIX3"] == 1 and 344.025e9 <= freq_hz <= 344.037e9
            and 344.025e9 <= ref_hz <= 344.037e9 and abs(width_hz - 11.534e6) <= 2000,
            "frequency coordinate does not identify the JVO singleton bin")
    rests = [float(header[key]) for key in ("RESTFRQ", "RESTFREQ") if key in header]
    require(rests and all(abs(value - 345.79599e9) <= 2e6 for value in rests)
            and (len(rests) == 1 or abs(rests[0] - rests[1]) <= 1),
            "missing or conflicting CO(3–2) laboratory rest frequency")
    return model, matrix, {"reference_frequency_hz": ref_hz, "first_pixel_frequency_hz": freq_hz,
                           "channel_bin_width_hz": width_hz, "rest_hz": rests[0], "SPECSYS": "LSRK",
                           "SSYSOBS": header.get("SSYSOBS"), "stokes_index": 1}


def verify_sky(model, candidate):
    edge = np.linspace(-.5, 499.5, 1001)
    lo = np.full_like(edge, -.5)
    hi = np.full_like(edge, 499.5)
    xy = [np.concatenate(coords) for coords in ((edge, edge, lo, hi), (lo, hi, edge, edge))]
    boundary = pixel_to_skycoord(*xy, model.celestial, origin=0, mode="wcs").icrs
    corners = pixel_to_skycoord([-.5, -.5, 499.5, 499.5], [-.5, 499.5, -.5, 499.5],
                                model.celestial, origin=0, mode="wcs").icrs
    archive = SkyCoord(*np.array(candidate["archive_polygon_icrs_deg"]).T, unit="deg")
    cap_centre = SkyCoord(archive.cartesian.mean()).icrs
    max_extent = float(cap_centre.separation(boundary).arcsec.max())
    require(np.isfinite(max_extent) and max_extent + 1 <= candidate["guarded_bounding_radius_arcsec"],
            "native WCS pixels exceed the frozen catalogue cap")
    return {"icrs_outer_corners_deg": np.column_stack((corners.ra.deg, corners.dec.deg)).tolist(),
            "maximum_boundary_radius_arcsec": max_extent}


def qualify(path: Path, header_only=False):
    candidate = scope()
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_size == (HEADER_BYTES if header_only else BYTES), "incorrect opaque file scope")
    with path.open("rb") as stream:
        header, size = read_primary_header(stream)
    verify_storage(header, size)
    origin = verify_provenance(header)
    model, matrix, channels = verify_wcs(header)
    footprint = verify_sky(model, candidate)
    raw = header["BUNIT"].strip()
    accepted = {"Jy/beam km/s": "Jy km / (beam s)", "Jy/beam.km/s": "Jy km / (beam s)",
                "Jy/beam*km/s": "Jy km / (beam s)", "K km/s": "K km / s",
                "K.km/s": "K km / s", "K*km/s": "K km / s"}
    unit = u.Unit(accepted.get(raw, raw))
    require(any(unit.is_equivalent(item) for item in (u.Jy / u.beam * u.km / u.s, u.K * u.km / u.s)),
            "BUNIT is not an integrated line intensity")
    beam = [float(header[key]) for key in ("BMAJ", "BMIN", "BPA")]
    require(all(np.isfinite(beam)) and 0 < beam[1] <= beam[0] <= 4 / 3600, "invalid restoring beam")
    markers = [str(card.value) for card in header.cards if card.keyword in ("HISTORY", "COMMENT")
               and any(mark in str(card.value).lower() for mark in ("pbcor", "primary beam", "immoments", "mosaic"))]
    return {"status": "metadata qualified only", "primary_layout": "single float32 HDU; identity scaling",
            "primary_header_bytes": size, "provenance": origin, "spectral": channels, "footprint": footprint,
            "signed_WCS_matrix_native_units_per_pixel": matrix.tolist(), "WCS_axis_units": model.world_axis_units,
            "beam_major_minor_arcsec_and_position_angle_deg": [*np.multiply(beam[:2], 3600), beam[2]],
            "BUNIT": raw, "possible_process_markers_uninterpreted": markers,
            "primary_beam_correction_support_and_noise": "unresolved", "science_samples_interpreted": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--header-only", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(qualify(arguments.input, arguments.header_only), indent=2))
