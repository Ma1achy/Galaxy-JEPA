"""Offline verification for the proposed JVO North moment, without reading spatial arrays."""
import argparse
import json
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord, proj_plane_pixel_scales
import numpy as np

BLOCK = 2880
MAX_HEADER_BLOCKS = 38
LIMIT = 1_111_680


def require(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def read_primary_header(stream):
    blocks = []
    for _ in range(MAX_HEADER_BLOCKS):
        block = stream.read(BLOCK)
        require(len(block) == BLOCK, "incomplete FITS header block")
        blocks.append(block)
        if any(block[i:i+80] == b"END".ljust(80) for i in range(0, BLOCK, 80)):
            result = b"".join(blocks).decode("ascii")
            require(result.startswith("SIMPLE  "), "not a primary FITS header")
            return fits.Header.fromstring(result), len(result)
    raise ValueError("FITS END was not located inside the capped primary-header probe")


def verify(header, header_bytes, candidate, require_single_hdu=True):
    require(header["SIMPLE"], "SIMPLE is false")
    require(header["NAXIS"] == 4 and [header[f"NAXIS{i}"] for i in range(1, 5)] == [500, 500, 1, 1],
            "native dimensions differ from the named North product")
    require(header["BITPIX"] == -32 and not header.get("GROUPS", False),
            "primary HDU is not a 32-bit float image")
    science_bytes = 500 * 500 * 4
    expected_span = header_bytes + (science_bytes + BLOCK - 1) // BLOCK * BLOCK
    whole_file_is_primary = expected_span == LIMIT
    if require_single_hdu:
        require(whole_file_is_primary,
                "object layout leaves unclassified bytes; do not authorize opaque full entity")

    for key in ("BMAJ", "BMIN", "BPA"):
        require(np.isfinite(float(header[key])), f"invalid or missing {key}")
    require(0 < header["BMIN"] <= header["BMAJ"] <= 4 / 3600,
            "header restoring beam incompatible with the proposed compact-support comparison")
    raw_unit = header["BUNIT"].strip()
    if raw_unit in ("Jy/beam km/s", "Jy/beam.km/s", "Jy/beam*km/s"):
        raw_unit = "Jy km / (beam s)"
    elif raw_unit in ("K km/s", "K.km/s", "K*km/s"):
        raw_unit = "K km / s"
    flux_unit = u.Unit(raw_unit)
    interpretable_units = (u.Jy / u.beam * u.km / u.s, u.K * u.km / u.s)
    require(any(flux_unit.is_equivalent(item) for item in interpretable_units),
            "BUNIT does not establish an integrated intensity")
    rest = float(header.get("RESTFRQ", header.get("RESTFREQ", 0)))
    require(abs(rest - 345.79599e9) <= 2e6, "CO(3–2) rest frequency missing or incompatible")

    model = WCS(header)
    celestial = model.celestial
    require(not model.has_distortion and
            tuple(celestial.wcs.ctype) in (("RA---SIN", "DEC--SIN"), ("RA---TAN", "DEC--TAN")) and
            np.allclose(proj_plane_pixel_scales(celestial) * 3600, 0.13, atol=0.002, rtol=0),
            "unsupported celestial geometry or sampling")
    edge = np.linspace(-0.5, 499.5, 1001)
    lo = np.full_like(edge, -0.5)
    hi = np.full_like(edge, 499.5)
    xy = [np.concatenate(coords) for coords in ((edge, edge, lo, hi), (lo, hi, edge, edge))]
    boundary = pixel_to_skycoord(*xy, celestial, origin=0, mode="wcs").icrs
    corners = pixel_to_skycoord([-0.5, -0.5, 499.5, 499.5], [-0.5, 499.5, -0.5, 499.5],
                                celestial, origin=0, mode="wcs").icrs
    archive = SkyCoord(*np.array(candidate["archive_polygon_icrs_deg"]).T, unit="deg")
    centre = SkyCoord(archive.cartesian.mean()).icrs
    # Require the exact edge samples inside the same split-screened enclosing cap,
    # reserving 1 arcsec for the finite-sampling and projection/rounding margin.
    max_extent = float(centre.separation(boundary).arcsec.max())
    require(np.isfinite(max_extent) and max_extent + 1 <= candidate["guarded_bounding_radius_arcsec"],
            "native footprint is outside the guarded catalogue cap")
    return {
        "status": "header gate only; primary beam and sensitivity are unresolved",
        "primary_header_bytes": header_bytes,
        "header_classifies_whole_single_hdu": whole_file_is_primary,
        "primary_expected_span_bytes": expected_span,
        "BUNIT": str(flux_unit),
        "rest_frequency_hz": rest,
        "beam_arcsec_and_P_A_deg": [header["BMAJ"] * 3600, header["BMIN"] * 3600, header["BPA"]],
        "icrs_pixel_boundary_corners_deg": np.column_stack((corners.ra.deg, corners.dec.deg)).tolist(),
        "maximum_edge_distance_in_catalogue_cap_arcsec": max_extent,
        "screened_sky_cap_arcsec": candidate["guarded_bounding_radius_arcsec"],
        "header_process_markers": [
            card.value for card in header.cards
            if card.keyword in ("HISTORY", "COMMENT")
            and any(mark in str(card.value).lower() for mark in ("pbcor", "primary beam", "immoments", "mosaic"))
        ],
    }


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("header_blocks", type=Path, help="local header-only FITS block file")
    arguments.add_argument("--gate", type=Path, default=Path(__file__).with_name("geometry.json"))
    args = arguments.parse_args()
    candidate = next(item for item in json.loads(args.gate.read_text())["products"] if item["id"] == "ALMA00000004")
    require(args.header_blocks.stat().st_size <= MAX_HEADER_BLOCKS * BLOCK,
            "input exceeds the conservative header-only cap")
    with args.header_blocks.open("rb") as stream:
        header, header_bytes = read_primary_header(stream)
    require(header_bytes == args.header_blocks.stat().st_size,
            "input must contain only the complete primary header blocks")
    print(json.dumps(verify(header, header_bytes, candidate), indent=2))


if __name__ == "__main__":
    main()
