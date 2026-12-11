"""Manufactured checks. No network and no observation arrays."""
from io import BytesIO
import json
from pathlib import Path

from astropy.io import fits

from verify_north_header import BLOCK, read_primary_header, verify

candidate = json.loads(Path(__file__).with_name("geometry.json").read_text())["products"][0]
header = fits.Header({
    "SIMPLE": True, "BITPIX": -32, "NAXIS": 4, "NAXIS1": 500, "NAXIS2": 500, "NAXIS3": 1, "NAXIS4": 1,
    "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CTYPE3": "FREQ", "CTYPE4": "STOKES",
    "RADESYS": "ICRS", "CRPIX1": 250.5, "CRPIX2": 250.5, "CRPIX3": 1, "CRPIX4": 1,
    "CDELT1": -.13 / 3600, "CDELT2": .13 / 3600, "CDELT3": 1, "CDELT4": 1,
    "CRVAL1": 180.47065, "CRVAL2": -18.8675, "CRVAL3": 344.032e9, "CRVAL4": 1,
    "BUNIT": "Jy/beam km/s", "BMAJ": 1.07 / 3600, "BMIN": .91 / 3600, "BPA": 25, "RESTFRQ": 345.79599e9,
})
for _ in range(1310):
    header.add_history("manufactured header padding")

payload = header.tostring().encode("ascii")
parsed, count = read_primary_header(BytesIO(payload))
assert count == len(payload) == 38 * BLOCK
report = verify(parsed, count, candidate)
assert report["header_classifies_whole_single_hdu"]
print("valid mock header, beam, units and full sky extent passed")

tests = [
    ("wrong layout", {}, count - BLOCK, "layout"),
    ("shifted WCS", {"CRVAL1": 181}, count, "footprint"),
    ("pixel scale", {"CDELT1": -.15 / 3600}, count, "sampling"),
    ("wrong integrated unit", {"BUNIT": "Jy/beam"}, count, "BUNIT"),
    ("wrong rest frequency", {"RESTFRQ": 230.538e9}, count, "frequency"),
]
for label, modifications, test_count, match in tests:
    trial = parsed.copy()
    trial.update(modifications)
    try:
        verify(trial, test_count, candidate)
    except ValueError as error:
        assert match in str(error), (label, str(error))
        print(f"{label} rejected")
    else:
        raise AssertionError(f"{label} passed unexpectedly")
try:
    read_primary_header(BytesIO(payload[:-BLOCK]))
except ValueError:
    print("truncated header rejected")
else:
    raise AssertionError("truncated header passed unexpectedly")
