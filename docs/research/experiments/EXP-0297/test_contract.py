"""Offline manufactured single-HDU and response torture tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from astropy.io import fits

import contract as c
import qualify_header as q
from stage_once import approval_check


def fixture():
    result = fits.Header({
        "SIMPLE": True, "BITPIX": -32, "NAXIS": 4, "NAXIS1": 500, "NAXIS2": 500, "NAXIS3": 1, "NAXIS4": 1,
        "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CTYPE3": "FREQ", "CTYPE4": "STOKES",
        "RADESYS": "ICRS", "SPECSYS": "LSRK", "SSYSOBS": "TOPO", "CRPIX1": 250.5, "CRPIX2": 250.5,
        "CRPIX3": 1, "CRPIX4": 1, "CDELT1": -.13 / 3600, "CDELT2": .13 / 3600, "CDELT3": 11.534e6, "CDELT4": 1,
        "CRVAL1": 180.47065, "CRVAL2": -18.8675, "CRVAL3": 344.031e9, "CRVAL4": 1, "CUNIT3": "Hz",
        "BUNIT": "Jy/beam km/s", "BMAJ": 1.07 / 3600, "BMIN": .91 / 3600, "BPA": 25, "RESTFRQ": 345.79599e9,
        "OBJECT": "NGC4038 - Antennae North", "TELESCOP": "ALMA", "NEXTEND": 0, "EXTEND": True,
    })
    while len(result) < 1334:
        result.add_history("manufactured header padding")
    return result


def expect_failure(function, fragment):
    try:
        function()
    except ValueError as error:
        assert fragment in str(error), str(error)
        print(f"rejected {fragment}")
    else:
        raise AssertionError(f"incorrectly accepted {fragment}")


with TemporaryDirectory(prefix="rosse-exp0297-mock-") as temporary:
    trial = Path(temporary) / "header.fits"
    body = trial.with_name("manufactured-opaque.fits")
    with patch("requests.adapters.HTTPAdapter.send", side_effect=AssertionError("network forbidden in tests")):
        c.scope()
        header = fixture()
        raw = header.tostring().encode("ascii")
        assert len(raw) == q.HEADER_BYTES
        trial.write_bytes(raw)
        result = q.qualify(trial, header_only=True)
        assert result["science_samples_interpreted"] == 0
        assert result["spectral"]["stokes_index"] == 1
        assert result["signed_WCS_matrix_native_units_per_pixel"][0][0] < 0
        body.write_bytes(raw + b'\0' * (c.BYTES - len(raw)))
        assert q.qualify(body) == result
        print("valid header and opaque manufactured body qualified")

        subjects = [
            ({"CRVAL3": 230.5e9}, "singleton bin"), ({"CRVAL3": 345.79599e9}, "singleton bin"),
            ({"CRPIX3": 2}, "singleton bin"), ({"CDELT3": 10e6}, "singleton bin"),
            ({"CRVAL4": 2}, "not Stokes I"), ({"CRVAL4": 4}, "not Stokes I"),
            ({"CRPIX4": 2}, "not Stokes I"), ({"CDELT4": -1}, "Stokes step"),
            ({"OBJECT": "NGC4039 - Antennae South", "TELESCOP": "VLA"}, "OBJECT provenance"),
            ({"TELESCOP": "VLA"}, "TELESCOP provenance"), ({"BSCALE": 3}, "value scaling"),
            ({"BZERO": -2}, "value scaling"), ({"NEXTEND": 1}, "single primary HDU"),
            ({"NAXIS4": 2}, "representation or layout"), ({"CTYPE3": "VRAD"}, "axis order"),
            ({"SPECSYS": "TOPO"}, "coordinate frame"), ({"RESTFREQ": 344.031e9}, "rest frequency"),
            ({"CDELT1": .13 / 3600}, "handedness"), ({"PC1_3": .01}, "nonseparable"),
            ({"CRVAL1": 182}, "frozen catalogue cap"), ({"BUNIT": "Jy/beam"}, "integrated line"),
            ({"BMAJ": .4}, "restoring beam"),
        ]
        for mutation, reason in subjects:
            attempt = header.copy()
            attempt.update(mutation)
            trial.write_bytes(attempt.tostring().encode("ascii"))
            expect_failure(lambda: q.qualify(trial, header_only=True), reason)
        duplicate = header.copy()
        duplicate.append(("BSCALE", 1))
        duplicate.append(("BSCALE", 3))
        trial.write_bytes(duplicate.tostring().encode("ascii"))
        expect_failure(lambda: q.qualify(trial, header_only=True), "duplicate FITS")
        trial.write_bytes(raw[:q.BLOCK] + b" " * (len(raw) - q.BLOCK))
        expect_failure(lambda: q.qualify(trial, header_only=True), "END missing")
        trial.write_bytes(raw[:-q.BLOCK])
        expect_failure(lambda: q.qualify(trial, header_only=True), "opaque file scope")

        def validate(url=c.URL, status=200, mutation=None):
            headers = {key: [value] for key, value in c.FIELDS.items()}
            headers.update(mutation or {})
            return c.verify_response(url, status, {key: ", ".join(values) for key, values in headers.items()},
                                     lambda key: headers.get(key, []))

        validate()
        print("valid archived response envelope qualified")
        for status in (206, 301, 302, 412, 404):
            expect_failure(lambda: validate(status=status), "exact static URL")
        expect_failure(lambda: validate(url=c.URL + "?alt=1"), "exact static URL")
        for mutation in ({"content-length": ["1111681"]}, {"content-length": ["1111680", "1111680"]},
                         {"last-modified": ["mismatch"]}, {"content-type": ["text/html"]}):
            expect_failure(lambda: validate(mutation=mutation), "archived exact HEAD")
        for mutation in ({"content-encoding": ["gzip"]}, {"transfer-encoding": ["chunked"]},
                         {"content-range": ["bytes 0-20/1111680"]}, {"etag": ['"unbound"']},
                         {"location": ["https://example.invalid/"]}):
            expect_failure(lambda: validate(mutation=mutation), "framing, routing or validator")
        approval = trial.with_name("not-approved.json")
        approval.write_text("{}")
        expect_failure(lambda: approval_check(approval), "scope approval")
