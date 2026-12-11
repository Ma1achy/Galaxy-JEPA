"""Binding to the one archived EXP-0293 HEAD and nominal DEV footprint."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ID = "ALMA00000004"
URL = "https://jvo.nao.ac.jp/skynode/do/download/alma/public/cube_primary/ALMA00000004_00_00_00"
BYTES = 1_111_680
FIELDS = {
    "content-type": "application/fits",
    "content-length": str(BYTES),
    "content-disposition": "attachment; filename=ALMA00000004_00_00_00.fits",
    "last-modified": "Fri, 27 Jul 2012 09:23:04 GMT",
}
PINS = {
    "archived-head-products.json": "36099b2972cc5a30c5061df541f953fefa13b28b26e52cd9d41e831d063bf238",
    "catalogue-split.json": "5ec95c1a95d831bcd16d1794087cfe4450f8d057f02b1818fdc60439433651c9",
    "deadline.py": "83dbd7b52ed80f84508e094e813ced8b426f39b88201cca3ccaa171faacd0e28",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scope():
    require(all(sha256((ROOT / file).read_bytes()).hexdigest() == pin
                for file, pin in PINS.items()), "archived digest or supervisor source changed")
    rows = json.loads((ROOT / "archived-head-products.json").read_text())
    selected = [row for row in rows if row["product"] == ID and row["url"] == URL]
    require(len(selected) == 1 and selected[0]["status"] == 200
            and selected[0]["headers"] == dict(FIELDS, etag=None, **{"accept-ranges": None}),
            "archived HEAD changed")
    entries = json.loads((ROOT / "catalogue-split.json").read_text())
    selected = [row for row in entries["products"] if row["id"] == ID]
    require(len(selected) == 1 and selected[0]["archive_HEAD_bytes"] == BYTES
            and selected[0]["minimum_positive_parent_margin_arcsec"] > 54
            and all(item["alias_counts"]["HOLDOUT"] == 0 and item["guarded_clearance_arcsec"] > 36000
                    for item in selected[0]["both_frozen_manifest_aggregate"].values())
            and entries["science_bytes_read"] == 0, "frozen footprint proof changed")
    return selected[0]


def verify_response(url, status, headers, occurrences):
    """Reject redirects, retries via redirects, duplicate and incompatible headers before any read."""
    require(url == URL and status == 200, "expected exact static URL and HTTP 200")
    require(all(occurrences(key) == [value] and headers.get(key) == value
                for key, value in FIELDS.items()), "response differs from archived exact HEAD metadata")
    require(occurrences("content-encoding") in ([], ["identity"])
            and not any(occurrences(key) for key in ("transfer-encoding", "content-range", "location", "etag")),
            "unexpected framing, routing or validator metadata")
