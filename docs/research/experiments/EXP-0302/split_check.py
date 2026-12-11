"""Candidate-centre and bounded aperture checks using only frozen registry metadata."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from astropy.coordinates import SkyCoord
import numpy as np
from tools.realism_loop.expand_iter13_references import DEV_TARGETS, HOLDOUT_TARGETS, select_multi_instrument_targets

work = Path(sys.argv[1]).resolve()
bench = work / "datasets/splat_realism_bench"
pins = json.loads((work / "docs/research/experiments/EXP-0060/m51_candidate_manifest.json").read_text())["split_checks"]
sets = {}
for name, meta in pins.items():
    raw = (bench / name).read_bytes()
    assert sha256(raw).hexdigest() == meta["sha256"]
    manifest = json.loads(raw)
    rows = sum((manifest.get(group, []) for group in ("entries", "extended_cutouts", "roman_first_images")), [])
    protected = [row for row in rows if row.get("split") == "HOLDOUT"]
    points = SkyCoord([row["ra"] for row in protected], [row["dec"] for row in protected], unit="deg")
    extents = np.array([row["fov_deg"] for row in protected]) * 3600 / np.sqrt(2)
    sets[name] = rows, points, extents

candidates = {
    "NGC 1097 nuclear comparison": ([r"ngc0*1097", r"(?:arp|apg)0*77(?![0-9])", r"(?:pgc|leda)0*(10488|10479)", r"eso0*4160*(19|20)"], 41.579375, -30.274889, 24.0),
    "NGC 3351 nuclear ring control": ([r"ngc0*3351", r"(?:messier|m)0*95(?![0-9])", r"(?:pgc|leda)0*32007"], 160.9905, 11.7036, 26.0),
    "NGC 922 collisional ring": ([r"ngc0*922(?![0-9])", r"(?:pgc|leda)0*9172", r"hipassj0224(?:24)?", r"2masxj022430022444441"], 36.0807, -24.7886, 60.0),
    "Arp 284": ([r"(?:arp|apg)0*284", r"ngc0*771[45]", r"(?:pgc|leda)0*(71868|71872)"], 354.0587, 2.1550, 50.0),
    "NGC 2207 / IC 2163": ([r"ngc0*2207", r"ic0*2163", r"(?:pgc|leda)0*(18749|18751)"], 94.0929, -21.3727, 70.0),
    "Arp 256 South prior lock": ([r"(?:arp|apg)0*256", r"mcg0*20*10*5[12]"], 4.711308322721476, -10.372470834230176, 20.0),
}
results = {}
for label, (patterns, ra, dec, radius) in candidates.items():
    centre = SkyCoord(ra, dec, unit="deg")
    guard = 10.
    out = {}
    for name, (rows, points, extents) in sets.items():
        protected_clearance = float(np.min(centre.separation(points).arcsec - extents - radius - guard))
        matching = []
        for row in rows:
            text = re.sub("[^a-z0-9]", "", str(row.get("object_id") or row.get("target") or "").lower())
            if any(re.search(pattern, text) for pattern in patterns):
                matching.append(row)
        positive = [row for row in matching if row.get("split") == "DEV"]
        margins = [float(row["fov_deg"] * 1800 - centre.separation(SkyCoord(row["ra"], row["dec"], unit="deg")).arcsec
                         - radius - guard) for row in positive]
        out[name] = {"manifest_sha256": pins[name]["sha256"], "protected_rows_screened": len(points),
                     "protected_alias_count": len(matching) - len(positive), "positive_alias_count": len(positive),
                     "positive_containing_cap_margins_arcsec": margins,
                     "minimum_protected_sky_clearance_arcsec": protected_clearance}
    results[label] = {"centre_icrs_deg": [ra, dec], "proposed_radius_arcsec": radius, "guard_arcsec": guard,
                      "searched_alias_patterns": patterns, "independent_manifest_checks": out}
primary = json.loads((bench / "manifest.json").read_bytes())
repaired = select_multi_instrument_targets(primary, DEV_TARGETS, HOLDOUT_TARGETS)
ngc1097_revalidation = any(row[0] == "DEV" and row[1] == "NGC1097_BarredRing" for row in repaired)
assert ngc1097_revalidation
print(json.dumps({"science_bytes": 0, "status": "nominal prescreen only; no archive HDU admitted",
                  "ngc1097_retained_by_repaired_dev_selector": ngc1097_revalidation,
                  "candidates": results}, indent=2))
