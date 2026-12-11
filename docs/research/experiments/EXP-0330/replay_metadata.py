"""Replay the local frozen geometry, live catalogue schema and known filter metadata."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from astropy.coordinates import SkyCoord
import numpy as np

parser = ArgumentParser(description=__doc__)
parser.add_argument("worktree", type=Path)
parser.add_argument("throughput", type=Path)
parser.add_argument("catalogue_schema_receipt", type=Path)
args = parser.parse_args()
bench = args.worktree / "datasets/splat_realism_bench"
prior = json.loads((args.worktree / "docs/research/experiments/EXP-0035/provenance.json").read_text())
pins = {"manifest.json": prior["dev_frozen_manifest_sha256"],
        "manifest_iter13_extended.json": prior["supplement_manifest_sha256"]}
aliases = r"ngc0*1365|(?:pgc|leda)0*13179|eso0*358g?0*17|mcg0*60*80*26|vv0*825|fcc0*121|irasf?033173618|greatbarredspiral"
centre = SkyCoord(53.401542, -36.140389, unit="deg")
out = {}
for name, pin in pins.items():
    raw = (bench / name).read_bytes()
    assert sha256(raw).hexdigest() == pin
    registry = json.loads(raw)
    rows = sum((registry.get(k, []) for k in ("entries", "extended_cutouts", "roman_first_images")), [])
    matched = [r for r in rows if re.search(aliases, re.sub(r"[^a-z0-9]", "",
               str(r.get("object_id") or r.get("target") or "").lower()))]
    assert not any(r.get("split") == "HOLDOUT" for r in matched)
    protected = [r for r in rows if r.get("split") == "HOLDOUT"]
    sky = SkyCoord([r["ra"] for r in protected], [r["dec"] for r in protected], unit="deg")
    caps = np.array([r["fov_deg"] for r in protected]) * 3600 / np.sqrt(2)
    minimum = float(np.min(sky.separation(centre).arcsec - caps))
    out[name] = {"manifest_sha256": pin, "matched_DEV_aliases": len([r for r in matched if r.get("split") == "DEV"]),
                 "matched_protected_aliases": 0, "aggregate_protected_centres": len(protected),
                 "min_protected_clearance_from_prior_10arcsec_cone": minimum-10,
                 "min_protected_clearance_from_5arcsec_new_aperture_plus_1arcsec_guard": minimum-6}
    if name == "manifest.json":
        parent, = [r for r in matched if r.get("uid") == "modea_hst_ngc1365_phangs_p0"]
        parent_offset = float(centre.separation(SkyCoord(parent["ra"], parent["dec"], unit="deg")).arcsec)
        parent_radius = parent["fov_deg"] * 1800
        assert parent["split"] == "DEV" and parent_radius - parent_offset > 6

profile_raw = args.throughput.read_bytes()
profile_hash = sha256(profile_raw).hexdigest()
assert profile_hash == "871d10cfc5ae3d99ec8a2c7fb065ee8da96a73e5c5838563df516e595456ae20"
profile = ET.fromstring(profile_raw)
wave, response = np.array([(float(r[0].text), float(r[1].text)) for r in profile.iter("TR")]).T
spectral = {}
for velocity in (1433, 1613, 1636, 1847):
    wavelengths = np.array([6549.86, 6564.6129, 6585.27]) * (1 + velocity/299792.458)
    spectral[str(velocity)] = {"wavelength_vacuum_angstrom": wavelengths.tolist(),
                               "normalized_to_peak_throughput": (np.interp(wavelengths, wave, response)/response.max()).tolist()}

schema_raw = args.catalogue_schema_receipt.read_bytes()
schema = ET.fromstring(schema_raw)
statuses = [elem.get("value") for elem in schema.findall(".//{*}INFO") if elem.get("name") == "QUERY_STATUS"]
assert statuses == ["OK"]
fields = [field.get("name") for field in schema.findall(".//{*}FIELD")]
defs = [dict(zip(fields, [td.text for td in row.findall("{*}TD")], strict=True)) for row in schema.findall(".//{*}TR")]
present = {row["column_name"] for row in defs}
assert {"HA6562_FLUX","HA6562_FLUX_ERR","HA6562_VEL","HA6562_VEL_ERR","NII6583_FLUX","NII6583_FLUX_ERR",
        "NII6583_VEL","NII6583_VEL_ERR"} <= present
assert not any(c.startswith("NII6548") for c in present)

print(json.dumps({"science_samples_read": 0, "target_icrs_deg": [centre.ra.deg, centre.dec.deg],
                  "tested_alias_patterns": aliases, "split_screens": out,
                  "positive_optical_parent_uid": parent["uid"], "positive_optical_parent_inscribed_radius_arcsec": parent_radius,
                  "positive_parent_center_offset_arcsec": parent_offset,
                  "new_aperture_and_guard_positive_margin_arcsec": parent_radius-parent_offset-6,
                  "old_scope": "EXP-0035 approved 10 arcsec centroid cone only; source apertures unverified",
                  "throughput_xml_sha256": profile_hash, "line_order": ["[N II] 6548","Halpha","[N II] 6583"],
                  "published_speed_envelope_diagnostic_not_local_rows": spectral,
                  "catalogue_schema_votable_sha256": sha256(schema_raw).hexdigest(),
                  "metadata_only_column_count": len(defs), "column_metadata": defs}, indent=2))
