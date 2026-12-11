"""Recheck eligibility of the selected nominal footprint using pinned registry metadata only."""
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord

worktree=Path(sys.argv[1])
packet=Path(__file__).resolve().parent
data=json.loads((packet/"metadata-result.json").read_text())
centre=SkyCoord(41.579375,-30.274889,unit="deg")
small=[h for h in data["hst"] if h["observationID"] in ("icc501010","icc501030","icc501050")]
assert len(small)==3
radius=2+max([h["max_vertex_radius_from_target_arcsec"] for h in small]+[data["muse"]["max_vertex_radius_from_target_arcsec"]])
patterns=r"ngc0*1097|(?:arp|apg)0*77(?![0-9])|(?:pgc|leda)0*(10488|10479)|eso0*4160*(19|20)"
pins=json.loads((worktree/"docs/research/experiments/EXP-0060/m51_candidate_manifest.json").read_text())["split_checks"]
out={}
for name,row in pins.items():
    raw=(worktree/"datasets/splat_realism_bench"/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row["sha256"]
    d=json.loads(raw)
    entries=[x for k in ("entries","extended_cutouts","roman_first_images") for x in d.get(k,[])]
    matched=[x for x in entries if re.search(patterns,re.sub(r"[^a-z0-9]","",str(x.get("object_id") or x.get("target")).lower()))]
    protected=[x for x in entries if x.get("split")=="HOLDOUT"]
    assert not any(x.get("split")=="HOLDOUT" for x in matched)
    positive=[x for x in matched if x.get("split")=="DEV" and x.get("calibration_allowed")]
    coords=SkyCoord([x["ra"] for x in protected],[x["dec"] for x in protected],unit="deg")
    extent=np.asarray([x["fov_deg"] for x in protected])*3600/np.sqrt(2)
    clear=float(np.min(centre.separation(coords).arcsec-radius-extent))
    assert clear>120.
    out[name]={"pin":row["sha256"],"protected_count":len(protected),"protected_aliases":0,
        "minimum_protected_clearance_arcsec":clear,
        "calibration_eligible_positive_parent_caps":[{"id":x["id"],
            "margin_arcsec":float(x["fov_deg"]*1800-radius-centre.separation(SkyCoord(x["ra"],x["dec"],unit="deg")).arcsec)}
            for x in positive]}
assert any(x["margin_arcsec"]>0 for x in out["manifest_iter13_extended.json"]["calibration_eligible_positive_parent_caps"])
print(json.dumps({"radius_includes_2arcsec_guard_arcsec":radius,"target_patterns":patterns,"checks":out,
                  "clearance_only_applies_to_nominal_association_catalogue_polygons_not_actual_full_FITS":True},indent=2))
