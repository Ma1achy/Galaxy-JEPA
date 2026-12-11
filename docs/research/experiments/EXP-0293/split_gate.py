"""Screen exact NAOJ catalogue polygons against both pinned public/DEV registries."""
from hashlib import sha256
import html
import json
from pathlib import Path
import re
import sys

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np

root=Path(__file__).resolve().parent
work=Path(sys.argv[1])
protected_digest=json.loads((work/"docs/research/experiments/EXP-0060/m51_candidate_manifest.json").read_text())["split_checks"]
registry=work/"datasets/splat_realism_bench"
by_name={}
for filename,meta in protected_digest.items():
    payload=(registry/filename).read_bytes()
    assert sha256(payload).hexdigest()==meta["sha256"]
    value=json.loads(payload)
    rows=[e for group in ("entries","extended_cutouts","roman_first_images") for e in value.get(group,[])]
    pattern=r"antennae|(?:arp|apg)0*244|ngc0*403[89]"
    alias=[e for e in rows if re.search(pattern,re.sub("[^a-z0-9]","",str(e.get("object_id") or e.get("target") or "").lower()))]
    hits={part:sum(r["split"]==part for r in alias) for part in ("DEV","HOLDOUT")}
    assert hits["HOLDOUT"]==0 and hits["DEV"]>0
    private=[r for r in rows if r.get("split")=="HOLDOUT"]
    coords=SkyCoord([r["ra"] for r in private],[r["dec"] for r in private],unit="deg")
    radii=np.array([r["fov_deg"] for r in private])*3600/np.sqrt(2)
    by_name[filename]=(hits,coords,radii,meta["sha256"])
    if filename=="manifest.json":
        parent,=[e for e in alias if e.get("uid")=="decals_merger_arp244_antennae"]
assert parent["split"]=="DEV" and parent["fov_deg"]==.08
centre=SkyCoord(parent["ra"],parent["dec"],unit="deg")
radius=parent["fov_deg"]*1800
guard=10.
meta=json.loads((root/"named-products.json").read_text())
head=json.loads((root/"head-products.json").read_text())
oracle=[]
for m in meta:
    coordinates=SkyCoord(*np.array(m["archive_polygon_icrs_deg"]).T,unit="deg")
    mean=SkyCoord(coordinates.cartesian.mean()).icrs
    buffered=np.max(mean.separation(coordinates).arcsec)+guard
    # Conservative full-footprint cap screen. Distortion and final FITS pixel-cell geometry remain unqualified.
    worst_in_parent=float(centre.separation(mean).arcsec+buffered)
    bounds={}
    for key,(aliases,q,radii,pin) in by_name.items():
        clear=float(np.min(mean.separation(q).arcsec-buffered-radii))
        assert clear>120
        bounds[key]={"sha256":pin,"alias_counts":aliases,"protected_metadata_count":len(q),"guarded_clearance_arcsec":clear}
    exact=[x for x in head if x["product"]==m["id"] and x.get("status")==200]
    sizes={row["headers"]["content-length"] for row in exact}
    assert len(sizes)==1
    oracle.append({**m,"archive_HEAD_bytes":int(sizes.pop()),"parent_nominal_radius_arcsec":radius,
                   "guard_arcsec":guard,"guarded_bounding_radius_arcsec":float(buffered),
                   "minimum_positive_parent_margin_arcsec":float(radius-worst_in_parent),
                   "both_frozen_manifest_aggregate":bounds})
print(json.dumps({"status":"catalogue polygon only; exact FITS header and valid PB mask pending","parent_uid":parent["uid"],
                  "products":oracle,"science_bytes_read":0},indent=2))
