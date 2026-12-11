"""Replay exact bounded byte plans against EXP-0205 FITS headers, without network or image data."""
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from geometry import geometry

base = Path(__file__).resolve().parent
worktree, p0180, p0186, p0205 = map(Path,sys.argv[1:5])
design = json.loads((base / "design.json").read_text())
specs, sky = geometry(p0205,p0186,design)
with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(p0205/"plan.py"))
regions = prior["regions"]
readonly_headers = prior["hdr"]
cap_proof = prior["cap_proof"]
edge_margin, components = prior["edge_margin"], prior["components"]
byte_request, pixel_edges = prior["byte_request"], prior["pixel_edges"]
ext_stage = {ext: stage for stage, exts in design["staging"].items() if stage in ("A","B") for ext in exts}

def geometry_rows(band, header, native_wcs):
    """Conservatively bound each guarded box in undistorted TAN native pixel cells."""
    limits = {}
    covered = defaultdict(list)
    nx,ny = header["NAXIS1"],header["NAXIS2"]
    for name, spec in specs.items():
        x0,y0,x1,y1 = spec["guarded_bounds_xy_arcsec"]
        xx,yy = np.meshgrid(np.linspace(x0,x1,121),np.linspace(y0,y1,177))
        points = sky(xx.ravel(),yy.ravel())
        margins = np.maximum.reduce([edge_margin(points,p) for p in components(header["S_REGION"])])
        edge_guard = float(np.hypot((x1-x0)/240,(y1-y0)/352)+0.005)
        nominal_margin = float(margins.min()-edge_guard)
        assert nominal_margin > 0
        xs,ys = native_wcs.world_to_pixel(points)
        pixel_guard = edge_guard / regions[band]["sampling_arcsec"]
        xl,xh = math.floor(xs.min()-.5-pixel_guard),math.ceil(xs.max()+.5+pixel_guard)
        yl,yh = math.floor(ys.min()-.5-pixel_guard),math.ceil(ys.max()+.5+pixel_guard)
        assert 0<=xl<=xh<nx and 0<=yl<=yh<ny
        limits[name] = {"native_bbox_inclusive_xyxy":[xl,yl,xh,yh],
                        "minimum_nominal_polygon_clearance_arcsec":nominal_margin,
                        "corners_proof":cap_proof(pixel_edges(native_wcs,xl,xh,yl,yh))}
        assert limits[name]["corners_proof"]["parent_margin_arcsec"] > 0
        assert min(limits[name]["corners_proof"]["protection_clearance_arcsec"].values()) > 120
        for row in range(yl,yh+1):
            covered[row].append((xl,xh))
    return limits, [(y,min(item[0] for item in spans),max(item[1] for item in spans))
                    for y,spans in sorted(covered.items())]

def grouped_runs(rows, nx, step):
    """Merge only exact selected adjacent rows, returning inclusive flattened indices."""
    groups = []
    for row,xmin,xmax in rows:
        if groups and groups[-1][-1][0]+1 == row and len(groups[-1]) < step:
            groups[-1].append((row,xmin,xmax))
        else:
            groups.append([(row,xmin,xmax)])
    return [(group[0][0]*nx+group[0][1],group[-1][0]*nx+group[-1][2]) for group in groups]

def exact_ranges(band, steps):
    metadata = readonly_headers[band]
    assert metadata["state"] == "complete header read only"
    hdus = {item["keywords"].get("EXTNAME","PRIMARY"):item for item in metadata["hdus"]}
    raw = (p0205/"fits-headers"/f"{band}-01-SCI.header").read_bytes()
    assert sha256(raw).hexdigest() == hdus["SCI"]["sha256"]
    h = Header.fromstring(raw.decode("ascii"))
    w = WCS(h,fix=False).celestial
    nx,ny = h["NAXIS1"],h["NAXIS2"]
    assert not w.has_distortion and (h["CTYPE1"],h["CTYPE2"]) == ("RA---TAN","DEC--TAN")
    bounds, rows = geometry_rows(band,h,w)
    strict_pixels = sum(xmax-xmin+1 for _,xmin,xmax in rows)
    products = {}
    for step in steps:
        groups = grouped_runs(rows,nx,step)
        ranges = []
        parent_margin = float("inf")
        protected_margin = float("inf")
        payload = sum(end-start+1 for start,end in groups)*4
        # The conservative whole-x convex TAN envelope of any multirow run covers every
        # byte, including the shortened first and last rows. Union across groups proves
        # all possibly disclosed sky separations; individual single rows use exact bounds.
        for start,end in groups:
            sy,sx = divmod(start,nx)
            ey,ex = divmod(end,nx)
            span = (sx,ex) if sy == ey else (0,nx-1)
            proof = cap_proof(pixel_edges(w,*span,sy,ey))
            parent_margin = min(parent_margin,proof["parent_margin_arcsec"])
            protected_margin = min(protected_margin,*proof["protection_clearance_arcsec"].values())
        assert parent_margin > 0 and protected_margin > 120
        for ext,stage in ext_stage.items():
            plane = hdus[ext]
            q = plane["keywords"]
            assert (q["NAXIS1"],q["NAXIS2"],q.get("NAXIS3",1),abs(q["BITPIX"])) == (nx,ny,1,32)
            assert plane["data_bytes"] == 4 * nx * ny
            for start,end in groups:
                begin = plane["data_start"] + 4*start
                stop = plane["data_start"] + 4*(end+1)-1
                size = stop-begin+1
                assert plane["data_start"]<=begin<=stop<plane["data_start"]+plane["data_bytes"]<metadata["file_bytes"]
                ranges.append(dict(band=band,stage=stage,**byte_request(ext,metadata,begin,stop,size)))
        products[step] = {"count":len(ranges),"payload_bytes":payload*4,
                          "minimum_parent_margin_arcsec":parent_margin,
                          "minimum_protected_margin_arcsec":protected_margin, "ranges":ranges}
    return bounds,strict_pixels*16,products

def sum_choice(spec):
    ranges = [r for b,step in spec.items() for r in result[b][2][step]["ranges"]]
    ranges.sort(key=lambda r:(r["stage"],r["band"],r["start"]))
    unique = {(r["url"],r["start"],r["end_inclusive"]) for r in ranges}
    assert len(unique) == len(ranges)
    stats = {}
    for stage in ("A","B"):
        rs = [r for r in ranges if r["stage"] == stage]
        stats[stage] = {"range_count":len(rs),"bytes":sum(r["payload_bytes"] for r in rs)}
    return {"per_band_merge_limit_rows":spec, "stage_totals":stats, "range_count":len(ranges),
            "total_bytes":sum(t["bytes"] for t in stats.values()),
            "parent_margin_arcsec":min(result[b][2][step]["minimum_parent_margin_arcsec"] for b,step in spec.items()),
            "minimum_protected_clearance_arcsec":min(result[b][2][step]["minimum_protected_margin_arcsec"] for b,step in spec.items()),
            "ranges":ranges}

bands = ("F212N","F210M","F770W")
steps = (1,2,4,8,16,32,10000)
result = {b:exact_ranges(b,steps) for b in bands}
strict = sum(result[b][1] for b in bands)
requested = sys.argv[5] if len(sys.argv) == 6 else "bounded_balanced"
choices = {"all_strict":dict.fromkeys(bands,1),"bounded_balanced":dict.fromkeys(bands,8),
           "fewest_requests":dict.fromkeys(bands,10000)}
compact = {}
exact = sum_choice(choices[requested])
for name, spec in choices.items():
    p = exact if name == requested else sum_choice(spec)
    compact[name] = {k:v for k,v in p.items() if k!="ranges"} | {"spatial_collateral_bytes":p["total_bytes"]-strict}
frontier = [
    {"merge_limit_rows":step, "range_count":sum(result[b][2][step]["count"] for b in bands),
     "payload_bytes":sum(result[b][2][step]["payload_bytes"] for b in bands)} for step in steps
]
print(json.dumps({"state":"headers and split metadata only; exact science requests not performed",
                  "geometry":specs, "bands":{b:result[b][0] for b in bands},
                  "strict_footprint_payload_bytes":strict,"choices":compact,"tradeoff_curve":frontier,
                  "listed_range_option":requested,"proposed_staged_requests":exact["ranges"],
                  "baseline_whole_strip_bytes":json.loads((p0205/"plan.json").read_text())["whole_row_payload_bytes"]},indent=2))
