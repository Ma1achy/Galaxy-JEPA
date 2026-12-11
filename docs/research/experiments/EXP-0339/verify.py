"""Use only the exact metadata responses and already admitted local SINGS control."""
from hashlib import sha256
import json
from pathlib import Path
from sys import argv
import re
import xml.etree.ElementTree as ET
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import maximum_filter
from matplotlib.path import Path as Polygon

packet = Path(__file__).resolve().parent
worktree = Path(argv[1])
sings = Path(argv[2])
sings_manifest = json.loads((worktree / "docs/research/experiments/EXP-0060/m51_candidate_manifest.json").read_text())
centre = SkyCoord(*sings_manifest["centre_icrs_deg"], unit=u.deg)
sn = SkyCoord(202.521273125, 47.169700750, unit=u.deg)
bounds = Polygon(sings_manifest["products"]["sings_HA_SUB"]["bounds_icrs_vertices_deg"])
trusted = {
    "manifest.json": "c1e6343c9e01da6b73ee19ff67172c902faae082b6ff91112aecb654602a0dbd",
    "manifest_iter13_extended.json": "c4853c817356cf3c0513c55c7b8cc299d98ebe21fbef6967cc47897897dfeb53",
}

def tabular_metadata(name, require_ok=True):
    raw = (packet / f"{name}.local.xml").read_bytes()
    root = ET.fromstring(raw)
    if require_ok:
        assert [e.get("value") for e in root.findall(".//{*}INFO") if e.get("name")=="QUERY_STATUS"] == ["OK"]
    fields = [f.get("name") for f in root.findall(".//{*}FIELD")]
    rows = [dict(zip(fields, [cell.text for cell in row], strict=True)) for row in root.findall(".//{*}TR")]
    return rows, {"bytes": len(raw), "sha256": sha256(raw).hexdigest(),
        "registered_service_descriptors": sum(r.get("utype")=="adhoc:service" for r in root.findall(".//{*}RESOURCE"))}

def sky_polygon(text):
    shape, *values = text.split()
    assert shape.lower() == "polygon"
    return np.array([float(x) for x in values]).reshape(-1,2)

def local_xy(origin, coords):
    frame = coords.transform_to(origin.skyoffset_frame())
    return np.column_stack((frame.lon.arcsec, frame.lat.arcsec))

def footprint(row):
    coords = sky_polygon(row["position_bounds"])
    sky = SkyCoord(*coords.T, unit=u.deg)
    r = float(np.max(centre.separation(sky).arcsec))
    vertices = local_xy(sn, sky)
    edges = np.roll(vertices,-1,axis=0)-vertices
    lines = np.abs((vertices[:,0]*edges[:,1]-vertices[:,1]*edges[:,0]))/np.linalg.norm(edges,axis=1)
    return {
        "nominal_icrs_polygon": coords.tolist(),
        "maximum_vertex_radius_from_exp0060_center_arcsec": r,
        "sn_inside_polygon": bool(Polygon(vertices).contains_point([0,0])),
        "sn_to_closest_edge_line_arcsec": float(min(lines)),
        "vertices_inside_sings_bounding_polygon": int(bounds.contains_points(coords).sum()),
        "number_of_vertices": len(coords),
    }

hst, hm = tabular_metadata("hst-companion.meta")
cfht, cm = tabular_metadata("cfht.meta")
dl, dm = tabular_metadata("cfht.datalink", require_ok=False)
small = {r["observationID"]: r for r in hst if r["observationID"] in (
    "id5p01040", "id5p01050",
    "hst_14763_01_wfc3_uvis_f631n_id5p01","hst_14763_01_wfc3_uvis_f657n_id5p01"
)}
assert len(small) == 4 and len(cfht) == 1 and cfht[0]["observationID"] == "2737065"
supports = {k: {**{x: r[x] for x in ("uri","contentLength","time_exposure","energy_bandpassName")}, **footprint(r)} for k,r in small.items()}
assert all(f["vertices_inside_sings_bounding_polygon"] == f["number_of_vertices"] for f in supports.values())
guard_radius = max(f["maximum_vertex_radius_from_exp0060_center_arcsec"] for f in supports.values()) + 2.
cap_checks = {}
for name,pin in trusted.items():
    manifest = worktree / "datasets/splat_realism_bench" / name
    raw = manifest.read_bytes()
    assert sha256(raw).hexdigest() == pin
    rows = [r for section in ("entries","extended_cutouts","roman_first_images") for r in json.loads(raw).get(section,[])]
    protect = [r for r in rows if r.get("split")=="HOLDOUT"]
    matching = [r for r in rows if any(re.search(p, re.sub(r"[^a-z0-9]", "", str(r.get("object_id") or r.get("target")).lower())) for p in sings_manifest["alias_regex"])]
    assert not any(r["split"]=="HOLDOUT" for r in matching)
    separations = centre.separation(SkyCoord([r["ra"] for r in protect], [r["dec"] for r in protect],unit=u.deg)).arcsec
    margins = separations - np.array([r["fov_deg"]*3600/np.sqrt(2) for r in protect]) - guard_radius
    assert min(margins)>120
    positive = [{ "uid": r.get("id"), "margin_arcsec": r["fov_deg"]*1800-centre.separation(
           SkyCoord(r["ra"],r["dec"],unit=u.deg)).arcsec-guard_radius }
           for r in matching if r.get("split")=="DEV" and r.get("calibration_allowed")]
    cap_checks[name] = {"sha256": pin, "min_protected_margin_arcsec": float(min(margins)),
                        "positive_parent_caps": [r for r in positive if r["margin_arcsec"]>0]}
assert cap_checks["manifest_iter13_extended.json"]["positive_parent_caps"]

known = json.loads((worktree / "docs/research/experiments/EXP-0060/sings_analysis_provenance.json").read_text())
source = sings / known["products"]["sings_HA_SUB"]["path"]
source_digest = sha256(source.read_bytes()).hexdigest()
assert source_digest == known["products"]["sings_HA_SUB"]["sha256"]
with fits.open(source, memmap=True) as f:
    hdu = f[0]
    wcs = WCS(hdu.header).celestial
    ix,iy = wcs.world_to_pixel(sn)
    x0,y0 = np.floor([ix,iy]).astype(int)
    span=52
    image=hdu.data[y0-span:y0+span+1,x0-span:x0+span+1].astype(float)
    y,x = np.indices(image.shape)
    loc = wcs.pixel_to_world(x+x0-span,y+y0-span)
    g = sn.separation(loc).arcsec
    outer = (g >= 11) & (g <= 14) & np.isfinite(image)
    bg = np.median(image[outer])
    mad = 1.4826*np.median(np.abs(image[outer]-bg))
    frame = supports["hst_14763_01_wfc3_uvis_f657n_id5p01"]
    within = Polygon(frame["nominal_icrs_polygon"]).contains_points(
       np.column_stack((loc.icrs.ra.deg.ravel(),loc.icrs.dec.deg.ravel()))).reshape(image.shape)
    poly = Polygon(local_xy(sn, SkyCoord(*np.array(frame["nominal_icrs_polygon"]).T, unit=u.deg)))
    local = local_xy(sn, loc.reshape(-1))
    edge_segments = poly.vertices - np.roll(poly.vertices, -1, axis=0)
    displacement = local[None,:,:]-poly.vertices[:,None,:]
    cross = displacement[:,:,0]*edge_segments[:,None,1]-displacement[:,:,1]*edge_segments[:,None,0]
    orth = np.abs(cross)/np.linalg.norm(edge_segments,axis=1)[:,None]
    edge = np.min(orth, axis=0).reshape(image.shape)
    eligible = within & (g > 2) & (edge > 2.5) & np.isfinite(image)
    peaks = np.argwhere(eligible & (image == maximum_filter(image, size=7)) & (image >= bg+5*mad))
    peaks = sorted(peaks, key=lambda p: -image[tuple(p)])
    sings_local = {
        "source_sha256": source_digest, "continuum_subtracted_line_blend_unit": hdu.header.get("BUNIT"),
        "software_criteria": "11–14 arcsec background annulus, robust pixel scatter; nonformal screen. Search metadata HST polygon eroded 2.5 arcsec, mask 2 arcsec around transient, local maxima in 7×7 SINGS pixels.",
        "finite_pixels_inside_nominal_hst_polygon": int((within & np.isfinite(image)).sum()),
        "eligible_pixels_after_geometry": int(eligible.sum()),
        "background_median": float(bg), "background_robust_pixel_scatter": float(mad),
        "candidate_peaks": [{"icrs_deg": [float(loc.icrs.ra.deg[i,j]),float(loc.icrs.dec.deg[i,j])],
                             "sn_separation_arcsec": float(g[i,j]),"line_blend_minus_background": float(image[i,j]-bg),
                             "line_blend_over_background_robust_scatter": float((image[i,j]-bg)/mad)}
                            for i,j in peaks],
    }
result = {"hst_archive": hm, "candidate_hst_products": supports, "hst_guard_envelope_radius_arcsec": guard_radius,
          "frozen_split_checks": cap_checks, "cfht_archive": cm,
          "cfht_product": {**cfht[0], **footprint(cfht[0])},
          "cfht_datalink": {**dm, "service_defs": sum(bool(r["service_def"]) for r in dl),
              "whole_object": [{k:r[k] for k in ("description","content_length","content_type")} for r in dl if r["semantics"]=="#this"]},
          "existing_sings_witness": sings_local,
          "new_science_accesses": 0}
print(json.dumps(result, indent=2))
