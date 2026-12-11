"""Administrative observation footprints and a single bounded candidate aperture."""
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from astropy.coordinates import SkyCoord
import astropy.units as u
from matplotlib.path import Path as Polygon
import numpy as np

rn=Path(__file__).resolve().parent
centre=SkyCoord(41.579375,-30.274889,unit="deg")
positive=SkyCoord(41.580,-30.274,unit="deg")
def votable(file, query_status=True):
    raw=(rn/file).read_bytes()
    root=ET.fromstring(raw)
    if query_status:
        assert [(e.get("value")) for e in root.findall(".//{*}INFO") if e.get("name")=="QUERY_STATUS"]==["OK"]
    cols=[f.get("name") for f in root.findall(".//{*}FIELD")]
    rows=[dict(zip(cols,[v.text for v in tr],strict=True)) for tr in root.findall(".//{*}TR")]
    return root,rows,{"bytes":len(raw),"sha256":sha256(raw).hexdigest()}

def angular_polygon(value):
    args=value.split()
    assert args[0].lower()=="polygon"
    if args[1].upper() in ("J2000","ICRS"):
        args.pop(1)
    xy=np.array([float(s) for s in args[1:]]).reshape(-1,2)
    return SkyCoord(*xy.T,unit="deg"),xy

def nominal(row,key):
    geometry, raw=angular_polygon(row[key])
    coords=geometry.transform_to(centre.skyoffset_frame())
    points=np.column_stack((coords.lon.arcsec,coords.lat.arcsec))
    poly=Polygon(points)
    def clearance(p):
        edges=np.roll(points,-1,axis=0)-points
        vectors=np.asarray(p)-points
        t=np.clip((edges*vectors).sum(axis=1)/(edges*edges).sum(axis=1),0,1)
        answer=float(np.min(np.linalg.norm(vectors-t[:,None]*edges,axis=1)))
        return answer if poly.contains_point(p) else -answer
    return {**{k:v for k,v in row.items() if k!=key},
        "nominal_polygon_icrs_deg":raw.tolist(),
        "nominal_nuclear_clearance_arcsec":clearance([0.,0.]),
        "nominal_r2_clearance_arcsec":clearance([0.,9.2]),
        "nominal_r8_clearance_by_RA_sign_arcsec":{str(sign):clearance([sign*9.4,3.6]) for sign in (-1,1)},
        "max_vertex_radius_from_target_arcsec":float(np.max(centre.separation(geometry).arcsec))}

_,images,image_meta=votable("hst.meta.local.xml")
_,cubes,cube_meta=votable("eso.meta.local.xml")
dlink, rows, link_meta=votable("eso-level3.datalink.local.xml",False)
product_id="ivo://eso.org/ID?ADP.2017-06-14T09:12:09.449"
assert all(row["ID"]==product_id and not row["error_message"] for row in rows)
cube,=[row for row in cubes if row["obs_publisher_did"]==product_id and row["calib_level"]=="3"]
full,=[row for row in rows if row["semantics"]=="#this"]
cut,=[row for row in rows if row["semantics"]=="#cutout"]
service,=[r for r in dlink.findall(".//{*}RESOURCE") if r.get("ID")==cut["service_def"]]
service_fields={p.get("name"):p.get("value") for p in service.findall("{*}PARAM")}
parameters={p.get("name"):{"unit":p.get("unit"),"xtype":p.get("xtype"),"value":p.get("value")}
            for p in service.findall(".//{*}GROUP/{*}PARAM")}
r2=centre.directional_offset_by(0*u.deg,9.2*u.arcsec).icrs
answer={
    "no_new_science_samples":True,"metadata": {"cadc":image_meta,"eso":cube_meta,"eso_datalink":link_meta},
    "hst":[nominal(row,"position_bounds") for row in images],
    "muse":{**nominal(cube,"s_region"),"archive_whole_product_bytes":full["content_length"],
            "archive_original_filename":full["eso_origfile"],"datalink_service":service_fields,
            "datalink_inputs":parameters},
    "reproducible_companion_plan": {"paper_landmark_metadata":"R2: projected north offset 9.2 arcsec; centre convention still requires registration",
        "tentative_centre_icrs_deg":[r2.ra.deg,r2.dec.deg],"soda_radius_arcsec":4.0,
        "candidate_air_wavelength_interval_A":[6480,6690],
        "nominal_box_corner_arcsec_from_centre":9.2+np.sqrt(2)*4.,
        "candidate_local_circle_arcsec":1.5,"sample_declared_as_paper_mask":False},
}
print(json.dumps(answer,indent=2))
