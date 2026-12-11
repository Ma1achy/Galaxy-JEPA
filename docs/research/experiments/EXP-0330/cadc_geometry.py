"""Offline replay of the bounded CADC observation planes and disclosed catalogue footprints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from astropy.coordinates import SkyCoord
import astropy.units as u
import numpy as np

HAP = {
    "hst_17126_04_wfc3_uvis_f657n_if0404": ("F657N", "17126", 2392),
    "hst_15654_09_wfc3_uvis_f555w_idxr09": ("F555W", "15654", 664),
    "hst_15654_09_wfc3_uvis_f814w_idxr09": ("F814W", "15654", 836),
}
STANDARD = {"if0404010": HAP[next(iter(HAP))],
            "idxr09070": ("F555W", "15654", 664), "idxr09030": ("F814W", "15654", 836)}
PARENT = SkyCoord(53.4015, -36.1404, unit=u.deg)
CENTRE = SkyCoord(53.401542, -36.140389, unit=u.deg)


def read_table(path):
    raw = path.read_bytes()
    xml = ET.fromstring(raw)
    assert [elem.get("value") for elem in xml.findall(".//{*}INFO") if elem.get("name") == "QUERY_STATUS"] == ["OK"]
    columns = [field.get("name") for field in xml.findall(".//{*}FIELD")]
    rows = [dict(zip(columns, [td.text for td in row.findall("{*}TD")], strict=True))
            for row in xml.findall(".//{*}TR")]
    assert len(rows) < 30
    return raw, rows


def project_gnomonic(sky, pivot):
    v = sky.cartesian.xyz.value.T
    c = pivot.cartesian.xyz.value
    east = np.array([-np.sin(pivot.ra.rad), np.cos(pivot.ra.rad), 0])
    north = np.cross(c, east)
    return np.column_stack((v @ east, v @ north))/(v @ c)[:, None] * 180 / np.pi * 3600


def clearance(coords):
    xy = project_gnomonic(coords, CENTRE)
    if np.linalg.norm(xy[0] - xy[-1]) < 1e-7:
        xy = xy[:-1]
    following = np.roll(xy, -1, axis=0)
    delta = following - xy
    assert np.all(np.linalg.norm(delta, axis=1) > 0)
    crossings = (xy[:,1] > 0) != (following[:,1] > 0)
    incident_x = xy[crossings,0] - xy[crossings,1] * delta[crossings,0]/delta[crossings,1]
    inside = bool(np.count_nonzero(incident_x > 0) % 2)
    closest_fraction = -np.einsum("ij,ij->i", xy, delta) / np.einsum("ij,ij->i", delta, delta)
    closest_xy = xy + np.clip(closest_fraction, 0, 1)[:, None] * delta
    min_segment = np.linalg.norm(closest_xy, axis=1).min()
    return float(np.rad2deg(np.arctan(min_segment * np.pi/180/3600))*3600) * (1 if inside else -1)


def verify_geometry(row):
    tag, *values = row["position_bounds"].split()
    assert tag.upper() == "POLYGON" and len(values) >= 6 and not len(values)%2
    vertices = np.array(values, dtype=float).reshape(-1, 2)
    coords = SkyCoord(*vertices.T, unit=u.deg)
    edge = clearance(coords)
    return {"public_target_name": row["target_name"], "proposal": row["proposal_id"],
            "observation_id": row["observationID"], "plane_product_id": row["productID"],
            "filter": row["energy_bandpassName"], "release": row["dataRelease"],
            "total_exptime_s": float(row["time_exposure"]), "nominal_polygon_icrs_deg": vertices.tolist(),
            "nominal_polygon_margin_after_aperture_plus_guard_arcsec": edge-6,
            "full_product_vertex_max_distance_from_positive_parent_arcsec": float(PARENT.separation(coords).arcsec.max()),
            "positive_parent_inscribed_radius_arcsec": 6.4008,
            "pipeline_resolution_metadata": row["position_resolution"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cadc_votable", type=Path)
    args = parser.parse_args()
    raw, rows = read_table(args.cadc_votable)
    products = []
    for target in (HAP, STANDARD):
        for obsid, expected in target.items():
            row, = [r for r in rows if r["observationID"] == obsid and r["calibrationLevel"] == "3"]
            assert (row["energy_bandpassName"], row["proposal_id"], float(row["time_exposure"])) == expected
            assert row["target_name"] == "NGC-1365-N" and row["instrument_name"] == "WFC3/UVIS"
            products.append(verify_geometry(row))
    print(json.dumps({"cadc_VOTable_sha256": sha256(raw).hexdigest(), "catalogue_rows": len(rows),
                      "catalogue_footprint_only": True, "science_samples_read": 0,
                      "products": products}, indent=2))
