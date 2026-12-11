"""Check the guarded fields using only the matched MUSE catalogue response."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def unit(ra, dec):
    ra, dec = map(math.radians, (ra, dec))
    return (math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w - z*v, z*u - x*w, x*v - y*u)


def arcseconds(radians):
    return math.degrees(radians) * 3600


def parse_record(raw):
    root = ET.fromstring(raw)
    status = [e.get("value") for e in root.findall(".//{*}INFO")
              if e.get("name") == "QUERY_STATUS"]
    fields = [field.get("name") for field in root.findall(".//{*}FIELD")]
    rows = root.findall(".//{*}TR")
    if status != ["OK"] or len(rows) != 1:
        raise ValueError("Expected one successful catalogue row")
    cells = [td.text for td in rows[0].findall("{*}TD")]
    record = dict(zip(fields, cells, strict=True))
    expected = {"target_name": "AM0644-741", "instrument_name": "MUSE",
                "proposal_id": "106.2155.001", "dataproduct_type": "cube"}
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError("The catalogue row does not match the registered target")
    return record


def footprint(record, preflight):
    kind, frame, *vertices = record["s_region"].split()
    if (kind, frame) != ("POLYGON", "J2000") or len(vertices) != 8:
        raise ValueError("Expected a four-vertex J2000 polygon")
    coords = iter(map(float, vertices))
    corners = [unit(ra, dec) for ra, dec in zip(coords, coords, strict=True)]
    product_center = unit(float(record["s_ra"]), float(record["s_dec"]))
    normals = []
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        n = cross(a, b)
        scale = math.sqrt(dot(n, n))
        if dot(n, product_center) < 0:
            scale = -scale
        normals.append(tuple(v / scale for v in n))

    caps = []
    for cap in preflight["checked_caps"]:
        center = unit(cap["ra_deg"], cap["dec_deg"])
        if not cap["admitted"]:
            raise ValueError("A proposed cap was excluded by dataset governance")
        signed_clearance = min(
            arcseconds(math.asin(dot(center, n))) for n in normals
        )
        farthest_corner = max(
            arcseconds(math.atan2(math.sqrt(dot(cross(center, corner), cross(center, corner))),
                                  dot(center, corner)))
            for corner in corners
        )
        caps.append({
            "label": cap["label"],
            "nearest_boundary_inside_arcsec": signed_clearance,
            "max_vertex_distance_arcsec": farthest_corner,
            "polygon_contains_cap": signed_clearance >= cap["radius_arcsec"],
            "cap_contains_polygon": farthest_corner <= cap["radius_arcsec"],
        })
    return caps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    raw = args.response.read_bytes()
    preflight = json.loads(Path(__file__).with_name("preflight.json").read_text())
    record = parse_record(raw)
    print(json.dumps({
        "response_sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw), "rows": 1, "record": record,
        "catalogue_geometry_checks": footprint(record, preflight),
        "science_bytes": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
