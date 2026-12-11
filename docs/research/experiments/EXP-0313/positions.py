"""Compare published centroids with a frozen ESO catalogue polygon. No data endpoints."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time
from astropy import units as u
from bs4 import BeautifulSoup
import numpy as np


HTML_DIGEST = "4f198de00e08bfc3163c9999753330586239a42dd483c0587beba5159d1ee098"
ESO_DIGEST = "f289708d9de00374372d1952f827e9dac24e97ad1a9ab49bb0d308435eb7a00b"
APERTURE_CLEARANCE = 1.162
REGISTRATION_ALLOWANCE = 0.1
MINOR_CHECK_FRAME = FK5(equinox=Time("J2000"))
LANDMARKS = (39, 92, 142)


def load_table(raw):
    assert sha256(raw).hexdigest() == HTML_DIGEST
    doc = BeautifulSoup(raw, "html.parser")
    matching = []
    for title in doc.find_all(id="tbl7"):
        assert "Table A1" in title.get_text(" ", strip=True)
        for table in title.parent.select("table"):
            header = table.select_one("thead").get_text(" ", strip=True)
            assert "Coordinates (J2000)" in header and "H97" in header
            rows = []
            for tr in table.select("tbody tr"):
                cells = tr.find_all("td", recursive=False)
                # Only the publication's identifier, two coordinates and a catalogue cross-reference.
                index, ra, dec, h97 = [cells[i].get_text(" ", strip=True) for i in (0, 1, 2, 9)]
                dec = dec.replace("–", "-").replace("−", "-")
                assert re.fullmatch(r"\d{2}:\d{2}:\d{2}\.\d{2}", ra) and re.fullmatch(r"-\d{2}:\d{2}:\d{2}\.\d{2}", dec)
                rows.append({"id": int(index), "ra_j2000": ra, "dec_j2000": dec,
                             "h97_cross_id": h97 if re.fullmatch(r"H[0-9]+(?:[a-z])?", h97) else ""})
            assert len(rows) == 179 and {row["id"] for row in rows} == set(range(1, 180))
            matching.append(sorted(rows, key=lambda row: row["id"]))
    assert len(matching) == 4 and all(table == matching[0] for table in matching)
    assert len({(r["ra_j2000"], r["dec_j2000"]) for r in matching[0]}) == 179
    return matching[0], len(matching)


def read_eso(raw):
    assert sha256(raw).hexdigest() == ESO_DIGEST
    root = ET.fromstring(raw)
    status = [e.get("value") for e in root.findall(".//{*}INFO") if e.get("name") == "QUERY_STATUS"]
    fields = [node.get("name") for node in root.findall(".//{*}FIELD")]
    matches = root.findall(".//{*}TR")
    assert status == ["OK"] and len(matches) == 1
    row = dict(zip(fields, [c.text for c in matches[0].findall("{*}TD")], strict=True))
    assert row["obs_publisher_did"] == "ivo://eso.org/ID?ADP.2020-12-21T13:41:59.340"
    assert row["proposal_id"] == "106.2155.001" and row["target_name"] == "AM0644-741"
    kind, frame, *numbers = row["s_region"].split()
    assert (kind, frame) == ("POLYGON", "J2000") and len(numbers) == 8
    positions = np.reshape(np.array(numbers, dtype=float), (4, 2))
    return row, SkyCoord(*positions.T, unit=u.deg)


def parse_positions(rows):
    return SkyCoord([r["ra_j2000"] for r in rows], [r["dec_j2000"] for r in rows], unit=(u.hourangle, u.deg))


def vectors(coordinates):
    return coordinates.cartesian.xyz.value.T


def orient_normals(vertices, centre):
    edges = np.cross(vertices, np.roll(vertices, -1, axis=0))
    return (edges / np.linalg.norm(edges, axis=1)[:, None]) * np.sign(edges @ centre)[..., None]


def sphere_clearance(points, normals):
    return np.rad2deg(np.arcsin(np.clip(vectors(points) @ normals.T, -1, 1))) * 3600


def project(points, centre):
    pivot = vectors(centre)
    ra = centre.ra.rad
    east = np.array([-np.sin(ra), np.cos(ra), 0])
    north = np.cross(pivot, east)
    v = vectors(points)
    return np.column_stack((v @ east, v @ north)) / (v @ pivot)[:, None] * (180 / np.pi) * 3600


def planar_clearance(points, corners, centre):
    polygon = project(corners, centre)
    xy = project(points, centre)
    sides = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack((-sides[:, 1], sides[:, 0]))
    orient = np.sign(np.einsum("ij,ij->i", normals, -polygon))
    normals = normals * orient[:, None] / np.linalg.norm(normals, axis=1)[:, None]
    return np.einsum("mni,ni->mn", xy[:, None, :] - polygon[None, :, :], normals)


def subset(rows, points, normals, old_centre, old_radius):
    signed = sphere_clearance(points, normals).min(axis=1)
    cap_sep = old_centre.separation(points).arcsec
    useful = lambda x: [row["id"] for row, yes in zip(rows, x, strict=True) if yes]
    return {
        "count": len(rows),
        "inside_eso_polygon": int(np.sum(signed >= 0)),
        "outside_eso_polygon_ids": useful(signed < 0),
        "inside_polygon_with_extraction_aperture": int(np.sum(signed >= APERTURE_CLEARANCE)),
        "inside_polygon_with_aperture_and_astrometry_allowance": int(np.sum(signed >= APERTURE_CLEARANCE + REGISTRATION_ALLOWANCE)),
        "outside_polygon_with_aperture_and_astrometry_allowance_ids": useful(signed < APERTURE_CLEARANCE + REGISTRATION_ALLOWANCE),
        "inside_polygon_with_two_fwhm_margin": int(np.sum(signed >= 2 * APERTURE_CLEARANCE)),
        "inside_exp0311_object_circle": int(np.sum(cap_sep <= old_radius)),
        "outside_exp0311_object_circle": int(np.sum(cap_sep > old_radius)),
        "max_exp0311_object_origin_distance_arcsec": float(max(cap_sep)),
        "clearance_arcsec_min_p10_median_max": np.quantile(signed, [0, .1, .5, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publisher_html", type=Path)
    parser.add_argument("exp0311", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, copies = load_table(args.publisher_html.read_bytes())
    eso, corners = read_eso((args.exp0311 / "muse-catalogue.xml").read_bytes())
    frozen = json.loads((args.exp0311 / "preflight.json").read_text())
    old = next(cap for cap in frozen["checked_caps"] if cap["label"] == "AM 0644-741 ring")
    assert old["admitted"] and old["radius_arcsec"] == 70
    old_centre = SkyCoord(old["ra_deg"], old["dec_deg"], unit=u.deg)
    pointing = SkyCoord(float(eso["s_ra"]), float(eso["s_dec"]), unit=u.deg)
    sky = parse_positions(rows)
    independent_nucleus = SkyCoord("06:43:06.18", "-74:14:10.7", unit=(u.hourangle, u.deg))
    normals = orient_normals(vectors(corners), vectors(pointing))
    edge_sphere = sphere_clearance(sky, normals)
    edge_plane = planar_clearance(sky, corners, pointing)
    delta = float(np.max(abs(edge_sphere - edge_plane)))
    assert delta < 0.0002 and np.array_equal(edge_sphere >= 0, edge_plane >= 0)
    literal_fk5_sphere = sphere_clearance(
        sky, orient_normals(vectors(SkyCoord(corners.ra.deg, corners.dec.deg, unit=u.deg, frame=MINOR_CHECK_FRAME).icrs),
                            vectors(pointing)))
    fk5_displacement = float(np.max(abs(literal_fk5_sphere - edge_sphere)))
    assert fk5_displacement < REGISTRATION_ALLOWANCE

    result = {
        "science_object_requests": 0, "science_samples_read": 0,
        "publisher_table_sha256": HTML_DIGEST, "duplicate_HTML_representations_agree": copies,
        "eso_metadata_votable_sha256": ESO_DIGEST, "eso_id": eso["obs_publisher_did"],
        "polygon": eso["s_region"], "independent_gnomonic_signed_edge_max_delta_arcsec": delta,
        "literal_fk5_vs_icrs_polygon_max_clearance_delta_arcsec": fk5_displacement,
        "published_nucleus_vs_exp0311_object_origin_arcsec": float(independent_nucleus.separation(old_centre).arcsec),
        "diagnostic_1_fwhm_arcsec": APERTURE_CLEARANCE, "astrometry_allowance_arcsec": REGISTRATION_ALLOWANCE,
        "all_published_hii_positions": subset(rows, sky, normals, old_centre, old["radius_arcsec"]),
    }
    indices = [i for i, row in enumerate(rows) if row["h97_cross_id"]]
    result["earlier_H97_cross_identifications"] = subset([rows[i] for i in indices], sky[indices], normals, old_centre, old["radius_arcsec"])
    indices = [i for i, row in enumerate(rows) if row["id"] in LANDMARKS]
    result["published_ULX_coincident_HII_ring_landmarks"] = {
        row["id"]: {"clearance_arcsec": float(min(edge_sphere[i])),
                    "old_circle_distance_arcsec": float(sky[i].separation(old_centre).arcsec)}
        for i, row in enumerate(rows) if row["id"] in LANDMARKS
    }
    with Path(__file__).with_name("sest-ring-pointings.csv").open(newline="") as src:
        sest = list(csv.DictReader(src))
    assert len(sest) == 14
    sest_sky = parse_positions(sest)
    result["independent_published_SEST_ring_pointing_centres"] = subset(
        sest, sest_sky, normals, old_centre, old["radius_arcsec"])
    result["independent_published_SEST_ring_pointing_centres"]["outside_exp0311_object_circle_ids"] = [
        row["id"] for i, row in enumerate(sest) if sest_sky[i].separation(old_centre).arcsec > old["radius_arcsec"]]
    result["inside_polygon_but_outside_exp0311_circle_count"] = int(np.sum(
        (edge_sphere.min(axis=1) >= 0) & (sky.separation(old_centre).arcsec > old["radius_arcsec"])))
    result["closest_catalogue_centroids"] = [
        {"id": rows[i]["id"], "nearest_edge_clearance_arcsec": float(edge_sphere[i].min())}
        for i in np.argsort(edge_sphere.min(axis=1))[:3]
    ]
    result["nucleus_and_barycentre_are_not_tested_as_ring_emitters"] = True
    args.output.mkdir(exist_ok=True)
    (args.output / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "coordinates.local.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
