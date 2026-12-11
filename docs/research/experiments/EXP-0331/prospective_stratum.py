"""Count metadata-only prospects for the preregistered real-only DEV stratum."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from astropy.coordinates import SkyCoord
import numpy as np
import pandas as pd

from galaxy_jepa.data.metadata import GZ2_TREE
from galaxy_jepa.data.splits import assignment_unit

CORPUS_SHA = "925ca31b6b91154cd7b81db4446940cea6cf9398bd4a13a1840ca9feeadfc329"
SNAPSHOT_BYTES = 125322625
FROZEN_MANIFESTS = (
    ("manifest.json", "entries", "c1e6343c9e01da6b73ee19ff67172c902faae082b6ff91112aecb654602a0dbd"),
    ("manifest_iter13_extended.json", "extended_cutouts",
     "c4853c817356cf3c0513c55c7b8cc299d98ebe21fbef6967cc47897897dfeb53"),
)
PILOT_SHA = "0ae3d0e4cebfe5e239a0322bb95d2e4457e862a3dcb1399ab70771bba5d20a8b"
STAMP_RADIUS = 256 * .396 / np.sqrt(2)
CLEARANCE = 120.0
IDS = ("object_id", "dr7objid", "specobjid")
NARROW_STRATUM = {
    "modelMag_r": (16., 17.6), "petroRad_r": (12., 22.), "specz": (.045, .075),
    "expAB_r": (.75, .95), "psfWidth_r": (1.05, 1.45), "snr_r": (110., 230.),
}
PILOT_ENVELOPE = {
    "modelMag_r": (14., 17.6), "petroRad_r": (6., 22.), "specz": (.030, .125),
    "expAB_r": (.50, .95), "psfWidth_r": (1.05, 1.70), "snr_r": (110., 500.),
}
STRATA = {"narrow": NARROW_STRATUM, "pilot-envelope": PILOT_ENVELOPE}
RAW_FRACTIONS = {
    "t01_smooth_or_features_a02_features_or_disk": .75, "t02_edgeon_a05_no": .75,
    "t03_bar_a07_no_bar": .70, "t04_spiral_a08_spiral": .80, "t11_arms_number_a32_2": .75,
}
REACH = {"t01": 25, "t02": 15, "t03": 15, "t04": 15, "t11": 15}
ARTIFACT = "t01_smooth_or_features_a03_star_or_artifact_fraction"


def pinned_json(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected metadata revision: {path.name}")
    return json.loads(raw)


def known_sources(root, pilot):
    # Only identity, geometry and footprint metadata are needed for exclusions.
    seen, geometry = set(), []
    for name, key, pin in FROZEN_MANIFESTS:
        for row in pinned_json(root / name, pin)[key]:
            radius = float(row["fov_deg"]) * 3600 / np.sqrt(2)
            geometry.append((row["ra"], row["dec"], radius))
            for field in (*IDS, "uid", "id", "target"):
                seen.update(re.findall(r"(?<!\d)\d{8,}(?!\d)", str(row.get(field, ""))))
    for row in pinned_json(pilot, PILOT_SHA)["entries"]:
        seen.update(str(row[key]) for key in IDS)
        geometry.append((row["ra"], row["dec"], STAMP_RADIUS))
    return seen, np.asarray(geometry, dtype=float)


def candidates(metadata, bounds):
    count_columns = {
        task[:3]: [f"{task}_{answer}_count" for answer in answers]
        for task, answers in GZ2_TREE.items() if task[:3] in REACH
    }
    if count_columns.keys() != REACH.keys():
        raise ValueError("Galaxy Zoo raw task schema changed")
    fractions = {f"{name}_fraction": value for name, value in RAW_FRACTIONS.items()}
    cols = [*IDS, "ra", "dec", *bounds, "total_classifications", "petrorad_suspect", ARTIFACT,
            *fractions, *(col for cols in count_columns.values() for col in cols)]
    for data in pd.read_csv(metadata, usecols=cols, dtype=dict.fromkeys(IDS, "string"), chunksize=40000):
        # Screen only raw catalogue metadata. No stamp paths are constructed.
        selected = data["petrorad_suspect"].eq(0) & data["total_classifications"].ge(25)
        selected &= data[ARTIFACT].between(0., .10, inclusive="left")
        for field, limits in bounds.items():
            selected &= data[field].between(*limits)
        for field, threshold in fractions.items():
            selected &= data[field].between(threshold, 1.)
        for task, names in count_columns.items():
            selected &= data[names].sum(axis=1, min_count=len(names)).ge(REACH[task])
        for row in data.loc[selected, [*IDS, "ra", "dec", *bounds]].itertuples(index=False):
            if not all(isinstance(key, str) and key.isdecimal() for key in row[:3]):
                continue
            if assignment_unit(row.object_id, 0, salt="probe") >= .70:
                continue
            if assignment_unit(row.object_id, 1729, salt="s0_splats_gz2") >= .50:
                continue
            yield row


def run(corpus, benchmark, pilot, stratum):
    manifest = pinned_json(corpus / "manifest.json", CORPUS_SHA)
    metadata = corpus / "metadata.csv"
    if metadata.stat().st_size != SNAPSHOT_BYTES:
        raise ValueError("Unexpected Galaxy Zoo catalogue size")
    known_aliases, geometry = known_sources(benchmark, pilot)
    sky = SkyCoord(geometry[:, 0], geometry[:, 1], unit="deg")
    bounds = STRATA[stratum]
    provisional = sorted(candidates(metadata, bounds), key=lambda row: row.object_id)
    retained = []
    excluded_alias = excluded_sky = 0
    for row in provisional:
        if any(key in known_aliases for key in row[:3]):
            excluded_alias += 1
            continue
        centre = SkyCoord(row.ra, row.dec, unit="deg")
        margin = float((centre.separation(sky).arcsec - geometry[:, 2] - STAMP_RADIUS).min())
        if not np.isfinite(margin) or margin <= CLEARANCE or any(
            centre.separation(other).arcsec <= 2 * STAMP_RADIUS for other in retained
        ):
            excluded_sky += 1
            continue
        known_aliases.update(row[:3])
        retained.append(centre)
    with metadata.open("rb") as stream:
        table_sha = file_digest(stream, "sha256").hexdigest()
    return {
        "metadata_sha256": table_sha,
        "corpus_manifest_sha256": CORPUS_SHA, "metadata_bytes": SNAPSHOT_BYTES,
        "corpus_snapshot": manifest["data_snapshot"],
        "screened_manifest_sha256": {name: pin for name, _, pin in FROZEN_MANIFESTS},
        "pilot_manifest_sha256": PILOT_SHA, "stamp_radius_arcsec": STAMP_RADIUS,
        "sky_clearance_arcsec": CLEARANCE, "stratum": stratum, "stratum_bounds": bounds,
        "dev_rows_in_stratum": len(provisional), "excluded_identity": excluded_alias,
        "excluded_footprint": excluded_sky, "remaining_metadata_prospects": len(retained),
        "minimum_eight_distinct_pair_count_met": len(retained) >= 16,
        "pixel_admission": "none",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "benchmark", "pilot"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stratum", choices=STRATA, default="narrow")
    args = parser.parse_args()
    print(json.dumps(run(args.corpus, args.benchmark, args.pilot, args.stratum), indent=2, allow_nan=False))
