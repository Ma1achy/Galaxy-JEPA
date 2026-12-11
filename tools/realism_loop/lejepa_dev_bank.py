"""Encode approved SDSS DEV FITS through the frozen C4 LeJEPA interface."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from astropy.io import fits
from scipy.spatial import cKDTree

from galaxy_jepa.core.encoder import assert_frozen
from galaxy_jepa.data.cache import pipeline_hash
from galaxy_jepa.data.splits import assignment_unit
from galaxy_jepa.data.transforms import AsinhStretch, NormalisationFreeze, Pipeline
from galaxy_jepa.models.vit import load_frozen_encoder

C4_SHA256 = "a2f0df46ecc3031b1a0c1bf72bea70ecf42bd6dccfbcc670f81b439d40887906"
C4_PIPELINE = "eab81d179579f2f083f11b2301a662db781bd395e664f5ba5d71041163d5abfd"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unit_sky_vectors(rows: list[dict]) -> np.ndarray:
    radians = np.deg2rad([[row["ra"], row["dec"]] for row in rows])
    ra, dec = radians.T
    return np.column_stack((np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)))


def inputs(
    manifest_path: Path, frozen_path: Path, synthetic: Path, forward_manifest_path: Path,
) -> tuple[list[str], list[dict]]:
    manifest = json.loads(manifest_path.read_text())
    if sha256(frozen_path) != manifest["splat_frozen_manifest_sha256"]:
        raise ValueError("The approved cohort belongs to a different frozen manifest")
    frozen = json.loads(frozen_path.read_text())
    frozen_ids = {str(row["object_id"]) for row in frozen["entries"]}
    minimum_sep = frozen["min_dev_holdout_separation_arcsec"]
    declared = manifest["entries"]
    ids = [str(row["object_id"]) for row in declared]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique approved DEV object IDs")
    spatial_rows = [row for row in frozen["entries"] if row.get("ra") is not None and row.get("dec") is not None]
    distances, _ = cKDTree(unit_sky_vectors(spatial_rows)).query(unit_sky_vectors(declared))
    separations = np.rad2deg(2 * np.arcsin(np.clip(distances / 2, 0, 1))) * 3600
    for obj, row, separation in zip(ids, declared, separations, strict=True):
        aliases = {obj, str(row.get("dr7objid")), str(row.get("specobjid"))}
        if (
            not obj.isdecimal() or row["split"] != "DEV" or row["probe_split"] != "train"
            or assignment_unit(obj, 0, salt="probe") >= 0.70
            or assignment_unit(obj, 1729, salt="s0_splats_gz2") >= 0.50
            or aliases & frozen_ids or not np.isfinite(separation) or separation <= minimum_sep
        ):
            raise ValueError(f"Object failed the DEV split checks: {obj}")

    forward_records = json.loads(forward_manifest_path.read_text())
    forward_hashes = {str(row["id"]): row["mode_b_sha256"] for row in forward_records}
    if len(forward_hashes) != len(forward_records) or set(forward_hashes) != set(ids):
        raise ValueError("Forward manifest and approved cohort must contain the same unique IDs")

    root = manifest_path.parent.resolve()
    synthetic = synthetic.resolve()
    records = []
    for obj, row in zip(ids, declared, strict=True):
        observed_path = (root / row["native_path"]).resolve()
        synth_path = (synthetic / f"{obj}.fits").resolve()
        if not observed_path.is_relative_to(root):
            raise ValueError(f"Native FITS lies outside the approved cohort: {obj}")
        observed_hash = sha256(observed_path)
        if observed_hash != row["native_sha256"]:
            raise ValueError(f"Unrecognized native FITS for {obj}")
        if not synth_path.is_relative_to(synthetic):
            raise ValueError(f"Synthetic FITS lies outside its approved directory: {obj}")
        synthetic_hash = sha256(synth_path)
        if synthetic_hash != forward_hashes[obj]:
            raise ValueError(f"Synthetic FITS differs from the declared forward product: {obj}")
        records.append({
            "id": obj, "observed_path": str(observed_path), "observed_sha256": observed_hash,
            "synthetic_path": str(synth_path), "synthetic_sha256": synthetic_hash,
        })
    return ids, records


def model_tensor(path: Path, pipeline: Pipeline, *, synthetic: bool) -> torch.Tensor:
    with fits.open(path, memmap=False) as image:
        data = np.asarray(image[0].data, dtype=np.float32)
        if synthetic and (
            image[0].header.get("BANDS") != "g,r,i"
            or image[0].header.get("BUNIT") != "nanomaggy/pixel"
            or not np.isclose(image[0].header.get("PIXSCALE", 0), 0.396, rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Expected calibrated SDSS-like Mode B FITS: {path}")
    if data.shape != (3, 256, 256) or not np.isfinite(data).all():
        raise ValueError(f"Invalid native SDSS data: {path}")
    # Canonical training and probe caches store the transformed tensors as f16.
    baked = np.asarray(pipeline(data), dtype=np.float16).astype(np.float32)
    if not np.isfinite(baked).all():
        raise ValueError(f"Non-finite transformed input: {path}")
    return torch.from_numpy(baked).unsqueeze(0)


def reuse_observed(path: Path, metadata: dict, ids: list[str]) -> np.ndarray:
    previous = json.loads(path.with_suffix(".json").read_text())
    keys = ("checkpoint_sha256", "pipeline_hash", "cohort_sha256", "partition", "feature", "torch_version")
    columns = ("id", "observed_sha256")
    if (
        previous["bank_sha256"] != sha256(path)
        or any(previous[key] != metadata[key] for key in keys)
        or [tuple(row[key] for key in columns) for row in previous["sources"]]
        != [tuple(row[key] for key in columns) for row in metadata["sources"]]
    ):
        raise ValueError("The supplied observed bank has different provenance")
    with np.load(path) as bank:
        observed = bank["observed"]
        if bank["case_ids"].tolist() != ids or observed.shape != (len(ids), 384) or not np.isfinite(observed).all():
            raise ValueError("Invalid cached observed embeddings")
        return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--forward-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--observed-bank", type=Path, help="Reuse an existing checksum-verified DEV reference")
    args = parser.parse_args()
    checkpoint_hash = sha256(args.checkpoint)
    if checkpoint_hash != C4_SHA256:
        parser.error("Checkpoint does not match the verified real-only C4 export")

    config = yaml.safe_load(args.config.read_text())
    freeze = NormalisationFreeze.model_validate(config["normalisation"])
    pipeline = Pipeline((AsinhStretch(q=config["q"]), freeze.to_normalise()))
    if pipeline_hash(pipeline) != C4_PIPELINE:
        parser.error("Input preprocessing does not match the frozen training cache")

    ids, sources = inputs(args.cohort, args.frozen_manifest, args.synthetic, args.forward_manifest)
    metadata = {
        "version": 1, "partition": "DEV", "checkpoint_sha256": checkpoint_hash,
        "step": 101200, "config_sha256": sha256(args.config), "pipeline_hash": C4_PIPELINE,
        "cohort_sha256": sha256(args.cohort), "frozen_manifest_sha256": sha256(args.frozen_manifest),
        "forward_manifest_sha256": sha256(args.forward_manifest),
        "torch_version": torch.__version__, "device": "cpu", "feature": "mean_b11", "sources": sources,
    }
    sidecar = args.out.with_suffix(".json")
    if args.out.exists() and sidecar.exists():
        previous = json.loads(sidecar.read_text())
        if previous.pop("bank_sha256", None) == sha256(args.out) and previous == metadata:
            print(f"Reusing verified DEV bank with {len(ids)} cases")
            return

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    encoder = load_frozen_encoder(args.checkpoint, map_location="cpu")
    assert_frozen(encoder)
    matrices = {}
    if args.observed_bank is not None:
        matrices["observed"] = reuse_observed(args.observed_bank, metadata, ids)
    with torch.inference_mode():
        for kind in ("observed", "synthetic"):
            if kind in matrices:
                continue
            embeddings = [
                encoder.encode(model_tensor(Path(row[f"{kind}_path"]), pipeline, synthetic=kind == "synthetic"))
                for row in sources
            ]
            matrix = torch.cat(embeddings).numpy()
            if matrix.shape != (len(ids), 384) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid C4 embedding output for {kind}")
            matrices[kind] = matrix
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        np.savez_compressed(stream, **matrices, case_ids=ids, partition="DEV")
    sidecar.write_text(json.dumps({**metadata, "bank_sha256": sha256(args.out)}, indent=2) + "\n")
    print(f"Verified {len(ids)} matched DEV cases per bank on CPU")


if __name__ == "__main__":
    main()
