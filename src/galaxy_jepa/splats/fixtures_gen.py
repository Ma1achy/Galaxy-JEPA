"""Migrate the frozen parity_v3 scenes without re-anchoring any reference image.

The v3 change b2c48e3 did not include its scene generator. Even substituting
the manifest seeds into the old v2 recipe changes all eight input buffers.
Rebuild from the actual source records in a fresh staging directory::

    stage=$(mktemp -d)
    git archive b2c48e3 tests/fixtures/splats/parity_v1 | tar -x -C "$stage"
    uv run python -m galaxy_jepa.splats.fixtures_gen \
        "$stage/tests/fixtures/splats/parity_v1" "$stage/v2"
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ._generated_abi import ABI_DIGEST
from .structs import RADIATIVE_SPLAT_3D_BYTES, RadiativeSplat3D

# Hash the original scene descriptions and uncompressed members in name order.
# This identifies the source even if the NPZ compression implementation changes.
SOURCE_DIGEST = "eed002cd0e4b4846f5bfa51d9c8e632a86ce39573b52f427e819ad980f939a8a"


def _migrate_splats(raw: np.ndarray) -> np.ndarray:
    """Decode the old split level, infer family from emission, leave frame at zero."""
    migrated = raw.copy()
    words = migrated.view("<u4").reshape(-1, 16)
    pop = words[:, 3].copy()
    if np.any(pop & 0xFF020000):
        raise ValueError("Reserved bits set in ABI v1 population")
    level = ((pop >> 18) & 3) | ((pop >> 21) & 4)
    family = (pop >> 14) & 1
    words[:, 3] = (pop & 0x71FFFF) | (level << 17) | (family << 23)
    encoded = RadiativeSplat3D.from_binary(migrated).to_binary().view(np.uint8)
    if not np.array_equal(migrated, encoded):
        raise ValueError("ABI v2 codec altered the frozen scene")
    return encoded


def export_parity_fixtures(source: Path, out_dir: Path) -> list[Path]:
    """Validate the complete legacy source before creating any output."""
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != "parity_v3" or "splat_abi_version" in manifest:
        raise ValueError("Expected the original parity_v3 manifest from b2c48e3")
    digest = sha256(json.dumps(manifest["scenes"], sort_keys=True).encode())
    archives = {}
    for scene in manifest["scenes"]:
        filename = scene["name"] + ".npz"
        with np.load(source / filename, allow_pickle=False) as archive:
            arrays = dict(archive)
        n = scene["num_splats"]
        cfg = scene["dust_cfg"]
        camera = scene["camera"]
        expected = {
            "splats_raw": ("u1", (64 * n,)),
            "residuals_raw": ("u1", (64 * n,)),
            "dust_packed_f16": ("u1", (cfg["nz"] // 4, cfg["ny"], cfg["nx"], 8)),
            "image_linear": ("<f4", (3, camera["height"], camera["width"])),
        }
        if arrays.keys() != expected.keys():
            raise ValueError(f"{filename}: unexpected NPZ members")
        for key in sorted(arrays):
            value = arrays[key]
            dtype, shape = expected[key]
            if value.dtype != np.dtype(dtype) or value.shape != shape:
                raise ValueError(f"{filename}: invalid {key} dtype or shape")
            digest.update(value.tobytes())
        arrays["splats_raw"] = _migrate_splats(arrays["splats_raw"])
        archives[filename] = arrays
    if digest.hexdigest() != SOURCE_DIGEST:
        raise ValueError("Source differs from the frozen b2c48e3 scenes")
    manifest.update(
        splat_abi_version=2,
        splat_stride_bytes=RADIATIVE_SPLAT_3D_BYTES,
        schema_digest=ABI_DIGEST,
        generator_revision=1,
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    for filename, arrays in archives.items():
        np.savez_compressed(out_dir / filename, **arrays)
    output = out_dir / "manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return [*(out_dir / name for name in archives), output]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    export_parity_fixtures(args.source, args.out_dir)
