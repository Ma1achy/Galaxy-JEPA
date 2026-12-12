"""CPU parity for the same frozen scenes consumed by the WebGPU suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from galaxy_jepa.splats._generated_abi import ABI_DIGEST
from galaxy_jepa.splats.fixtures_gen import export_parity_fixtures
from galaxy_jepa.splats.renderer import RadiativeSplatRenderer
from galaxy_jepa.splats.structs import (
    CameraView,
    ObsUniform,
    RadiativeSplat3D,
    SplatResidual,
    SplatScene,
)

FIXTURES = Path(__file__).parent / "fixtures" / "splats" / "parity_v1"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))


@pytest.mark.invariant
def test_lossless_parity_migration(tmp_path: Path) -> None:
    """Reconstruct the v1 source and verify its pinned digest during regeneration."""
    assert MANIFEST["splat_abi_version"] == 2
    assert MANIFEST["splat_stride_bytes"] == 64
    assert MANIFEST["schema_digest"] == ABI_DIGEST
    assert len(MANIFEST["scenes"]) == 8
    original = {key: MANIFEST[key] for key in ("version", "scenes")}
    (tmp_path / "manifest.json").write_text(json.dumps(original), encoding="utf-8")
    for scene in MANIFEST["scenes"]:
        filename = scene["name"] + ".npz"
        with np.load(FIXTURES / filename) as archive:
            arrays = dict(archive)
        meta = arrays["splats_raw"].view("<u4")[3::16]
        np.testing.assert_array_equal(meta >> 23, (meta >> 14) & 1)
        level = (meta >> 17) & 7
        meta[:] = (meta & 0x71FFFF) | ((level & 3) << 18) | ((level >> 2) << 23)
        np.savez_compressed(tmp_path / filename, **arrays)

    output = tmp_path / "regenerated"
    for path in export_parity_fixtures(tmp_path, output):
        if path.name == "manifest.json":
            assert json.loads(path.read_text(encoding="utf-8")) == MANIFEST
            continue
        with np.load(path) as actual, np.load(FIXTURES / path.name) as expected:
            assert actual.files == expected.files
            for name in expected.files:
                assert actual[name].shape == expected[name].shape
                assert actual[name].dtype == expected[name].dtype
                assert actual[name].tobytes() == expected[name].tobytes()


@pytest.mark.invariant
@pytest.mark.parametrize("description", MANIFEST["scenes"], ids=lambda scene: scene["name"])
@torch.no_grad()
def test_frozen_scene_cpu_parity(description: dict) -> None:
    """Check the packed inputs against the original references using the WebGPU tolerances."""
    with np.load(FIXTURES / (description["name"] + ".npz")) as archive:
        splats = RadiativeSplat3D.from_binary(archive["splats_raw"])
        assert splats.num_splats == description["num_splats"]
        residual = SplatResidual.zeros_like(splats)
        assert residual.to_binary().tobytes() == archive["residuals_raw"].tobytes()
        cfg = description["dust_cfg"]
        dust = archive["dust_packed_f16"].view("<f2").transpose(0, 3, 1, 2)
        volume = dust.reshape(cfg["nz"], cfg["ny"], cfg["nx"]).astype(np.float32)
        reference = archive["image_linear"]
    scene = SplatScene(
        splats=splats,
        residual=residual,
        dust_volume=torch.from_numpy(volume),
        dust_bounds_xy=cfg["bounds_xy"],
        dust_bounds_z=cfg["bounds_z"],
        seed=description["seed"],
    )
    renderer = RadiativeSplatRenderer(backend="webgpu_twin", emulate_fp16_accum=True)
    image = renderer.render(
        scene,
        CameraView(**description["camera"]),
        ObsUniform(**description["obs"]),
    ).image_linear.numpy()
    assert np.isfinite(image).all()
    flux = reference.sum(axis=(1, 2))
    assert np.max(np.abs(image.sum(axis=(1, 2)) - flux) / flux) < 0.015
    p995 = np.sort(reference.ravel())[int(reference.size * 0.995)]
    assert np.mean(np.abs(image - reference)) / max(p995, 1e-4) < 0.01
