"""Offline drift checks. Set ROSSE_WEB_ROOT to include a paired Rosse checkout."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from galaxy_jepa.splats import generate_config as gen


@pytest.mark.invariant
def test_generated_contract(tmp_path: Path) -> None:
    web = Path(os.environ.get("ROSSE_WEB_ROOT", tmp_path))
    if web == tmp_path:
        target = web / "src/photometric"
        target.mkdir(parents=True)
        shutil.copy(gen.HERE.parents[2] / "configs/spectra/default_sed_v2.json", target)
    sources = gen.outputs(web)
    for path, source in sources.items():
        if path.is_relative_to(tmp_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
        else:
            assert path.read_bytes() == source.encode(), path
    gen.generate(web, check=True)
    defaults = json.loads(sources[web / "src/photometric/procedural_defaults.json"])
    assert defaults == yaml.safe_load((gen.CONFIG / "procedural_defaults.yaml").read_text())
    assert defaults["hierarchy"] == {
        "max_level": 4,
        "brick_size": 64,
        "child_pool_capacity": 32768,
        "hash_table_capacity": 32768,
        "max_spawns_per_frame": 384,
        "r_split_px": 26,
        "r_fade_px": 52,
        "eta_spread": 0.30,
    }
    if web != tmp_path:
        for path in [*sources, web / "src/photometric/default_sed_v2.json"]:
            if path.is_relative_to(web):
                dest = tmp_path / path.relative_to(web)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, dest)
    shader = tmp_path / "src/shaders/photometric/generated/abi.wgsl"
    shader.write_text(shader.read_text().replace("4096u", "4095u"))
    with pytest.raises(ValueError, match="abi.wgsl"):
        gen.generate(tmp_path, check=True)


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("fields", "meta", [13, "u32"]),
        ("bits", "frame", [25, 6]),
        ("bits", "family", [23, 10]),
        ("enums", "SplatComponent", {"BULGE": 16}),
        ("constants", "MAX_PRIMS_PER_TILE", 4097),
    ],
)
def test_invalid_wire_format(section: str, key: str, value: object) -> None:
    abi = yaml.safe_load((gen.CONFIG / "abi.yaml").read_text())
    abi[section][key] = value
    with pytest.raises(ValueError):
        gen.abi_sources(abi)


@pytest.mark.invariant
def test_wgsl_only_field_name_override() -> None:
    abi = yaml.safe_load((gen.CONFIG / "abi.yaml").read_text())
    ts, wgsl, py = gen.abi_sources(abi)
    assert "meta_word: u32" in wgsl
    assert '"meta": 3' in ts
    assert '"meta",' in py
    assert gen.digest({key: value for key, value in abi.items() if key != "wgsl_names"}) in ts

    del abi["wgsl_names"]
    with pytest.raises(ValueError, match="Reserved WGSL identifier 'meta'"):
        gen.abi_sources(abi)


@pytest.mark.invariant
@pytest.mark.parametrize("name", ["meta", "active", "NULL", "fn", "override", "yield"])
def test_generated_wgsl_rejects_reserved_identifiers(name: str) -> None:
    abi = yaml.safe_load((gen.CONFIG / "abi.yaml").read_text())
    abi["wgsl_names"]["meta"] = name
    with pytest.raises(ValueError, match=f"Reserved WGSL identifier '{name}'"):
        gen.abi_sources(abi)

    abi["wgsl_names"]["meta"] = "meta_word"
    abi["constants"][name] = 1
    with pytest.raises(ValueError, match=f"Reserved WGSL identifier '{name}'"):
        gen.abi_sources(abi)


@pytest.mark.invariant
@pytest.mark.parametrize("bad", [True, "42", float("inf"), float("nan"), None])
def test_config_validation(bad: object) -> None:
    with pytest.raises(ValueError, match="profile.threshold"):
        gen.validate("profile", {"threshold": bad}, {"threshold": "number"})
    with pytest.raises(ValueError, match="unknown"):
        gen.validate("profile", {"unknown": bad}, {"threshold": "number"})
