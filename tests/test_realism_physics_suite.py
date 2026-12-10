"""Automated pytest wrapper for the Phase 4 Physics Suite & Clean-Room 3D Peel-Off MCRT Validator."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop.physics_validator import (  # noqa: E402
    check_arm_offsets,
    check_disc_scale_heights,
    check_energy_balance_and_mcrt_multiband,
    check_halpha_ionising_consistency,
    check_lod_and_module_conservation,
    check_scaling_relations,
    export_ts_scene,
)


@pytest.fixture(scope="module")
def spiral_scene_bundle():
    return export_ts_scene("spiral", with_downstream=True)


def test_1_density_wave_arm_offsets(spiral_scene_bundle) -> None:
    sc, meta, sdown = spiral_scene_bundle
    res = check_arm_offsets(sc, meta, sdown)
    assert res["passed"], f"Arm offset physics test failed: {res}"


def test_2_disc_scale_heights_ordered_by_age(spiral_scene_bundle) -> None:
    sc, _, _ = spiral_scene_bundle
    res = check_disc_scale_heights(sc)
    assert res["passed"], f"Vertical scale height physics test failed: {res}"


def test_3_and_4_energy_balance_inclination_and_3d_mcrt() -> None:
    res = check_energy_balance_and_mcrt_multiband()
    assert res["energy_balance"]["passed"], f"Bolometric energy balance test failed: {res['energy_balance']}"
    assert res["inclination_and_mcrt"]["passed"], f"Inclination / 3D MCRT test failed: {res['inclination_and_mcrt']}"


def test_5_halpha_ionising_photon_consistency() -> None:
    res = check_halpha_ionising_consistency()
    assert res["passed"], f"H-alpha ionising consistency test failed: {res}"


def test_6_empirical_galaxy_scaling_relations() -> None:
    res = check_scaling_relations()
    assert res["passed"], f"Scaling relations physics test failed: {res}"


def test_7_lod_and_module_toggle_conservation_harness() -> None:
    res = check_lod_and_module_conservation()
    # LOD L0->L2 4-ary splitting conservation and ALL module toggles must hold strictly (<= 1.5%)
    assert abs(res["lod_l0_to_l2_flux_ratio"] - 1.0) <= 0.015
    assert "no_hii" in res["module_toggle_stellar_r_drifts"]
    assert res["passed"], f"Module toggle / LOD flux conservation test failed: {res}"
