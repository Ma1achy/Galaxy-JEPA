"""Quantitative astrophysics, 4-slab inclination, and L0->L2 hierarchy tests (S0-F)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from galaxy_jepa.splats.dust_volume import DustVolumeConfig
from galaxy_jepa.splats.hierarchy import FourArySplatHierarchy, encode_node_key32
from galaxy_jepa.splats.procedural import ProceduralGalaxyParams, generate_procedural_galaxy
from galaxy_jepa.splats.renderer import RadiativeSplatRenderer
from galaxy_jepa.splats.structs import (
    RADIATIVE_SPLAT_3D_DTYPE,
    CameraView,
    ObsUniform,
    RadiativeSplat3D,
    SplatArchetype,
    SplatComponent,
    SplatProvenance,
    SplatScene,
    pack_population_word,
    pack_splat_flags,
)


def _radial_profile(img_2d: np.ndarray, r_edges_px: np.ndarray) -> np.ndarray:
    h, w = img_2d.shape
    yy, xx = np.meshgrid(np.arange(h) + 0.5 - 0.5 * h, np.arange(w) + 0.5 - 0.5 * w, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    means = np.zeros(len(r_edges_px) - 1, dtype=np.float64)
    for k in range(len(means)):
        m = (rr >= r_edges_px[k]) & (rr < r_edges_px[k + 1])
        means[k] = float(img_2d[m].mean()) if np.any(m) else 0.0
    return means


@pytest.mark.unit
@pytest.mark.invariant
def test_elliptical_bulge_profile_monotone_without_central_pinpoint_spike() -> None:
    """Equal-mass density-scaled 3D Prugniel-Simien bulge avoids central pinpoint spikes."""
    params = ProceduralGalaxyParams(
        seed=101,
        n_stellar=2400,
        n_dust_emit=0,
        bulge=0.98,
        bulge_size=0.60,
        bulge_flat=1.0,
        sersic_n=4.0,
        halo=0.0,
        arms=0,
        arm_strength=0.0,
        dust=0.0,
        knots=0.0,
    )
    scene = generate_procedural_galaxy(params, dust_cfg=DustVolumeConfig(nx=16, ny=16, nz=8))
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    cam = CameraView(incl_deg=0.0, width=128, height=128)
    obs = ObsUniform(present_mode=0, enable_dust=False)
    img = renderer.render(scene, cam, obs).image_linear[1].detach().cpu().numpy()  # SDSS r

    re_px = params.bulge_size * cam.scale_px  # ~ 0.60 * 18 = 10.8 px
    edges = np.linspace(0.08 * re_px, 3.2 * re_px, 10)
    prof = _radial_profile(img, edges)
    # Strictly monotone decreasing outward across all radial annuli
    assert np.all(np.diff(prof) < 0.0)
    # Unsmoothed n=4 de Vaucouleurs has I(0.046 R_e) / I(0.26 R_e) ~ 6.86; density-scaled core
    # smoothing bounds the central 2x2 px below that analytical ratio (vs >25x pinpoint spike)
    centre_peak = float(img[62:66, 62:66].max())
    assert centre_peak / max(float(prof[0]), 1e-12) < 5.5
    ring_1_2px = float(
        np.mean(
            [
                img[62, 62],
                img[62, 65],
                img[65, 62],
                img[65, 65],
                img[62, 63],
                img[65, 64],
            ]
        )
    )
    assert centre_peak / max(ring_1_2px, 1e-12) < 2.2


@pytest.mark.unit
@pytest.mark.invariant
def test_spiral_arm_mean_normalisation_preserves_exponential_disc_profile() -> None:
    """arm_mean(R) normalisation keeps azimuthally averaged disc profile near smooth disc."""
    base_kw = dict(
        seed=42,
        n_stellar=3600,
        n_dust_emit=0,
        bulge=0.0,
        halo=0.0,
        arms=2,
        pitch_deg=18.0,
        dust=0.0,
        knots=0.0,
        scaffold_only=True,
    )
    dcfg = DustVolumeConfig(nx=16, ny=16, nz=8)
    s_smooth = generate_procedural_galaxy(
        ProceduralGalaxyParams(**base_kw, arm_strength=0.0), dust_cfg=dcfg
    )
    s_armed = generate_procedural_galaxy(
        ProceduralGalaxyParams(**base_kw, arm_strength=0.82), dust_cfg=dcfg
    )

    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    cam = CameraView(incl_deg=0.0, width=128, height=128)
    obs = ObsUniform(present_mode=0, enable_dust=False)
    img_smooth = renderer.render(s_smooth, cam, obs).image_linear[1].detach().cpu().numpy()
    img_armed = renderer.render(s_armed, cam, obs).image_linear[1].detach().cpu().numpy()

    hr_px = cam.scale_px  # 18 px per h_R at 128x128
    edges = np.array([0.6, 1.1, 1.6, 2.2, 2.9]) * hr_px
    p_smooth = _radial_profile(img_smooth, edges)
    p_armed = _radial_profile(img_armed, edges)
    rel_diff = np.abs(p_armed - p_smooth) / np.maximum(p_smooth, 1e-8)
    assert float(np.median(rel_diff)) < 0.14

    # Meanwhile azimuthal arm-to-interarm contrast at R ~ 1.4 h_R is clearly structured (> 2.2x)
    yy, xx = np.meshgrid(np.arange(128) - 63.5, np.arange(128) - 63.5, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    ring_vals = img_armed[(rr >= 1.25 * hr_px) & (rr <= 1.55 * hr_px)]
    contrast = float(np.percentile(ring_vals, 92) / max(np.percentile(ring_vals, 15), 1e-8))
    assert contrast > 2.2


@pytest.mark.unit
@pytest.mark.invariant
def test_dust_energy_balance_and_4slab_vs_64slab_across_inclinations() -> None:
    """Verifies global dust energy balance and 4-slab vs 64-slab agreement at 30, 60, 84, 89 deg."""
    params = ProceduralGalaxyParams(
        seed=891,
        n_stellar=768,
        n_dust_emit=192,
        bulge=0.34,
        arms=2,
        dust=0.85,
        knots=0.55,
    )
    dcfg = DustVolumeConfig(nx=32, ny=32, nz=16)
    scene = generate_procedural_galaxy(params, dust_cfg=dcfg)

    assert scene.absorbed_bol_1e6_lsun > 0.0
    assert scene.emitted_ir_1e6_lsun == pytest.approx(scene.absorbed_bol_1e6_lsun, rel=1e-4)

    renderer = RadiativeSplatRenderer(backend="webgpu_twin", emulate_fp16_accum=False)
    obs_opt = ObsUniform(
        band_names=("sdss.i", "sdss.r", "sdss.g"),
        band_wavelengths_um=(0.748, 0.6166, 0.4686),
        present_mode=0,
        enable_dust=True,
    )

    for incl in (30.0, 60.0, 84.0, 89.0):
        cam = CameraView(incl_deg=incl, az_deg=20.0, width=48, height=48)
        img_4 = renderer.render(scene, cam, obs_opt).image_linear
        img_64 = renderer.render_reference_slabs(scene, cam, obs_opt, n_slabs=64)
        rel_flux_err = float(
            torch.abs(img_4.sum(dim=(-2, -1)) - img_64.sum(dim=(-2, -1)))
            .div(torch.clamp(img_64.sum(dim=(-2, -1)), min=1e-8))
            .max()
            .item()
        )
        assert rel_flux_err < 0.045, (
            f"4-slab vs 64-slab flux error at {incl} deg was {rel_flux_err:.3%}"
        )

    # At 89 deg edge-on, optical g-band midplane row is visibly attenuated relative to dust-free
    cam_89 = CameraView(incl_deg=89.0, pa_deg=0.0, width=48, height=48)
    g_dusty = renderer.render(scene, cam_89, obs_opt).image_linear[2]
    g_nodust = renderer.render(
        scene, cam_89, ObsUniform(**{**obs_opt.model_dump(), "enable_dust": False})
    ).image_linear[2]
    mid_ratio = float(
        g_dusty[23:25, 16:32].mean() / torch.clamp(g_nodust[23:25, 16:32].mean(), min=1e-8)
    )
    assert mid_ratio < 0.55

    # And JWST MIRI 7.7 um shows non-zero dust emission along the midplane
    obs_miri = ObsUniform(
        band_names=("jwst.miri.f2100w", "jwst.miri.f1130w", "jwst.miri.f770w"),
        band_wavelengths_um=(20.795, 11.3085, 7.6393),
        present_mode=0,
    )
    miri_img = renderer.render(scene, cam_89, obs_miri).image_linear[2]
    assert float(miri_img[22:26, 14:34].mean()) > float(miri_img[4:10, 14:34].mean()) * 4.0


@pytest.mark.unit
@pytest.mark.invariant
@pytest.mark.parametrize("archetype", [0, 1])
def test_unequal_child_flux_preserves_rotated_parent_covariance(archetype: int) -> None:
    hierarchy = FourArySplatHierarchy(eta_spread=0.30)
    angle = 0.73
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    quat = np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])
    centre = np.array([0.31, -0.18, 0.09])
    axes = np.array([0.31, 0.12, 0.025])
    intrinsic_luminosity = 2.0e-10

    positions, scales, rotations, log_amp = hierarchy.synthesize_children_single(
        seed=42,
        key32=913,
        parent_pos=centre,
        parent_scale=axes,
        parent_quat=quat,
        parent_rotmat=rot,
        parent_log_amp=float(np.log(np.expm1(intrinsic_luminosity))),
        parent_u_spec=np.zeros(4),
        parent_dn=0.0,
        parent_cls=1,
        parent_comp=int(SplatComponent.CLUMP),
        parent_flags=pack_splat_flags(archetype=archetype),
        parent_global_idx=0,
    )
    luminosities = np.logaddexp(0.0, log_amp.astype(np.float64))
    assert np.ptp(luminosities) > 1e-12
    assert luminosities.sum() == pytest.approx(intrinsic_luminosity, rel=1e-5, abs=0.0)
    weights = luminosities / luminosities.sum()
    np.testing.assert_allclose(weights @ positions, centre, atol=1e-7)
    np.testing.assert_allclose(rotations, np.tile(quat, (4, 1)), atol=1e-7)
    delta = positions - centre
    between = (delta.T * weights) @ delta
    within = rot @ np.diag(weights @ (scales**2)) @ rot.T
    np.testing.assert_allclose(within + between, rot @ np.diag(axes**2) @ rot.T, atol=2e-7)


@pytest.mark.unit
@pytest.mark.invariant
def test_l0_l2_4ary_hierarchy_flux_conservation_and_crossfade_continuity() -> None:
    """L0 -> L2 4-ary hierarchy conserves multi-band flux and cross-fades continuously."""
    params = ProceduralGalaxyParams(seed=42, n_stellar=256, n_dust_emit=48, n_fg_stars=3, dust=0.0)
    scene = generate_procedural_galaxy(params, dust_cfg=DustVolumeConfig(nx=16, ny=16, nz=8))
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    obs = ObsUniform(present_mode=0, enable_dust=False)

    # Full-field camera where all splats stay inside frame across L0, L1, L2
    cam_wide = CameraView(incl_deg=25.0, zoom=1.35, width=96, height=96)
    f_l0 = renderer.render(scene, cam_wide, obs).image_linear.sum(dim=(-2, -1))

    # Force split threshold low so L1 and L2 both activate inside the wide frame
    hier = FourArySplatHierarchy(max_level=2, r_split_px=1.5, r_fade_px=4.0, eta_spread=0.58)
    ev = hier.evaluate(scene, cam_wide)
    assert ev.counts_by_level[1] + ev.counts_by_level[2] > 200
    f_l2 = renderer.render(ev.scene, cam_wide, obs, lod_weights=ev.lod_weights).image_linear.sum(
        dim=(-2, -1)
    )
    rel_err = float(torch.abs(f_l2 - f_l0).div(torch.clamp(f_l0, min=1e-8)).max().item())
    assert rel_err < 0.012

    # Pure cross-fade continuity at fixed camera geometry as split threshold sweeps across splats
    cz = CameraView(incl_deg=25.0, zoom=2.40, width=64, height=64, pan_gal=(0.8, 0.3, 0.0))
    imgs = []
    for r_sp in (5.92, 6.00, 6.08):
        h_sweep = FourArySplatHierarchy(max_level=2, r_split_px=r_sp, r_fade_px=r_sp + 8.0)
        ev_z = h_sweep.evaluate(scene, cz)
        imgs.append(renderer.render(ev_z.scene, cz, obs, lod_weights=ev_z.lod_weights).image_linear)
    peak = float(imgs[1].max().item())
    step_delta = float(torch.abs(imgs[2] - imgs[1]).max().item()) / max(peak, 1e-8)
    assert step_delta < 0.015


@pytest.mark.unit
@pytest.mark.invariant
def test_canonical_linear_mode_ignores_display_psf() -> None:
    """present_mode == 0 ignores display psf_sigma_px completely (Correction 6)."""
    params = ProceduralGalaxyParams(seed=7, n_stellar=64, n_dust_emit=0, n_fg_stars=2, dust=0.0)
    scene = generate_procedural_galaxy(params, dust_cfg=DustVolumeConfig(nx=16, ny=16, nz=8))
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    cam = CameraView(width=48, height=48)

    r_a = renderer.render(
        scene, cam, ObsUniform(present_mode=0, psf_sigma_px=0.0, enable_dust=False)
    )
    r_b = renderer.render(
        scene, cam, ObsUniform(present_mode=0, psf_sigma_px=4.5, enable_dust=False)
    )
    torch.testing.assert_close(r_a.image_linear, r_b.image_linear, atol=0.0, rtol=0.0)


@pytest.mark.unit
def test_wide_keys_preserve_rng_identity() -> None:
    roots = (0, 65534, 65535, 65536, 524279, 524280, 524287, 524288, 524289, 1048575, 4194303)
    keys = {encode_node_key32(root, 3, 63) for root in roots}
    assert len(keys) == len(roots)
    assert 0xFFFFFFFF not in keys
    for root in (0, 65534, 65535):
        assert encode_node_key32(root, 2, 9) == (root << 8) | (2 << 6) | 9
    assert encode_node_key32(65536, 0, 0) == 0x20000000
    assert encode_node_key32(524288, 0, 0) == 0x01000000
    for args in ((-1, 0, 0), (4194304, 0, 0), (0, 4, 0), (0, 0, 64)):
        with pytest.raises(ValueError):
            encode_node_key32(*args)


@pytest.mark.unit
def test_four_level_child_metadata_inheritance() -> None:
    raw = np.zeros(1, dtype=RADIATIVE_SPLAT_3D_DTYPE)
    raw["scale"] = 1
    raw["quat"][0, 3] = 1
    raw["seed_id"] = 0xFFFFFFFF
    raw["meta"] = pack_population_word(
        255,
        SplatComponent.DISC,
        SplatProvenance.LEARNED_RESIDUAL,
        pack_splat_flags(
            frame_id=63,
            emitter_family=7,
            archetype=SplatArchetype.FRACTAL_DUST,
            is_dust_extinction=True,
        ),
    )
    scene = SplatScene(splats=RadiativeSplat3D.from_binary(raw))
    hierarchy = FourArySplatHierarchy(max_level=4, r_split_px=0, r_fade_px=0.01)
    result = hierarchy.evaluate(scene, CameraView())
    sp = result.scene.splats
    assert torch.bincount(sp.hierarchy_level).tolist() == [1, 4, 16, 64, 256]
    assert result.counts_by_level == (0, 0, 0, 0, 256)
    assert torch.all(sp.provenance[1:] == SplatProvenance.PROCEDURAL_SUB_PSF_LOD)
    assert sp.parent_id[0].item() == 0xFFFFFFFF
    unaffected = np.uint32(0xFFFFFFFF ^ ((7 << 17) | (3 << 12)))
    assert np.all((sp.to_binary()["meta"] & unaffected) == (raw["meta"][0] & unaffected))
