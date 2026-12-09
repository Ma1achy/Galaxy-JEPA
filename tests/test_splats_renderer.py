"""Physics, flux conservation, multi-resolution, and gradient tests for the splat renderer."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from galaxy_jepa.splats.dust_volume import DustVolumeConfig, pack_dust_volume_rgba16f
from galaxy_jepa.splats.procedural import (
    ProceduralGalaxyParams,
    from_votes_photometric,
    generate_procedural_galaxy,
)
from galaxy_jepa.splats.renderer import RadiativeSplatRenderer
from galaxy_jepa.splats.structs import (
    CameraView,
    ObsUniform,
    RadiativeSplat3D,
    SplatComponent,
    SplatResidual,
    SplatScene,
)


def _mini_scene(
    n: int = 8, flux_amp: float = 5.0, dtype: torch.dtype = torch.float32
) -> SplatScene:
    g = torch.Generator().manual_seed(123)
    pos = (torch.randn((n, 3), generator=g) * 0.4).to(dtype)
    scale = (torch.rand((n, 3), generator=g) * 0.15 + 0.08).to(dtype)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * n, dtype=dtype)
    log_amp = torch.full((n,), flux_amp, dtype=dtype)
    # Interior physical FSPS coordinates: log10(age/yr)=9.2, log10(Z/Z_sun)=-0.25
    u_spec = torch.tensor([[9.2, -0.25, 0.0, 0.0]] * n, dtype=dtype)
    dn = torch.full((n,), 0.1, dtype=dtype)
    sp = RadiativeSplat3D(
        pos=pos,
        scale=scale,
        quat=quat,
        log_amp=log_amp,
        u_spec=u_spec,
        dust_or_neb=dn,
        cls_id=torch.zeros((n,), dtype=torch.int64),
        component=torch.full((n,), int(SplatComponent.DISC), dtype=torch.int64),
        provenance=torch.zeros((n,), dtype=torch.int64),
        parent_id=torch.arange(n, dtype=torch.int64),
        flags=torch.zeros((n,), dtype=torch.int64),
    )
    return SplatScene(splats=sp, residual=SplatResidual.zeros_like(sp), dust_volume=None)


@pytest.mark.unit
@pytest.mark.invariant
def test_inclination_flux_conservation_dust_free() -> None:
    """Dust-free total flux must stay invariant (< 0.5% drift) from face-on to edge-on."""
    scene = _mini_scene(n=12, flux_amp=4.0)
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    obs = ObsUniform(psf_sigma_px=1.5, enable_dust=False)

    f0 = renderer.render(
        scene, CameraView(incl_deg=0.0, width=96, height=96, base_scale_256=28.0), obs
    )
    f90 = renderer.render(
        scene, CameraView(incl_deg=90.0, width=96, height=96, base_scale_256=28.0), obs
    )

    s0 = float(f0.image_linear.sum().item())
    s90 = float(f90.image_linear.sum().item())
    rel_err = abs(s90 - s0) / max(s0, 1e-12)
    assert rel_err < 0.005, f"Flux drift across 0->90 deg was {rel_err:.4%}"


@pytest.mark.unit
@pytest.mark.invariant
def test_multiresolution_surface_brightness_conservation() -> None:
    """AreaAvg(512 -> 256) must conserve canonical nMgy/(0.396")^2 surface brightness."""
    scene = _mini_scene(n=6, flux_amp=3.5)
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")

    # Scale display PSF sigma linearly with resolution in present_mode=1
    obs_lo = ObsUniform(psf_sigma_px=1.8, present_mode=1, enable_dust=False)
    obs_hi = ObsUniform(psf_sigma_px=3.6, present_mode=1, enable_dust=False)
    r_lo = renderer.render(scene, CameraView(incl_deg=35.0, width=64, height=64), obs_lo)
    r_hi = renderer.render(scene, CameraView(incl_deg=35.0, width=128, height=128), obs_hi)

    down = F.avg_pool2d(r_hi.image_linear.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
    # Surface brightness matches cleanly between native and 2x-oversampled AreaAvg
    rel_sum = abs(float(down.sum() - r_lo.image_linear.sum())) / max(
        float(r_lo.image_linear.sum()), 1e-12
    )
    assert rel_sum < 1e-3
    torch.testing.assert_close(down, r_lo.image_linear, rtol=2e-2, atol=2e-2)


@pytest.mark.unit
@pytest.mark.invariant
def test_bright_core_exposure_prescale_avoids_fp16_overflow() -> None:
    """Bright core (~1e5 nMgy) stays finite and < 65504 in rgba16float with exposure pre-scale."""
    scene = _mini_scene(n=2, flux_amp=120000.0)
    renderer = RadiativeSplatRenderer(backend="webgpu_twin", emulate_fp16_accum=True)
    obs = ObsUniform(psf_sigma_px=1.2, enable_dust=False, exposure_scale=0.05)
    res = renderer.render(scene, CameraView(width=64, height=64), obs)
    assert torch.isfinite(res.image_linear).all()
    assert res.image_prescaled_fp16_max < 65504.0


@pytest.mark.unit
@pytest.mark.invariant
def test_webgpu_twin_matches_galaxygs_exact_in_optically_thin_limit() -> None:
    scene = _mini_scene(n=6, flux_amp=3.0)
    cam = CameraView(incl_deg=45.0, az_deg=25.0, width=48, height=48)
    obs = ObsUniform(psf_sigma_px=1.4, enable_dust=False)

    r_fast = RadiativeSplatRenderer(backend="webgpu_twin").render(scene, cam, obs)
    r_exact = RadiativeSplatRenderer(backend="galaxygs_exact").render(scene, cam, obs)
    torch.testing.assert_close(r_fast.image_linear, r_exact.image_linear, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_differentiable_gradients_wrt_splats_and_residuals() -> None:
    scene = _mini_scene(n=4, flux_amp=2.5)
    assert scene.residual is not None
    scene.residual.dpos.requires_grad_(True)
    scene.residual.dlog_scale.requires_grad_(True)
    scene.residual.dlog_amp.requires_grad_(True)
    scene.residual.du_spec.requires_grad_(True)

    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    cam = CameraView(incl_deg=40.0, width=32, height=32)
    obs = ObsUniform(psf_sigma_px=1.2, enable_dust=False)
    out = renderer.render(scene, cam, obs)
    loss = out.image_linear.pow(2).mean()
    loss.backward()

    for grad in (
        scene.residual.dpos.grad,
        scene.residual.dlog_scale.grad,
        scene.residual.dlog_amp.grad,
        scene.residual.du_spec.grad,
    ):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert float(grad.abs().sum().item()) > 0.0


@pytest.mark.unit
def test_procedural_galaxy_dust_edge_on_reddening_and_unrestricted_mode() -> None:
    params = ProceduralGalaxyParams(
        seed=42,
        n_stellar=256,
        n_dust_emit=64,
        arms=12,
        n_rings=3,
        ring=0.6,
        dust=0.55,
        unrestricted=True,
    )
    dcfg = DustVolumeConfig(nx=32, ny=32, nz=16)
    scene = generate_procedural_galaxy(params, dust_cfg=dcfg)
    assert scene.dust_volume is not None
    packed = pack_dust_volume_rgba16f(scene.dust_volume)
    assert packed.shape == (4, 32, 32, 4)
    assert packed.dtype == torch.zeros(1, dtype=torch.float16).numpy().dtype

    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    obs_opt = ObsUniform(
        band_names=("sdss.g", "sdss.r", "sdss.i"),
        band_wavelengths_um=(0.4686, 0.6166, 0.7480),
    )
    obs_miri = ObsUniform(
        band_names=("jwst.miri.f770w", "jwst.miri.f1130w", "jwst.miri.f2100w"),
        band_wavelengths_um=(7.7, 11.3, 21.0),
    )

    r_face = renderer.render(
        scene, CameraView(incl_deg=5.0, width=48, height=48), obs_opt, dust_cfg=dcfg
    )
    r_edge = renderer.render(
        scene, CameraView(incl_deg=85.0, width=48, height=48), obs_opt, dust_cfg=dcfg
    )
    r_miri = renderer.render(
        scene, CameraView(incl_deg=5.0, width=48, height=48), obs_miri, dust_cfg=dcfg
    )

    assert torch.isfinite(r_face.image_linear).all()
    assert torch.isfinite(r_edge.image_linear).all()
    assert torch.isfinite(r_miri.image_linear).all()
    # Edge-on dusty disc experiences higher peak midplane optical depth (while 2D-integrated
    # dust mass is conserved by Fubini's theorem) and a redder i/g ratio than face-on
    tau_edge = r_edge.slab_taus_v.sum(dim=0)
    tau_face = r_face.slab_taus_v.sum(dim=0)
    assert float(tau_edge.max()) > float(tau_face.max()) * 1.8
    ratio_face = float(
        r_face.image_linear[2].sum() / torch.clamp(r_face.image_linear[0].sum(), min=1e-9)
    )
    ratio_edge = float(
        r_edge.image_linear[2].sum() / torch.clamp(r_edge.image_linear[0].sum(), min=1e-9)
    )
    assert ratio_edge > ratio_face
    # JWST MIRI band renders positive PAH dust emission
    assert float(r_miri.image_linear[0].sum()) > 0.0


@pytest.mark.unit
def test_from_votes_photometric_rejects_debiased_and_handles_spiral() -> None:
    with pytest.raises(ValueError, match="Disqualified GZ2 vote variant"):
        from_votes_photometric({"t01_smooth_or_features_a01_smooth_debiased": 0.5})

    spiral = from_votes_photometric(
        {
            "total_classifications": 50.0,
            "t01_smooth_or_features_a01_smooth_fraction": 0.1,
            "t01_smooth_or_features_a02_features_or_disk_fraction": 0.9,
            "t02_edgeon_a05_no_fraction": 0.95,
            "t03_bar_a06_bar_fraction": 0.8,
            "t04_spiral_a08_spiral_fraction": 0.9,
            "t11_arms_number_a32_2_fraction": 0.85,
        }
    )
    assert spiral.photometric_lit is True
    assert spiral.arms == 2
    assert spiral.bar == pytest.approx(0.8)
    assert spiral.bar_len > 0.8  # fixes Rosse's hardcoded barLen = 0.45!
