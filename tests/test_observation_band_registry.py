"""Mandatory 4 invariant tests for the Forward-Model Band Registry (§4.1A)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from galaxy_jepa.observation import (
    ForwardObservationOperator,
    MaskBit,
    ObservationContext,
    load_band_registry,
)
from galaxy_jepa.observation.operator import compile_band_projection_row
from galaxy_jepa.splats.procedural import ProceduralGalaxyParams, generate_procedural_galaxy
from galaxy_jepa.splats.renderer import RadiativeSplatRenderer
from galaxy_jepa.splats.structs import CameraView

REGISTRY_PATH = Path(__file__).resolve().parents[1] / "configs" / "bands" / "registry.yaml"


@pytest.mark.unit
@pytest.mark.invariant
def test_band_registry_loads_and_conserves_flux_across_redshift() -> None:
    """Test 1: Registry validates strictly; flat-spectrum flux & AB-colour conservation < 1e-4."""
    reg = load_band_registry(REGISTRY_PATH)
    assert "sdss.r" in reg.bands
    assert "jwst.miri.f770w" in reg.bands
    assert "herschel.spire.psw" in reg.bands

    # Flat f_nu spectrum integrates identically to 1.0 across all bands and redshifts
    for band_id in ("sdss.g", "sdss.r", "euclid.vis", "jwst.miri.f770w", "herschel.spire.psw"):
        band = reg.get(band_id)
        for z in (0.0, 0.15, 0.5):
            row, k_eff = compile_band_projection_row(band, redshift_z=z, galactic_ebv=0.0)
            assert abs(float(row.sum()) - 1.0) < 1e-4
            assert np.isfinite(k_eff) and k_eff >= 0.0


@pytest.mark.unit
@pytest.mark.invariant
def test_euclid_vis_wideband_quadrature_extinction_parity() -> None:
    """Test 2: Euclid VIS n_quad_nodes=5 matches dense 51-node reference to < 0.005 mag."""
    reg = load_band_registry(REGISTRY_PATH)
    vis = reg.get("euclid.vis")
    assert vis.n_quad_nodes == 5

    _, k_5 = compile_band_projection_row(vis, redshift_z=0.0)
    vis_dense = vis.model_copy(update={"n_quad_nodes": 51})
    _, k_51 = compile_band_projection_row(vis_dense, redshift_z=0.0)
    # At A_V = 1.0 mag, |k_5 - k_51| equals magnitude error directly
    assert abs(k_5 - k_51) < 0.005


@pytest.mark.unit
@pytest.mark.invariant
def test_coarse_bands_enforce_zero_geometry_gradients() -> None:
    """Test 3: grad_geometry=False bands (wise.w3, herschel.spire.psw) yield pos.grad == 0."""
    reg = load_band_registry(REGISTRY_PATH)
    scene = generate_procedural_galaxy(
        ProceduralGalaxyParams(seed=3, n_stellar=64, n_dust_emit=32, dust=0.4)
    )
    scene.splats.pos.requires_grad_(True)
    scene.splats.scale.requires_grad_(True)
    scene.splats.log_amp.requires_grad_(True)
    scene.splats.u_spec.requires_grad_(True)

    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    op = ForwardObservationOperator()
    cam = CameraView(width=24, height=24)

    for coarse_id in ("wise.w3", "herschel.spire.psw"):
        band = reg.get(coarse_id)
        assert band.grad_geometry is False
        out = op.forward_band(renderer, scene, cam, ObservationContext(band=band))
        loss = out.image_native.pow(2).mean()
        loss.backward()
        # Geometry parameters must receive ZERO gradient!
        assert scene.splats.pos.grad is None
        assert scene.splats.scale.grad is None
        # SED/amplitude parameters MUST still receive non-zero gradient!
        assert scene.splats.log_amp.grad is not None
        assert float(scene.splats.log_amp.grad.abs().sum()) > 0.0
        scene.splats.log_amp.grad.zero_()
        if scene.splats.u_spec.grad is not None:
            scene.splats.u_spec.grad.zero_()


@pytest.mark.unit
@pytest.mark.invariant
def test_post_psf_masking_and_multiscale_corr_invariance() -> None:
    """Test 4: Masked pixels contribute zero residual and never leak NaN through PSF."""
    reg = load_band_registry(REGISTRY_PATH)
    band = reg.get("sdss.r")
    scene = generate_procedural_galaxy(
        ProceduralGalaxyParams(seed=9, n_stellar=64, n_dust_emit=16, dust=0.3)
    )
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    op = ForwardObservationOperator()
    cam = CameraView(width=32, height=32)

    bitmask = torch.zeros((32, 32), dtype=torch.int32)
    bitmask[0:8, 0:8] = int(MaskBit.FOREGROUND_STAR | MaskBit.DIFFRACTION_SPIKE)
    ctx = ObservationContext(
        band=band,
        bitmask=bitmask,
        noise_corr_factors=(1.0, 2.0, 4.0),
    )
    out = op.forward_band(renderer, scene, cam, ctx)
    assert out.image_native.shape == (32, 32)
    assert not bool(out.valid_mask[0:8, 0:8].any())
    assert bool(out.valid_mask[16, 16].item())

    # Inject huge garbage values strictly inside masked pixels; loss must be identical!
    target_clean = out.image_native.detach().clone()
    target_corrupt = target_clean.clone()
    target_corrupt[0:8, 0:8] = 1e6

    loss_clean = op.multiscale_correlated_residual(out, target_clean, ctx)
    loss_corrupt = op.multiscale_correlated_residual(out, target_corrupt, ctx)
    assert float(loss_clean.item()) == pytest.approx(0.0, abs=1e-12)
    assert float(loss_corrupt.item()) == pytest.approx(0.0, abs=1e-12)
