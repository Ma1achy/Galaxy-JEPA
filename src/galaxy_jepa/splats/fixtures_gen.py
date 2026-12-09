"""Export frozen cross-engine PyTorch <-> WebGPU parity fixture scenes (Stage S0 v2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from galaxy_jepa.splats.dust_volume import DustVolumeConfig, pack_dust_volume_rgba16f
from galaxy_jepa.splats.procedural import ProceduralGalaxyParams, generate_procedural_galaxy
from galaxy_jepa.splats.renderer import RadiativeSplatRenderer
from galaxy_jepa.splats.structs import CameraView, ObsUniform

PARITY_SCENES: tuple[tuple[str, ProceduralGalaxyParams, CameraView, ObsUniform], ...] = (
    (
        "01_smooth_elliptical",
        ProceduralGalaxyParams(
            seed=101,
            n_stellar=384,
            n_dust_emit=0,
            bulge=0.96,
            bulge_size=0.58,
            sersic_n=4.0,
            arms=0,
            arm_strength=0.0,
            dust=0.0,
            knots=0.0,
            intrinsic_lum_1e6_lsun_r=22000.0,
        ),
        CameraView(incl_deg=28.0, az_deg=15.0, pa_deg=10.0, width=64, height=64),
        ObsUniform(present_mode=0, enable_dust=False),
    ),
    (
        "02_grand_design_face_on",
        ProceduralGalaxyParams(
            seed=42, n_stellar=448, n_dust_emit=96, arms=2, pitch_deg=18.0, dust=0.55, knots=0.65
        ),
        CameraView(incl_deg=18.0, az_deg=10.0, pa_deg=20.0, width=64, height=64),
        ObsUniform(present_mode=0, enable_dust=True),
    ),
    (
        "03_edge_on_dust_lane",
        ProceduralGalaxyParams(
            seed=891, n_stellar=512, n_dust_emit=96, arms=2, pitch_deg=17.0, dust=0.90, knots=0.50
        ),
        CameraView(incl_deg=86.0, az_deg=25.0, pa_deg=12.0, width=64, height=64),
        ObsUniform(present_mode=0, enable_dust=True),
    ),
    (
        "04_hooked_barred_ringed",
        ProceduralGalaxyParams(
            seed=104,
            n_stellar=448,
            n_dust_emit=96,
            bar=0.88,
            bar_len=1.05,
            ring=0.76,
            ring_r=1.15,
            arms=2,
            dust=0.50,
            knots=0.60,
        ),
        CameraView(incl_deg=40.0, az_deg=55.0, pa_deg=35.0, width=64, height=64),
        ObsUniform(present_mode=0, enable_dust=True),
    ),
    (
        "05_foreground_stars_and_spiral",
        ProceduralGalaxyParams(
            seed=42,
            n_stellar=384,
            n_dust_emit=64,
            n_fg_stars=6,
            arms=2,
            dust=0.60,
            knots=0.60,
        ),
        CameraView(incl_deg=55.0, az_deg=30.0, pa_deg=0.0, width=64, height=64),
        ObsUniform(present_mode=0, enable_dust=True),
    ),
    (
        "06_galex_uv_young_arms",
        ProceduralGalaxyParams(
            seed=42, n_stellar=448, n_dust_emit=64, arms=2, knots=0.72, dust=0.50
        ),
        CameraView(incl_deg=32.0, az_deg=40.0, pa_deg=0.0, width=64, height=64),
        ObsUniform(
            band_names=("sdss.g", "galex.nuv", "galex.fuv"),
            band_wavelengths_um=(0.4686, 0.2316, 0.1539),
            present_mode=0,
        ),
    ),
    (
        "07_nir_roman_jwst",
        ProceduralGalaxyParams(
            seed=104, n_stellar=448, n_dust_emit=64, bar=0.85, arms=2, dust=0.75
        ),
        CameraView(incl_deg=72.0, az_deg=20.0, pa_deg=30.0, width=64, height=64),
        ObsUniform(
            band_names=("jwst.nircam.f200w", "roman.wfi.f158", "jwst.nircam.f115w"),
            band_wavelengths_um=(1.9886, 1.5770, 1.1543),
            present_mode=0,
        ),
    ),
    (
        "08_jwst_miri_pah_dust",
        ProceduralGalaxyParams(
            seed=42, n_stellar=384, n_dust_emit=128, arms=2, dust=0.65, knots=0.65
        ),
        CameraView(incl_deg=25.0, az_deg=15.0, pa_deg=0.0, width=64, height=64),
        ObsUniform(
            band_names=("jwst.miri.f2100w", "jwst.miri.f1130w", "jwst.miri.f770w"),
            band_wavelengths_um=(20.795, 11.3085, 7.6393),
            present_mode=0,
        ),
    ),
)


def export_parity_fixtures(out_dir: Path) -> list[Path]:
    """Generate and save binary + JSON PyTorch <-> WebGPU parity fixtures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.npz"):
        stale.unlink()

    renderer = RadiativeSplatRenderer(backend="webgpu_twin", emulate_fp16_accum=True)
    dcfg = DustVolumeConfig(nx=32, ny=32, nz=16)
    written: list[Path] = []
    manifest: list[dict[str, object]] = []

    for name, params, cam, obs in PARITY_SCENES:
        scene = generate_procedural_galaxy(params, dust_cfg=dcfg)
        with torch.no_grad():
            res = renderer.render(scene, cam, obs)

        npz_path = out_dir / f"{name}.npz"
        assert scene.dust_volume is not None
        assert scene.residual is not None
        np.savez_compressed(
            npz_path,
            splats_raw=scene.splats.to_binary().view(np.uint8),
            residuals_raw=scene.residual.to_binary().view(np.uint8),
            dust_packed_f16=pack_dust_volume_rgba16f(scene.dust_volume),
            projected_centre=res.projected.centre.cpu().numpy().astype(np.float32),
            projected_extent=res.projected.extent.cpu().numpy().astype(np.float32),
            projected_inv_cov=res.projected.inv_cov.cpu().numpy().astype(np.float32),
            projected_norm_coeff=res.projected.norm_coeff.cpu().numpy().astype(np.float32),
            projected_flux=res.projected.flux_prescaled.cpu().numpy().astype(np.float32),
            projected_qmax=res.projected.q_max.cpu().numpy().astype(np.float32),
            projected_slab_w=res.projected.slab_weights.cpu().numpy().astype(np.float32),
            image_linear=res.image_linear.cpu().numpy().astype(np.float32),
        )
        manifest.append(
            {
                "name": name,
                "num_splats": scene.splats.num_splats,
                "camera": cam.model_dump(mode="json"),
                "obs": obs.model_dump(mode="json"),
                "dust_cfg": dcfg.model_dump(mode="json"),
                "max_linear": float(res.image_linear.max().item()),
                "sum_linear": [float(res.image_linear[c].sum().item()) for c in range(3)],
            }
        )
        written.append(npz_path)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"version": "parity_v2", "scenes": manifest}, indent=2), encoding="utf-8"
    )
    written.append(manifest_path)
    return written


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "splats" / "parity_v1"
    paths = export_parity_fixtures(target)
    print(f"Exported {len(paths)} parity fixture artefacts to {target}")
