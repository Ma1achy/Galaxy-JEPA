"""Export 10 frozen cross-engine PyTorch <-> WebGPU parity fixture scenes (S0.1)."""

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
        "01_smooth_elliptical_bright_core",
        ProceduralGalaxyParams(
            seed=101,
            n_stellar=128,
            n_dust_emit=0,
            bulge=0.95,
            bulge_size=0.55,
            sersic_n=4.0,
            arms=0,
            arm_strength=0.0,
            dust=0.0,
            knots=0.0,
            total_flux_nmgy=25000.0,
        ),
        CameraView(incl_deg=25.0, az_deg=15.0, pa_deg=10.0, width=64, height=64),
        ObsUniform(exposure_scale=0.1, enable_dust=False),
    ),
    (
        "02_grand_design_face_on",
        ProceduralGalaxyParams(
            seed=102, n_stellar=192, n_dust_emit=48, arms=2, pitch_deg=18.0, dust=0.35
        ),
        CameraView(incl_deg=8.0, az_deg=0.0, pa_deg=20.0, width=64, height=64),
        ObsUniform(enable_dust=True),
    ),
    (
        "03_grand_design_edge_on_dust",
        ProceduralGalaxyParams(
            seed=102, n_stellar=192, n_dust_emit=48, arms=2, pitch_deg=18.0, dust=0.65
        ),
        CameraView(incl_deg=86.0, az_deg=30.0, pa_deg=12.0, width=64, height=64),
        ObsUniform(enable_dust=True),
    ),
    (
        "04_barred_ringed_spiral",
        ProceduralGalaxyParams(
            seed=104,
            n_stellar=192,
            n_dust_emit=48,
            bar=0.85,
            bar_len=1.05,
            ring=0.75,
            ring_r=1.15,
            arms=2,
            dust=0.40,
        ),
        CameraView(incl_deg=42.0, az_deg=60.0, pa_deg=45.0, width=64, height=64),
        ObsUniform(enable_dust=True),
    ),
    (
        "05_unrestricted_12_arms_3_rings",
        ProceduralGalaxyParams(
            seed=105,
            n_stellar=256,
            n_dust_emit=48,
            arms=12,
            n_rings=3,
            ring=0.7,
            dust=0.4,
            unrestricted=True,
        ),
        CameraView(incl_deg=35.0, az_deg=110.0, pa_deg=0.0, width=64, height=64),
        ObsUniform(enable_dust=True),
    ),
    (
        "06_scaffold_only_no_clumps",
        ProceduralGalaxyParams(
            seed=106, n_stellar=160, n_dust_emit=32, arms=2, dust=0.35, scaffold_only=True
        ),
        CameraView(incl_deg=50.0, az_deg=90.0, pa_deg=15.0, width=64, height=64),
        ObsUniform(enable_dust=True),
    ),
    (
        "07_galex_uv_young_arms",
        ProceduralGalaxyParams(
            seed=107, n_stellar=192, n_dust_emit=48, arms=2, knots=0.6, dust=0.45
        ),
        CameraView(incl_deg=30.0, az_deg=45.0, pa_deg=0.0, width=64, height=64),
        ObsUniform(
            band_names=("galex_fuv", "galex_nuv", "sdss_g"),
            band_wavelengths_um=(0.1539, 0.2316, 0.4686),
        ),
    ),
    (
        "08_jwst_nircam_transparent_dust",
        ProceduralGalaxyParams(seed=108, n_stellar=192, n_dust_emit=48, bar=0.8, arms=2, dust=0.70),
        CameraView(incl_deg=72.0, az_deg=20.0, pa_deg=30.0, width=64, height=64),
        ObsUniform(
            band_names=("nircam_150", "nircam_200", "nircam_444"),
            band_wavelengths_um=(1.50, 2.00, 4.44),
        ),
    ),
    (
        "09_jwst_miri_pah_glow",
        ProceduralGalaxyParams(seed=109, n_stellar=160, n_dust_emit=96, arms=2, dust=0.60),
        CameraView(incl_deg=25.0, az_deg=15.0, pa_deg=0.0, width=64, height=64),
        ObsUniform(
            band_names=("miri_770", "miri_1130", "miri_2100"), band_wavelengths_um=(7.7, 11.3, 21.0)
        ),
    ),
    (
        "10_pinhole_3d_flythrough",
        ProceduralGalaxyParams(seed=110, n_stellar=160, n_dust_emit=32, arms=3, dust=0.35),
        CameraView(
            incl_deg=60.0, az_deg=75.0, pa_deg=22.0, zoom=1.4, persp=0.08, width=64, height=64
        ),
        ObsUniform(enable_dust=True),
    ),
)


def export_parity_fixtures(out_dir: Path) -> list[Path]:
    """Generate and save all 10 binary+JSON PyTorch<->WGSL parity fixtures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = RadiativeSplatRenderer(backend="webgpu_twin")
    dcfg = DustVolumeConfig(nx=32, ny=32, nz=16)  # compact fixture grid (< 64 KB each)
    written: list[Path] = []
    manifest: list[dict[str, object]] = []

    for name, params, cam, obs in PARITY_SCENES:
        scene = generate_procedural_galaxy(params, dust_cfg=dcfg)
        with torch.no_grad():
            res = renderer.render(scene, cam, obs, dust_cfg=dcfg)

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
            tau_v=res.tau_v.cpu().numpy().astype(np.float32),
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
        json.dumps({"version": "parity_v1", "scenes": manifest}, indent=2), encoding="utf-8"
    )
    written.append(manifest_path)
    return written


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "splats" / "parity_v1"
    paths = export_parity_fixtures(target)
    print(f"Exported {len(paths)} parity fixture artefacts to {target}")
