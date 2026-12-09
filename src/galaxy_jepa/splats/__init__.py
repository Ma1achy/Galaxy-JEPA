"""Pure-rendering photometric multi-wavelength 3D Gaussian splatting package.

Implements Stage S0 of ``docs/spec/rosse_3dgs_sr_bridge.md``:

* :mod:`structs` — exact 64 B ``RadiativeSplat3D`` / ``SplatResidual`` and 48 B
  ``ProjectedSplat2D`` layouts, Rosse-compatible ``pcg4d`` counter-RNG, camera
  rotations, and the ``stamps.f16 ↔ nMgy`` surface-brightness bijection.
* :mod:`spectra` — GalaxyGS (arXiv:2611.24723) bounded PCA stellar+nebular basis,
  multi-component PAH+VSG+MBB dust emission basis, continuous rest-frame extinction
  curves, and log-wavelength Gaussian RBF attenuation.
* :mod:`dust_volume` — differentiable ``128 × 128 × 32`` 3D volumetric dust grid
  (with 4-Z-packed ``rgba16float`` Core-WebGPU packing) and AABB-clipped raymarch.
* :mod:`renderer` — dual-backend differentiable PyTorch renderer (``webgpu_twin``
  matching ``splat-project/draw/tonemap.wgsl`` and ``galaxygs_exact`` Eq. 2 sorted
  front-to-back compositing).
* :mod:`procedural` — atlas-free 3D photometric procedural galaxy generator with
  ``scaffold_only``, ``unrestricted``, and raw-only ``from_votes_photometric``.
"""

from __future__ import annotations

from galaxy_jepa.splats.dust_volume import (
    DustVolumeConfig,
    build_dust_volume,
    pack_dust_volume_rgba16f,
    raymarch_dust_tau,
)
from galaxy_jepa.splats.procedural import (
    ProceduralGalaxyParams,
    from_votes_photometric,
    generate_procedural_galaxy,
)
from galaxy_jepa.splats.renderer import RadiativeSplatRenderer, RenderResult
from galaxy_jepa.splats.spectra import (
    DEFAULT_WAVELENGTH_GRID_UM,
    SpectralLibrary,
    attenuation_curve_k_lambda,
    build_default_spectral_library,
    rbf_optical_depth,
)
from galaxy_jepa.splats.structs import (
    CANONICAL_PIXEL_SCALE_ARCSEC,
    NMGY_TO_NJY,
    ROSSE_RESERVED_STREAM_LIMIT,
    CameraView,
    ObsUniform,
    ProjectedSplat2D,
    RadiativeSplat3D,
    SplatComponent,
    SplatProvenance,
    SplatResidual,
    SplatScene,
    nmgy_to_stamps_f16,
    pack_population_word,
    pcg4d,
    rand_f32,
    stamps_f16_to_nmgy,
    unpack_population_word,
)

__all__ = [
    "CANONICAL_PIXEL_SCALE_ARCSEC",
    "DEFAULT_WAVELENGTH_GRID_UM",
    "NMGY_TO_NJY",
    "ROSSE_RESERVED_STREAM_LIMIT",
    "CameraView",
    "DustVolumeConfig",
    "ObsUniform",
    "ProceduralGalaxyParams",
    "ProjectedSplat2D",
    "RadiativeSplat3D",
    "RadiativeSplatRenderer",
    "RenderResult",
    "SpectralLibrary",
    "SplatComponent",
    "SplatProvenance",
    "SplatResidual",
    "SplatScene",
    "attenuation_curve_k_lambda",
    "build_default_spectral_library",
    "build_dust_volume",
    "from_votes_photometric",
    "generate_procedural_galaxy",
    "nmgy_to_stamps_f16",
    "pack_dust_volume_rgba16f",
    "pack_population_word",
    "pcg4d",
    "rand_f32",
    "raymarch_dust_tau",
    "rbf_optical_depth",
    "stamps_f16_to_nmgy",
    "unpack_population_word",
]
