"""Pure-rendering photometric multi-wavelength 3D Gaussian splatting package (splat ABI v2).

* :mod:`structs` — measured 64 B ``RadiativeSplat3D`` / ``SplatResidual`` / ``ProjectedSplat2D``
  layouts, Rosse-compatible ``pcg4d`` counter-RNG, shared ``erf_approx_f32``, camera
  rotations, shared view-depth slab bounds, and the ``stamps.f16 ↔ nMgy`` bijection.
* :mod:`spectra` — published **FSPS v3.2** + **Draine & Li (2007)** physical 2D bilinear
  template tables (``configs/spectra/default_sed_v2.json``) separating intrinsic rest-frame
  luminosity from observed ``nMgy`` flux density via ``(distance_mpc, redshift_z)``.
* :mod:`dust_volume` — differentiable ``128 × 128 × 32`` 3D volumetric dust grid with
  3-octave float32 ``pcg4d`` FBM clumping, 4-Z-packed ``rgba16float`` Core-WebGPU packing,
  and per-pixel slab / directional raymarching.
* :mod:`renderer` — dual-backend differentiable PyTorch renderer (``webgpu_twin`` 4-slab
  homogeneous radiative approximation + ``render_reference_slabs(n_slabs=64)`` and
  ``galaxygs_exact`` Eq. 2 front-to-back compositing).
* :mod:`hierarchy` — ``L0 -> L2`` 4-ary tetrahedral splat hierarchy with smooth cross-fade
  and multi-band flux / 3D centroid conservation.
* :mod:`procedural` — configurable 3D photometric procedural galaxy generator backed by
  ``configs/splats/procedural_defaults.yaml``.
"""

from __future__ import annotations

from galaxy_jepa.splats.dust_volume import (
    DustVolumeConfig,
    build_dust_volume,
    pack_dust_volume_rgba16f,
    raymarch_dust_tau,
    raymarch_pixel_slab_taus,
)
from galaxy_jepa.splats.hierarchy import (
    FourArySplatHierarchy,
    HierarchyEvalResult,
    encode_node_key32,
)
from galaxy_jepa.splats.procedural import (
    ProceduralGalaxyParams,
    from_votes_photometric,
    generate_procedural_galaxy,
    load_procedural_defaults,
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
    RADIATIVE_SPLAT_3D_BYTES,
    RADIATIVE_SPLAT_3D_DTYPE,
    ROSSE_RESERVED_STREAM_LIMIT,
    CameraView,
    ObsUniform,
    ProjectedSplat2D,
    RadiativeSplat3D,
    SplatArchetype,
    SplatComponent,
    SplatEmitterFamily,
    SplatProvenance,
    SplatResidual,
    SplatScene,
    compute_shared_view_depth_slabs,
    erf_approx_f32,
    nmgy_to_stamps_f16,
    pack_population_word,
    pack_splat_flags,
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
    "FourArySplatHierarchy",
    "HierarchyEvalResult",
    "ObsUniform",
    "ProceduralGalaxyParams",
    "ProjectedSplat2D",
    "RadiativeSplat3D",
    "RadiativeSplatRenderer",
    "RenderResult",
    "SpectralLibrary",
    "SplatComponent",
    "SplatArchetype",
    "SplatEmitterFamily",
    "RADIATIVE_SPLAT_3D_DTYPE",
    "RADIATIVE_SPLAT_3D_BYTES",
    "pack_splat_flags",
    "SplatProvenance",
    "SplatResidual",
    "SplatScene",
    "attenuation_curve_k_lambda",
    "build_default_spectral_library",
    "build_dust_volume",
    "compute_shared_view_depth_slabs",
    "encode_node_key32",
    "erf_approx_f32",
    "from_votes_photometric",
    "generate_procedural_galaxy",
    "load_procedural_defaults",
    "nmgy_to_stamps_f16",
    "pack_dust_volume_rgba16f",
    "pack_population_word",
    "pcg4d",
    "rand_f32",
    "raymarch_dust_tau",
    "raymarch_pixel_slab_taus",
    "rbf_optical_depth",
    "stamps_f16_to_nmgy",
    "unpack_population_word",
]
