"""Canonical binary structs, camera math, ``pcg4d`` RNG, ``erf``, and flux calibration.

Every struct layout here matches ``web/src/shaders/photometric/splat-types.wgsl`` byte
for byte (``vec4``-packed, zero implicit ``vec3`` padding, verified by ``wgsl_reflect``):

* ``RadiativeSplat3D``: 64 bytes (4 × ``vec4<f32>``)
* ``SplatResidual``: 64 bytes (4 × ``vec4<f32>``, zero-initialised in S0)
* ``ProjectedSplat2D``: 64 bytes (4 × ``vec4<f32>``, including 4-slab ``erf`` weights)
* ``ObsUniform``: 256 bytes (16 × ``vec4<f32>``)

Rosse's ``pcg4d`` stream namespace ``0..63`` is permanently reserved so future bidirectional
port-back (``splats-to-samples.wgsl``) never collides with any Rosse ink draw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch

from galaxy_jepa.core.config import RunConfig

# --- physical unit & calibration constants (configs/pretrain_v2.yaml) --------------

#: Canonical angular pixel scale of native 256×256 SDSS DR17 stamps (arcsec/px).
CANONICAL_PIXEL_SCALE_ARCSEC: float = 0.396

#: Exact AB conversion factor: 1 nanomaggy = 3631 nanojanskys (3.631e-6 Jy).
NMGY_TO_NJY: float = 3631.0

#: Frozen pretrain_v2 AsinhStretch softening and NormalisationFreeze constants.
PRETRAIN_V2_ASINH_Q: float = 4.0
PRETRAIN_V2_MEAN: tuple[float, float, float] = (
    0.009459646669173968,
    0.01631342181788525,
    0.023158476770099405,
)
PRETRAIN_V2_STD: tuple[float, float, float] = (
    0.08040294415855574,
    0.11002026825239317,
    0.14313119765917692,
)
PRETRAIN_V2_SKY_SIGMA_NMGY: tuple[float, float, float] = (0.0166, 0.0268, 0.0448)

#: Rosse ink streams 0..63 are permanently reserved; photometric streams start at 64.
ROSSE_RESERVED_STREAM_LIMIT: int = 64
STREAM_PHOTO_STELLAR: int = 64
STREAM_PHOTO_DUST: int = 65
STREAM_PHOTO_KNOTS: int = 66
STREAM_PHOTO_LOD: int = 67
STREAM_PHOTO_VARIATION: int = 68
STREAM_PHOTO_NOISE: int = 69
STREAM_PHOTO_FGSTARS: int = 70

#: Splat bitflags stored in bits 14..31 of pos_pop.w
SPLAT_FLAG_DUST_EMISSION: int = 1
SPLAT_FLAG_FOREGROUND_STAR: int = 2
SPLAT_FLAG_DUST_EXTINCTION: int = 4


class SplatArchetype(IntEnum):
    """3DGRT volumetric micro-structure archetype stored in bits 6..8 of ``flags``."""

    DIFFUSE_STELLAR = 0
    FRACTAL_DUST = 1
    HII_NEBULA = 2
    STAR_CLUSTER = 3
    POINT_STAR = 4
    AGN_OUTFLOW = 5


def pack_splat_flags(
    *,
    is_dust_emission: bool = False,
    is_foreground_star: bool = False,
    is_dust_extinction: bool = False,
    hierarchy_level: int = 0,
    archetype: SplatArchetype | int = SplatArchetype.DIFFUSE_STELLAR,
) -> int:
    """Encode 18-bit ``flags`` payload for ``RadiativeSplat3D``."""
    f = 0
    if is_dust_emission:
        f |= SPLAT_FLAG_DUST_EMISSION
    if is_foreground_star:
        f |= SPLAT_FLAG_FOREGROUND_STAR
    if is_dust_extinction:
        f |= SPLAT_FLAG_DUST_EXTINCTION
    f |= (int(hierarchy_level) & 0x3) << 4
    f |= (int(archetype) & 0x7) << 6
    return f


#: Measured binary struct sizes (bytes) — asserted against WGSL layouts via wgsl_reflect.
RADIATIVE_SPLAT_3D_BYTES: int = 64
SPLAT_RESIDUAL_BYTES: int = 64
PROJECTED_SPLAT_2D_BYTES: int = 64
OBS_UNIFORM_BYTES: int = 256

RADIATIVE_SPLAT_3D_DTYPE = np.dtype(
    [
        ("pos_pop", "<f4", (4,)),
        ("scale_dust", "<f4", (4,)),
        ("quat", "<f4", (4,)),
        ("spec_parent", "<f4", (4,)),
    ]
)
SPLAT_RESIDUAL_DTYPE = np.dtype(
    [
        ("dpos_da", "<f4", (4,)),
        ("dscale_dtau", "<f4", (4,)),
        ("dquat", "<f4", (4,)),
        ("du_flags", "<f4", (4,)),
    ]
)
PROJECTED_SPLAT_2D_DTYPE = np.dtype(
    [
        ("centre_extent", "<f4", (4,)),
        ("inv_cov_norm", "<f4", (4,)),
        ("flux_qmax", "<f4", (4,)),
        ("slab_weights", "<f4", (4,)),
    ]
)


class SplatComponent(IntEnum):
    """Semantic galaxy component encoded in bits 8..11 of ``pos_pop.w``."""

    BULGE = 0
    HALO = 1
    BAR = 2
    RING = 3
    DISC = 4
    STREAM = 5
    CLUMP = 6
    DUST_EMISSION = 7
    SHELL = 8
    TIDAL = 9
    FOREGROUND_STAR = 10


class SplatProvenance(IntEnum):
    """Provenance tag encoded in bits 12..13 of ``pos_pop.w`` for attribution filtering."""

    PROCEDURAL_SCAFFOLD = 0
    LEARNED_RESIDUAL = 1
    PROCEDURAL_SUB_PSF_LOD = 2
    LEARNED_SUB_PSF_LOD = 3


def erf_approx_f32(x: torch.Tensor) -> torch.Tensor:
    """Abramowitz & Stegun 7.1.26 odd-symmetric float32 ``erf`` matching WGSL ``erf_approx_f32``."""
    ax = torch.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t
    y = 1.0 - poly * torch.exp(-torch.clamp(ax * ax, max=80.0))
    return torch.where(x >= 0.0, y, -y)


def pack_population_word(
    cls_id: int,
    component: SplatComponent,
    provenance: SplatProvenance = SplatProvenance.PROCEDURAL_SCAFFOLD,
    flags: int = 0,
) -> int:
    """Pack ``(cls_8 | comp_4 | prov_2 | flags_18)`` into a single ``u32``."""
    if not (0 <= cls_id <= 255):
        raise ValueError(f"cls_id must fit in 8 bits, got {cls_id}")
    if not (0 <= int(component) <= 15):
        raise ValueError(f"component must fit in 4 bits, got {component}")
    if not (0 <= int(provenance) <= 3):
        raise ValueError(f"provenance must fit in 2 bits, got {provenance}")
    if not (0 <= flags <= 0x3FFFF):
        raise ValueError(f"flags must fit in 18 bits, got {flags}")
    return (
        (cls_id & 0xFF)
        | ((int(component) & 0xF) << 8)
        | ((int(provenance) & 0x3) << 12)
        | ((flags & 0x3FFFF) << 14)
    )


def unpack_population_word(word: int) -> tuple[int, SplatComponent, SplatProvenance, int]:
    """Inverse of :func:`pack_population_word`."""
    u = int(word) & 0xFFFFFFFF
    cls_id = u & 0xFF
    component = SplatComponent((u >> 8) & 0xF)
    provenance = SplatProvenance((u >> 12) & 0x3)
    flags = (u >> 14) & 0x3FFFF
    return cls_id, component, provenance, flags


def pack_f16x4_into_f32x2(u_scores: np.ndarray) -> np.ndarray:
    """Pack ``(N, 4)`` floats into ``(N, 2)`` ``float32`` bit-patterns (WGSL ``pack2x16float``)."""
    arr = np.asarray(u_scores, dtype=np.float16)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) spectral coordinates, got {arr.shape}")
    return np.ascontiguousarray(arr).view(np.float32).reshape(-1, 2)


def unpack_f32x2_to_f16x4(packed: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_f16x4_into_f32x2`, returning ``(N, 4)`` float32."""
    arr = np.ascontiguousarray(np.asarray(packed, dtype=np.float32))
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) packed f32 words, got {arr.shape}")
    return arr.view(np.float16).reshape(-1, 4).astype(np.float32)


def u32_bits_to_f32(values: np.ndarray) -> np.ndarray:
    """Reinterpret ``uint32`` array as ``float32`` bit-patterns (WGSL ``bitcast<f32>``)."""
    return np.ascontiguousarray(np.asarray(values, dtype=np.uint32)).view(np.float32)


def f32_bits_to_u32(values: np.ndarray) -> np.ndarray:
    """Reinterpret ``float32`` array as ``uint32`` bit-patterns (WGSL ``bitcast<u32>``)."""
    return np.ascontiguousarray(np.asarray(values, dtype=np.float32)).view(np.uint32)


# --- Rosse bit-exact counter-based pcg4d RNG (Jarzynski & Olano 2020) --------------


def pcg4d(a: int, b: int, c: int, d: int) -> tuple[int, int, int, int]:
    """Bit-exact integer Python twin of Rosse's ``src/core/rng.ts`` & ``common/rng.wgsl``."""
    mask = 0xFFFFFFFF
    x = ((a * 1664525) + 1013904223) & mask
    y = ((b * 1664525) + 1013904223) & mask
    z = ((c * 1664525) + 1013904223) & mask
    w = ((d * 1664525) + 1013904223) & mask
    x = (x + (y * w)) & mask
    y = (y + (z * x)) & mask
    z = (z + (x * y)) & mask
    w = (w + (y * z)) & mask
    x = (x ^ (x >> 16)) & mask
    y = (y ^ (y >> 16)) & mask
    z = (z ^ (z >> 16)) & mask
    w = (w ^ (w >> 16)) & mask
    x = (x + (y * w)) & mask
    y = (y + (z * x)) & mask
    z = (z + (x * y)) & mask
    w = (w + (y * z)) & mask
    return x, y, z, w


def pcg4d_vec(
    seed: int,
    stream: int,
    indices: np.ndarray,
    draw: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised bit-exact ``pcg4d`` over a ``uint32`` array of indices."""
    idx = np.asarray(indices, dtype=np.uint32)
    with np.errstate(over="ignore"):
        x: np.ndarray = np.full_like(idx, np.uint32(seed)) * np.uint32(1664525) + np.uint32(
            1013904223
        )
        y: np.ndarray = np.full_like(idx, np.uint32(stream)) * np.uint32(1664525) + np.uint32(
            1013904223
        )
        z: np.ndarray = idx * np.uint32(1664525) + np.uint32(1013904223)
        w: np.ndarray = np.full_like(idx, np.uint32(draw)) * np.uint32(1664525) + np.uint32(
            1013904223
        )

        x = x + y * w
        y = y + z * x
        z = z + x * y
        w = w + y * z

        x = x ^ (x >> np.uint32(16))
        y = y ^ (y >> np.uint32(16))
        z = z ^ (z >> np.uint32(16))
        w = w ^ (w >> np.uint32(16))

        x = x + y * w
        y = y + z * x
        z = z + x * y
        w = w + y * z
    return x, y, z, w


def rand_f32(seed: int, stream: int, index: int, draw: int) -> float:
    """Exact ``f32(u >> 8) * 2^-24`` uniform draw in ``[0, 1)`` matching Rosse."""
    u = pcg4d(seed, stream, index, draw)[0]
    return float(np.float32(u >> 8) * np.float32(1.0 / 16777216.0))


def rand_f32_vec(seed: int, stream: int, indices: np.ndarray, draw: int) -> np.ndarray:
    """Vectorised ``[0, 1)`` float32 draw matching Rosse ``randF32``."""
    x, _, _, _ = pcg4d_vec(seed, stream, indices, draw)
    return ((x >> np.uint32(8)).astype(np.float32)) * np.float32(1.0 / 16777216.0)


# --- stamps.f16 ↔ linear nMgy surface-brightness bijection -------------------------


def nmgy_to_stamps_f16(
    flux_nmgy: torch.Tensor,
    *,
    q: float = PRETRAIN_V2_ASINH_Q,
    mean: tuple[float, ...] = PRETRAIN_V2_MEAN,
    std: tuple[float, ...] = PRETRAIN_V2_STD,
) -> torch.Tensor:
    """Differentiable map from linear ``nMgy/(0.396")²`` to ``stamps.f16`` space."""
    orig_dtype = flux_nmgy.dtype
    x64 = flux_nmgy.to(torch.float64)
    c = x64.shape[-3]
    if len(mean) != c or len(std) != c:
        raise ValueError(f"Expected {len(mean)} channels, got {c}")
    stretched = torch.asinh(q * x64) / math.asinh(q)
    m = torch.tensor(mean, dtype=torch.float64, device=x64.device).view(
        *([1] * (x64.ndim - 3)), c, 1, 1
    )
    s = torch.tensor(std, dtype=torch.float64, device=x64.device).view(
        *([1] * (x64.ndim - 3)), c, 1, 1
    )
    return ((stretched - m) / s).to(orig_dtype)


def stamps_f16_to_nmgy(
    normalised: torch.Tensor,
    *,
    q: float = PRETRAIN_V2_ASINH_Q,
    mean: tuple[float, ...] = PRETRAIN_V2_MEAN,
    std: tuple[float, ...] = PRETRAIN_V2_STD,
) -> torch.Tensor:
    """Inverse of :func:`nmgy_to_stamps_f16` (evaluated in float64)."""
    orig_dtype = normalised.dtype
    x64 = normalised.to(torch.float64)
    c = x64.shape[-3]
    if len(mean) != c or len(std) != c:
        raise ValueError(f"Expected {len(mean)} channels, got {c}")
    m = torch.tensor(mean, dtype=torch.float64, device=x64.device).view(
        *([1] * (x64.ndim - 3)), c, 1, 1
    )
    s = torch.tensor(std, dtype=torch.float64, device=x64.device).view(
        *([1] * (x64.ndim - 3)), c, 1, 1
    )
    stretched = x64 * s + m
    flux = torch.sinh(stretched * math.asinh(q)) / q
    return flux.to(orig_dtype)


# --- Camera & Observation Uniforms -------------------------------------------------


class CameraView(RunConfig):
    """Rosse-compatible 3D camera state with 3D galaxy-frame pan target for arm zoom."""

    incl_deg: float = 45.0
    az_deg: float = 0.0
    pa_deg: float = 0.0
    winding: float = 1.0
    zoom: float = 1.0
    width: int = 256
    height: int = 256
    base_scale_256: float = 36.0
    persp: float = 0.0
    pan_gal: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def scale_px(self) -> float:
        return self.base_scale_256 * (self.width / 256.0) * self.zoom

    @property
    def cx(self) -> float:
        return 0.5 * self.width

    @property
    def cy(self) -> float:
        return 0.5 * self.height

    def rotation_matrix(
        self, dtype: torch.dtype = torch.float32, device: torch.device | None = None
    ) -> torch.Tensor:
        """3×3 rotation matrix mapping galaxy frame to view frame (``+z`` towards observer)."""
        inc = math.radians(self.incl_deg)
        az = math.radians(self.az_deg)
        pa = math.radians(self.pa_deg)
        ci, si = math.cos(inc), math.sin(inc)
        ca, sa = math.cos(az), math.sin(az)
        cp, sp = math.cos(pa), math.sin(pa)
        w = 1.0 if self.winding >= 0 else -1.0

        r_fwd = torch.tensor(
            [
                [w * ca, -sa, 0.0],
                [w * sa * ci, ca * ci, -si],
                [w * sa * si, ca * si, ci],
            ],
            dtype=dtype,
            device=device,
        )
        r_pa = torch.tensor(
            [
                [cp, -sp, 0.0],
                [sp, cp, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=dtype,
            device=device,
        )
        return r_pa @ r_fwd


def compute_shared_view_depth_slabs(
    camera: CameraView,
    bounds_xy: float = 4.5,
    bounds_z: float = 0.6,
) -> tuple[float, float, float, float]:
    """Compute shared per-view camera-depth slab bounds ``(s0, s4, dz_slab, inv_dz_slab)``.

    Projects all 8 corners of ``[-bounds_xy, +bounds_xy]^2 × [-bounds_z, +bounds_z]`` into
    camera view depth ``z_view`` (``+z`` towards observer), returning ``s0 = z_max`` (front)
    and ``s4 = z_min`` (back) shared across all pixels and splats for this camera view.
    """
    r_cam = camera.rotation_matrix(dtype=torch.float64).numpy()
    pan = np.asarray(camera.pan_gal, dtype=np.float64)
    corners = np.array(
        [
            [sx * bounds_xy, sy * bounds_xy, sz * bounds_z]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    z_views = ((corners - pan[None, :]) @ r_cam.T)[:, 2]
    s0 = float(z_views.max() + 1e-3)
    s4 = float(z_views.min() - 1e-3)
    span = max(s0 - s4, 1e-3)
    dz = span / 4.0
    return s0, s4, dz, 1.0 / dz


class ObsUniform(RunConfig):
    """Observation & display configuration passed to PyTorch and WGSL.

    Canonical output (``present_mode = 0``) produces unweighted linear ``nMgy / px`` band
    images without cosmetic display PSF smoothing or tonemapping.
    """

    #: Active 3 band IDs / aliases (default ordered [R=i, G=r, B=g] or [g, r, i] per caller).
    band_names: tuple[str, str, str] = ("sdss.i", "sdss.r", "sdss.g")
    band_wavelengths_um: tuple[float, float, float] = (0.7480, 0.6166, 0.4686)
    #: Luminosity distance D_L (Mpc) and redshift z converting intrinsic L_r -> observed nMgy.
    distance_mpc: float = 100.0
    redshift_z: float = 0.023
    #: Display-only PSF Gaussian sigma in pixels (applied ONLY when present_mode == 1).
    psf_sigma_px: float = 0.0
    #: Flux cutoff floor epsilon_cut (nMgy) for flux-adaptive q_max.
    flux_cut_eps_nmgy: float = 1e-3
    #: Minimum 3D Gaussian scale floor (disc scale lengths).
    min_scale_3d: float = 0.008
    #: Exposure pre-scale S_exp keeping rgba16float HDR slab accumulation well inside fp16 range.
    exposure_scale: float = 1.0
    #: Dust raymarch steps per slab (4 slabs * 10 = 40 total steps along the dust interval).
    dust_steps_per_slab: int = 10
    enable_dust: bool = True
    #: 0 = canonical pre-tonemap linear nMgy/px output; 1 = viewport presentation mode.
    present_mode: int = 0
    #: Presentation-only RGB white-balance weights and Lupton gain (ignored when present_mode == 0).
    display_weights_rgb: tuple[float, float, float] = (0.78, 1.00, 1.38)
    display_gain: float = 0.42
    #: Optional rest-frame HST WFC3 F657N continuum-subtracted H-alpha line weight blended into R.
    halpha_narrowband_weight: float = 0.0
    #: Provenance filter (-1 = all, 0 = scaffold, 1 = residual, 2 = sub-PSF hierarchy).
    provenance_filter: int = -1


# --- Differentiable PyTorch containers with binary WGSL packing --------------------


@dataclass
class RadiativeSplat3D:
    """SoA tensor bundle for ``N`` 3D radiative Gaussians matching ``splat-types.wgsl`` (64 B)."""

    pos: torch.Tensor  # (N, 3) galaxy-frame 3D position
    scale: torch.Tensor  # (N, 3) positive 3D semi-axes
    quat: torch.Tensor  # (N, 4) unit quaternion (x, y, z, w)
    log_amp: (
        torch.Tensor
    )  # (N,) softplus intrinsic luminosity parameter (10^6 L_sun,r or L_sun,bol)
    u_spec: torch.Tensor  # (N, 4) [log10_age/q_pah, log10_Z/log10_Umin, tau_v0, micro_detail]
    dust_or_neb: torch.Tensor  # (N,) f_neb in [0,1] (G_star) or gamma_pdr in [0,1] (G_dust)
    cls_id: torch.Tensor  # (N,) int64 Rosse class id
    component: torch.Tensor  # (N,) int64 SplatComponent
    provenance: torch.Tensor  # (N,) int64 SplatProvenance
    parent_id: torch.Tensor  # (N,) int64 deterministic parent / phase seed identifier
    flags: (
        torch.Tensor
    )  # (N,) int64 bitflags (dust_emit=1, fg_star=2, dust_ext=4, lvl=4..5, arch=6..8)

    @property
    def num_splats(self) -> int:
        return int(self.pos.shape[0])

    @property
    def is_dust_emission(self) -> torch.Tensor:
        return (self.flags & SPLAT_FLAG_DUST_EMISSION) != 0

    @property
    def is_foreground_star(self) -> torch.Tensor:
        return (self.flags & SPLAT_FLAG_FOREGROUND_STAR) != 0

    @property
    def is_dust_extinction(self) -> torch.Tensor:
        return (self.flags & SPLAT_FLAG_DUST_EXTINCTION) != 0

    @property
    def archetype(self) -> torch.Tensor:
        return (self.flags >> 6) & 0x7

    def to_binary(self) -> np.ndarray:
        """Pack into 64-byte structured NumPy array matching WGSL ``RadiativeSplat3D``."""
        n = self.num_splats
        out = np.zeros(n, dtype=RADIATIVE_SPLAT_3D_DTYPE)
        pos_np = self.pos.detach().cpu().numpy().astype(np.float32)
        scale_np = self.scale.detach().cpu().numpy().astype(np.float32)
        quat_np = self.quat.detach().cpu().numpy().astype(np.float32)
        amp_np = self.log_amp.detach().cpu().numpy().astype(np.float32)
        u_np = self.u_spec.detach().cpu().numpy().astype(np.float32)
        dn_np = self.dust_or_neb.detach().cpu().numpy().astype(np.float32)

        cls_np = self.cls_id.detach().cpu().numpy().astype(np.uint32)
        comp_np = self.component.detach().cpu().numpy().astype(np.uint32)
        prov_np = self.provenance.detach().cpu().numpy().astype(np.uint32)
        flags_np = self.flags.detach().cpu().numpy().astype(np.uint32)
        pop_u32 = (
            (cls_np & np.uint32(0xFF))
            | ((comp_np & np.uint32(0xF)) << np.uint32(8))
            | ((prov_np & np.uint32(0x3)) << np.uint32(12))
            | ((flags_np & np.uint32(0x3FFFF)) << np.uint32(14))
        )
        parent_u32 = self.parent_id.detach().cpu().numpy().astype(np.uint32)

        out["pos_pop"][:, :3] = pos_np
        out["pos_pop"][:, 3] = u32_bits_to_f32(pop_u32)
        out["scale_dust"][:, :3] = scale_np
        out["scale_dust"][:, 3] = dn_np
        out["quat"] = quat_np
        out["spec_parent"][:, 0] = amp_np
        out["spec_parent"][:, 1:3] = pack_f16x4_into_f32x2(u_np)
        out["spec_parent"][:, 3] = u32_bits_to_f32(parent_u32)
        return out


@dataclass
class SplatResidual:
    """Optional learned per-splat residual matching WGSL ``SplatResidual`` (64 B)."""

    dpos: torch.Tensor
    dlog_amp: torch.Tensor
    dlog_scale: torch.Tensor
    ddust_or_neb: torch.Tensor
    dquat: torch.Tensor
    du_spec: torch.Tensor
    confidence: torch.Tensor

    @classmethod
    def zeros_like(cls, splats: RadiativeSplat3D) -> SplatResidual:
        n = splats.num_splats
        dev = splats.pos.device
        dt = splats.pos.dtype
        return cls(
            dpos=torch.zeros((n, 3), dtype=dt, device=dev),
            dlog_amp=torch.zeros((n,), dtype=dt, device=dev),
            dlog_scale=torch.zeros((n, 3), dtype=dt, device=dev),
            ddust_or_neb=torch.zeros((n,), dtype=dt, device=dev),
            dquat=torch.zeros((n, 4), dtype=dt, device=dev),
            du_spec=torch.zeros((n, 4), dtype=dt, device=dev),
            confidence=torch.zeros((n,), dtype=dt, device=dev),
        )

    def to_binary(self) -> np.ndarray:
        n = int(self.dpos.shape[0])
        out = np.zeros(n, dtype=SPLAT_RESIDUAL_DTYPE)
        out["dpos_da"][:, :3] = self.dpos.detach().cpu().numpy().astype(np.float32)
        out["dpos_da"][:, 3] = self.dlog_amp.detach().cpu().numpy().astype(np.float32)
        out["dscale_dtau"][:, :3] = self.dlog_scale.detach().cpu().numpy().astype(np.float32)
        out["dscale_dtau"][:, 3] = self.ddust_or_neb.detach().cpu().numpy().astype(np.float32)
        out["dquat"] = self.dquat.detach().cpu().numpy().astype(np.float32)
        out["du_flags"][:, 0:2] = pack_f16x4_into_f32x2(
            self.du_spec.detach().cpu().numpy().astype(np.float32)
        )
        out["du_flags"][:, 2] = 0.0
        out["du_flags"][:, 3] = self.confidence.detach().cpu().numpy().astype(np.float32)
        return out


@dataclass
class ProjectedSplat2D:
    """Screen-space projected 2D Gaussians matching WGSL ``ProjectedSplat2D`` (64 B)."""

    centre: torch.Tensor  # (N, 2) px
    extent: torch.Tensor  # (N, 2) half-extent px
    inv_cov: torch.Tensor  # (N, 3) (inv_xx, inv_xy, inv_yy)
    norm_coeff: torch.Tensor  # (N,) r^2 / (2*pi*sqrt(det))
    flux_prescaled: torch.Tensor  # (N, 3) S_exp * F_unatt_obs_nmgy
    q_max: torch.Tensor  # (N,) flux-adaptive cutoff (negative -q_max signals foreground star!)
    slab_weights: torch.Tensor  # (N, 4) shared-view-depth 4-slab erf weights (sum = 1)


@dataclass
class SplatScene:
    """Renderable 3D galaxy scene combining base splats, optional residual & 3D dust grid."""

    splats: RadiativeSplat3D
    residual: SplatResidual | None = None
    dust_volume: torch.Tensor | None = None  # (nz, ny, nx) = (32, 128, 128) optical depth density
    dust_bounds_xy: float = 4.5
    dust_bounds_z: float = 0.6
    seed: int = 7
    absorbed_bol_1e6_lsun: float = 0.0
    emitted_ir_1e6_lsun: float = 0.0
