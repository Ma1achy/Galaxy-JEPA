"""Canonical binary structs, camera math, ``pcg4d`` RNG, and flux calibration.

Every struct layout here matches ``web/src/shaders/photometric/splat-types.wgsl`` byte
for byte (``vec4``-packed, zero implicit ``vec3`` padding):

* ``RadiativeSplat3D``: 64 bytes (4 × ``vec4<f32>``)
* ``SplatResidual``: 64 bytes (4 × ``vec4<f32>``, zero-initialised in S0)
* ``ProjectedSplat2D``: 48 bytes (3 × ``vec4<f32>``)

Rosse's ``pcg4d`` stream namespace ``0..63`` is frozen/reserved so future bidirectional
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

#: Rosse ink streams 0..63 are permanently reserved; new photometric streams start at 64.
ROSSE_RESERVED_STREAM_LIMIT: int = 64
STREAM_PHOTO_STELLAR: int = 64
STREAM_PHOTO_DUST: int = 65
STREAM_PHOTO_KNOTS: int = 66
STREAM_PHOTO_LOD: int = 67
STREAM_PHOTO_SPECIALS: int = 68

#: Exact binary struct sizes (bytes) — asserted against WGSL layouts in tests.
RADIATIVE_SPLAT_3D_BYTES: int = 64
SPLAT_RESIDUAL_BYTES: int = 64
PROJECTED_SPLAT_2D_BYTES: int = 48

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


class SplatProvenance(IntEnum):
    """Provenance tag encoded in bits 12..13 of ``pos_pop.w`` for 4-panel attribution."""

    PROCEDURAL_SCAFFOLD = 0
    LEARNED_RESIDUAL = 1
    PROCEDURAL_SUB_PSF_LOD = 2
    LEARNED_SUB_PSF_LOD = 3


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
        raise ValueError(f"Expected (N, 4) spectral scores, got {arr.shape}")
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
    """Bit-exact Python twin of Rosse's ``src/core/rng.ts`` & ``common/rng.wgsl``."""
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
    return float((u >> 8) * (1.0 / 16777216.0))


def rand_f32_vec(seed: int, stream: int, indices: np.ndarray, draw: int) -> np.ndarray:
    """Vectorised exact ``[0, 1)`` float32 draw matching Rosse ``randF32``."""
    x, _, _, _ = pcg4d_vec(seed, stream, indices, draw)
    return ((x >> np.uint32(8)).astype(np.float32)) * np.float32(1.0 / 16777216.0)


# --- Exact stamps.f16 ↔ linear nMgy surface-brightness bijection -------------------


def nmgy_to_stamps_f16(
    flux_nmgy: torch.Tensor,
    *,
    q: float = PRETRAIN_V2_ASINH_Q,
    mean: tuple[float, ...] = PRETRAIN_V2_MEAN,
    std: tuple[float, ...] = PRETRAIN_V2_STD,
) -> torch.Tensor:
    """Exact differentiable map from linear ``nMgy/(0.396")²`` to ``stamps.f16`` space.

    Matches :class:`~galaxy_jepa.data.transforms.AsinhStretch` followed by
    :class:`~galaxy_jepa.data.transforms.Normalise` in float64 to avoid drift.
    Accepts ``(..., C, H, W)`` tensors.
    """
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
    """Exact inverse of :func:`nmgy_to_stamps_f16` (strictly evaluated in float64)."""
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


# --- Camera & Observation Uniforms (exact match to Rosse camera.wgsl) --------------


class CameraView(RunConfig):
    """Rosse-compatible 3D camera state separating Telescope Zoom from 3D Fly-Through.

    Galaxy frame: ``(x, y)`` in disc scale lengths, ``z`` along the disc spin axis.
    View frame: ``x`` right, ``y`` down the image, ``z`` towards the observer.
    """

    incl_deg: float = 45.0
    az_deg: float = 0.0
    pa_deg: float = 0.0
    winding: float = 1.0  # +1.0 or -1.0 chirality mirror
    zoom: float = 1.0
    width: int = 256
    height: int = 256
    #: Base pixels per galaxy scale length at zoom=1 and width=256 (scales linearly with width).
    base_scale_256: float = 36.0
    #: 0.0 = orthographic Telescope Zoom (exact flux conservation); > 0 = pinhole 1/d_cam.
    persp: float = 0.0

    @property
    def scale_px(self) -> float:
        """Pixels per galaxy scale length at the active image resolution."""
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
        """Exact 3×3 matrix matching Rosse ``rot_fwd`` + ``pa`` roll in view frame.

        Applies winding mirror on ``x``, azimuth rotation about ``z``, inclination tilt
        about ``x``, and position-angle roll in the image ``(x, y)`` plane.
        """
        inc = math.radians(self.incl_deg)
        az = math.radians(self.az_deg)
        pa = math.radians(self.pa_deg)
        ci, si = math.cos(inc), math.sin(inc)
        ca, sa = math.cos(az), math.sin(az)
        cp, sp = math.cos(pa), math.sin(pa)
        w = 1.0 if self.winding >= 0 else -1.0

        # rot_fwd(p): x = w*p.x*ca - p.y*sa; ya = w*p.x*sa + p.y*ca;
        #             y = ya*ci - p.z*si;    z  = ya*si + p.z*ci
        r_fwd = torch.tensor(
            [
                [w * ca, -sa, 0.0],
                [w * sa * ci, ca * ci, -si],
                [w * sa * si, ca * si, ci],
            ],
            dtype=dtype,
            device=device,
        )
        # Image-plane PA roll matches Rosse to_plate / to_screen:
        # px = cx + (x*cp - y*sp)*scale; py = cy + (x*sp + y*cp)*scale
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


class ObsUniform(RunConfig):
    """Observation & instrument state passed identically to PyTorch and WGSL."""

    #: Display/output band labels (3 channels for RGB/false-colour rendering).
    band_names: tuple[str, str, str] = ("sdss_g", "sdss_r", "sdss_i")
    #: Effective wavelengths (microns) corresponding to the 3 active channels.
    band_wavelengths_um: tuple[float, float, float] = (0.4686, 0.6166, 0.7480)
    #: Instrument PSF Gaussian sigma in pixels (sigma = FWHM / 2.35482).
    psf_sigma_px: float = 1.5
    #: Flux cutoff floor epsilon_cut (nMgy) for flux-adaptive q_max.
    flux_cut_eps_nmgy: float = 1e-3
    #: Mip-Splatting minimum 3D scale floor (in galaxy scale units) to avoid sub-pixel aliasing.
    min_scale_3d: float = 0.008
    #: Per-scene exposure pre-scale S_exp keeping rgba16float peak around ~1000.
    exposure_scale: float = 1.0
    #: Number of coarse front-to-back depth slabs (1 = pure zero-sort additive).
    num_depth_slabs: int = 1
    #: Whether dust raymarching is enabled.
    enable_dust: bool = True
    #: Redshift z (0.0 for rest-frame / local galaxies).
    redshift_z: float = 0.0


# --- Differentiable PyTorch containers with binary WGSL packing --------------------


@dataclass
class RadiativeSplat3D:
    """SoA tensor bundle for ``N`` 3D radiative Gaussians matching ``splat-types.wgsl``.

    All fields are differentiable PyTorch tensors except integer metadata (``cls_id``,
    ``component``, ``provenance``, ``flags``, ``parent_id``).
    """

    pos: torch.Tensor  # (N, 3) galaxy-frame 3D position
    scale: torch.Tensor  # (N, 3) positive 3D semi-axes
    quat: torch.Tensor  # (N, 4) unit quaternion (x, y, z, w)
    log_amp: torch.Tensor  # (N,) softplus amplitude scalar a_k (GalaxyGS Eq. 4)
    u_spec: torch.Tensor  # (N, 4) bounded spectral basis scores (PCA or PAH/VSG/MBB)
    dust_or_neb: torch.Tensor  # (N,) w_neb (for G_star) or tau_V weight (for G_dust/G_att)
    cls_id: torch.Tensor  # (N,) int64 Rosse class id
    component: torch.Tensor  # (N,) int64 SplatComponent
    provenance: torch.Tensor  # (N,) int64 SplatProvenance
    parent_id: torch.Tensor  # (N,) int64 deterministic parent identifier
    flags: torch.Tensor  # (N,) int64 bitflags (bit 0 = is_dust_emission)

    @property
    def num_splats(self) -> int:
        return int(self.pos.shape[0])

    @property
    def is_dust_emission(self) -> torch.Tensor:
        return (self.flags & 1) != 0

    def to_binary(self) -> np.ndarray:
        """Pack into exact 64-byte structured NumPy array matching WGSL ``RadiativeSplat3D``."""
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
    """Optional learned per-splat residual matching WGSL ``SplatResidual`` (64 B).

    Zero-initialised throughout S0 so Mode-A/Mode-B neural predictors bolt straight on
    in S2 without changing a single WGSL or PyTorch renderer line.
    """

    dpos: torch.Tensor  # (N, 3)
    dlog_amp: torch.Tensor  # (N,)
    dlog_scale: torch.Tensor  # (N, 3)
    ddust_or_neb: torch.Tensor  # (N,)
    dquat: torch.Tensor  # (N, 4)
    du_spec: torch.Tensor  # (N, 4) — only first 3 stored in f32 or 4 in f16x4
    confidence: torch.Tensor  # (N,)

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
    """Screen-space projected 2D Gaussians matching WGSL ``ProjectedSplat2D`` (48 B)."""

    centre: torch.Tensor  # (N, 2) px
    extent: torch.Tensor  # (N, 2) half-extent px
    inv_cov: torch.Tensor  # (N, 3) (inv_xx, inv_xy, inv_yy)
    norm_coeff: torch.Tensor  # (N,) 1 / (2*pi*sqrt(det))
    flux_prescaled: torch.Tensor  # (N, 3) S_exp * L_att
    q_max: torch.Tensor  # (N,) flux-adaptive cutoff


@dataclass
class SplatScene:
    """Complete renderable 3D galaxy scene combining base splats, optional residual & dust."""

    splats: RadiativeSplat3D
    residual: SplatResidual | None = None
    dust_volume: torch.Tensor | None = None  # (D, H, W) = (32, 128, 128) optical depth density
    dust_bounds_xy: float = 4.5
    dust_bounds_z: float = 0.6
    seed: int = 7
