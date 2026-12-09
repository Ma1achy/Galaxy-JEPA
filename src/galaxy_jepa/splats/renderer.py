"""Differentiable 3DGRT front-to-back radiative 3D Gaussian splat renderer (Stage S0 v3).

Provides two pure-rendering backends over :class:`~galaxy_jepa.splats.structs.SplatScene`:

1. ``backend="webgpu_twin"`` (default): Float-matched PyTorch twin of the S0 v3 WebGPU compute
   pipeline (``tile-cull-count.wgsl`` -> ``tile-prefix-scatter.wgsl`` -> ``tile-sort.wgsl`` ->
   ``tile-radiative-raster.wgsl``). Evaluates exact 3D Gaussian Ray Tracing (3DGRT; Moenne-Loccoz
   et al. 2024) ray-ellipsoid peak-response local coordinates ``u_loc in R^3``, galaxy-locked 3D
   anisotropic dust filaments & frothy Stromgren H II shells, Liouville surface-brightness /
   inverse-square point-star scaling, and front-to-back 3-band differential extinction & reddening
   without voxel grids or flat view-depth slabs.
2. ``backend="galaxygs_exact"``: Front-to-back depth-sorted Gaussian compositing following
   GalaxyGS (Wu et al. 2026, ``arXiv:2611.24723`` Eq. 2) for Paper-2 benchmarking.

Canonical outputs are always pre-tonemap linear band flux images (``nMgy / px``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from galaxy_jepa.core.config import Configurable
from galaxy_jepa.splats.dust_volume import (
    DustVolumeConfig,
    raymarch_dust_tau,
    raymarch_pixel_slab_taus,
)
from galaxy_jepa.splats.spectra import (
    SpectralLibrary,
    build_default_spectral_library,
)
from galaxy_jepa.splats.structs import (
    CameraView,
    ObsUniform,
    ProjectedSplat2D,
    RadiativeSplat3D,
    SplatArchetype,
    SplatResidual,
    SplatScene,
    compute_shared_view_depth_slabs,
    erf_approx_f32,
)


def quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Convert ``(N, 4)`` quaternions ``(x, y, z, w)`` to ``(N, 3, 3)`` rotation matrices."""
    q = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def default_gaussian_band_matrix(
    wavelength_grid_um: torch.Tensor,
    band_wavelengths_um: tuple[float, float, float],
    *,
    redshift_z: float = 0.0,
    rel_bandwidth: float = 0.14,
) -> torch.Tensor:
    """Construct a ``(3, L)`` normalised photon-weighted bandpass matrix on the scrubber grid."""
    lam_rest = wavelength_grid_um.to(torch.float64)
    lam_obs = lam_rest * (1.0 + redshift_z)
    rows: list[torch.Tensor] = []
    for lam_c in band_wavelengths_um:
        sigma = max(rel_bandwidth * lam_c, 0.008)
        resp = torch.exp(-0.5 * ((lam_obs - lam_c) / sigma) ** 2) / torch.clamp(lam_obs, min=1e-6)
        resp = resp / torch.clamp(resp.sum(), min=1e-30)
        rows.append(resp)
    return torch.stack(rows, dim=0).to(torch.float32)


def _self_atten_phi(tau: torch.Tensor) -> torch.Tensor:
    small = 1.0 - 0.5 * tau + (tau * tau) * (1.0 / 6.0)
    safe_t = torch.clamp(tau, min=1e-4)
    exact = (1.0 - torch.exp(-torch.clamp(safe_t, max=60.0))) / safe_t
    return torch.where(tau < 1e-3, small, exact)


def _upper_tail_gauss(
    plane_z: torch.Tensor | float, mu_z: torch.Tensor, sigma_z: torch.Tensor
) -> torch.Tensor:
    u = (plane_z - mu_z) / (1.41421356237 * torch.clamp(sigma_z, min=1e-4))
    return 0.5 * (1.0 - erf_approx_f32(u))


def _smoothstep_torch(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _phase_from_seed_u32_vec(
    parent_ids: torch.Tensor, galaxy_seed: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Bit-exact vectorised twin of WGSL ``phase_from_seed_u32``."""
    n = int(parent_ids.shape[0])
    idx_u = np.arange(n, dtype=np.uint32)
    par_u = parent_ids.detach().cpu().numpy().astype(np.uint32)
    seed_u = np.uint32(int(galaxy_seed) & 0xFFFFFFFF)
    phase_u = par_u ^ (idx_u * np.uint32(747796405) + seed_u)

    h1 = (phase_u ^ np.uint32(0x9E3779B9)) * np.uint32(1664525) + np.uint32(1013904223)
    h1 = h1 ^ (h1 >> np.uint32(16))
    h2 = (h1 ^ np.uint32(0x85EBCA6B)) * np.uint32(1664525) + np.uint32(1013904223)
    h2 = h2 ^ (h2 >> np.uint32(16))
    h3 = (h2 ^ np.uint32(0xC2B2AE35)) * np.uint32(1664525) + np.uint32(1013904223)
    h3 = h3 ^ (h3 >> np.uint32(16))

    k = np.float32(6.28318530718 / 16777216.0)
    p = np.stack(
        [
            (h1 >> np.uint32(8)).astype(np.float32) * k - np.float32(3.14159265),
            (h2 >> np.uint32(8)).astype(np.float32) * k - np.float32(3.14159265),
            (h3 >> np.uint32(8)).astype(np.float32) * k - np.float32(3.14159265),
        ],
        axis=-1,
    )
    return torch.as_tensor(p, dtype=dtype, device=device)


def _hash3_u01_np(x: np.ndarray, y: np.ndarray, z: np.ndarray, salt: int) -> np.ndarray:
    """Bit-exact NumPy uint32 twin of WGSL ``hash3_u01``."""
    with np.errstate(over="ignore"):
        h: np.ndarray = (
            x * np.uint32(374761393)
            + y * np.uint32(668265263)
            + z * np.uint32(2246822519)
            + np.uint32((salt * 3266489917) & 0xFFFFFFFF)
        )
        h = (h ^ (h >> np.uint32(15))) * np.uint32(2246822519)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(3266489917)
        h = h ^ (h >> np.uint32(16))
        return (h >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def _vnoise3_f32_torch(p: torch.Tensor, salt: int) -> torch.Tensor:
    """Differentiable float32 twin of WGSL ``vnoise3_f32`` over ``p`` shape ``(..., 3)``."""
    ps = torch.clamp(p + 128.0, min=0.0)
    ip = torch.floor(ps)
    f = ps - ip
    w = f * f * (3.0 - 2.0 * f)

    ip_np = ip.detach().cpu().numpy().astype(np.uint32)
    ix = ip_np[..., 0]
    iy = ip_np[..., 1]
    iz = ip_np[..., 2]
    u1 = np.uint32(1)

    dev, dt = p.device, p.dtype
    c000 = torch.as_tensor(_hash3_u01_np(ix, iy, iz, salt), dtype=dt, device=dev)
    c100 = torch.as_tensor(_hash3_u01_np(ix + u1, iy, iz, salt), dtype=dt, device=dev)
    c010 = torch.as_tensor(_hash3_u01_np(ix, iy + u1, iz, salt), dtype=dt, device=dev)
    c110 = torch.as_tensor(_hash3_u01_np(ix + u1, iy + u1, iz, salt), dtype=dt, device=dev)
    c001 = torch.as_tensor(_hash3_u01_np(ix, iy, iz + u1, salt), dtype=dt, device=dev)
    c101 = torch.as_tensor(_hash3_u01_np(ix + u1, iy, iz + u1, salt), dtype=dt, device=dev)
    c011 = torch.as_tensor(_hash3_u01_np(ix, iy + u1, iz + u1, salt), dtype=dt, device=dev)
    c111 = torch.as_tensor(_hash3_u01_np(ix + u1, iy + u1, iz + u1, salt), dtype=dt, device=dev)

    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    cx00 = c000 + (c100 - c000) * wx
    cx10 = c010 + (c110 - c010) * wx
    cx01 = c001 + (c101 - c001) * wx
    cx11 = c011 + (c111 - c011) * wx
    cy0 = cx00 + (cx10 - cx00) * wy
    cy1 = cx01 + (cx11 - cx01) * wy
    return cy0 + (cy1 - cy0) * wz


def _eval_dust_filament_3d_torch(
    u_loc: torch.Tensor, phase: torch.Tensor, detail: float
) -> torch.Tensor:
    """Float32 twin of WGSL ``eval_dust_filament_3d`` over ``u_loc`` shape ``(..., 3)``."""
    if detail <= 1e-4:
        return torch.ones_like(u_loc[..., 0])
    scale_vec = torch.tensor([1.15, 2.85, 3.20], dtype=u_loc.dtype, device=u_loc.device)
    q1 = u_loc * scale_vec + phase * 6.73
    n1 = _vnoise3_f32_torch(q1, 0x9E3779B9)
    warp = torch.stack([n1 * 1.35 + 11.3, -n1 * 1.15 - 7.7, n1 * 0.95 + 5.1], dim=-1)
    q2 = q1 * 2.15 + warp
    n2 = _vnoise3_f32_torch(q2, 0x85EBCA6B)
    r1 = 1.0 - torch.abs(2.0 * n1 - 1.0)
    r2 = 1.0 - torch.abs(2.0 * n2 - 1.0)
    ridge = 0.64 * r1 + 0.36 * r2
    fil = torch.clamp(torch.clamp(ridge, min=0.02) ** 1.65 * 1.95, 0.06, 3.2)
    d_cl = min(max(detail, 0.0), 1.4)
    return (1.0 - d_cl) + d_cl * fil


def _eval_hii_shell_3d_torch(
    u_loc: torch.Tensor, q_3d: torch.Tensor, phase: torch.Tensor, detail: float
) -> torch.Tensor:
    """Float32 twin of WGSL ``eval_hii_shell_3d``."""
    if detail <= 1e-4:
        return torch.ones_like(q_3d)
    r_u = torch.sqrt(torch.clamp(q_3d, min=0.0))
    shell = 0.48 + 1.08 * _smoothstep_torch(0.08, 0.90, r_u)
    p1 = u_loc * 2.15 + phase * 5.87
    n1 = _vnoise3_f32_torch(p1, 0xC2B2AE35)
    warp = torch.stack([n1 * 1.1, -n1 * 0.9, torch.full_like(n1, 3.7)], dim=-1)
    n2 = _vnoise3_f32_torch(p1 * 2.25 + warp, 0x27D4EB2D)
    b1 = 1.0 - torch.abs(2.0 * n1 - 1.0)
    b2 = 1.0 - torch.abs(2.0 * n2 - 1.0)
    froth = torch.clamp((0.64 * b1 + 0.36 * b2) * 1.52, 0.22, 2.45)
    d_cl = min(max(detail, 0.0), 1.35)
    return (1.0 - d_cl) + d_cl * (shell * froth)


@dataclass
class RenderResult:
    """Canonical linear output of :meth:`RadiativeSplatRenderer.render`."""

    image_linear: torch.Tensor  # (3, H, W) canonical pre-tonemap linear flux (nMgy / px)
    image_prescaled_fp16_max: float
    projected: ProjectedSplat2D
    slab_taus_v: torch.Tensor  # (K_or_1, H, W) per-pixel V-band optical depth map


class RadiativeSplatRenderer(Configurable):
    """Differentiable PyTorch twin of the S0 v3 Tile-Sorted 3DGRT Radiative Splat Engine."""

    def __init__(
        self,
        backend: Literal["webgpu_twin", "galaxygs_exact"] = "webgpu_twin",
        chunk_size: int = 512,
        emulate_fp16_accum: bool = False,
    ) -> None:
        if backend not in ("webgpu_twin", "galaxygs_exact"):
            raise ValueError(f"Unknown backend {backend!r}")
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        self.backend = backend
        self.chunk_size = int(chunk_size)
        self.emulate_fp16_accum = bool(emulate_fp16_accum)
        self._spectra: SpectralLibrary = build_default_spectral_library()

    @property
    def spectra(self) -> SpectralLibrary:
        return self._spectra

    def _apply_residual(
        self,
        splats: RadiativeSplat3D,
        residual: SplatResidual | None,
        min_scale_3d: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        is_star_like = splats.is_foreground_star | (
            splats.archetype == int(SplatArchetype.POINT_STAR)
        )
        min_vec = torch.where(
            is_star_like[:, None],
            torch.full_like(splats.scale, 1e-4),
            torch.full_like(splats.scale, min_scale_3d),
        )
        if residual is None:
            pos = splats.pos
            scale = torch.maximum(splats.scale, min_vec)
            quat = splats.quat
            log_amp = splats.log_amp
            u_spec = splats.u_spec
            dust_or_neb = splats.dust_or_neb
        else:
            pos = splats.pos + residual.dpos
            scale = torch.maximum(
                splats.scale * torch.exp(torch.clamp(residual.dlog_scale, -4.0, 4.0)),
                min_vec,
            )
            quat = splats.quat + residual.dquat
            log_amp = splats.log_amp + residual.dlog_amp
            u_spec = splats.u_spec + residual.du_spec
            dust_or_neb = torch.clamp(splats.dust_or_neb + residual.ddust_or_neb, min=0.0)
        return pos, scale, quat, log_amp, u_spec, dust_or_neb

    def project_splats(
        self,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        *,
        band_weights: torch.Tensor | None = None,
        lod_weights: torch.Tensor | None = None,
    ) -> tuple[ProjectedSplat2D, torch.Tensor, torch.Tensor, tuple[float, float, float]]:
        """Project 3D Gaussians into screen-space 2D bounds + Liouville weights."""
        splats = scene.splats
        dev, dt = splats.pos.device, splats.pos.dtype
        pos, scale, quat, log_amp, u_spec, dust_or_neb = self._apply_residual(
            splats, scene.residual, obs.min_scale_3d
        )

        custom_bw = band_weights.detach().cpu().numpy() if band_weights is not None else None
        lut_np, k_ext_3 = self._spectra.compile_band_lut(
            obs.band_names,
            obs.band_wavelengths_um,
            distance_mpc=obs.distance_mpc,
            redshift_z=obs.redshift_z,
            custom_band_weights=custom_bw,
            halpha_narrowband_weight=obs.halpha_narrowband_weight,
        )
        flux_obs = self._spectra.evaluate_lut_torch(
            lut_np,
            log_amp,
            u_spec,
            dust_or_neb,
            splats.is_dust_emission,
            quantise_fp16_coords=True,
        )
        flux_obs = torch.where(
            (log_amp < -16.0)[:, None],
            torch.zeros_like(flux_obs),
            flux_obs,
        )

        if lod_weights is not None:
            flux_obs = flux_obs * lod_weights.to(dtype=dt, device=dev)[:, None]

        if obs.provenance_filter >= 0:
            keep = (splats.provenance == int(obs.provenance_filter)).to(dt)[:, None]
            flux_obs = flux_obs * keep

        r_cam = camera.rotation_matrix(dtype=dt, device=dev)
        pan = torch.tensor(camera.pan_gal, dtype=dt, device=dev)
        p_view = (pos - pan[None, :]) @ r_cam.T
        z_view = p_view[:, 2]

        scale_px = float(camera.scale_px)
        if camera.persp == 0.0:
            k_persp = torch.ones_like(z_view)
        else:
            k_persp = 1.0 / torch.clamp(1.0 - z_view * abs(camera.persp), min=0.12)

        s_eff = scale_px * k_persp
        cx = float(camera.cx) + p_view[:, 0] * s_eff
        cy = float(camera.cy) + p_view[:, 1] * s_eff
        centre = torch.stack([cx, cy], dim=-1)

        r_q = quat_to_rotmat(quat)
        m = (r_cam[None, :, :] @ r_q) * scale[:, None, :]
        sigma_view = m @ m.transpose(-1, -2)
        sigma_z_view = torch.clamp(torch.sqrt(torch.clamp(sigma_view[:, 2, 2], min=1e-8)), min=1e-4)

        if camera.persp == 0.0:
            cov2d = sigma_view[:, :2, :2] * (s_eff * s_eff)[:, None, None]
        else:
            j_mat = torch.zeros((splats.num_splats, 2, 3), dtype=dt, device=dev)
            j_mat[:, 0, 0] = s_eff
            j_mat[:, 1, 1] = s_eff
            pk = abs(camera.persp) * k_persp
            j_mat[:, 0, 2] = s_eff * pk * p_view[:, 0]
            j_mat[:, 1, 2] = s_eff * pk * p_view[:, 1]
            cov2d = j_mat @ sigma_view @ j_mat.transpose(-1, -2)

        disp_psf = float(obs.psf_sigma_px) if int(obs.present_mode) == 1 else 0.0
        psf_var = disp_psf * disp_psf + 0.09
        a = cov2d[:, 0, 0] + psf_var
        b = cov2d[:, 0, 1]
        c_val = cov2d[:, 1, 1] + psf_var

        det = torch.clamp(a * c_val - b * b, min=1e-8)
        inv_det = 1.0 / det
        inv_cov = torch.stack([c_val * inv_det, -b * inv_det, a * inv_det], dim=-1)

        # Liouville surface-brightness scaling (s_eff / base_scale_256)^2 (== (W/256)^2 at zoom=1)
        sb_ratio = s_eff / max(float(camera.base_scale_256), 1.0)
        norm_coeff = (sb_ratio * sb_ratio) / (2.0 * math.pi * torch.sqrt(det))

        peak_flux = torch.clamp(flux_obs.amax(dim=-1) * norm_coeff, min=1e-12)
        q_adaptive = 2.0 * torch.log(peak_flux / max(float(obs.flux_cut_eps_nmgy), 1e-12))
        q_max_pos = torch.clamp(q_adaptive, min=9.0, max=64.0)

        sqrt_q = torch.sqrt(q_max_pos)
        ext_x = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(a, min=1e-6)), min=1.25)
        ext_y = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(c_val, min=1e-6)), min=1.25)
        extent = torch.stack([ext_x, ext_y], dim=-1)

        u_q = u_spec + (u_spec.to(torch.float16).to(dt) - u_spec).detach()
        has_tau = splats.is_dust_extinction & (u_q[:, 2] > 1e-5) & bool(obs.enable_dust)
        active = (flux_obs.amax(dim=-1) > 1e-11) | has_tau
        extent = torch.where(active[:, None], extent, torch.zeros_like(extent))

        s0, _, dz, _ = compute_shared_view_depth_slabs(
            camera, bounds_xy=scene.dust_bounds_xy, bounds_z=scene.dust_bounds_z
        )
        c1 = _upper_tail_gauss(s0 - dz, z_view, sigma_z_view)
        c2 = _upper_tail_gauss(s0 - 2.0 * dz, z_view, sigma_z_view)
        c3 = _upper_tail_gauss(s0 - 3.0 * dz, z_view, sigma_z_view)
        slab_w = torch.stack(
            [
                torch.clamp(c1, min=0.0),
                torch.clamp(c2 - c1, min=0.0),
                torch.clamp(c3 - c2, min=0.0),
                torch.clamp(1.0 - c3, min=0.0),
            ],
            dim=-1,
        )
        is_fg = splats.is_foreground_star
        slab_w = torch.where(is_fg[:, None], torch.zeros_like(slab_w), slab_w)
        q_signed = torch.where(is_fg, -q_max_pos, q_max_pos)
        q_signed = torch.where(active, q_signed, torch.zeros_like(q_signed))

        projected = ProjectedSplat2D(
            centre=centre,
            extent=extent,
            inv_cov=inv_cov,
            norm_coeff=norm_coeff,
            flux_prescaled=flux_obs * float(obs.exposure_scale),
            q_max=q_signed,
            slab_weights=slab_w,
        )
        return projected, z_view, sigma_z_view, k_ext_3

    def _rasterise_3dgrt_front_to_back(
        self,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        *,
        band_weights: torch.Tensor | None = None,
        lod_weights: torch.Tensor | None = None,
        n_ray_substeps: int = 1,
    ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """Exact PyTorch twin of ``tile-cull-count`` + ``tile-sort`` + ``tile-radiative-raster``."""
        splats = scene.splats
        dev, dt = splats.pos.device, splats.pos.dtype
        n = splats.num_splats
        h, w = int(camera.height), int(camera.width)
        if n == 0:
            return (
                torch.zeros((3, h, w), dtype=dt, device=dev),
                0.0,
                torch.zeros((1, h, w), dtype=dt, device=dev),
            )

        pos, scale_raw, quat, log_amp, u_spec, dust_or_neb = self._apply_residual(
            splats, scene.residual, obs.min_scale_3d
        )
        u_q = u_spec + (u_spec.to(torch.float16).to(dt) - u_spec).detach()

        custom_bw = band_weights.detach().cpu().numpy() if band_weights is not None else None
        lut_np, k_ext_3 = self._spectra.compile_band_lut(
            obs.band_names,
            obs.band_wavelengths_um,
            distance_mpc=obs.distance_mpc,
            redshift_z=obs.redshift_z,
            custom_band_weights=custom_bw,
            halpha_narrowband_weight=obs.halpha_narrowband_weight,
        )
        flux_obs = self._spectra.evaluate_lut_torch(
            lut_np,
            log_amp,
            u_spec,
            dust_or_neb,
            splats.is_dust_emission,
            quantise_fp16_coords=True,
        )
        flux_obs = torch.where((log_amp < -16.0)[:, None], torch.zeros_like(flux_obs), flux_obs)

        w_lod = (
            lod_weights.to(dtype=dt, device=dev)
            if lod_weights is not None
            else torch.ones((n,), dtype=dt, device=dev)
        )
        flux_obs = flux_obs * w_lod[:, None]
        if obs.provenance_filter >= 0:
            keep = (splats.provenance == int(obs.provenance_filter)).to(dt)
            flux_obs = flux_obs * keep[:, None]
            w_lod = w_lod * keep

        is_fg_t = splats.is_foreground_star
        is_dust_ext_t = splats.is_dust_extinction
        arch_t = splats.archetype

        tau_v0 = torch.where(
            is_dust_ext_t & bool(obs.enable_dust),
            torch.clamp(u_q[:, 2], min=0.0) * w_lod,
            torch.zeros_like(w_lod),
        )
        micro_detail = torch.clamp(u_q[:, 3], min=0.0)

        r_cam = camera.rotation_matrix(dtype=dt, device=dev)
        pan = torch.tensor(camera.pan_gal, dtype=dt, device=dev)
        mu_v = (pos - pan[None, :]) @ r_cam.T

        persp = float(camera.persp)
        scale_px = float(camera.scale_px)
        if persp != 0.0:
            denom = 1.0 - mu_v[:, 2] * abs(persp)
            valid_cam = denom > 0.12
            k_persp = 1.0 / torch.clamp(denom, min=0.12)
        else:
            valid_cam = torch.ones((n,), dtype=torch.bool, device=dev)
            k_persp = torch.ones_like(mu_v[:, 2])

        s_eff = scale_px * k_persp
        cx_px = float(camera.cx) + mu_v[:, 0] * s_eff
        cy_px = float(camera.cy) + mu_v[:, 1] * s_eff

        disp_psf = float(obs.psf_sigma_px) if int(obs.present_mode) == 1 else 0.0
        is_star_like = is_fg_t | (arch_t == int(SplatArchetype.POINT_STAR))
        base_psf_var = disp_psf * disp_psf + 0.09
        star_psf_var = (
            max(0.36, 0.34 * disp_psf * disp_psf + 0.22)
            if int(obs.present_mode) == 1
            else base_psf_var
        )
        psf_var_px = torch.where(
            is_star_like,
            torch.full_like(s_eff, star_psf_var),
            torch.full_like(s_eff, base_psf_var),
        )
        var_3d_aa = psf_var_px / torch.clamp(s_eff * s_eff, min=1e-8)
        s_conv = torch.sqrt(scale_raw * scale_raw + var_3d_aa[:, None])

        r_q = quat_to_rotmat(quat)
        q_v = r_cam[None, :, :] @ r_q  # (N, 3, 3), columns are primitive axes in view space
        # Rows of A_i = (1 / s_conv_k) * q_v[:, :, k]^T -> A_i = transpose(q_v) / s_conv[:, :, None]
        a_mat = q_v.transpose(-1, -2) / torch.clamp(s_conv[:, :, None], min=1e-6)  # (N, 3, 3)

        base256 = max(float(camera.base_scale_256), 1.0)
        vol_conv = torch.clamp(s_conv[:, 0] * s_conv[:, 1] * s_conv[:, 2], min=1e-18)
        norm_vol = 1.0 / (2.0 * math.pi * base256 * base256 * vol_conv)
        flux_vol = flux_obs * norm_vol[:, None]

        vol_raw = scale_raw[:, 0] * scale_raw[:, 1] * scale_raw[:, 2]
        s_min_raw = torch.clamp(scale_raw.amin(dim=-1), min=1e-5)
        kappa_v_vol = tau_v0 * (vol_raw / (s_min_raw * vol_conv))

        if persp != 0.0:
            pk = abs(persp) * k_persp
            d_centre = torch.stack([mu_v[:, 0] * pk, mu_v[:, 1] * pk, -torch.ones_like(pk)], dim=-1)
        else:
            d_centre = torch.tensor([0.0, 0.0, -1.0], dtype=dt, device=dev).expand(n, 3)

        dt_c = torch.einsum("nij,nj->ni", a_mat, d_centre)
        chord_c = torch.sqrt(
            (d_centre * d_centre).sum(dim=-1) / torch.clamp((dt_c * dt_c).sum(dim=-1), min=1e-12)
        )
        peak_flux = flux_vol.amax(dim=-1) * chord_c
        peak_tau = kappa_v_vol * chord_c
        eps_cut = max(float(obs.flux_cut_eps_nmgy), 1e-9)

        q_diff_val = 64.0 if int(obs.present_mode) == 0 else 12.5
        q_other_val = 22.0 if int(obs.present_mode) == 0 else 15.5
        q_hi = torch.where(
            arch_t == int(SplatArchetype.DIFFUSE_STELLAR),
            torch.full_like(peak_flux, q_diff_val),
            torch.full_like(peak_flux, q_other_val),
        )
        q_adapt = 2.0 * torch.log(
            torch.clamp(torch.maximum(peak_flux, peak_tau * 0.25), min=1e-12) / eps_cut
        )
        q_max = torch.clamp(q_adapt, min=9.0)
        q_max = torch.minimum(q_max, q_hi)

        m_conv = q_v * s_conv[:, None, :]
        sig_v = m_conv @ m_conv.transpose(-1, -2)
        var_x = sig_v[:, 0, 0] * s_eff * s_eff
        var_y = sig_v[:, 1, 1] * s_eff * s_eff
        if persp != 0.0:
            pk = abs(persp) * k_persp
            j02 = s_eff * pk * mu_v[:, 0]
            j12 = s_eff * pk * mu_v[:, 1]
            var_x = var_x + 2.0 * s_eff * j02 * sig_v[:, 0, 2] + j02 * j02 * sig_v[:, 2, 2]
            var_y = var_y + 2.0 * s_eff * j12 * sig_v[:, 1, 2] + j12 * j12 * sig_v[:, 2, 2]

        margin = 1.18 if persp != 0.0 else 1.06
        sqrt_q = torch.sqrt(q_max) * margin
        ext_x = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(var_x, min=0.25)), min=1.25)
        ext_y = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(var_y, min=0.25)), min=1.25)

        visible = (
            valid_cam
            & (w_lod > 1e-6)
            & ((flux_obs.amax(dim=-1) > 1e-11) | (tau_v0 > 1e-5))
            & ((peak_flux >= eps_cut * 0.15) | (peak_tau >= 1e-3))
            & (cx_px + ext_x >= 0.0)
            & (cx_px - ext_x < float(w))
            & (cy_px + ext_y >= 0.0)
            & (cy_px - ext_y < float(h))
        )

        px_1d = torch.arange(w, dtype=dt, device=dev) + 0.5
        py_1d = torch.arange(h, dtype=dt, device=dev) + 0.5
        gy, gx = torch.meshgrid(py_1d, px_1d, indexing="ij")

        if persp != 0.0:
            p_abs = abs(persp)
            o_ray_grid = torch.zeros((h, w, 3), dtype=dt, device=dev)
            o_ray_grid[..., 2] = 1.0 / p_abs
            d_v_grid = torch.stack(
                [
                    ((gx - float(camera.cx)) / max(scale_px, 1e-4)) * p_abs,
                    ((gy - float(camera.cy)) / max(scale_px, 1e-4)) * p_abs,
                    -torch.ones_like(gx),
                ],
                dim=-1,
            )
        else:
            o_ray_grid = torch.stack(
                [
                    (gx - float(camera.cx)) / max(scale_px, 1e-4),
                    (gy - float(camera.cy)) / max(scale_px, 1e-4),
                    torch.zeros_like(gx),
                ],
                dim=-1,
            )
            d_v_grid = torch.zeros((h, w, 3), dtype=dt, device=dev)
            d_v_grid[..., 2] = -1.0

        dv_norm2_grid = (d_v_grid * d_v_grid).sum(dim=-1)  # (H, W)
        phases = _phase_from_seed_u32_vec(splats.parent_id, scene.seed, dev, dt)

        # Exact front-to-back depth sort matching WGSL bitcast<u32>(depth_sort) + tie-break by idx
        depth_sort_np = np.maximum(
            128.0 - mu_v[:, 2].detach().cpu().numpy().astype(np.float32), 1e-3
        )
        is_fg_np = is_fg_t.detach().cpu().numpy()
        depth_sort_np = np.where(is_fg_np, np.float32(1e-5), depth_sort_np)
        depth_bits = depth_sort_np.view(np.uint32)
        vis_np = visible.detach().cpu().numpy()
        vis_indices = np.nonzero(vis_np)[0]

        if len(vis_indices) == 0:
            return (
                torch.zeros((3, h, w), dtype=dt, device=dev),
                0.0,
                torch.zeros((1, h, w), dtype=dt, device=dev),
            )

        # Lexicographic sort: primary key = depth_bits, secondary key = vis_indices
        sort_perm = np.lexsort((vis_indices, depth_bits[vis_indices]))
        sorted_ids_np = vis_indices[sort_perm]

        has_any_tau = bool((tau_v0.detach() > 1e-5).any().item())
        has_any_micro = bool(
            (
                (arch_t.detach() != int(SplatArchetype.DIFFUSE_STELLAR))
                | (micro_detail.detach() > 1e-4)
            )
            .any()
            .item()
        )
        k_ext_t = torch.tensor(k_ext_3, dtype=dt, device=dev).view(3, 1, 1)

        # Fast vectorised path for pure optically-thin smooth Gaussians (unit gradient/flux tests)
        if not has_any_tau and not has_any_micro and not self.emulate_fp16_accum:
            sorted_t = torch.as_tensor(sorted_ids_np, dtype=torch.int64, device=dev)
            accum = torch.zeros((3, h, w), dtype=dt, device=dev)
            for start in range(0, len(sorted_ids_np), self.chunk_size):
                ids = sorted_t[start : min(start + self.chunk_size, len(sorted_ids_np))]
                do_v = o_ray_grid[None, :, :, :] - mu_v[ids, None, None, :]  # (B, H, W, 3)
                o_t = torch.einsum("bij,bhwj->bhwi", a_mat[ids], do_v)
                d_t = torch.einsum("bij,hwj->bhwi", a_mat[ids], d_v_grid)
                dt_n2 = torch.clamp((d_t * d_t).sum(dim=-1), min=1e-12)
                t_st = -(o_t * d_t).sum(dim=-1) / dt_n2
                u_l = o_t + t_st[..., None] * d_t
                q3 = (u_l * u_l).sum(dim=-1)
                mask = q3 <= q_max[ids, None, None]
                chord = torch.sqrt(dv_norm2_grid[None, :, :] / dt_n2)
                g_val = torch.where(
                    mask,
                    torch.exp(-0.5 * torch.clamp(q3, max=80.0)) * chord,
                    torch.zeros_like(q3),
                )
                accum = accum + torch.einsum("bc,bhw->chw", flux_vol[ids], g_val)

            # Fallback support if legacy dust_volume was attached without primitive extinction
            if obs.enable_dust and scene.dust_volume is not None:
                projected, zv, szv, _ = self.project_splats(
                    scene, camera, obs, band_weights=band_weights, lod_weights=lod_weights
                )
                return self._rasterise_legacy_slabs(
                    projected, zv, szv, scene, camera, obs, k_ext_3, n_slabs=4
                )
            s_exp = max(float(obs.exposure_scale), 1e-12)
            return (
                accum,
                float((accum * s_exp).max().detach().cpu()),
                torch.zeros((1, h, w), dtype=dt, device=dev),
            )

        # Tile-culled front-to-back 3DGRT radiative integration matching tile-radiative-raster.wgsl
        cx_np = cx_px.detach().cpu().numpy()
        cy_np = cy_px.detach().cpu().numpy()
        ex_np = ext_x.detach().cpu().numpy()
        ey_np = ext_y.detach().cpu().numpy()
        arch_np = arch_t.detach().cpu().numpy()
        det_np = micro_detail.detach().cpu().numpy()

        img_rows: list[torch.Tensor] = []
        tau_rows: list[torch.Tensor] = []

        for ty0 in range(0, h, 16):
            ty1 = min(ty0 + 16, h)
            th = ty1 - ty0
            img_cols: list[torch.Tensor] = []
            tau_cols: list[torch.Tensor] = []

            for tx0 in range(0, w, 16):
                tx1 = min(tx0 + 16, w)
                tw = tx1 - tx0

                ov = (
                    (cx_np[sorted_ids_np] + ex_np[sorted_ids_np] >= float(tx0))
                    & (cx_np[sorted_ids_np] - ex_np[sorted_ids_np] < float(tx1))
                    & (cy_np[sorted_ids_np] + ey_np[sorted_ids_np] >= float(ty0))
                    & (cy_np[sorted_ids_np] - ey_np[sorted_ids_np] < float(ty1))
                )
                t_ids = sorted_ids_np[ov]
                if len(t_ids) > 4096:
                    t_ids = t_ids[:4096]

                accum_t = torch.zeros((3, th, tw), dtype=dt, device=dev)
                trans_t = torch.ones((3, th, tw), dtype=dt, device=dev)
                tau_acc_t = torch.zeros((1, th, tw), dtype=dt, device=dev)

                if len(t_ids) > 0:
                    o_tile = o_ray_grid[ty0:ty1, tx0:tx1, :]
                    d_tile = d_v_grid[ty0:ty1, tx0:tx1, :]
                    dv2_tile = dv_norm2_grid[ty0:ty1, tx0:tx1]

                    for idx_i in t_ids:
                        i = int(idx_i)
                        ai = a_mat[i]  # (3, 3)
                        do_v = o_tile - mu_v[i]
                        o_tilde = torch.einsum("kj,hwj->hwk", ai, do_v)
                        d_tilde = torch.einsum("kj,hwj->hwk", ai, d_tile)
                        dt_norm2 = torch.clamp((d_tilde * d_tilde).sum(dim=-1), min=1e-12)
                        t_star = -(o_tilde * d_tilde).sum(dim=-1) / dt_norm2
                        u_loc = o_tilde + t_star[..., None] * d_tilde
                        q_3d = (u_loc * u_loc).sum(dim=-1)

                        in_ell = q_3d <= q_max[i]
                        if not bool(in_ell.any().item()):
                            continue

                        chord_len = torch.sqrt(dv2_tile / dt_norm2)
                        arch_i = int(arch_np[i])
                        det_i = float(det_np[i])
                        ph_i = phases[i]
                        q_cl = torch.clamp(q_3d, max=80.0)

                        if arch_i == int(SplatArchetype.DIFFUSE_STELLAR):
                            g = torch.exp(-0.5 * q_cl)
                            env_emit = g
                            env_tau = g
                        elif arch_i == int(SplatArchetype.FRACTAL_DUST):
                            fil = _eval_dust_filament_3d_torch(u_loc, ph_i, det_i)
                            g = torch.exp(-0.5 * q_cl) * fil
                            env_emit = g
                            env_tau = g
                        elif arch_i == int(SplatArchetype.HII_NEBULA):
                            g = torch.exp(-0.5 * q_cl)
                            env_emit = g * _eval_hii_shell_3d_torch(u_loc, q_3d, ph_i, det_i)
                            r_u = torch.sqrt(torch.clamp(q_3d, min=0.0))
                            env_tau = g * _smoothstep_torch(0.45, 1.35, r_u) * 1.25
                        elif arch_i == int(SplatArchetype.STAR_CLUSTER):
                            king = 0.62 * 2.2 * torch.exp(-1.1 * q_cl) + 0.38 * 0.65 * torch.exp(
                                -0.325 * q_cl
                            )
                            if det_i > 1e-4:
                                pg = u_loc * 3.4 + ph_i * 6.13
                                ng = _vnoise3_f32_torch(pg, 0x165667B1)
                                d_c = min(max(det_i, 0.0), 1.0)
                                gran = (1.0 - d_c) + d_c * torch.clamp(
                                    0.58 + 1.15 * ng * ng, 0.38, 1.85
                                )
                            else:
                                gran = torch.ones_like(king)
                            env_emit = king * gran
                            env_tau = torch.zeros_like(king)
                        elif arch_i == int(SplatArchetype.POINT_STAR):
                            env_emit = 0.84 * 1.35 * torch.exp(
                                -0.675 * q_cl
                            ) + 0.16 * 0.32 * torch.exp(-0.16 * q_cl)
                            env_tau = torch.zeros_like(env_emit)
                        else:
                            u_agn = u_loc * torch.tensor([1.8, 1.8, 0.65], dtype=dt, device=dev)
                            fil_a = _eval_dust_filament_3d_torch(u_agn, ph_i, det_i)
                            g = torch.exp(-0.5 * q_cl) * fil_a
                            env_emit = g
                            env_tau = g

                        env_emit = torch.where(in_ell, env_emit, torch.zeros_like(env_emit))
                        env_tau = torch.where(in_ell, env_tau, torch.zeros_like(env_tau))

                        # Optional volumetric ray sub-stepping for radiative validation
                        if n_ray_substeps <= 1:
                            emit_rgb = (
                                flux_vol[i][:, None, None] * (chord_len * env_emit)[None, :, :]
                            )
                            tv = torch.clamp(kappa_v_vol[i] * chord_len * env_tau, 0.0, 18.0)
                            if float(tv.max().detach().item()) > 1e-5:
                                tau_rgb = tv[None, :, :] * k_ext_t
                                phi = _self_atten_phi(tau_rgb)
                                accum_t = accum_t + trans_t * emit_rgb * phi
                                trans_t = trans_t * torch.exp(-torch.clamp(tau_rgb, max=30.0))
                                tau_acc_t = tau_acc_t + tv[None, :, :]
                            else:
                                accum_t = accum_t + trans_t * emit_rgb
                        else:
                            sub_e = (
                                flux_vol[i][:, None, None] * (chord_len * env_emit)[None, :, :]
                            ) / float(n_ray_substeps)
                            sub_tv = torch.clamp(
                                kappa_v_vol[i] * chord_len * env_tau, 0.0, 18.0
                            ) / float(n_ray_substeps)
                            for _ in range(n_ray_substeps):
                                tau_rgb = sub_tv[None, :, :] * k_ext_t
                                phi = _self_atten_phi(tau_rgb)
                                accum_t = accum_t + trans_t * sub_e * phi
                                trans_t = trans_t * torch.exp(-torch.clamp(tau_rgb, max=30.0))
                                tau_acc_t = tau_acc_t + sub_tv[None, :, :]

                img_cols.append(accum_t)
                tau_cols.append(tau_acc_t)
            img_rows.append(torch.cat(img_cols, dim=-1))
            tau_rows.append(torch.cat(tau_cols, dim=-1))

        image_linear = torch.cat(img_rows, dim=-2)
        tau_map = torch.cat(tau_rows, dim=-2)
        s_exp = max(float(obs.exposure_scale), 1e-12)
        peak_prescaled = float((image_linear * s_exp).max().detach().cpu())
        return image_linear, peak_prescaled, tau_map

    def _rasterise_legacy_slabs(
        self,
        projected: ProjectedSplat2D,
        z_view: torch.Tensor,
        sigma_z_view: torch.Tensor,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        k_ext_3: tuple[float, float, float],
        *,
        n_slabs: int = 4,
    ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """Fallback slab transfer used only when legacy ``dust_volume`` has no dust splats."""
        dev = projected.centre.device
        dt = projected.centre.dtype
        h, w = int(camera.height), int(camera.width)
        s0, s4, _, _ = compute_shared_view_depth_slabs(
            camera, bounds_xy=scene.dust_bounds_xy, bounds_z=scene.dust_bounds_z
        )
        dz = (s0 - s4) / float(n_slabs)
        planes = [s0 - float(m) * dz for m in range(1, n_slabs)]
        c_prev = torch.zeros_like(z_view)
        cols: list[torch.Tensor] = []
        for p_z in planes:
            c_next = _upper_tail_gauss(p_z, z_view, sigma_z_view)
            cols.append(torch.clamp(c_next - c_prev, min=0.0))
            c_prev = c_next
        cols.append(torch.clamp(1.0 - c_prev, min=0.0))
        slab_w_all = torch.stack(cols, dim=-1)
        is_fg_all = projected.q_max < 0.0
        slab_w_all = torch.where(is_fg_all[:, None], torch.zeros_like(slab_w_all), slab_w_all)

        px = torch.arange(w, dtype=dt, device=dev) + 0.5
        py = torch.arange(h, dtype=dt, device=dev) + 0.5
        gy, gx = torch.meshgrid(py, px, indexing="ij")
        slabs_accum = torch.zeros((n_slabs, 3, h, w), dtype=dt, device=dev)
        fg_accum = torch.zeros((3, h, w), dtype=dt, device=dev)

        for start in range(0, projected.centre.shape[0], self.chunk_size):
            ids = slice(start, min(start + self.chunk_size, projected.centre.shape[0]))
            qm_signed = projected.q_max[ids]
            qm_abs = torch.abs(qm_signed)[:, None, None]
            dx = gx[None, :, :] - projected.centre[ids, 0][:, None, None]
            dy = gy[None, :, :] - projected.centre[ids, 1][:, None, None]
            q = (
                dx * dx * projected.inv_cov[ids, 0][:, None, None]
                + 2.0 * dx * dy * projected.inv_cov[ids, 1][:, None, None]
                + dy * dy * projected.inv_cov[ids, 2][:, None, None]
            )
            valid = (qm_abs > 0.0) & (q <= qm_abs)
            g_val = torch.where(
                valid,
                torch.exp(-0.5 * torch.clamp(q, max=80.0))
                * projected.norm_coeff[ids][:, None, None],
                torch.zeros_like(q),
            )
            is_fg = (qm_signed < 0.0).to(dt)[:, None]
            fl = projected.flux_prescaled[ids]
            slabs_accum = slabs_accum + torch.einsum(
                "bkc,bhw->kchw", (fl * (1.0 - is_fg))[:, None, :] * slab_w_all[ids, :, None], g_val
            )
            fg_accum = fg_accum + torch.einsum("bc,bhw->chw", fl * is_fg, g_val)

        s_exp = max(float(obs.exposure_scale), 1e-12)
        e_slabs = torch.clamp(slabs_accum / s_exp, min=0.0)
        fg_lin = torch.clamp(fg_accum / s_exp, min=0.0)
        if obs.enable_dust and scene.dust_volume is not None:
            dtau_v = raymarch_pixel_slab_taus(
                scene.dust_volume,
                camera,
                n_slabs=n_slabs,
                steps_per_slab=max(2, 64 // n_slabs),
                bounds_xy=scene.dust_bounds_xy,
                bounds_z=scene.dust_bounds_z,
            )
        else:
            dtau_v = torch.zeros((n_slabs, h, w), dtype=dt, device=dev)
        k_vec = torch.tensor(k_ext_3, dtype=dt, device=dev).view(1, 3, 1, 1)
        dtau_c = dtau_v[:, None, :, :] * k_vec
        cum_before = torch.cumsum(dtau_c, dim=0) - dtau_c
        image_linear = (
            torch.exp(-torch.clamp(cum_before, max=80.0)) * e_slabs * _self_atten_phi(dtau_c)
        ).sum(dim=0) + fg_lin
        return image_linear, float((image_linear * s_exp).max().detach().cpu()), dtau_v

    def _rasterise_galaxygs_exact(
        self,
        projected: ProjectedSplat2D,
        z_view: torch.Tensor,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        k_ext_3: tuple[float, float, float],
    ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """GalaxyGS Eq. 2 front-to-back depth-sorted compositing backend."""
        dev = projected.centre.device
        dt = projected.centre.dtype
        h, w = int(camera.height), int(camera.width)
        s_exp = max(float(obs.exposure_scale), 1e-12)

        if obs.enable_dust and scene.dust_volume is not None:
            dcfg = DustVolumeConfig(
                nx=int(scene.dust_volume.shape[2]),
                ny=int(scene.dust_volume.shape[1]),
                nz=int(scene.dust_volume.shape[0]),
                bounds_xy=scene.dust_bounds_xy,
                bounds_z=scene.dust_bounds_z,
            )
            tau_v_pt = raymarch_dust_tau(scene.splats.pos, scene.dust_volume, camera, dcfg)
            k_t = torch.tensor(k_ext_3, dtype=dt, device=dev)
            atten = torch.exp(-tau_v_pt[:, None] * k_t[None, :])
            is_fg = scene.splats.is_foreground_star
            atten = torch.where(is_fg[:, None], torch.ones_like(atten), atten)
        else:
            atten = torch.ones((scene.splats.num_splats, 3), dtype=dt, device=dev)

        order = torch.argsort(z_view, descending=True)
        px = torch.arange(w, dtype=dt, device=dev) + 0.5
        py = torch.arange(h, dtype=dt, device=dev) + 0.5
        gy, gx = torch.meshgrid(py, px, indexing="ij")

        accum = torch.zeros((3, h, w), dtype=dt, device=dev)
        for idx_t in order:
            i = int(idx_t.item())
            qm_abs = abs(float(projected.q_max[i].item()))
            if qm_abs <= 0.0:
                continue
            dx = gx - projected.centre[i, 0]
            dy = gy - projected.centre[i, 1]
            in_box = (torch.abs(dx) <= projected.extent[i, 0]) & (
                torch.abs(dy) <= projected.extent[i, 1]
            )
            q = (
                dx * dx * projected.inv_cov[i, 0]
                + 2.0 * dx * dy * projected.inv_cov[i, 1]
                + dy * dy * projected.inv_cov[i, 2]
            )
            valid = in_box & (q <= qm_abs)
            g_val = torch.where(
                valid,
                torch.exp(-0.5 * torch.clamp(q, max=80.0)) * projected.norm_coeff[i],
                torch.zeros_like(q),
            )
            fl_att = (projected.flux_prescaled[i] / s_exp) * atten[i]
            accum = accum + fl_att[:, None, None] * g_val[None, :, :]

        return (
            accum,
            float((accum * s_exp).max().detach().cpu()),
            torch.zeros((1, h, w), dtype=dt, device=dev),
        )

    def render(
        self,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        *,
        band_weights: torch.Tensor | None = None,
        lod_weights: torch.Tensor | None = None,
        dust_cfg: DustVolumeConfig | None = None,
    ) -> RenderResult:
        """Render ``scene`` into canonical pre-tonemap linear flux ``(3, H, W)`` (``nMgy/px``)."""
        del dust_cfg
        projected, z_view, _, k_ext_3 = self.project_splats(
            scene,
            camera,
            obs,
            band_weights=band_weights,
            lod_weights=lod_weights,
        )
        if self.backend == "webgpu_twin":
            img, peak, slab_taus = self._rasterise_3dgrt_front_to_back(
                scene,
                camera,
                obs,
                band_weights=band_weights,
                lod_weights=lod_weights,
                n_ray_substeps=1,
            )
        else:
            img, peak, slab_taus = self._rasterise_galaxygs_exact(
                projected, z_view, scene, camera, obs, k_ext_3
            )
        return RenderResult(
            image_linear=img,
            image_prescaled_fp16_max=peak,
            projected=projected,
            slab_taus_v=slab_taus,
        )

    def render_reference_slabs(
        self,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        *,
        n_slabs: int = 64,
    ) -> torch.Tensor:
        """Render a fine ray-substepped float32 reference ``(3, H, W)`` across inclinations."""
        has_prim_dust = bool(
            (scene.splats.is_dust_extinction & (scene.splats.u_spec[:, 2] > 1e-5)).any().item()
        )
        if has_prim_dust or scene.dust_volume is None:
            img, _, _ = self._rasterise_3dgrt_front_to_back(
                scene,
                camera,
                obs,
                n_ray_substeps=max(4, min(n_slabs // 8, 8)),
            )
            return img
        projected, z_view, sigma_z_view, k_ext_3 = self.project_splats(scene, camera, obs)
        img, _, _ = self._rasterise_legacy_slabs(
            projected, z_view, sigma_z_view, scene, camera, obs, k_ext_3, n_slabs=n_slabs
        )
        return img
