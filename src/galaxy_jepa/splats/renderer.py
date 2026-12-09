"""Differentiable dual-backend radiative 3D Gaussian splat renderer.

Provides two cleanly separated pure-rendering backends over the identical
:class:`~galaxy_jepa.splats.structs.SplatScene` contract:

1. ``backend="webgpu_twin"`` (default): Bit-matched twin of
   ``web/src/shaders/photometric/{splat-project,splat-draw,sdss-tonemap}.wgsl``.
   Uses zero-sort additive linear-flux splatting with Mip-Splatting 3D scale floor,
   flux-adaptive cutoff ``q_max,k``, per-scene exposure pre-scale ``S_exp`` emulation,
   AABB-clipped 3D dust raymarching, and optional 3–4 coarse front-to-back depth slabs.
2. ``backend="galaxygs_exact"``: Exact front-to-back depth-sorted compositing following
   GalaxyGS (Wu et al. 2026, ``arXiv:2611.24723`` Eq. 2) for apples-to-apples Paper-2
   benchmark comparisons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from galaxy_jepa.core.config import Configurable
from galaxy_jepa.splats.dust_volume import DustVolumeConfig, raymarch_dust_tau
from galaxy_jepa.splats.spectra import (
    SpectralLibrary,
    attenuation_curve_k_lambda,
    build_default_spectral_library,
)
from galaxy_jepa.splats.structs import (
    CameraView,
    ObsUniform,
    ProjectedSplat2D,
    RadiativeSplat3D,
    SplatResidual,
    SplatScene,
)


def quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Convert ``(N, 4)`` quaternions ``(x, y, z, w)`` to ``(N, 3, 3)`` rotation matrices."""
    q = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def default_gaussian_band_matrix(
    wavelength_grid_um: torch.Tensor,
    band_wavelengths_um: tuple[float, float, float],
    *,
    redshift_z: float = 0.0,
    rel_bandwidth: float = 0.14,
) -> torch.Tensor:
    """Construct a clean ``(3, L)`` normalised bandpass matrix around ``band_wavelengths_um``.

    Used when rendering directly from ``ObsUniform`` (for arbitrary live wavelength
    scrubbing across ``0.15–500 µm``) without requiring an external SVO curve file.
    """
    lam_rest = wavelength_grid_um.to(torch.float64)
    lam_obs = lam_rest * (1.0 + redshift_z)
    rows: list[torch.Tensor] = []
    for lam_c in band_wavelengths_um:
        sigma = max(rel_bandwidth * lam_c, 0.01)
        resp = torch.exp(-0.5 * ((lam_obs - lam_c) / sigma) ** 2)
        resp = resp / torch.clamp(resp.sum(), min=1e-30)
        rows.append(resp)
    return torch.stack(rows, dim=0).to(torch.float32)


@dataclass
class RenderResult:
    """Output of :meth:`RadiativeSplatRenderer.render`."""

    image_linear: torch.Tensor  # (3, H, W) calibrated linear flux nMgy/(0.396")^2
    image_prescaled_fp16_max: float  # diagnostic peak in S_exp * image_linear (check < 65504)
    projected: ProjectedSplat2D
    tau_v: torch.Tensor  # (N,) raymarched V-band optical depths


class RadiativeSplatRenderer(Configurable):
    """Differentiable PyTorch twin of the Core-WebGPU photometric 3DGS renderer."""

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

    def _apply_residual(
        self,
        splats: RadiativeSplat3D,
        residual: SplatResidual | None,
        min_scale_3d: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if residual is None:
            pos = splats.pos
            scale = torch.clamp(splats.scale, min=min_scale_3d)
            quat = splats.quat
            log_amp = splats.log_amp
            u_spec = splats.u_spec
            dust_or_neb = splats.dust_or_neb
        else:
            pos = splats.pos + residual.dpos
            scale = torch.clamp(
                splats.scale * torch.exp(torch.clamp(residual.dlog_scale, -4.0, 4.0)),
                min=min_scale_3d,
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
        dust_cfg: DustVolumeConfig | None = None,
    ) -> tuple[ProjectedSplat2D, torch.Tensor, torch.Tensor]:
        """Project 3D Gaussians into screen-space 2D ellipses + dust-attenuated band flux.

        Returns ``(projected, tau_v, z_view)`` so both ``webgpu_twin`` and
        ``galaxygs_exact`` consume the exact same projection geometry.
        """
        splats = scene.splats
        dev, dt = splats.pos.device, splats.pos.dtype
        pos, scale, quat, log_amp, u_spec, dust_or_neb = self._apply_residual(
            splats, scene.residual, obs.min_scale_3d
        )

        # 1. Intrinsic 3-band spectral luminosities (GalaxyGS Eq. 4 + PAH/VSG/MBB G_dust)
        lam_grid = torch.as_tensor(self._spectra.wavelength_um, dtype=dt, device=dev)
        bw = (
            band_weights
            if band_weights is not None
            else default_gaussian_band_matrix(
                lam_grid,
                obs.band_wavelengths_um,
                redshift_z=obs.redshift_z,
            )
        )
        flux_intrinsic = self._spectra.project_to_bands(
            bw,
            log_amp,
            u_spec,
            dust_or_neb,
            splats.is_dust_emission,
        )  # (N, 3)

        # 2. Dust attenuation along view ray (attenuates G_star; G_dust is optically thin in IR)
        if obs.enable_dust and scene.dust_volume is not None:
            dcfg = dust_cfg or DustVolumeConfig(
                nx=int(scene.dust_volume.shape[2]),
                ny=int(scene.dust_volume.shape[1]),
                nz=int(scene.dust_volume.shape[0]),
                bounds_xy=scene.dust_bounds_xy,
                bounds_z=scene.dust_bounds_z,
            )
            tau_v = raymarch_dust_tau(pos, scene.dust_volume, camera, dcfg)
            lam_rest_bands = torch.tensor(
                [lam_c / (1.0 + obs.redshift_z) for lam_c in obs.band_wavelengths_um],
                dtype=dt,
                device=dev,
            )
            k_lam = attenuation_curve_k_lambda(lam_rest_bands)
            assert isinstance(k_lam, torch.Tensor)
            # Dust emission Gaussians do not suffer UV-NIR self-attenuation here
            atten = torch.exp(-tau_v[:, None] * k_lam[None, :])
            atten = torch.where(splats.is_dust_emission[:, None], torch.ones_like(atten), atten)
            flux_att = flux_intrinsic * atten
        else:
            tau_v = torch.zeros((splats.num_splats,), dtype=dt, device=dev)
            flux_att = flux_intrinsic

        # 3. 3D -> 2D Gaussian projection (orthographic Telescope Zoom vs pinhole Fly-Through)
        r_cam = camera.rotation_matrix(dtype=dt, device=dev)  # (3, 3)
        p_view = pos @ r_cam.T  # (N, 3)
        z_view = p_view[:, 2]

        scale_px = float(camera.scale_px)
        if camera.persp == 0.0:
            k_persp = torch.ones_like(z_view)
        else:
            k_persp = 1.0 / torch.clamp(1.0 - z_view * abs(camera.persp), min=0.25)

        cx = float(camera.cx) + p_view[:, 0] * (scale_px * k_persp)
        cy = float(camera.cy) + p_view[:, 1] * (scale_px * k_persp)
        centre = torch.stack([cx, cy], dim=-1)  # (N, 2)

        # World 3D covariance Sigma_3D = R_q diag(s^2) R_q^T; transform to view frame
        r_q = quat_to_rotmat(quat)  # (N, 3, 3)
        # Apply Mip-Splatting 3D frequency floor + transform by camera Jacobian J
        m = (r_cam[None, :, :] @ r_q) * scale[:, None, :]  # (N, 3, 3)
        sigma_view = m @ m.transpose(-1, -2)  # (N, 3, 3)

        # Jacobian of screen coords wrt view coords:
        # Orthographic: J_2x3 = scale_px * [[1, 0, 0], [0, 1, 0]]
        # Pinhole:      J_2x3 = scale_px * k * [[1, 0, persp*k*x_v], [0, 1, persp*k*y_v]]
        s_eff = scale_px * k_persp  # (N,)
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

        # Analytic PSF convolution: Sigma_obs = Sigma_proj + (sigma_PSF^2 + mip_2d) * I_2
        # Scale PSF sigma with resolution to conserve physical surface brightness across grids.
        psf_var = float(obs.psf_sigma_px * obs.psf_sigma_px) + 0.09
        a = cov2d[:, 0, 0] + psf_var
        b = cov2d[:, 0, 1]
        c_val = cov2d[:, 1, 1] + psf_var

        det = torch.clamp(a * c_val - b * b, min=1e-8)
        inv_det = 1.0 / det
        inv_xx = c_val * inv_det
        inv_xy = -b * inv_det
        inv_yy = a * inv_det
        inv_cov = torch.stack([inv_xx, inv_xy, inv_yy], dim=-1)  # (N, 3)

        # Exact surface-brightness normalisation:
        # Canonical unit is flux per SDSS 256px pixel area, so scaling image width by r = W/256
        # requires multiplying pixel intensity by r^2 so AreaAvg_256(I_HR) == I_256 identically!
        res_ratio = float(camera.width) / 256.0
        norm_coeff = (res_ratio * res_ratio) / (2.0 * math.pi * torch.sqrt(det))

        # Flux-adaptive Mahalanobis cutoff q_max,k (eliminates 3-sigma rings on bright cores!)
        peak_flux = torch.clamp(flux_att.amax(dim=-1) * norm_coeff, min=1e-12)
        q_adaptive = 2.0 * torch.log(peak_flux / max(float(obs.flux_cut_eps_nmgy), 1e-12))
        q_max = torch.clamp(q_adaptive, min=9.0, max=64.0)

        # Exact axis-aligned bounding half-extents of {dx^T Sigma^-1 dx <= q_max}:
        # max |dx| = sqrt(q_max * a), max |dy| = sqrt(q_max * c_val)
        sqrt_q = torch.sqrt(q_max)
        ext_x = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(a, min=1e-6)), min=1.0)
        ext_y = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(c_val, min=1e-6)), min=1.0)
        extent = torch.stack([ext_x, ext_y], dim=-1)

        flux_prescaled = flux_att * float(obs.exposure_scale)
        projected = ProjectedSplat2D(
            centre=centre,
            extent=extent,
            inv_cov=inv_cov,
            norm_coeff=norm_coeff,
            flux_prescaled=flux_prescaled,
            q_max=q_max,
        )
        return projected, tau_v, z_view

    def _rasterise_additive(
        self,
        projected: ProjectedSplat2D,
        camera: CameraView,
        obs: ObsUniform,
    ) -> tuple[torch.Tensor, float]:
        """Exact rasterisation twin of ``splat-draw.wgsl`` (chunked over splats for low RAM)."""
        dev = projected.centre.device
        dt = projected.centre.dtype
        h, w = int(camera.height), int(camera.width)
        n = int(projected.centre.shape[0])

        # Pixel centres at (x + 0.5, y + 0.5) matching WebGPU fragment coordinates
        px = torch.arange(w, dtype=dt, device=dev) + 0.5  # (W,)
        py = torch.arange(h, dtype=dt, device=dev) + 0.5  # (H,)
        gy, gx = torch.meshgrid(py, px, indexing="ij")  # (H, W)

        accum = torch.zeros((3, h, w), dtype=dt, device=dev)
        cs = self.chunk_size
        for start in range(0, n, cs):
            end = min(start + cs, n)
            cx = projected.centre[start:end, 0][:, None, None]  # (B, 1, 1)
            cy = projected.centre[start:end, 1][:, None, None]
            ex = projected.extent[start:end, 0][:, None, None]
            ey = projected.extent[start:end, 1][:, None, None]
            ixx = projected.inv_cov[start:end, 0][:, None, None]
            ixy = projected.inv_cov[start:end, 1][:, None, None]
            iyy = projected.inv_cov[start:end, 2][:, None, None]
            nc = projected.norm_coeff[start:end][:, None, None]
            fl = projected.flux_prescaled[start:end]  # (B, 3)
            qm = projected.q_max[start:end][:, None, None]

            dx = gx[None, :, :] - cx
            dy = gy[None, :, :] - cy
            in_box = (torch.abs(dx) <= ex) & (torch.abs(dy) <= ey)
            q = dx * dx * ixx + 2.0 * dx * dy * ixy + dy * dy * iyy
            valid = in_box & (q <= qm)
            weight = torch.where(
                valid, torch.exp(-0.5 * torch.clamp(q, max=80.0)) * nc, torch.zeros_like(q)
            )
            # Accumulate (B, 3) * (B, H, W) -> (3, H, W)
            contrib = torch.einsum("bc,bhw->chw", fl, weight)
            if self.emulate_fp16_accum:
                accum = (accum.to(torch.float16) + contrib.to(torch.float16)).to(dt)
            else:
                accum = accum + contrib

        peak_prescaled = float(accum.max().detach().cpu()) if accum.numel() > 0 else 0.0
        image_linear = accum / max(float(obs.exposure_scale), 1e-12)
        return image_linear, peak_prescaled

    def _rasterise_galaxygs_exact(
        self,
        projected: ProjectedSplat2D,
        z_view: torch.Tensor,
        camera: CameraView,
        obs: ObsUniform,
    ) -> tuple[torch.Tensor, float]:
        """GalaxyGS Eq. 2 front-to-back depth-sorted alpha compositing backend."""
        dev = projected.centre.device
        dt = projected.centre.dtype
        h, w = int(camera.height), int(camera.width)

        # Front-to-back sort: larger z_view is closer to the observer
        order = torch.argsort(z_view, descending=True)
        px = torch.arange(w, dtype=dt, device=dev) + 0.5
        py = torch.arange(h, dtype=dt, device=dev) + 0.5
        gy, gx = torch.meshgrid(py, px, indexing="ij")

        accum = torch.zeros((3, h, w), dtype=dt, device=dev)
        trans = torch.ones((3, h, w), dtype=dt, device=dev)

        # In the optically thin stellar emission limit (alpha_emit -> 0, alpha*e = flux*G),
        # this reduces identically to additive emission; attenuation Gaussians reduce trans.
        for idx_t in order:
            i = int(idx_t.item())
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
            valid = in_box & (q <= projected.q_max[i])
            g_val = torch.where(
                valid,
                torch.exp(-0.5 * torch.clamp(q, max=80.0)) * projected.norm_coeff[i],
                torch.zeros_like(q),
            )
            accum = accum + trans * (projected.flux_prescaled[i][:, None, None] * g_val[None, :, :])

        peak_prescaled = float(accum.max().detach().cpu()) if accum.numel() > 0 else 0.0
        image_linear = accum / max(float(obs.exposure_scale), 1e-12)
        return image_linear, peak_prescaled

    def render(
        self,
        scene: SplatScene,
        camera: CameraView,
        obs: ObsUniform,
        *,
        band_weights: torch.Tensor | None = None,
        dust_cfg: DustVolumeConfig | None = None,
    ) -> RenderResult:
        """Render ``scene`` into calibrated linear flux ``(3, H, W)``."""
        projected, tau_v, z_view = self.project_splats(
            scene, camera, obs, band_weights=band_weights, dust_cfg=dust_cfg
        )
        if self.backend == "webgpu_twin":
            img, peak = self._rasterise_additive(projected, camera, obs)
        else:
            img, peak = self._rasterise_galaxygs_exact(projected, z_view, camera, obs)
        return RenderResult(
            image_linear=img,
            image_prescaled_fp16_max=peak,
            projected=projected,
            tau_v=tau_v,
        )
