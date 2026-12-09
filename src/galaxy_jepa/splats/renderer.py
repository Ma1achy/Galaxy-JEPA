"""Differentiable dual-backend radiative 3D Gaussian splat renderer.

Provides two pure-rendering backends over :class:`~galaxy_jepa.splats.structs.SplatScene`:

1. ``backend="webgpu_twin"`` (default): Twin of the Core-WebGPU pipeline
   ``splat-project.wgsl`` -> ``splat-draw.wgsl`` (4 × ``rgba16float`` MRT) ->
   ``radiative-compose.wgsl``. Implements the shared-view-depth 4-slab homogeneous-slab
   radiative approximation using the shared ``erf_approx_f32`` polynomial, physical
   FSPS v3.2 + Draine & Li (2007) 2D bilinear ``BandLutBuffer`` lookup, and optional
   ``emulate_fp16_accum=True`` matching ``rgba16float`` blend precision.
   Also provides :meth:`RadiativeSplatRenderer.render_reference_slabs` (default ``n_slabs=64``
   in ``float32``) to quantify the 4-slab approximation error across inclinations.
2. ``backend="galaxygs_exact"``: Front-to-back depth-sorted compositing following GalaxyGS
   (Wu et al. 2026, ``arXiv:2611.24723`` Eq. 2) for Paper-2 benchmarking.

Canonical outputs are always pre-tonemap linear band flux images (``nMgy / px``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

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


def _slab_self_atten(tau: torch.Tensor) -> torch.Tensor:
    return torch.where(
        tau < 1e-3,
        1.0 - 0.5 * tau + (tau * tau) / 6.0,
        (1.0 - torch.exp(-torch.clamp(tau, max=80.0))) / torch.clamp(tau, min=1e-6),
    )


def _upper_tail_gauss(
    plane_z: torch.Tensor | float, mu_z: torch.Tensor, sigma_z: torch.Tensor
) -> torch.Tensor:
    u = (plane_z - mu_z) / (1.41421356237 * torch.clamp(sigma_z, min=1e-4))
    return 0.5 * (1.0 - erf_approx_f32(u))


@dataclass
class RenderResult:
    """Canonical linear output of :meth:`RadiativeSplatRenderer.render`."""

    image_linear: torch.Tensor  # (3, H, W) canonical pre-tonemap linear flux (nMgy / px)
    image_prescaled_fp16_max: float
    projected: ProjectedSplat2D
    slab_taus_v: torch.Tensor  # (K_slabs, H, W) per-pixel slab V-band optical depths


class RadiativeSplatRenderer(Configurable):
    """Differentiable PyTorch twin of the Core-WebGPU 4-slab radiative 3DGS renderer."""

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
        lod_weights: torch.Tensor | None = None,
    ) -> tuple[ProjectedSplat2D, torch.Tensor, torch.Tensor, tuple[float, float, float]]:
        """Project 3D Gaussians into screen-space 2D ellipses + 4-slab view-depth weights.

        Returns ``(projected, z_view, sigma_z_view, k_ext_3)``.
        """
        splats = scene.splats
        dev, dt = splats.pos.device, splats.pos.dtype
        pos, scale, quat, log_amp, u_spec, dust_or_neb = self._apply_residual(
            splats, scene.residual, obs.min_scale_3d
        )

        # 1. Observed unattenuated 3-band fluxes (nMgy) via shared FSPS v3.2 + DL07 2D bilinear LUT
        custom_bw = band_weights.detach().cpu().numpy() if band_weights is not None else None
        lut_np, k_ext_3 = self._spectra.compile_band_lut(
            obs.band_names,
            obs.band_wavelengths_um,
            distance_mpc=obs.distance_mpc,
            redshift_z=obs.redshift_z,
            custom_band_weights=custom_bw,
        )
        flux_obs = self._spectra.evaluate_lut_torch(
            lut_np,
            log_amp,
            u_spec,
            dust_or_neb,
            splats.is_dust_emission,
            quantise_fp16_coords=True,
        )  # (N, 3)

        if lod_weights is not None:
            flux_obs = flux_obs * lod_weights.to(dtype=dt, device=dev)[:, None]

        if obs.provenance_filter >= 0:
            keep = (splats.provenance == int(obs.provenance_filter)).to(dt)[:, None]
            flux_obs = flux_obs * keep

        # 2. 3D -> 2D Gaussian projection (with camera pan target)
        r_cam = camera.rotation_matrix(dtype=dt, device=dev)
        pan = torch.tensor(camera.pan_gal, dtype=dt, device=dev)
        p_view = (pos - pan[None, :]) @ r_cam.T
        z_view = p_view[:, 2]

        scale_px = float(camera.scale_px)
        if camera.persp == 0.0:
            k_persp = torch.ones_like(z_view)
        else:
            k_persp = 1.0 / torch.clamp(1.0 - z_view * abs(camera.persp), min=0.25)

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

        # Canonical mode (present_mode == 0) uses sub-pixel anti-aliasing floor 0.09 only.
        disp_psf = float(obs.psf_sigma_px) if int(obs.present_mode) == 1 else 0.0
        psf_var = disp_psf * disp_psf + 0.09
        a = cov2d[:, 0, 0] + psf_var
        b = cov2d[:, 0, 1]
        c_val = cov2d[:, 1, 1] + psf_var

        det = torch.clamp(a * c_val - b * b, min=1e-8)
        inv_det = 1.0 / det
        inv_cov = torch.stack([c_val * inv_det, -b * inv_det, a * inv_det], dim=-1)

        res_ratio = float(camera.width) / 256.0
        norm_coeff = (res_ratio * res_ratio) / (2.0 * math.pi * torch.sqrt(det))

        peak_flux = torch.clamp(flux_obs.amax(dim=-1) * norm_coeff, min=1e-12)
        q_adaptive = 2.0 * torch.log(peak_flux / max(float(obs.flux_cut_eps_nmgy), 1e-12))
        q_max_pos = torch.clamp(q_adaptive, min=9.0, max=64.0)

        sqrt_q = torch.sqrt(q_max_pos)
        ext_x = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(a, min=1e-6)), min=1.0)
        ext_y = torch.clamp(sqrt_q * torch.sqrt(torch.clamp(c_val, min=1e-6)), min=1.0)
        extent = torch.stack([ext_x, ext_y], dim=-1)

        # Zero out filtered/zero-weight splats cleanly
        active = flux_obs.amax(dim=-1) > 0.0
        extent = torch.where(active[:, None], extent, torch.zeros_like(extent))

        # Shared per-view camera-depth 4-slab telescoping weights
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

    def _rasterise_slabs(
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
        emulate_fp16: bool | None = None,
    ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """Rasterise into ``n_slabs`` shared view-depth slabs + homogeneous-slab dust transfer."""
        dev = projected.centre.device
        dt = projected.centre.dtype
        h, w = int(camera.height), int(camera.width)
        use_fp16 = self.emulate_fp16_accum if emulate_fp16 is None else emulate_fp16

        if n_slabs == 4:
            slab_w_all = projected.slab_weights  # (N, 4)
        else:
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

        cs = self.chunk_size
        tile_sz = 64
        qm_all_1d = torch.abs(projected.q_max).detach()
        cx_all_1d = projected.centre[:, 0].detach()
        cy_all_1d = projected.centre[:, 1].detach()
        ex_all_1d = projected.extent[:, 0].detach()
        ey_all_1d = projected.extent[:, 1].detach()

        slab_rows: list[torch.Tensor] = []
        fg_rows: list[torch.Tensor] = []
        for y0 in range(0, h, tile_sz):
            y1 = min(y0 + tile_sz, h)
            th = y1 - y0
            slab_cols: list[torch.Tensor] = []
            fg_cols: list[torch.Tensor] = []
            for x0 in range(0, w, tile_sz):
                x1 = min(x0 + tile_sz, w)
                tw = x1 - x0
                tile_slabs = torch.zeros((n_slabs, 3, th, tw), dtype=dt, device=dev)
                tile_fg = torch.zeros((3, th, tw), dtype=dt, device=dev)

                hit_mask = (
                    (qm_all_1d > 0.0)
                    & (ex_all_1d > 0.0)
                    & (cx_all_1d + ex_all_1d >= float(x0))
                    & (cx_all_1d - ex_all_1d <= float(x1))
                    & (cy_all_1d + ey_all_1d >= float(y0))
                    & (cy_all_1d - ey_all_1d <= float(y1))
                )
                active_ids = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
                n_act = int(active_ids.numel())
                if n_act > 0:
                    gx_t = gx[y0:y1, x0:x1]
                    gy_t = gy[y0:y1, x0:x1]
                    for start in range(0, n_act, cs):
                        ids = active_ids[start : min(start + cs, n_act)]
                        qm_signed = projected.q_max[ids]
                        qm_abs = torch.abs(qm_signed)[:, None, None]
                        cx = projected.centre[ids, 0][:, None, None]
                        cy = projected.centre[ids, 1][:, None, None]
                        ex = projected.extent[ids, 0][:, None, None]
                        ey = projected.extent[ids, 1][:, None, None]
                        ixx = projected.inv_cov[ids, 0][:, None, None]
                        ixy = projected.inv_cov[ids, 1][:, None, None]
                        iyy = projected.inv_cov[ids, 2][:, None, None]
                        nc = projected.norm_coeff[ids][:, None, None]
                        fl = projected.flux_prescaled[ids]
                        sw = slab_w_all[ids]

                        dx = gx_t[None, :, :] - cx
                        dy = gy_t[None, :, :] - cy
                        in_box = (ex > 0.0) & (torch.abs(dx) <= ex) & (torch.abs(dy) <= ey)
                        q = dx * dx * ixx + 2.0 * dx * dy * ixy + dy * dy * iyy
                        valid = in_box & (q <= qm_abs) & (qm_abs > 0.0)
                        g_val = torch.where(
                            valid,
                            torch.exp(-0.5 * torch.clamp(q, max=80.0)) * nc,
                            torch.zeros_like(q),
                        )

                        is_fg = (qm_signed < 0.0).to(dt)[:, None]
                        fl_gal = fl * (1.0 - is_fg)
                        fl_fg = fl * is_fg

                        fl_slabs = fl_gal[:, None, :] * sw[:, :, None]
                        contrib_slabs = torch.einsum("bkc,bhw->kchw", fl_slabs, g_val)
                        contrib_fg = torch.einsum("bc,bhw->chw", fl_fg, g_val)

                        if use_fp16:
                            raw_s = tile_slabs + contrib_slabs
                            fp16_s = (
                                tile_slabs.to(torch.float16) + contrib_slabs.to(torch.float16)
                            ).to(dt)
                            tile_slabs = raw_s + (fp16_s - raw_s).detach()
                            raw_fg = tile_fg + contrib_fg
                            fp16_fg = (tile_fg.to(torch.float16) + contrib_fg.to(torch.float16)).to(
                                dt
                            )
                            tile_fg = raw_fg + (fp16_fg - raw_fg).detach()
                        else:
                            tile_slabs = tile_slabs + contrib_slabs
                            tile_fg = tile_fg + contrib_fg

                slab_cols.append(tile_slabs)
                fg_cols.append(tile_fg)
            slab_rows.append(torch.cat(slab_cols, dim=-1))
            fg_rows.append(torch.cat(fg_cols, dim=-1))

        slabs_accum = (
            torch.cat(slab_rows, dim=-2)
            if slab_rows
            else torch.zeros((n_slabs, 3, h, w), dtype=dt, device=dev)
        )
        fg_accum = (
            torch.cat(fg_rows, dim=-2) if fg_rows else torch.zeros((3, h, w), dtype=dt, device=dev)
        )

        peak_prescaled = float(
            max(
                float(slabs_accum.max().detach().cpu()) if slabs_accum.numel() > 0 else 0.0,
                float(fg_accum.max().detach().cpu()) if fg_accum.numel() > 0 else 0.0,
            )
        )
        s_exp = max(float(obs.exposure_scale), 1e-12)
        e_slabs = torch.clamp(slabs_accum / s_exp, min=0.0)  # (K, 3, H, W)
        fg_lin = torch.clamp(fg_accum / s_exp, min=0.0)

        if obs.enable_dust and scene.dust_volume is not None:
            steps_per = max(
                1, int(obs.dust_steps_per_slab) if n_slabs == 4 else max(2, 64 // n_slabs)
            )
            dtau_v = raymarch_pixel_slab_taus(
                scene.dust_volume,
                camera,
                n_slabs=n_slabs,
                steps_per_slab=steps_per,
                bounds_xy=scene.dust_bounds_xy,
                bounds_z=scene.dust_bounds_z,
            )  # (K, H, W)
        else:
            dtau_v = torch.zeros((n_slabs, h, w), dtype=dt, device=dev)

        k_vec = torch.tensor(k_ext_3, dtype=dt, device=dev).view(1, 3, 1, 1)
        dtau_c = dtau_v[:, None, :, :] * k_vec  # (K, 3, H, W)
        cum_before = torch.cumsum(dtau_c, dim=0) - dtau_c
        trans_before = torch.exp(-torch.clamp(cum_before, max=80.0))
        phi = _slab_self_atten(dtau_c)
        image_linear = (trans_before * e_slabs * phi).sum(dim=0) + fg_lin
        return image_linear, peak_prescaled, dtau_v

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
        del dust_cfg  # dust bounds live on scene.{dust_bounds_xy, dust_bounds_z}
        projected, z_view, sigma_z_view, k_ext_3 = self.project_splats(
            scene,
            camera,
            obs,
            band_weights=band_weights,
            lod_weights=lod_weights,
        )
        if self.backend == "webgpu_twin":
            img, peak, slab_taus = self._rasterise_slabs(
                projected, z_view, sigma_z_view, scene, camera, obs, k_ext_3, n_slabs=4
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
        """Render a high-slab-count float32 reference ``(3, H, W)`` to benchmark 4-slab error."""
        projected, z_view, sigma_z_view, k_ext_3 = self.project_splats(scene, camera, obs)
        img, _, _ = self._rasterise_slabs(
            projected,
            z_view,
            sigma_z_view,
            scene,
            camera,
            obs,
            k_ext_3,
            n_slabs=n_slabs,
            emulate_fp16=False,
        )
        return img
