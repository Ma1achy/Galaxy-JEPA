"""Differentiable 3D volumetric dust grid, slab raymarching, and point-to-observer raymarch.

Provides:
1. ``build_dust_volume``: Synthesises the ``(nz, ny, nx) = (32, 128, 128)`` 3D V-band
   extinction density grid with thin dust disc geometry, concave spiral shock lanes,
   quartic hooked leading-edge bar lanes, ring lanes, and 3-octave float32 ``pcg4d`` FBM
   clumping matching ``web/src/shaders/photometric/dust-volume.wgsl``.
2. ``raymarch_pixel_slab_taus``: Integrates V-band optical depth ``Δτ_{V,m}(y, x)`` per
   screen pixel across ``K`` shared camera view-depth slabs (used by both the 4-slab
   ``webgpu_twin`` renderer and the 64-slab float32 numerical reference).
3. ``raymarch_dust_tau`` / ``raymarch_dust_tau_dir``: Point-to-direction optical depth
   integrator used for 12-direction solid-angle dust energy balance and ``galaxygs_exact``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from galaxy_jepa.core.config import RunConfig
from galaxy_jepa.splats import _generated_config as profile
from galaxy_jepa.splats.noise import NOISE_SALT_DUST_3D, fbm3d
from galaxy_jepa.splats.structs import CameraView, compute_shared_view_depth_slabs


class DustVolumeConfig(RunConfig):
    """Geometry and resolution of the 3D volumetric dust density grid."""

    nx: int = profile.VOLUME_NX
    ny: int = profile.VOLUME_NY
    nz: int = profile.VOLUME_NZ
    bounds_xy: float = profile.VOLUME_BOUNDS_XY
    bounds_z: float = profile.VOLUME_BOUNDS_Z
    min_steps: int = profile.VOLUME_MIN_STEPS
    max_steps: int = profile.VOLUME_MAX_STEPS


def build_dust_volume(
    *,
    tau_face_on: float = 0.35,
    h_r_dust: float = 1.35,
    h_z_dust: float = 0.055,
    arms: int = 2,
    pitch_deg: float = 18.0,
    arm_strength: float = 0.45,
    bar: float = 0.0,
    bar_len: float = 0.9,
    bar_angle_rad: float = 0.0,
    ring: float = 0.0,
    ring_r: float = 1.1,
    clumpiness: float = 0.45,
    seed: int = 7,
    scaffold_only: bool = False,
    cfg: DustVolumeConfig | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Synthesise a 3D V-band dust optical-depth density volume ``(nz, ny, nx)``."""
    c = cfg or DustVolumeConfig()
    if tau_face_on <= 0.0:
        return torch.zeros((c.nz, c.ny, c.nx), dtype=dtype, device=device)

    xs = np.linspace(-c.bounds_xy, c.bounds_xy, c.nx, dtype=np.float32)
    ys = np.linspace(-c.bounds_xy, c.bounds_xy, c.ny, dtype=np.float32)
    zs = np.linspace(-c.bounds_z, c.bounds_z, c.nz, dtype=np.float32)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")  # (nz, ny, nx)

    r = np.sqrt(xx * xx + yy * yy + np.float32(1e-6))
    theta = np.arctan2(yy, xx)

    hz = max(float(h_z_dust), 0.018)
    hr = max(float(h_r_dust), 0.25)
    rho0 = float(tau_face_on) / (2.0 * hz)

    outer_taper = 1.0 / (1.0 + np.exp(-(3.8 - r) * 3.0))
    rho = (rho0 * np.exp(-r / hr) * np.exp(-np.abs(zz) / hz) * outer_taper).astype(np.float32)

    # Asymmetric concave-side spiral dust shock lanes
    if arms > 0 and arm_strength > 0.0:
        cot_pitch = 1.0 / math.tan(math.radians(max(min(float(pitch_deg), 65.0), 4.0)))
        r_safe = np.maximum(r, np.float32(0.25))
        r0_arm = max(0.85 * bar_len, 0.25) if bar > 0.15 else 0.25
        phase = float(arms) * (theta - cot_pitch * np.log(r_safe / r0_arm) + 0.14)
        wave = 0.5 * (1.0 + np.cos(phase))
        arm_ridge = np.power(wave, 6.0)
        r_in = max(0.75 * bar_len, 0.30) if bar > 0.15 else 0.30
        radial_gate = (1.0 / (1.0 + np.exp(-(r - r_in) * 6.0))) * (
            1.0 / (1.0 + np.exp(-(3.5 - r) * 2.5))
        )
        lane_z = np.exp(-np.abs(zz) / (0.60 * hz))
        rho = rho + (
            (1.65 * arm_strength * rho0)
            * arm_ridge
            * radial_gate
            * lane_z
            * np.exp(-r / (1.15 * hr))
        ).astype(np.float32)

    # Quartic hooked leading-edge bar shock lanes (inspired by Rosse ADR 0125, 0129)
    if bar > 0.15 and bar_len > 0.2:
        cb, sb = math.cos(bar_angle_rad), math.sin(bar_angle_rad)
        xb = xx * cb + yy * sb
        yb = -xx * sb + yy * cb
        u_bar = np.abs(xb) / max(bar_len, 1e-3)
        along = (1.0 / (1.0 + np.exp(-(0.96 - u_bar) * 14.0))) * (
            1.0 / (1.0 + np.exp(-(u_bar - 0.10) * 16.0))
        )
        sgn = np.where(xb >= 0.0, 1.0, -1.0)
        y_off = sgn * bar_len * (0.08 + 0.06 * u_bar * u_bar)
        # Follow quartic bar hook past u = 0.70
        uh = np.maximum(u_bar - 0.70, 0.0) / 0.30
        y_off = y_off + sgn * bar_len * (0.28 * (uh**4))
        w_lane = max(0.045 * bar_len, 0.025)
        across = np.exp(-0.5 * ((yb - y_off) / w_lane) ** 2)
        bar_z = np.exp(-np.abs(zz) / (0.55 * hz))
        rho = rho + ((1.25 * bar * rho0) * along * across * bar_z).astype(np.float32)

    # Resonance ring dust concentration
    if ring > 0.1 and ring_r > 0.2:
        ring_prof = np.exp(-0.5 * ((r - ring_r) / max(0.09 * ring_r, 0.04)) ** 2)
        ring_z = np.exp(-np.abs(zz) / (0.60 * hz))
        rho = rho + ((0.95 * ring * rho0) * ring_prof * ring_z).astype(np.float32)

    # 3-octave float32 pcg4d 3D FBM filamentary clumping (disabled in scaffold_only mode)
    if not scaffold_only and clumpiness > 0.0:
        n3 = fbm3d(
            xx * np.float32(2.4),
            yy * np.float32(2.4),
            zz * np.float32(8.0),
            seed=int(seed),
            salt=NOISE_SALT_DUST_3D,
            octaves=3,
        )
        mod = (n3 - np.float32(0.48)) * np.float32(2.4)
        rho = rho * np.clip(1.0 + float(clumpiness) * mod, 0.20, 2.60).astype(np.float32)

    return torch.as_tensor(np.maximum(rho, 0.0), dtype=dtype, device=device)


def pack_dust_volume_rgba16f(dust_vol: torch.Tensor) -> np.ndarray:
    """Pack ``(32, 128, 128)`` dust grid into Core-WebGPU ``(8, 128, 128, 4)`` float16."""
    arr = dust_vol.detach().cpu().numpy().astype(np.float16)
    nz, ny, nx = arr.shape
    if nz % 4 != 0:
        raise ValueError(f"nz must be divisible by 4 for rgba16float packing, got {nz}")
    return np.ascontiguousarray(arr.reshape(nz // 4, 4, ny, nx).transpose(0, 2, 3, 1))


def _sample_dust_trilinear(
    pts_gal: torch.Tensor,
    dust_volume: torch.Tensor,
    bounds_xy: float,
    bounds_z: float,
) -> torch.Tensor:
    """Trilinear lookup on ``(nz, ny, nx)`` returning 0 strictly outside the dust AABB."""
    orig_shape = pts_gal.shape[:-1]
    p = pts_gal.reshape(-1, 3)
    inside = (
        (torch.abs(p[:, 0]) <= bounds_xy)
        & (torch.abs(p[:, 1]) <= bounds_xy)
        & (torch.abs(p[:, 2]) <= bounds_z)
    )
    gx = p[:, 0] / bounds_xy
    gy = p[:, 1] / bounds_xy
    gz = p[:, 2] / bounds_z
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, 1, -1, 3)
    vol5 = dust_volume.unsqueeze(0).unsqueeze(0)
    sampled = F.grid_sample(
        vol5,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(-1)
    sampled = torch.where(inside, sampled, torch.zeros_like(sampled))
    return sampled.view(orig_shape)


def raymarch_pixel_slab_taus(
    dust_volume: torch.Tensor,
    camera: CameraView,
    *,
    n_slabs: int = 4,
    steps_per_slab: int = 10,
    bounds_xy: float = 4.5,
    bounds_z: float = 0.6,
) -> torch.Tensor:
    """Integrate V-band optical depth ``Δτ_{V,m}(y, x)`` across ``n_slabs`` view-depth slabs.

    Matches ``web/src/shaders/photometric/radiative-compose.wgsl`` when ``n_slabs = 4``,
    and provides the ``n_slabs = 64`` numerical reference when benchmarking slab count.

    Returns:
        ``(n_slabs, H, W)`` non-negative V-band optical depths ordered front-to-back
        (``m = 0`` closest to observer -> ``m = n_slabs - 1`` farthest from observer).
    """
    dev, dt = dust_volume.device, dust_volume.dtype
    h, w = int(camera.height), int(camera.width)
    s0, s4, _, _ = compute_shared_view_depth_slabs(camera, bounds_xy=bounds_xy, bounds_z=bounds_z)
    dz_slab = (s0 - s4) / float(n_slabs)

    px = torch.arange(w, dtype=dt, device=dev) + 0.5
    py = torch.arange(h, dtype=dt, device=dev) + 0.5
    gy, gx = torch.meshgrid(py, px, indexing="ij")  # (H, W)
    dx_scr = gx - float(camera.cx)
    dy_scr = gy - float(camera.cy)
    scale_px = max(float(camera.scale_px), 1e-6)
    persp_abs = abs(float(camera.persp))

    xv0 = dx_scr / scale_px
    yv0 = dy_scr / scale_px
    orig_v = torch.stack([xv0, yv0, torch.zeros_like(xv0)], dim=-1)
    dir_v = torch.stack([-persp_abs * xv0, -persp_abs * yv0, torch.ones_like(xv0)], dim=-1)
    dl_fac = torch.sqrt(1.0 + dir_v[..., 0] * dir_v[..., 0] + dir_v[..., 1] * dir_v[..., 1])

    r_cam = camera.rotation_matrix(dtype=dt, device=dev)  # (3, 3)
    pan = torch.tensor(camera.pan_gal, dtype=dt, device=dev)
    orig_gal = pan[None, None, :] + torch.matmul(orig_v, r_cam)
    dir_gal = torch.matmul(dir_v, r_cam)

    # Clip each pixel's ray parameter zv to the exact 3D dust AABB [-bxy, bxy]^2 x [-bz, bz]
    t_min = torch.full((h, w), float(s4), dtype=dt, device=dev)
    t_max = torch.full((h, w), float(s0), dtype=dt, device=dev)
    for ax_i, b_lim in enumerate((float(bounds_xy), float(bounds_xy), float(bounds_z))):
        o_ax = orig_gal[..., ax_i]
        d_ax = dir_gal[..., ax_i]
        parallel = torch.abs(d_ax) < 1e-7
        safe_d = torch.where(parallel, torch.ones_like(d_ax), d_ax)
        t1 = (-b_lim - o_ax) / safe_d
        t2 = (b_lim - o_ax) / safe_d
        lo_ax = torch.minimum(t1, t2)
        hi_ax = torch.maximum(t1, t2)
        miss_parallel = parallel & (torch.abs(o_ax) > b_lim)
        t_min = torch.where(parallel, t_min, torch.maximum(t_min, lo_ax))
        t_max = torch.where(parallel, t_max, torch.minimum(t_max, hi_ax))
        t_max = torch.where(miss_parallel, t_min - 1.0, t_max)

    n_steps = max(steps_per_slab, 1)
    taus = torch.zeros((n_slabs, h, w), dtype=dt, device=dev)
    for m in range(n_slabs):
        z_top = s0 - float(m) * dz_slab
        z_bot = z_top - dz_slab
        seg_lo = torch.clamp(t_min, min=z_bot)
        seg_hi = torch.clamp(t_max, max=z_top)
        seg_len = torch.clamp(seg_hi - seg_lo, min=0.0)
        if float(seg_len.max().item()) <= 1e-7:
            continue
        dz_sub = seg_len / float(n_steps)
        slab_acc = torch.zeros((h, w), dtype=dt, device=dev)
        for q in range(n_steps):
            zv = seg_hi - (float(q) + 0.5) * dz_sub
            p_gal = orig_gal + zv[..., None] * dir_gal
            rho = _sample_dust_trilinear(p_gal, dust_volume, bounds_xy, bounds_z)
            slab_acc = slab_acc + rho * (dz_sub * dl_fac)
        taus[m] = torch.where(
            seg_len > 1e-7, torch.clamp(slab_acc, min=0.0), torch.zeros_like(slab_acc)
        )

    return taus


def raymarch_dust_tau_dir(
    pos_galaxy: torch.Tensor,
    dust_volume: torch.Tensor,
    ray_dir_galaxy: torch.Tensor,
    cfg: DustVolumeConfig | None = None,
) -> torch.Tensor:
    """Integrate V-band optical depth ``τ_V`` from ``pos_galaxy`` along ``ray_dir_galaxy``."""
    c = cfg or DustVolumeConfig()
    dev, dt = pos_galaxy.device, pos_galaxy.dtype
    n = int(pos_galaxy.shape[0])
    if n == 0:
        return torch.zeros((0,), dtype=dt, device=dev)

    ray_dir = ray_dir_galaxy.to(dtype=dt, device=dev)
    ray_dir = ray_dir / torch.clamp(torch.linalg.norm(ray_dir), min=1e-8)

    b_min = torch.tensor([-c.bounds_xy, -c.bounds_xy, -c.bounds_z], dtype=dt, device=dev)
    b_max = torch.tensor([c.bounds_xy, c.bounds_xy, c.bounds_z], dtype=dt, device=dev)

    inv_d = torch.where(
        torch.abs(ray_dir) > 1e-7,
        1.0 / torch.where(torch.abs(ray_dir) > 1e-7, ray_dir, torch.ones_like(ray_dir)),
        torch.full_like(ray_dir, 1e12),
    )
    t1 = (b_min[None, :] - pos_galaxy) * inv_d[None, :]
    t2 = (b_max[None, :] - pos_galaxy) * inv_d[None, :]
    t_near = torch.minimum(t1, t2).amax(dim=-1)
    t_far = torch.maximum(t1, t2).amin(dim=-1)

    t_start = torch.clamp(t_near, min=0.0)
    t_end = torch.clamp(t_far, min=0.0)
    ray_len = torch.clamp(t_end - t_start, min=0.0)

    n_steps = c.min_steps
    dt_step = ray_len / float(n_steps)
    s_idx = (torch.arange(n_steps, dtype=dt, device=dev) + 0.5) / float(n_steps)
    t_samples = t_start[:, None] + ray_len[:, None] * s_idx[None, :]
    pts = pos_galaxy[:, None, :] + t_samples[:, :, None] * ray_dir[None, None, :]
    rho = _sample_dust_trilinear(pts, dust_volume, c.bounds_xy, c.bounds_z)
    return torch.clamp(rho.sum(dim=-1) * dt_step, min=0.0)


def raymarch_dust_tau(
    pos_galaxy: torch.Tensor,
    dust_volume: torch.Tensor,
    camera: CameraView,
    cfg: DustVolumeConfig | None = None,
) -> torch.Tensor:
    """Integrate V-band optical depth ``τ_V`` from each 3D splat centre towards the camera."""
    r_cam = camera.rotation_matrix(dtype=pos_galaxy.dtype, device=pos_galaxy.device)
    return raymarch_dust_tau_dir(pos_galaxy, dust_volume, r_cam[2, :], cfg=cfg)
