"""Differentiable 3D volumetric dust grid & AABB-clipped raymarch.

Replaces Rosse's four ink-mode dust culls (``dustTau`` binary deletion, ``inclKeep``
double-counting, 2D screen-space lane carving, and circular ``V.dust`` holes) with one
physically consistent 3D optical-depth density field ``ρ_dust(x, y, z)``:

* Grid dimensions: ``(D, H, W) = (32, 128, 128)`` (``1 MB`` in FP16), packable into a
  100% Core-WebGPU-valid ``128 × 128 × 8`` ``rgba16float`` 3D storage texture (4 Z slices
  per texel — zero optional WebGPU extensions required).
* Raymarch: clips each stellar splat's view ray against the dust slab AABB
  ``|x|, |y| <= bounds_xy, |z| <= bounds_z`` and integrates with adaptive step size
  ``Δl <= 1.0`` voxel (``24–48`` steps along grazing edge-on rays) so thin dust lanes
  never alias or strobe across ``incl = 75° → 90°``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from galaxy_jepa.core.config import RunConfig
from galaxy_jepa.splats.structs import CameraView


class DustVolumeConfig(RunConfig):
    """Geometry and resolution of the 3D volumetric dust density grid."""

    nx: int = 128
    ny: int = 128
    nz: int = 32
    bounds_xy: float = 4.5  # galaxy disc scale lengths
    bounds_z: float = 0.6  # galaxy disc scale lengths
    min_steps: int = 24
    max_steps: int = 48


def build_dust_volume(
    *,
    tau_face_on: float = 0.35,
    h_r_dust: float = 1.4,
    h_z_dust: float = 0.08,
    arms: int = 2,
    pitch_deg: float = 18.0,
    arm_strength: float = 0.45,
    bar: float = 0.0,
    bar_len: float = 0.9,
    bar_angle_rad: float = 0.0,
    clumpiness: float = 0.25,
    scaffold_only: bool = False,
    cfg: DustVolumeConfig | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Synthesise a smooth + spiral/bar shock-lane 3D dust extinction density volume.

    The returned tensor has shape ``(nz, ny, nx)`` in units of V-band optical depth per
    unit galaxy scale length, normalised so a vertical ray at ``(x=0, y=0)`` integrates
    to ``tau_face_on`` for the smooth disc component.
    """
    c = cfg or DustVolumeConfig()
    if tau_face_on <= 0.0:
        return torch.zeros((c.nz, c.ny, c.nx), dtype=dtype, device=device)

    xs = torch.linspace(-c.bounds_xy, c.bounds_xy, c.nx, dtype=dtype, device=device)
    ys = torch.linspace(-c.bounds_xy, c.bounds_xy, c.ny, dtype=dtype, device=device)
    zs = torch.linspace(-c.bounds_z, c.bounds_z, c.nz, dtype=dtype, device=device)
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")  # (nz, ny, nx)

    r = torch.sqrt(xx * xx + yy * yy + 1e-6)
    theta = torch.atan2(yy, xx)

    # Smooth exponential disc in R and sech^2 / exponential vertically (integral over z = 2*h_z)
    hz = max(h_z_dust, 0.02)
    hr = max(h_r_dust, 0.25)
    # Central density rho_0 = tau_face_on / (2 * hz) so vertical integral equals tau_face_on
    rho_smooth = (tau_face_on / (2.0 * hz)) * torch.exp(-r / hr) * torch.exp(-torch.abs(zz) / hz)

    # Smooth outer truncation matching Rosse discAuto (3.5 -> 4.5 scale lengths)
    outer_taper = torch.sigmoid((3.8 - r) * 3.0)
    rho = rho_smooth * outer_taper

    # Volumetric concave-side spiral shock lanes (dust lanes sit slightly inside stellar arm ridge)
    if arms > 0 and arm_strength > 0.0:
        cot_pitch = 1.0 / math.tan(math.radians(max(min(pitch_deg, 65.0), 4.0)))
        r_safe = torch.clamp(r, min=0.25)
        # Concave inner-edge phase offset (~0.18 rad upstream of stellar arm)
        phase = float(arms) * (theta - cot_pitch * torch.log(r_safe) - 0.18)
        # Narrow filamentary ridge along concave edge, concentrated in thin dust midplane
        arm_ridge = torch.pow(0.5 * (1.0 + torch.cos(phase)), 4.0)
        radial_gate = torch.sigmoid((r - 0.35) * 6.0) * torch.sigmoid((3.4 - r) * 2.5)
        lane_z = torch.exp(-torch.abs(zz) / (0.65 * hz))
        rho = rho + (
            1.35 * arm_strength * (tau_face_on / (2.0 * hz))
        ) * arm_ridge * radial_gate * lane_z * torch.exp(-r / (1.15 * hr))

    # Leading-edge bar dust lanes (Rosse ADR 0125/0129 straight shock lanes offset along bar)
    if bar > 0.15 and bar_len > 0.2:
        cb, sb = math.cos(bar_angle_rad), math.sin(bar_angle_rad)
        xb = xx * cb + yy * sb
        yb = -xx * sb + yy * cb
        # Two opposite leading-edge lanes offset by +-0.12*bar_len
        along = torch.sigmoid((bar_len - torch.abs(xb)) * 8.0) * torch.sigmoid(
            (torch.abs(xb) - 0.12) * 12.0
        )
        y_off = 0.11 * bar_len * torch.sign(xb + 1e-5)
        across = torch.exp(-0.5 * ((yb - y_off) / max(0.055 * bar_len, 0.03)) ** 2)
        bar_z = torch.exp(-torch.abs(zz) / (0.6 * hz))
        rho = rho + (0.9 * bar * (tau_face_on / (2.0 * hz))) * along * across * bar_z

    # Gentle deterministic trigonometric clumping (disabled in scaffold_only mode!)
    if not scaffold_only and clumpiness > 0.0:
        mod = 0.5 * torch.sin(4.7 * xx + 2.3 * yy + 9.0 * zz) * torch.cos(
            3.9 * yy - 5.1 * xx - 7.0 * zz
        ) + 0.35 * torch.sin(9.3 * xx - 8.1 * yy)
        rho = rho * torch.clamp(1.0 + clumpiness * mod, min=0.25, max=2.2)

    return torch.clamp(rho, min=0.0)


def pack_dust_volume_rgba16f(dust_vol: torch.Tensor) -> np.ndarray:
    """Pack ``(32, 128, 128)`` dust grid into Core-WebGPU ``(8, 128, 128, 4)`` float16.

    Packs 4 consecutive Z slices into RGBA channels of a ``128 × 128 × 8``
    ``rgba16float`` 3D texture (valid Core WebGPU ``STORAGE_BINDING`` without
    ``texture-formats-tier1``).
    """
    arr = dust_vol.detach().cpu().numpy().astype(np.float16)
    nz, ny, nx = arr.shape
    if nz % 4 != 0:
        raise ValueError(f"nz must be divisible by 4 for rgba16float packing, got {nz}")
    return np.ascontiguousarray(arr.reshape(nz // 4, 4, ny, nx).transpose(0, 2, 3, 1))


def raymarch_dust_tau(
    pos_galaxy: torch.Tensor,
    dust_volume: torch.Tensor,
    camera: CameraView,
    cfg: DustVolumeConfig | None = None,
) -> torch.Tensor:
    """Integrate V-band optical depth ``τ_V`` from each 3D splat towards the observer.

    Clips the ray ``p(t) = pos_galaxy + t * d_obs`` (``t >= 0``) against the dust AABB
    ``[-bounds_xy, +bounds_xy]^2 × [-bounds_z, +bounds_z]`` and integrates via trilinear
    sampling with adaptive step count in ``[min_steps, max_steps]``.

    Args:
        pos_galaxy: ``(N, 3)`` splat centres in galaxy frame.
        dust_volume: ``(nz, ny, nx)`` V-band extinction density per unit length.
        camera: active :class:`CameraView` defining view direction.
    Returns:
        ``(N,)`` non-negative V-band optical depth ``τ_V`` along the line of sight.
    """
    c = cfg or DustVolumeConfig()
    dev, dt = pos_galaxy.device, pos_galaxy.dtype
    n = pos_galaxy.shape[0]
    if n == 0:
        return torch.zeros((0,), dtype=dt, device=dev)

    # View-frame +z points towards the observer; map (0, 0, +1) back to galaxy frame.
    # Because rot_fwd includes winding on x, R_cam^T * (0, 0, 1) is the exact unit direction
    # in galaxy coordinates that increases view depth z_view!
    r_cam = camera.rotation_matrix(dtype=dt, device=dev)
    ray_dir = r_cam[2, :]  # (3,) unit vector (winding^2 = 1 so rows are orthonormal!)
    ray_dir = ray_dir / torch.clamp(torch.linalg.norm(ray_dir), min=1e-8)

    b_min = torch.tensor([-c.bounds_xy, -c.bounds_xy, -c.bounds_z], dtype=dt, device=dev)
    b_max = torch.tensor([c.bounds_xy, c.bounds_xy, c.bounds_z], dtype=dt, device=dev)

    # Slab intersection in galaxy frame (safe against near-zero ray components)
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

    # Choose step count so median active step size <= 1 voxel, clamped to [min_steps, max_steps]
    voxel_xy = (2.0 * c.bounds_xy) / max(c.nx - 1, 1)
    voxel_z = (2.0 * c.bounds_z) / max(c.nz - 1, 1)
    voxel_eff = float(
        1.0
        / math.sqrt(
            (float(ray_dir[0]) ** 2 + float(ray_dir[1]) ** 2) / (voxel_xy**2)
            + (float(ray_dir[2]) ** 2) / (voxel_z**2)
            + 1e-12
        )
    )
    max_len = float(ray_len.max().detach().cpu()) if n > 0 else 0.0
    n_steps = max(c.min_steps, min(c.max_steps, int(math.ceil(max_len / max(voxel_eff, 1e-4)))))

    # Midpoint rule along each ray segment [t_start, t_end]
    u = (torch.arange(n_steps, dtype=dt, device=dev) + 0.5) / float(n_steps)  # (S,)
    t_vals = t_start[:, None] + ray_len[:, None] * u[None, :]  # (N, S)
    pts = pos_galaxy[:, None, :] + t_vals[:, :, None] * ray_dir[None, None, :]  # (N, S, 3)

    # Normalise to [-1, 1] for F.grid_sample (grid layout: x, y, z matching W, H, D)
    gx = pts[:, :, 0] / c.bounds_xy
    gy = pts[:, :, 1] / c.bounds_xy
    gz = pts[:, :, 2] / c.bounds_z
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, n, n_steps, 3)

    vol = dust_volume.to(dtype=dt, device=dev).view(1, 1, c.nz, c.ny, c.nx)
    sampled = F.grid_sample(
        vol,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(n, n_steps)

    dt_step = ray_len / float(n_steps)
    tau = sampled.sum(dim=-1) * dt_step
    return torch.clamp(tau, min=0.0)
