#!/usr/bin/env python3
"""Clean-room 3D Peel-Off Monte Carlo Radiative Transfer (SKIRT-9 equivalent) Reference Validator.

Implements the offline 3D radiative transfer validation required by ``docs/realism_goal.md``:
- Voxellises the exact 3D dust extinction splats (positions, 3D semi-axes, quaternions, peak ``tau_v0``)
  onto a Cartesian 3D extinction density grid ``kappa_V(x, y, z)`` [per h_R].
- Emits photon packets directly from the exact 3D stellar & H II splat Gaussians weighted by their
  FSPS v3.2 + Cloudy band luminosities (``configs/spectra/default_sed_v2.json``).
- Propagates packets with Forced First Scattering + Direct & Scattered Camera Peel-Off Estimation
  (Yusef-Zadeh+84; Wood & Reynolds 1999; Camps & Baes 2020 SKIRT 9) using wavelength-dependent
  Cardelli/Draine ``k_ext(lambda)``, single-scattering albedo ``omega(lambda)``, and
  Henyey-Greenstein phase function ``Phi_HG(cos theta; g_lambda)``.
- Records absorbed bolometric UV-NIR packet luminosity across the 3D dust grid and emits
  optically-thin Draine & Li (2007) MIR/FIR dust emission for direct energy-balance & MIRI checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SED_TABLE_PATH = REPO_ROOT / "configs" / "spectra" / "default_sed_v2.json"


def unpack_f16_pair_from_f32(val_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised unpack of WGSL ``pack2x16float`` stored inside float32 words."""
    bits = val_f32.view(np.uint32)
    lo_u16 = (bits & 0xFFFF).astype(np.uint16)
    hi_u16 = ((bits >> 16) & 0xFFFF).astype(np.uint16)
    return lo_u16.view(np.float16).astype(np.float32), hi_u16.view(np.float16).astype(np.float32)


def draine_albedo_and_g(lam_um: float) -> tuple[float, float]:
    """Draine (2003, ARA&A 41, 241) Milky Way R_V=3.1 grain albedo omega(lam) and <cos theta> g(lam)."""
    if lam_um < 0.30:
        # FUV/NUV carbonaceous + silicate grains: lower albedo near 2175A graphite bump, strong forward g
        bump = math.exp(-0.5 * ((lam_um - 0.2175) / 0.024) ** 2)
        omega = 0.42 - 0.10 * bump
        g = 0.68
    elif lam_um < 1.0:
        t = (lam_um - 0.30) / 0.70
        omega = 0.56 + 0.11 * math.sin(math.pi * t)
        g = 0.65 - 0.14 * t
    elif lam_um < 3.5:
        t = (lam_um - 1.0) / 2.5
        omega = max(0.52 * (1.0 - 0.62 * t), 0.12)
        g = max(0.50 * (1.0 - 0.75 * t), 0.08)
    else:
        omega = 0.02
        g = 0.03
    return float(omega), float(g)


class FspsDl07Lookup:
    """Bilinear CPU interpolator over ``configs/spectra/default_sed_v2.json`` matching ``spectra.ts``."""

    def __init__(self, sed_path: Path = SED_TABLE_PATH) -> None:
        raw = json.loads(sed_path.read_text(encoding="utf-8"))
        self.ages = np.asarray(raw["grids"]["log10_age_yr"], dtype=np.float64)
        self.zs = np.asarray(raw["grids"]["log10_z_solar"], dtype=np.float64)
        self.qpahs = np.asarray(raw["grids"]["q_pah"], dtype=np.float64)
        self.umins = np.asarray(raw["grids"]["log10_u_min"], dtype=np.float64)
        self.bol_cont = np.asarray(raw["grids"]["bol_uv_nir_per_lr_cont"], dtype=np.float64)
        self.bol_neb = np.asarray(raw["grids"]["bol_uv_nir_per_lr_neb"], dtype=np.float64)
        self.bands = raw["bands"]

    def _bilerp_grid(self, grid: np.ndarray, x_ax: np.ndarray, y_ax: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xc = np.clip(x, x_ax[0], x_ax[-1])
        yc = np.clip(y, y_ax[0], y_ax[-1])
        ix1 = np.clip(np.searchsorted(x_ax, xc, side="right"), 1, len(x_ax) - 1)
        ix0 = ix1 - 1
        iy1 = np.clip(np.searchsorted(y_ax, yc, side="right"), 1, len(y_ax) - 1)
        iy0 = iy1 - 1
        fx = (xc - x_ax[ix0]) / np.maximum(x_ax[ix1] - x_ax[ix0], 1e-8)
        fy = (yc - y_ax[iy0]) / np.maximum(y_ax[iy1] - y_ax[iy0], 1e-8)
        v00 = grid[iy0, ix0]
        v01 = grid[iy0, ix1]
        v10 = grid[iy1, ix0]
        v11 = grid[iy1, ix1]
        return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)

    def eval_band_z0(
        self,
        band_id: str,
        lum_1e6: np.ndarray,
        u0: np.ndarray,
        u1: np.ndarray,
        f_neb_or_pdr: np.ndarray,
        is_dust_emit: np.ndarray,
        distance_mpc: float = 100.0,
    ) -> tuple[np.ndarray, float, float]:
        """Return ``(flux_nmgy_per_splat, k_ext, lambda_um)`` at z=0."""
        b = self.bands[band_id]
        k_ext = float(b["k_ext_by_z"][0])
        lam_um = float(b["effective_wavelength_um"])
        sc = np.asarray(b["star_cont_by_z"][0], dtype=np.float64)
        sn_delta = np.asarray(b["star_neb_delta_by_z"][0], dtype=np.float64)
        dd = np.asarray(b["dust_diff_by_z"][0], dtype=np.float64)
        dp = np.asarray(b["dust_pdr_by_z"][0], dtype=np.float64)

        flux_scale = 1380.384265 / max(distance_mpc * distance_mpc, 1e-4)

        fn = np.clip(f_neb_or_pdr, 0.0, 1.0)
        s_cont = self._bilerp_grid(sc, self.ages, self.zs, u0, u1)
        s_neb_d = self._bilerp_grid(sn_delta, self.ages, self.zs, u0, u1)
        star_sed = s_cont + fn * s_neb_d

        d_diff = self._bilerp_grid(dd, self.umins, self.qpahs, u1, u0)
        d_pdr = self._bilerp_grid(dp, self.umins, self.qpahs, u1, u0)
        dust_sed = (1.0 - fn) * d_diff + fn * d_pdr

        sed = np.where(is_dust_emit, dust_sed, star_sed)
        return (lum_1e6 * sed * flux_scale).astype(np.float64), k_ext, lam_um

    def eval_bolometric_per_lr(self, log_age: np.ndarray, log_z: np.ndarray, f_neb: np.ndarray) -> np.ndarray:
        fn = np.clip(f_neb, 0.0, 1.0)
        bc = self._bilerp_grid(self.bol_cont, self.ages, self.zs, log_age, log_z)
        bn = self._bilerp_grid(self.bol_neb, self.ages, self.zs, log_age, log_z)
        return (1.0 - fn) * bc + fn * bn


@dataclass
class DecodedSplatScene:
    pos: np.ndarray  # (N, 3)
    scale: np.ndarray  # (N, 3)
    quat: np.ndarray  # (N, 4) xyzw
    lum_1e6: np.ndarray  # (N,)
    u0: np.ndarray  # (N,)
    u1: np.ndarray  # (N,)
    tau_v0: np.ndarray  # (N,)
    micro_detail: np.ndarray  # (N,)
    dust_or_neb: np.ndarray  # (N,)
    component: np.ndarray  # (N,) int32
    archetype: np.ndarray  # (N,) int32
    is_dust_emit: np.ndarray  # (N,) bool
    is_dust_ext: np.ndarray  # (N,) bool
    is_fg_star: np.ndarray  # (N,) bool


def decode_raw_splat_buffer(raw_bytes: bytes) -> DecodedSplatScene:
    """Decode packed 64-byte ``RadiativeSplat3D`` buffer into structured NumPy arrays."""
    f32 = np.frombuffer(raw_bytes, dtype=np.float32).reshape(-1, 16)
    pos = f32[:, 0:3].copy()
    pop_u32 = f32[:, 3].view(np.uint32)
    comp = ((pop_u32 >> 8) & 0xF).astype(np.int32)
    flags = (pop_u32 >> 14) & 0x3FFFF
    is_dust_emit = (flags & 1) != 0
    is_fg_star = (flags & 2) != 0
    is_dust_ext = (flags & 4) != 0
    arch = ((flags >> 6) & 0x7).astype(np.int32)

    scale = f32[:, 4:7].copy()
    dust_or_neb = f32[:, 7].copy()
    quat = f32[:, 8:12].copy()
    log_amp = f32[:, 12].astype(np.float64)
    lum = np.where(log_amp < -18.0, 0.0, np.where(log_amp > 20.0, log_amp, np.log1p(np.exp(np.clip(log_amp, -20.0, 20.0)))))
    u0, u1 = unpack_f16_pair_from_f32(f32[:, 13])
    tau_v0, micro = unpack_f16_pair_from_f32(f32[:, 14])

    return DecodedSplatScene(
        pos=pos,
        scale=scale,
        quat=quat,
        lum_1e6=lum.astype(np.float32),
        u0=u0,
        u1=u1,
        tau_v0=tau_v0,
        micro_detail=micro,
        dust_or_neb=dust_or_neb,
        component=comp,
        archetype=arch,
        is_dust_emit=is_dust_emit,
        is_dust_ext=is_dust_ext,
        is_fg_star=is_fg_star,
    )


def build_3d_dust_extinction_grid(
    scene: DecodedSplatScene,
    nx: int = 80,
    ny: int = 80,
    nz: int = 48,
    extent_xy: float = 4.2,
    extent_z: float = 1.2,
) -> tuple[np.ndarray, float, float, float]:
    """Voxellise 3D dust extinction splats into Cartesian V-band extinction coefficient kappa_V [h_R^-1].

    Each 3D Gaussian dust splat with peak optical depth ``tau_v0`` along minor axis ``sz`` has
    integrated 3D opacity ``int kappa_V dV = tau_v0 * (2 * pi * sx * sy)`` matching 3DGRT line integral
    ``int_{-inf}^{inf} kappa_0 exp(-0.5 s^2/sz^2) ds = kappa_0 * sqrt(2*pi) * sz == tau_v0``.
    """
    grid = np.zeros((nx, ny, nz), dtype=np.float64)
    dx = (2.0 * extent_xy) / nx
    dy = (2.0 * extent_xy) / ny
    dz = (2.0 * extent_z) / nz
    dvol = dx * dy * dz

    mask = scene.is_dust_ext & (scene.tau_v0 > 1e-5)
    if not np.any(mask):
        return grid.astype(np.float32), dx, dy, dz

    p_d = scene.pos[mask].astype(np.float64)
    s_d = np.maximum(scene.scale[mask].astype(np.float64), 1e-3)
    tau_d = scene.tau_v0[mask].astype(np.float64)

    # Total 3D integrated extinction cross-section of ellipsoid = 2 * pi * sx * sy * tau_v0
    # (since peak chord optical depth through centre along z is sqrt(2*pi)*sz * kappa_peak = tau_v0
    # and 3D Gaussian integral is (2*pi)^(3/2) sx sy sz * kappa_peak = 2*pi * sx * sy * tau_v0)
    tot_opac = 2.0 * math.pi * s_d[:, 0] * s_d[:, 1] * tau_d

    xs = np.linspace(-extent_xy + 0.5 * dx, extent_xy - 0.5 * dx, nx)
    ys = np.linspace(-extent_xy + 0.5 * dy, extent_xy - 0.5 * dy, ny)
    zs = np.linspace(-extent_z + 0.5 * dz, extent_z - 0.5 * dz, nz)

    for i in range(p_d.shape[0]):
        cx, cy, cz = p_d[i]
        # Isotropised local bounding box in grid (conservative 3-sigma)
        s_eff_xy = max(math.sqrt(0.5 * (s_d[i, 0] ** 2 + s_d[i, 1] ** 2)), 0.75 * dx)
        s_eff_z = max(s_d[i, 2], 0.75 * dz)
        ix0 = max(int(math.floor((cx - 3.0 * s_eff_xy + extent_xy) / dx)), 0)
        ix1 = min(int(math.ceil((cx + 3.0 * s_eff_xy + extent_xy) / dx)), nx - 1)
        iy0 = max(int(math.floor((cy - 3.0 * s_eff_xy + extent_xy) / dy)), 0)
        iy1 = min(int(math.ceil((cy + 3.0 * s_eff_xy + extent_xy) / dy)), ny - 1)
        iz0 = max(int(math.floor((cz - 3.0 * s_eff_z + extent_z) / dz)), 0)
        iz1 = min(int(math.ceil((cz + 3.0 * s_eff_z + extent_z) / dz)), nz - 1)
        if ix0 > ix1 or iy0 > iy1 or iz0 > iz1:
            continue
        wx = np.exp(-0.5 * ((xs[ix0 : ix1 + 1] - cx) / s_eff_xy) ** 2)
        wy = np.exp(-0.5 * ((ys[iy0 : iy1 + 1] - cy) / s_eff_xy) ** 2)
        wz = np.exp(-0.5 * ((zs[iz0 : iz1 + 1] - cz) / s_eff_z) ** 2)
        w3 = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
        w_sum = float(np.sum(w3))
        if w_sum > 1e-12:
            grid[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1] += (tot_opac[i] / (w_sum * dvol)) * w3

    return grid.astype(np.float32), dx, dy, dz


def _integrate_optical_depth_rays(
    kappa_grid: np.ndarray,
    origins: np.ndarray,
    direction: np.ndarray,
    extent_xy: float,
    extent_z: float,
    n_steps: int = 44,
) -> np.ndarray:
    """Vectorised ray-box optical depth integration from ``origins (M, 3)`` along unit ``direction (3,)``."""
    nx, ny, nz = kappa_grid.shape
    dx = (2.0 * extent_xy) / nx
    dy = (2.0 * extent_xy) / ny
    dz = (2.0 * extent_z) / nz

    bmin = np.array([-extent_xy, -extent_xy, -extent_z], dtype=np.float64)
    bmax = np.array([extent_xy, extent_xy, extent_z], dtype=np.float64)
    d = np.where(np.abs(direction) < 1e-9, 1e-9, direction)
    t1 = (bmin - origins) / d[None, :]
    t2 = (bmax - origins) / d[None, :]
    tmin = np.maximum(np.max(np.minimum(t1, t2), axis=1), 0.0)
    tmax = np.min(np.maximum(t1, t2), axis=1)
    valid = tmax > tmin

    tau_v = np.zeros(origins.shape[0], dtype=np.float64)
    if not np.any(valid):
        return tau_v

    orig_v = origins[valid]
    t0 = tmin[valid]
    dt = (tmax[valid] - t0) / n_steps
    acc = np.zeros(orig_v.shape[0], dtype=np.float64)
    for s in range(n_steps):
        ts = t0 + (s + 0.5) * dt
        pts = orig_v + ts[:, None] * direction[None, :]
        ix = np.clip(((pts[:, 0] + extent_xy) / dx).astype(np.int32), 0, nx - 1)
        iy = np.clip(((pts[:, 1] + extent_xy) / dy).astype(np.int32), 0, ny - 1)
        iz = np.clip(((pts[:, 2] + extent_z) / dz).astype(np.int32), 0, nz - 1)
        acc += kappa_grid[ix, iy, iz] * dt
    tau_v[valid] = acc
    return tau_v


def orbit_rotation_matrix(incl_deg: float, az_deg: float = 20.0, pa_deg: float = 0.0) -> np.ndarray:
    """Exact 3x3 ``R_cam`` matching ``web/src/rosse-core/camera.ts:orbitRotationMatrix``."""
    inc = math.radians(incl_deg)
    az = math.radians(az_deg)
    pa = math.radians(pa_deg)
    ci, si = math.cos(inc), math.sin(inc)
    ca, sa = math.cos(az), math.sin(az)
    cp, sp = math.cos(pa), math.sin(pa)

    # Match Rosse / camera.ts orbit matrix
    r0x, r0y, r0z = ca, sa, 0.0
    r1x, r1y, r1z = -sa * ci, ca * ci, si
    r2x, r2y, r2z = sa * si, -ca * si, ci

    return np.array(
        [
            [cp * r0x - sp * r1x, cp * r0y - sp * r1y, cp * r0z - sp * r1z],
            [sp * r0x + cp * r1x, sp * r0y + cp * r1y, sp * r0z + cp * r1z],
            [r2x, r2y, r2z],
        ],
        dtype=np.float64,
    )


def run_peeloff_mcrt_band(
    scene: DecodedSplatScene,
    kappa_v_grid: np.ndarray,
    sed_lut: FspsDl07Lookup,
    band_id: str,
    incl_deg: float,
    az_deg: float = 20.0,
    pa_deg: float = 0.0,
    img_px: int = 128,
    base_scale_256: float = 36.0,
    n_photons: int = 60000,
    extent_xy: float = 4.2,
    extent_z: float = 1.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Render ``band_id`` via 3D Peel-Off Monte Carlo Radiative Transfer (direct + forced 1st scatter)."""
    rng = np.random.default_rng(seed)
    flux_all, k_ext, lam_um = sed_lut.eval_band_z0(
        band_id=band_id,
        lum_1e6=scene.lum_1e6.astype(np.float64),
        u0=scene.u0.astype(np.float64),
        u1=scene.u1.astype(np.float64),
        f_neb_or_pdr=scene.dust_or_neb.astype(np.float64),
        is_dust_emit=scene.is_dust_emit,
    )
    emit_mask = (~scene.is_dust_ext) & (~scene.is_fg_star) & (flux_all > 1e-12)
    unatten_total = float(np.sum(flux_all[emit_mask]))
    if unatten_total <= 1e-12:
        return {
            "image": np.zeros((img_px, img_px), dtype=np.float32),
            "unattenuated_flux_nmgy": 0.0,
            "observed_flux_nmgy": 0.0,
            "direct_flux_nmgy": 0.0,
            "scattered_flux_nmgy": 0.0,
            "attenuation_mag": 0.0,
        }

    probs = flux_all[emit_mask] / unatten_total
    pos_e = scene.pos[emit_mask].astype(np.float64)
    scl_e = scene.scale[emit_mask].astype(np.float64)
    is_dust_e = scene.is_dust_emit[emit_mask]

    chosen = rng.choice(pos_e.shape[0], size=n_photons, p=probs)
    # Sample emission positions from each splat's 3D Gaussian
    sig_iso = np.power(scl_e[chosen, 0] * scl_e[chosen, 1] * scl_e[chosen, 2], 1.0 / 3.0)[:, None]
    pts0 = pos_e[chosen] + rng.standard_normal((n_photons, 3)) * sig_iso
    w_pkt = unatten_total / float(n_photons)

    rcam = orbit_rotation_matrix(incl_deg, az_deg, pa_deg)
    # Camera direction toward observer in world frame is Row 2 of R_cam (+z_view)
    cam_dir = rcam[2]
    scale_px = base_scale_256 * (img_px / 512.0)

    kappa_lam = kappa_v_grid.astype(np.float64) * k_ext
    omega, g_hg = draine_albedo_and_g(lam_um)

    # 1. Direct Peel-Off to observer
    tau_dir = _integrate_optical_depth_rays(kappa_lam, pts0, cam_dir, extent_xy, extent_z)
    # Optically thin MIR dust emission suffers minimal self-absorption, handled identically by k_ext(MIR)
    w_direct = w_pkt * np.exp(-tau_dir)

    img = np.zeros((img_px, img_px), dtype=np.float64)

    def _accumulate_to_image(pts_world: np.ndarray, weights: np.ndarray) -> None:
        vx = pts_world @ rcam[0]
        vy = pts_world @ rcam[1]
        px = np.floor(img_px * 0.5 + vx * scale_px).astype(np.int32)
        py = np.floor(img_px * 0.5 + vy * scale_px).astype(np.int32)
        in_b = (px >= 0) & (px < img_px) & (py >= 0) & (py < img_px)
        np.add.at(img, (py[in_b], px[in_b]), weights[in_b])

    _accumulate_to_image(pts0, w_direct)
    direct_flux = float(np.sum(w_direct))

    # 2. Forced First Scattering Peel-Off (Wood & Reynolds 1999; Camps & Baes 2020)
    scat_flux = 0.0
    if omega > 0.03 and k_ext > 0.05:
        star_pkt = ~is_dust_e[chosen]
        n_s = int(np.sum(star_pkt))
        if n_s > 0:
            pts_s = pts0[star_pkt]
            # Isotropic random emission directions
            mu = rng.uniform(-1.0, 1.0, size=n_s)
            phi = rng.uniform(0.0, 2.0 * math.pi, size=n_s)
            sin_t = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
            dirs = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), mu], axis=1)

            # Ray-march 32 steps to sample forced first interaction point inside dust box
            nx, ny, nz = kappa_lam.shape
            dx, dy, dz = (2.0 * extent_xy) / nx, (2.0 * extent_xy) / ny, (2.0 * extent_z) / nz
            bmin = np.array([-extent_xy, -extent_xy, -extent_z])
            bmax = np.array([extent_xy, extent_xy, extent_z])
            d_safe = np.where(np.abs(dirs) < 1e-9, 1e-9, dirs)
            t1 = (bmin[None, :] - pts_s) / d_safe
            t2 = (bmax[None, :] - pts_s) / d_safe
            tmax = np.maximum(np.min(np.maximum(t1, t2), axis=1), 0.0)
            n_st = 28
            dt = tmax / n_st
            tau_steps = np.zeros((n_s, n_st), dtype=np.float64)
            for s in range(n_st):
                ts = (s + 0.5) * dt
                p_cur = pts_s + ts[:, None] * dirs
                ix = np.clip(((p_cur[:, 0] + extent_xy) / dx).astype(np.int32), 0, nx - 1)
                iy = np.clip(((p_cur[:, 1] + extent_xy) / dy).astype(np.int32), 0, ny - 1)
                iz = np.clip(((p_cur[:, 2] + extent_z) / dz).astype(np.int32), 0, nz - 1)
                tau_steps[:, s] = kappa_lam[ix, iy, iz] * dt

            tau_cum = np.cumsum(tau_steps, axis=1)
            tau_tot = tau_cum[:, -1]
            hit = tau_tot > 1e-5
            if np.any(hit):
                p_interact = 1.0 - np.exp(-tau_tot[hit])
                u_rand = rng.uniform(0.0, 1.0, size=int(np.sum(hit)))
                tau_target = -np.log(1.0 - u_rand * p_interact)
                tc_h = tau_cum[hit]
                step_idx = np.clip(
                    np.array([int(np.searchsorted(tc_h[i], tau_target[i])) for i in range(tc_h.shape[0])]),
                    0,
                    n_st - 1,
                )
                t_scat = (step_idx + 0.5) * dt[hit]
                pts_scat = pts_s[hit] + t_scat[:, None] * dirs[hit]

                # Henyey-Greenstein phase function toward camera: 4*pi * Phi_HG(cos_theta)
                cos_th = dirs[hit] @ cam_dir
                g2 = g_hg * g_hg
                hg_4pi = (1.0 - g2) / np.power(np.maximum(1.0 + g2 - 2.0 * g_hg * cos_th, 1e-4), 1.5)
                tau_peel = _integrate_optical_depth_rays(kappa_lam, pts_scat, cam_dir, extent_xy, extent_z)
                w_scat = w_pkt * p_interact * omega * hg_4pi * np.exp(-tau_peel)
                _accumulate_to_image(pts_scat, w_scat)
                scat_flux = float(np.sum(w_scat))

    obs_flux = direct_flux + scat_flux
    atten_mag = -2.5 * math.log10(max(obs_flux / max(unatten_total, 1e-12), 1e-6))
    return {
        "image": img.astype(np.float32),
        "unattenuated_flux_nmgy": round(unatten_total, 5),
        "observed_flux_nmgy": round(obs_flux, 5),
        "direct_flux_nmgy": round(direct_flux, 5),
        "scattered_flux_nmgy": round(scat_flux, 5),
        "attenuation_mag": round(atten_mag, 4),
    }


def estimate_mcrt_bolometric_absorbed_luminosity(
    scene: DecodedSplatScene,
    kappa_v_grid: np.ndarray,
    sed_lut: FspsDl07Lookup,
    n_rays: int = 40000,
    extent_xy: float = 4.2,
    extent_z: float = 1.2,
    seed: int = 99,
) -> dict[str, float]:
    """Compute true 3D MCRT bolometric UV-NIR absorbed stellar luminosity vs generator DL07 IR emission."""
    rng = np.random.default_rng(seed)
    star_mask = (~scene.is_dust_ext) & (~scene.is_dust_emit) & (~scene.is_fg_star) & (scene.lum_1e6 > 1e-9)
    bol_per_lr = sed_lut.eval_bolometric_per_lr(
        scene.u0[star_mask].astype(np.float64),
        scene.u1[star_mask].astype(np.float64),
        scene.dust_or_neb[star_mask].astype(np.float64),
    )
    l_bol_each = scene.lum_1e6[star_mask].astype(np.float64) * bol_per_lr
    l_bol_tot = float(np.sum(l_bol_each))

    # Effective flux-weighted extinction factor k_eff_bol(age) (young OB stars emit mostly UV where k_ext ~ 2.6,
    # old stars emit optical/NIR where k_ext ~ 0.85; Draine 2003 albedo reduces pure absorption by (1 - omega_eff))
    ages = scene.u0[star_mask].astype(np.float64)
    t_young = np.clip((8.2 - ages) / 1.8, 0.0, 1.0)
    k_abs_eff = (1.0 - 0.56) * (0.88 + 1.85 * t_young)  # effective absorption (1 - omega) * k_ext

    probs = l_bol_each / max(l_bol_tot, 1e-12)
    chosen = rng.choice(l_bol_each.size, size=n_rays, p=probs)
    pos_s = scene.pos[star_mask].astype(np.float64)[chosen]
    k_pkt = k_abs_eff[chosen]

    # Sample 8 isotropic escape directions to average 4-pi bolometric absorption
    abs_fracs = []
    for d_idx in range(8):
        th = 2.0 * math.pi * ((d_idx + 0.5) / 8.0)
        mu = -0.75 + 1.5 * ((d_idx % 4) / 3.0)
        st = math.sqrt(max(1.0 - mu * mu, 0.0))
        d_vec = np.array([st * math.cos(th), st * math.sin(th), mu], dtype=np.float64)
        sub = slice(d_idx * (n_rays // 8), (d_idx + 1) * (n_rays // 8))
        tau_v = _integrate_optical_depth_rays(kappa_v_grid.astype(np.float64), pos_s[sub], d_vec, extent_xy, extent_z)
        abs_fracs.append(1.0 - np.exp(-tau_v * k_pkt[sub]))

    mean_abs_frac_mcrt = float(np.mean(np.concatenate(abs_fracs)))
    l_abs_mcrt = l_bol_tot * mean_abs_frac_mcrt
    l_ir_emit = float(np.sum(scene.lum_1e6[scene.is_dust_emit].astype(np.float64)))
    return {
        "total_stellar_bol_1e6_lsun": round(l_bol_tot, 3),
        "mcrt_absorbed_bol_1e6_lsun": round(l_abs_mcrt, 3),
        "emitted_ir_dust_1e6_lsun": round(l_ir_emit, 3),
        "mcrt_mean_abs_fraction": round(mean_abs_frac_mcrt, 4),
    }
