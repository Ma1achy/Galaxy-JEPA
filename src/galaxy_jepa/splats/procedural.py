"""Configurable 3D photometric procedural galaxy splat generator (Stage S0 v2).

Implements:
1. Equal-mass 3D Prugniel–Simien Sérsic bulges with local number-density-scaled Gaussian
   smoothing radii (eliminating double-counted central concentration and pinpoint spikes).
2. Spatial spiral density-wave sampling with ``arm_mean(R)`` normalisation (preserving
   exponential azimuthally averaged radial profiles), per-arm variation, secondary spurs,
   and spiral-tangent quaternion alignment with ``1 / m`` transverse arm-width scaling.
3. Quartic hooked bar ends, bar-tip ansae, and inner/outer resonance rings.
4. Hierarchical star-forming complexes (Pareto sub-splat clusters with H II cores and
   dispersed OB associations) replacing 1D beads-on-a-string knots.
5. Importance-sampled Draine & Li (2007) ``G_dust`` emission splats satisfying global
   12-direction absorbed-to-IR energy balance (``sum L_IR == L_{*,abs}``).
6. Foreground Milky Way PSF/masking test stars (``n_fg_stars``).

All tunable heuristic constants live in ``splats/configs/procedural_defaults.yaml``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml  # type: ignore[import-untyped]

from galaxy_jepa.core.config import RunConfig
from galaxy_jepa.data.metadata import GZ2_CONDITIONS
from galaxy_jepa.splats import _generated_config as profile
from galaxy_jepa.splats.dust_volume import (
    DustVolumeConfig,
    build_dust_volume,
    raymarch_dust_tau_dir,
)
from galaxy_jepa.splats.noise import NOISE_SALT_FLOCC, NOISE_SALT_RING, vnoise2d
from galaxy_jepa.splats.spectra import (
    attenuation_curve_k_lambda,
    build_default_spectral_library,
)
from galaxy_jepa.splats.structs import (
    STREAM_PHOTO_DUST,
    STREAM_PHOTO_FGSTARS,
    STREAM_PHOTO_KNOTS,
    STREAM_PHOTO_STELLAR,
    STREAM_PHOTO_VARIATION,
    RadiativeSplat3D,
    SplatArchetype,
    SplatComponent,
    SplatProvenance,
    SplatResidual,
    SplatScene,
    pack_splat_flags,
    rand_f32,
    rand_f32_vec,
)

# Rosse CLS_* identifiers preserved for splats-to-samples compatibility
CLS_OLD: int = 0
CLS_YOUNG: int = 1
CLS_KNOT: int = 2
CLS_DUST: int = 3
CLS_FGSTAR: int = 4

# 12 icosahedral unit vectors for 4-pi solid-angle dust absorption quadrature
_PHI_ICO = (1.0 + math.sqrt(5.0)) * 0.5
_ICO_RAW = np.array(
    [
        [-1, _PHI_ICO, 0],
        [1, _PHI_ICO, 0],
        [-1, -_PHI_ICO, 0],
        [1, -_PHI_ICO, 0],
        [0, -1, _PHI_ICO],
        [0, 1, _PHI_ICO],
        [0, -1, -_PHI_ICO],
        [0, 1, -_PHI_ICO],
        [_PHI_ICO, 0, -1],
        [_PHI_ICO, 0, 1],
        [-_PHI_ICO, 0, -1],
        [-_PHI_ICO, 0, 1],
    ],
    dtype=np.float32,
)
ICOSAHEDRAL_DIRS_12: np.ndarray = _ICO_RAW / np.linalg.norm(_ICO_RAW, axis=-1, keepdims=True)


@functools.lru_cache(maxsize=2)
def load_procedural_defaults(path: Path | None = None) -> dict[str, Any]:
    """Load ``splats/configs/procedural_defaults.yaml``."""
    if path is None:
        path = Path(__file__).with_name("configs") / "procedural_defaults.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid procedural_defaults.yaml at {path}")
    return raw


class ProceduralGalaxyParams(RunConfig):
    """Intrinsic photometric 3D galaxy parameters."""

    seed: int = profile.GALAXY_SEED
    n_stellar: int = profile.GALAXY_N_STELLAR
    n_dust_emit: int = profile.GALAXY_N_DUST_EMIT
    n_fg_stars: int = profile.GALAXY_N_FG_STARS
    # Macro morphology
    bulge: float = profile.GALAXY_BULGE
    bulge_size: float = profile.GALAXY_BULGE_SIZE
    bulge_flat: float = profile.GALAXY_BULGE_FLAT
    sersic_n: float = profile.GALAXY_SERSIC_N
    thick: float = profile.GALAXY_THICK
    halo: float = profile.GALAXY_HALO
    arms: int = profile.GALAXY_ARMS
    pitch_deg: float = profile.GALAXY_PITCH_DEG
    arm_strength: float = profile.GALAXY_ARM_STRENGTH
    arm_width: float = profile.GALAXY_ARM_WIDTH
    flocc: float = profile.GALAXY_FLOCC
    bar: float = profile.GALAXY_BAR
    bar_len: float = profile.GALAXY_BAR_LEN
    bar_angle_deg: float = profile.GALAXY_BAR_ANGLE_DEG
    ring: float = profile.GALAXY_RING
    ring_r: float = profile.GALAXY_RING_R
    n_rings: int = profile.GALAXY_N_RINGS
    dust: float = profile.GALAXY_DUST
    knots: float = profile.GALAXY_KNOTS
    #: Intrinsic rest-frame SDSS r-band luminosity in units of 10^6 L_{sun,r}.
    intrinsic_lum_1e6_lsun_r: float = profile.GALAXY_INTRINSIC_LUM_1E6_LSUN_R
    #: Optional observed nMgy override (if set > 0, converted at reference 100 Mpc, z=0.023).
    total_flux_nmgy: float | None = None
    # Mode switches
    photometric_lit: bool = profile.GALAXY_PHOTOMETRIC_LIT
    scaffold_only: bool = profile.GALAXY_SCAFFOLD_ONLY
    unrestricted: bool = profile.GALAXY_UNRESTRICTED


@dataclass(frozen=True)
class ArmVar:
    pitch_mult: float
    amp: float
    phase: float
    rmax: float
    wig: float
    wf: float
    wp: float


@dataclass(frozen=True)
class SpurVar:
    arm_k: int
    r0: float
    length: float
    pitch_mult: float


@dataclass(frozen=True)
class PhotoVariation:
    arms: tuple[ArmVar, ...]
    spurs: tuple[SpurVar, ...]


def _box_muller(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    r = np.sqrt(-2.0 * np.log(np.clip(u1, 1e-7, 1.0)))
    return (r * np.cos(2.0 * math.pi * u2)).astype(np.float32)


def _scalar_gauss(seed: int, stream: int, index: int, draw: int) -> float:
    u1 = max(rand_f32(seed, stream, index, draw), 1e-7)
    u2 = rand_f32(seed, stream, index, draw + 1)
    return float(math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))


def make_photo_variation(
    seed: int,
    arms: int,
    vary: float,
    cfg: Mapping[str, Any],
) -> PhotoVariation:
    """Deterministic per-galaxy arm & spur variation on ``STREAM_PHOTO_VARIATION``."""
    d_cfg = cfg["disc"]
    n_arms = max(1, arms)
    arm_list: list[ArmVar] = []
    base_pitch_mult = 1.0
    for k in range(n_arms):
        idx = 100 + k
        g0 = _scalar_gauss(seed, STREAM_PHOTO_VARIATION, idx, 0)
        if k == 0:
            base_pitch_mult = 1.0 + 0.14 * vary * g0
            pm = base_pitch_mult
        else:
            pm = base_pitch_mult * (1.0 + float(d_cfg["arm_pitch_spread"]) * vary * g0)
        amp = 1.0 - 0.35 * vary * rand_f32(seed, STREAM_PHOTO_VARIATION, idx, 2)
        ph = 0.16 * vary * _scalar_gauss(seed, STREAM_PHOTO_VARIATION, idx, 3)
        rmax = float(d_cfg["arm_rmax_min_hr"]) + float(d_cfg["arm_rmax_span_hr"]) * rand_f32(
            seed, STREAM_PHOTO_VARIATION, idx, 5
        )
        wig = 0.22 * vary * rand_f32(seed, STREAM_PHOTO_VARIATION, idx, 6)
        wf = 1.5 + 2.5 * rand_f32(seed, STREAM_PHOTO_VARIATION, idx, 7)
        wp = 2.0 * math.pi * rand_f32(seed, STREAM_PHOTO_VARIATION, idx, 8)
        arm_list.append(ArmVar(pm, amp, ph, rmax, wig, wf, wp))

    spurs: list[SpurVar] = []
    if arms > 0 and vary > 0.0:
        max_sp = int(d_cfg["max_spurs"])
        n_sp = min(
            max_sp,
            max(2, int(round(vary * (2.0 + 3.5 * rand_f32(seed, STREAM_PHOTO_VARIATION, 1, 0))))),
        )
        p_min = float(d_cfg["spur_pitch_mult_min"])
        p_span = float(d_cfg["spur_pitch_mult_max"]) - p_min
        for i in range(n_sp):
            base_d = 1 + i * 4
            ak = int(math.floor(rand_f32(seed, STREAM_PHOTO_VARIATION, 1, base_d) * arms)) % arms
            r0 = 0.75 + 1.65 * rand_f32(seed, STREAM_PHOTO_VARIATION, 1, base_d + 1)
            ln = 0.45 + 0.85 * rand_f32(seed, STREAM_PHOTO_VARIATION, 1, base_d + 2)
            pk = p_min + p_span * rand_f32(seed, STREAM_PHOTO_VARIATION, 1, base_d + 3)
            spurs.append(SpurVar(ak, r0, ln, pk))

    return PhotoVariation(arms=tuple(arm_list), spurs=tuple(spurs))


def _bar_winding(pitch_rad: float, u_ln: np.ndarray, bar_tip_phase: float) -> np.ndarray:
    """Rosse ``bar_winding``: arm leaves hooked bar tip steeper, unwinding to ``pitch_rad``."""
    p0 = 0.5 * pitch_rad
    u_lim = 0.5
    b = pitch_rad * 0.5 / u_lim
    uc = np.minimum(u_ln, u_lim)
    val = (np.log(np.sin(p0 + b * uc)) - math.log(max(math.sin(p0), 1e-4))) / max(b, 1e-5)
    return (val + (u_ln - uc) / math.tan(pitch_rad) + bar_tip_phase).astype(np.float32)


def _arm_phase_vec(
    r: np.ndarray,
    k: int,
    base_pitch_deg: float,
    arm_r0: float,
    bar_active: bool,
    bar_angle_rad: float,
    bar_tip_phase: float,
    var: PhotoVariation,
) -> np.ndarray:
    av = var.arms[k % len(var.arms)]
    p_rad = math.radians(max(min(base_pitch_deg * av.pitch_mult, 62.0), 4.0))
    u_ln = np.log(np.maximum(r, arm_r0) / max(arm_r0, 1e-3))
    if bar_active:
        ph = _bar_winding(p_rad, u_ln, bar_tip_phase) + bar_angle_rad
        t = np.clip((r - arm_r0) / 0.6, 0.0, 1.0)
        ramp = t * t * (3.0 - 2.0 * t)
    else:
        ph = (u_ln / math.tan(p_rad)).astype(np.float32) + bar_angle_rad
        ramp = np.ones_like(r, dtype=np.float32)
    wiggle = av.wig * np.sin(r * av.wf + av.wp)
    return (ph + (av.phase + wiggle) * ramp).astype(np.float32)


def _wrap_pi(a: np.ndarray) -> np.ndarray:
    return ((a + math.pi) % (2.0 * math.pi) - math.pi).astype(np.float32)


def _arm_profile_and_mean(
    r: np.ndarray,
    th: np.ndarray,
    *,
    arms: int,
    base_pitch_deg: float,
    arm_width: float,
    flocc: float,
    arm_r0: float,
    arm_inner: float,
    arm_taper: float,
    bar_active: bool,
    bar_angle_rad: float,
    bar_tip_phase: float,
    seed: int,
    scaffold_only: bool,
    var: PhotoVariation,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Rosse ``arm_profile(R, th)`` and ``arm_mean(R)`` vectorised in float32."""
    if arms < 1:
        z = np.zeros_like(r, dtype=np.float32)
        return z, z

    per = (2.0 * math.pi) / float(arms)
    half = 0.5 * per
    w = float(arm_width)
    w2 = max(w * w, 1e-4)

    fv = np.zeros_like(r, dtype=np.float32)
    mean_sum = np.zeros_like(r, dtype=np.float32)

    for k in range(arms):
        av = var.arms[k % len(var.arms)]
        fade = np.where(
            r > av.rmax,
            np.clip(1.0 - (r - av.rmax) / max(arm_taper, 1e-3), 0.0, 1.0),
            1.0,
        ).astype(np.float32)
        mean_sum = mean_sum + (av.amp * fade) * ((w * 1.7724539) / (2.0 * float(arms)))

        ph = _arm_phase_vec(
            r, k, base_pitch_deg, arm_r0, bar_active, bar_angle_rad, bar_tip_phase, var
        )
        d = _wrap_pi((th - ph) - per * float(k))
        x = d / half
        gk = np.exp(-(x * x) / w2) * av.amp * fade
        gk = np.where(r <= av.rmax + arm_taper, gk, 0.0)
        fv = np.maximum(fv, gk)

    if not scaffold_only:
        for sp in var.spurs:
            in_sp = (r >= sp.r0) & (r <= sp.r0 + sp.length)
            if not np.any(in_sp):
                continue
            r0_arr = np.full_like(r, sp.r0)
            base_ph = _arm_phase_vec(
                r0_arr,
                sp.arm_k,
                base_pitch_deg,
                arm_r0,
                bar_active,
                bar_angle_rad,
                bar_tip_phase,
                var,
            ) + per * float(sp.arm_k)
            sp_p = math.radians(max(min(base_pitch_deg * sp.pitch_mult, 68.0), 8.0))
            if bar_active:
                adv = _bar_winding(
                    sp_p, np.log(np.maximum(r, arm_r0) / arm_r0), bar_tip_phase
                ) - _bar_winding(sp_p, np.log(np.maximum(r0_arr, arm_r0) / arm_r0), bar_tip_phase)
            else:
                adv = np.log(np.maximum(r, 1e-3) / sp.r0) / math.tan(sp_p)
            ds = _wrap_pi(th - (base_ph + adv)) / half
            gs = (0.78 * np.exp(-(ds * ds) / (0.45 * w2))) * np.clip(
                1.0 - (r - sp.r0) / max(sp.length, 1e-3), 0.0, 1.0
            )
            fv = np.where(in_sp, np.maximum(fv, gs), fv)

        if flocc > 0.0:
            ph0 = _arm_phase_vec(
                r, 0, base_pitch_deg, arm_r0, bar_active, bar_angle_rad, bar_tip_phase, var
            )
            nz = vnoise2d(r * 2.2 + 11.0, (th - ph0) * 1.6, seed, NOISE_SALT_FLOCC)
            fv = (fv * ((1.0 - flocc) + flocc * np.maximum(0.0, (nz - 0.35) * 2.2))).astype(
                np.float32
            )

    if arm_inner > 0.0:
        fv = np.where(r < arm_inner, fv * (r / arm_inner), fv)

    return fv.astype(np.float32), np.minimum(mean_sum, 0.92).astype(np.float32)


def _euler_z_to_quat(theta: np.ndarray) -> np.ndarray:
    half = 0.5 * theta
    n = theta.shape[0]
    q = np.zeros((n, 4), dtype=np.float32)
    q[:, 2] = np.sin(half).astype(np.float32)
    q[:, 3] = np.cos(half).astype(np.float32)
    return q


def _inv_softplus(y: np.ndarray) -> np.ndarray:
    y_safe = np.maximum(y, 1e-6)
    y_clipped = np.minimum(y_safe, 20.0)
    return np.where(y_safe > 20.0, y_safe, np.log(np.expm1(y_clipped))).astype(np.float32)


def _sample_prugniel_simien_3d(
    n_bulge: int,
    seed: int,
    sersic_n: float,
    re_proj: float,
    cfg_b: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3D Prugniel–Simien mass draws + local number-density Gaussian smoothing scale.

    Avoids double-counting central concentration: radial coordinate probability already
    equals ``4*pi*r^2*rho_PS(r)``, so every splat receives equal stellar mass and a
    smoothing radius ``sigma(r) = clamp(kappa * (N * rho_PS(r))^(-1/3), min_sigma, max_sigma)``.
    """
    n_eff = max(float(sersic_n), 0.55)
    p_n = 1.0 - 0.6097 / n_eff + 0.05463 / (n_eff * n_eff)
    b_n = 2.0 * n_eff - 1.0 / 3.0 + 0.009876 / n_eff
    re_3d = float(cfg_b["r3d_to_re_ratio"]) * max(re_proj, 0.08)
    r_cut = float(cfg_b["sersic_cut_re"]) * max(re_proj, 0.08)

    # Pre-tabulate exact 3D cumulative mass quantile function M(<r) / M(<r_cut) on 2048 log nodes
    r_grid = np.geomspace(1e-3 * re_proj, r_cut, 2048, dtype=np.float64)
    x_rel = r_grid / re_3d
    rho_unnorm = (x_rel ** (-p_n)) * np.exp(-b_n * (x_rel ** (1.0 / n_eff)))
    shell_integrand = 4.0 * math.pi * (r_grid**2) * rho_unnorm
    cum_mass = np.zeros_like(r_grid)
    cum_mass[1:] = np.cumsum(0.5 * (shell_integrand[:-1] + shell_integrand[1:]) * np.diff(r_grid))
    total_mass = max(float(cum_mass[-1]), 1e-30)
    cdf = cum_mass / total_mass
    rho_norm_grid = rho_unnorm / total_mass  # integral 4*pi*r^2*rho_norm dr == 1

    idx = np.arange(n_bulge, dtype=np.uint32)
    u_r = np.clip(rand_f32_vec(seed, STREAM_PHOTO_STELLAR, idx, 0), 1e-6, 0.999999)
    r_draws = np.interp(u_r.astype(np.float64), cdf, r_grid).astype(np.float32)
    rho_at_r = np.interp(r_draws.astype(np.float64), r_grid, rho_norm_grid)

    kappa = float(cfg_b["density_scale_kappa"])
    s_min = float(cfg_b["min_sigma_scale"])
    s_max = float(cfg_b["max_sigma_scale"])
    # Local mean inter-particle spacing ~ (N * rho)^(-1/3)
    sigma = kappa * np.power(np.maximum(float(n_bulge) * rho_at_r, 1e-12), -1.0 / 3.0)
    sigma_clamped = np.clip(sigma, s_min, s_max).astype(np.float32)
    return r_draws, sigma_clamped


def from_votes_photometric(
    row: Mapping[str, float],
    *,
    seed: int = 7,
    min_reach_votes: float = 3.0,
    intrinsic_lum_1e6_lsun_r: float = 18000.0,
) -> ProceduralGalaxyParams:
    """Convert raw Galaxy Zoo 2 vote fractions to photometric 3D galaxy parameters."""
    for k in row:
        if "_debiased" in k or "_flag" in k:
            raise ValueError(
                f"Disqualified GZ2 vote variant {k!r}: from_votes_photometric accepts only "
                "raw '_fraction' columns (metadata.py raw-only contract)."
            )

    def _frac(q: str, a: str, default: float = 0.0) -> float:
        key = f"{q}_{a}_fraction"
        val = float(row.get(key, default))
        return max(0.0, min(1.0, val if math.isfinite(val) else default))

    def _reached(q: str) -> bool:
        conds = GZ2_CONDITIONS.get(q, ())
        if not conds:
            return True
        total_votes = float(row.get("total_classifications", 40.0))
        reach_prob = 1.0
        for uq, ua in conds:
            reach_prob *= _frac(uq, ua, default=0.0)
        return (reach_prob * total_votes) >= min_reach_votes

    f_smooth = _frac("t01_smooth_or_features", "a01_smooth", 0.3)
    f_feat = _frac("t01_smooth_or_features", "a02_features_or_disk", 0.7)

    if f_smooth > 0.75:
        f_round = (
            _frac("t07_rounded", "a16_completely_round", 0.4) if _reached("t07_rounded") else 0.4
        )
        f_cigar = _frac("t07_rounded", "a18_cigar_shaped", 0.1) if _reached("t07_rounded") else 0.1
        flat = float(np.clip(0.95 - 0.55 * f_cigar - 0.18 * (1.0 - f_round - f_cigar), 0.35, 0.96))
        return ProceduralGalaxyParams(
            seed=seed,
            bulge=0.94,
            bulge_size=0.65,
            bulge_flat=flat,
            sersic_n=float(np.clip(3.2 + 1.2 * f_round, 2.0, 5.0)),
            thick=0.22,
            halo=0.06,
            arms=0,
            arm_strength=0.0,
            bar=0.0,
            ring=0.0,
            dust=0.0,
            knots=0.0,
            intrinsic_lum_1e6_lsun_r=intrinsic_lum_1e6_lsun_r,
            photometric_lit=True,
        )

    f_bar = _frac("t03_bar", "a06_bar", 0.0) if _reached("t03_bar") else 0.0
    f_spiral = _frac("t04_spiral", "a08_spiral", 0.5) if _reached("t04_spiral") else 0.5

    if _reached("t05_bulge_prominence"):
        b_no = _frac("t05_bulge_prominence", "a10_no_bulge")
        b_jn = _frac("t05_bulge_prominence", "a11_just_noticeable")
        b_ob = _frac("t05_bulge_prominence", "a12_obvious")
        b_dom = _frac("t05_bulge_prominence", "a13_dominant")
        bulge_bt = float(
            np.clip(0.04 * b_no + 0.16 * b_jn + 0.34 * b_ob + 0.58 * b_dom, 0.04, 0.68)
        )
    else:
        bulge_bt = 0.22
    sersic_n = float(np.clip(1.0 + 3.8 * bulge_bt, 1.0, 4.2))

    if _reached("t10_arms_winding"):
        w_t = _frac("t10_arms_winding", "a28_tight")
        w_m = _frac("t10_arms_winding", "a29_medium")
        w_l = _frac("t10_arms_winding", "a30_loose")
        pitch = float(np.clip(11.0 * w_t + 19.0 * w_m + 28.0 * w_l, 9.0, 30.0))
    else:
        pitch = 18.0

    arms = 0
    if f_spiral > 0.25:
        if _reached("t11_arms_number"):
            arm_votes = [
                (1, _frac("t11_arms_number", "a31_1")),
                (2, _frac("t11_arms_number", "a32_2")),
                (3, _frac("t11_arms_number", "a33_3")),
                (4, _frac("t11_arms_number", "a34_4")),
                (5, _frac("t11_arms_number", "a36_more_than_4")),
            ]
            best_m, best_v = max(arm_votes, key=lambda kv: kv[1])
            arms = best_m if best_v > 0.15 else 2
        else:
            arms = 2

    f_ring = _frac("t08_odd_feature", "a19_ring") if _reached("t08_odd_feature") else 0.0
    f_dust_odd = _frac("t08_odd_feature", "a38_dust_lane") if _reached("t08_odd_feature") else 0.0

    bar_strength = float(np.clip(f_bar, 0.0, 1.0))
    bar_len = float(np.clip(0.65 + 0.75 * bar_strength, 0.65, 1.45)) if bar_strength > 0.2 else 0.0

    return ProceduralGalaxyParams(
        seed=seed,
        bulge=bulge_bt,
        bulge_size=float(np.clip(0.20 + 0.30 * bulge_bt, 0.20, 0.50)),
        bulge_flat=float(np.clip(0.75 - 0.15 * bar_strength, 0.55, 0.85)),
        sersic_n=sersic_n,
        thick=float(np.clip(0.09 + 0.07 * bulge_bt, 0.08, 0.20)),
        halo=0.06,
        arms=arms,
        pitch_deg=pitch,
        arm_strength=float(np.clip(0.82 * f_spiral * f_feat, 0.0, 0.88)),
        bar=bar_strength,
        bar_len=bar_len,
        ring=float(np.clip(f_ring, 0.0, 0.85)),
        ring_r=float(1.10 * bar_len) if bar_len > 0.2 else 1.05,
        dust=float(np.clip(0.35 + 0.55 * f_dust_odd, 0.15, 0.95)),
        knots=float(np.clip(0.55 * f_spiral, 0.05, 0.75)),
        intrinsic_lum_1e6_lsun_r=intrinsic_lum_1e6_lsun_r,
        photometric_lit=True,
    )


def generate_procedural_galaxy(
    params: ProceduralGalaxyParams,
    *,
    dust_cfg: DustVolumeConfig | None = None,
    physics_cfg: Mapping[str, Any] | None = None,
    device: torch.device | None = None,
) -> SplatScene:
    """Generate a physical 3D multi-wavelength :class:`SplatScene` deterministically."""
    cfg = physics_cfg or load_procedural_defaults()
    cfg_b = cfg["bulge"]
    cfg_d = cfg["disc"]
    cfg_br = cfg["bar_and_rings"]
    cfg_sf = cfg["star_formation"]
    cfg_du = cfg["dust"]
    cfg_fg = cfg["foreground_stars"]

    spectra = build_default_spectral_library()
    p = params

    # Resolve intrinsic rest-frame r-band luminosity (10^6 L_{sun,r})
    if p.total_flux_nmgy is not None and p.total_flux_nmgy > 0.0:
        ref_scale = spectra.observed_flux_scale(
            float(cfg["default_distance_mpc"]), float(cfg["default_redshift_z"])
        )
        lum_tot = float(p.total_flux_nmgy) / max(ref_scale, 1e-12)
    else:
        lum_tot = float(p.intrinsic_lum_1e6_lsun_r)

    arms = max(0, p.arms if p.unrestricted else min(p.arms, 6))
    sersic_n = max(0.55, p.sersic_n if p.unrestricted else min(p.sersic_n, 6.0))
    n_rings_user = max(1, p.n_rings if p.unrestricted else 1)

    w_bulge = max(0.0, p.bulge)
    w_halo = max(0.0, p.halo)
    w_bar = max(0.0, 0.20 * p.bar) if p.bar > 0.05 else 0.0
    w_ring = max(0.0, 0.15 * p.ring) if p.ring > 0.05 else 0.0
    w_disc = max(0.0, 1.0 - min(0.96, w_bulge + w_halo)) if p.bulge < 0.90 else 0.0
    w_sf = (
        0.0
        if (p.scaffold_only or arms == 0 or p.knots <= 0.01 or p.bulge >= 0.90)
        else max(0.0, 0.11 * min(p.knots, 1.0))
    )
    w_sum = max(w_bulge + w_halo + w_bar + w_ring + w_disc + w_sf, 1e-6)
    w_bulge, w_halo, w_bar, w_ring, w_disc, w_sf = (
        w_bulge / w_sum,
        w_halo / w_sum,
        w_bar / w_sum,
        w_ring / w_sum,
        w_disc / w_sum,
        w_sf / w_sum,
    )

    n_tot = max(64, int(p.n_stellar))
    if w_sf > 0.0:
        n_complex_per_arm = int(cfg_sf["complexes_per_arm"])
        n_sub = int(cfg_sf["subsplats_per_complex"])
        n_complex = max(
            arms * 2,
            int(round(min(arms, 6) * n_complex_per_arm * max(0.25, min(p.knots, 1.2)))),
        )
        n_knots = min(int(round(n_tot * 0.24)), n_complex * n_sub)
        n_complex = max(1, n_knots // n_sub)
        n_knots = n_complex * n_sub
    else:
        n_complex = 0
        n_knots = 0

    n_main = max(32, n_tot - n_knots)
    w_main_sum = max(w_bulge + w_halo + w_bar + w_ring + w_disc, 1e-6)
    n_bulge = int(round(n_main * (w_bulge / w_main_sum)))
    n_halo = int(round(n_main * (w_halo / w_main_sum)))
    n_bar = int(round(n_main * (w_bar / w_main_sum)))
    n_ring = int(round(n_main * (w_ring / w_main_sum)))
    n_disc = max(0, n_main - n_bulge - n_halo - n_bar - n_ring)
    if p.bulge >= 0.92 and n_disc < 8:
        n_bulge += n_disc
        n_disc = 0

    bar_angle = math.radians(p.bar_angle_deg)
    bar_active = p.bar > 0.20 and p.bar_len > 0.25
    hook_u = float(cfg_br["bar_hook_u"])
    tip_y = float(cfg_br["bar_tip_y"])
    bar_tip_r = math.hypot(1.0, tip_y)
    bar_tip_phase = math.atan(tip_y)
    arm_r0 = (bar_tip_r * p.bar_len) if bar_active else max(0.22, 0.55 * p.bulge_size)
    ring_r_eff = (
        float(cfg_br["inner_ring_to_bar_ratio"]) * p.bar_len
        if (bar_active and p.ring > 0.1)
        else p.ring_r
    )
    vary_amt = 0.0 if p.scaffold_only else 0.55
    var = make_photo_variation(p.seed, arms, vary_amt, cfg)

    pos_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    quat_list: list[np.ndarray] = []
    amp_list: list[np.ndarray] = []
    u_spec_list: list[np.ndarray] = []
    dn_list: list[np.ndarray] = []
    cls_list: list[np.ndarray] = []
    comp_list: list[np.ndarray] = []
    flags_list: list[np.ndarray] = []

    # 1. Equal-mass 3D Prugniel-Simien Sérsic bulge (zero central double-counting!)
    if n_bulge > 0:
        idx = np.arange(n_bulge, dtype=np.uint32)
        r_b, sigma_b = _sample_prugniel_simien_3d(
            n_bulge, p.seed, sersic_n, max(p.bulge_size, 0.10), cfg_b
        )
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        cos_th = 2.0 * u1 - 1.0
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * u2
        flat = float(np.clip(p.bulge_flat, 0.32, 1.0))
        x = r_b * sin_th * np.cos(phi)
        y = r_b * sin_th * np.sin(phi)
        z = r_b * cos_th * flat
        if bar_active and p.bar > 0.30:
            cb, sb = math.cos(bar_angle), math.sin(bar_angle)
            xb = x * cb + y * sb
            t_p = np.minimum(np.abs(xb) / max(1.1 * p.bar_len, 0.2), 1.0)
            w_p = 1.0 - t_p
            z = z * (1.0 + float(cfg_b["peanut_vertical_amp"]) * p.bar * t_p * w_p)

        pos_b = np.stack([x, y, z], axis=-1).astype(np.float32)
        scale_b = np.stack([sigma_b, sigma_b, sigma_b * max(flat, 0.45)], axis=-1).astype(
            np.float32
        )
        lum_b = np.full(n_bulge, (lum_tot * w_bulge) / float(n_bulge), dtype=np.float64)

        u_b = np.zeros((n_bulge, 4), dtype=np.float32)
        u_b[:, 0] = float(cfg_b["mean_log10_age_yr"])
        lg_r = np.clip(np.log10(np.maximum(r_b / max(p.bulge_size, 0.08), 0.08)), -1.2, 1.0)
        u_b[:, 1] = np.clip(
            float(cfg_b["mean_log10_z_solar"]) + float(cfg_b["radial_log_z_grad_dex"]) * lg_r,
            -1.45,
            0.25,
        )

        pos_list.append(pos_b)
        scale_list.append(scale_b)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(lum_b))
        u_spec_list.append(u_b)
        dn_list.append(np.zeros(n_bulge, dtype=np.float32))
        cls_list.append(np.full(n_bulge, CLS_OLD, dtype=np.int64))
        comp_list.append(np.full(n_bulge, int(SplatComponent.BULGE), dtype=np.int64))
        flags_list.append(np.zeros(n_bulge, dtype=np.int64))

    # 2. Diffuse metal-poor stellar halo
    if n_halo > 0:
        idx = np.arange(n_halo, dtype=np.uint32) + np.uint32(100_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        r_h = (-1.35 * np.log(np.clip(1.0 - 0.94 * u0, 0.04, 1.0))).astype(np.float32)
        cos_th = 2.0 * u1 - 1.0
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * u2
        pos_h = np.stack(
            [r_h * sin_th * np.cos(phi), r_h * sin_th * np.sin(phi), 0.72 * r_h * cos_th],
            axis=-1,
        ).astype(np.float32)
        sc_h = (0.28 + 0.22 * r_h).astype(np.float32)
        scale_h = np.stack([sc_h, sc_h, 0.80 * sc_h], axis=-1)
        lum_h = np.full(n_halo, (lum_tot * w_halo) / float(n_halo), dtype=np.float64)
        u_h = np.zeros((n_halo, 4), dtype=np.float32)
        u_h[:, 0] = 10.02
        u_h[:, 1] = -0.95

        pos_list.append(pos_h)
        scale_list.append(scale_h)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(lum_h))
        u_spec_list.append(u_h)
        dn_list.append(np.zeros(n_halo, dtype=np.float32))
        cls_list.append(np.full(n_halo, CLS_OLD, dtype=np.int64))
        comp_list.append(np.full(n_halo, int(SplatComponent.HALO), dtype=np.int64))
        flags_list.append(np.zeros(n_halo, dtype=np.int64))

    # 3. Quartic hooked bar + ansae (Rosse ADR 0117, 0129)
    if n_bar > 0:
        idx = np.arange(n_bar, dtype=np.uint32) + np.uint32(200_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        u3 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 3)
        u4 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 4)
        g_y = _box_muller(u1, u2)
        g_z = _box_muller(u3, u4)

        raw_x = 2.0 * u0 - 1.0
        xb = np.sign(raw_x) * (np.abs(raw_x) ** 0.82) * p.bar_len
        yb = g_y * (0.10 * p.bar_len)
        zb = g_z * max(0.035, 0.45 * p.thick)

        is_ansa = u4 < float(cfg_br["ansae_fraction"])
        sgn_x = np.where(xb >= 0.0, 1.0, -1.0)
        xb = np.where(is_ansa, sgn_x * (0.94 * p.bar_len) + g_y * (0.05 * p.bar_len), xb)
        yb = np.where(is_ansa, g_z * (0.055 * p.bar_len), yb)

        # Quartic hook towards spiral arm departure past bar_hook_u
        uh = np.maximum(np.abs(xb) / max(p.bar_len, 1e-3) - hook_u, 0.0) / max(1.0 - hook_u, 1e-3)
        yb = yb + np.sign(xb) * (tip_y * (uh**4) * p.bar_len)
        # Local tangent rotation of hooked bar
        dy_dx = np.where(
            uh > 0.0,
            (4.0 * tip_y / max(1.0 - hook_u, 1e-3)) * (uh**3),
            0.0,
        )
        local_ang = bar_angle + np.arctan(dy_dx)

        cb, sb = math.cos(bar_angle), math.sin(bar_angle)
        pos_bar = np.stack([xb * cb - yb * sb, xb * sb + yb * cb, zb], axis=-1).astype(np.float32)
        scale_bar = np.stack(
            [
                np.where(is_ansa, 0.08 * p.bar_len, 0.14 * max(p.bar_len, 0.4)).astype(np.float32),
                np.where(is_ansa, 0.07 * p.bar_len, 0.065 * max(p.bar_len, 0.4)).astype(np.float32),
                np.full(n_bar, max(0.035, 0.45 * p.thick), dtype=np.float32),
            ],
            axis=-1,
        )
        lum_bar = np.full(n_bar, (lum_tot * w_bar) / float(n_bar), dtype=np.float64)
        u_bar = np.zeros((n_bar, 4), dtype=np.float32)
        u_bar[:, 0] = 9.82
        u_bar[:, 1] = 0.04

        pos_list.append(pos_bar)
        scale_list.append(scale_bar)
        quat_list.append(_euler_z_to_quat(local_ang.astype(np.float32)))
        amp_list.append(_inv_softplus(lum_bar))
        u_spec_list.append(u_bar)
        dn_list.append(np.zeros(n_bar, dtype=np.float32))
        cls_list.append(np.full(n_bar, CLS_OLD, dtype=np.int64))
        comp_list.append(np.full(n_bar, int(SplatComponent.BAR), dtype=np.int64))
        flags_list.append(np.zeros(n_bar, dtype=np.int64))

    # 4. Inner + outer R1/R2 resonance rings (or unrestricted multiple concentric rings)
    if n_ring > 0:
        idx = np.arange(n_ring, dtype=np.uint32) + np.uint32(300_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        u3 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 3)
        g_r = _box_muller(u1, u2)

        phi = 2.0 * math.pi * u0
        if not p.scaffold_only:
            nz_r = vnoise2d(np.cos(phi) * 2.2, np.sin(phi) * 2.2, p.seed, NOISE_SALT_RING)
            phi = phi + 0.10 * (nz_r - 0.5)

        has_outer = (not p.unrestricted) and (p.ring >= 0.55) and bar_active
        if p.unrestricted and n_rings_user > 1:
            r_idx = (idx % np.uint32(n_rings_user)).astype(np.float32)
            r0 = ring_r_eff * (1.0 + 0.62 * r_idx)
            ex = np.ones(n_ring, dtype=np.float32)
            ey = np.ones(n_ring, dtype=np.float32)
            wr = 0.045
        elif has_outer:
            is_outer = u3 < 0.38
            r_out = min(
                ring_r_eff * float(cfg_br["outer_ring_to_inner_ratio"]),
                float(cfg_br["outer_ring_max_hr"]),
            )
            r0 = np.where(is_outer, r_out, ring_r_eff).astype(np.float32)
            q_ax = float(cfg_br["outer_ring_axis_ratio_q"])
            across = (p.seed & 1) == 0
            ex = np.where(is_outer & across, q_ax, 1.0).astype(np.float32)
            ey = np.where(is_outer & (not across), q_ax, 1.0).astype(np.float32)
            wr = 0.048
        else:
            r0 = np.full(n_ring, ring_r_eff, dtype=np.float32)
            ex = np.ones(n_ring, dtype=np.float32)
            ey = np.ones(n_ring, dtype=np.float32)
            wr = 0.040

        rr = r0 * (1.0 + g_r * wr)
        xr_b = rr * np.cos(phi) * ex
        yr_b = rr * np.sin(phi) * ey
        cb, sb = math.cos(bar_angle), math.sin(bar_angle)
        pos_r = np.stack(
            [xr_b * cb - yr_b * sb, xr_b * sb + yr_b * cb, (u3 - 0.5) * 0.7 * p.thick],
            axis=-1,
        ).astype(np.float32)

        tang_ang = phi + (0.5 * math.pi) + bar_angle
        scale_r = np.stack(
            [
                (0.12 + 0.05 * rr).astype(np.float32),  # along ring tangent
                (0.05 + 0.02 * rr).astype(np.float32),  # across ring
                np.full(n_ring, max(0.025, 0.38 * p.thick), dtype=np.float32),
            ],
            axis=-1,
        )
        lum_r = np.full(n_ring, (lum_tot * w_ring) / float(n_ring), dtype=np.float64)
        u_r = np.zeros((n_ring, 4), dtype=np.float32)
        u_r[:, 0] = np.where(u2 < 0.45, 7.65, 9.10)  # mixed young & intermediate ring stars
        u_r[:, 1] = -0.05

        pos_list.append(pos_r)
        scale_list.append(scale_r)
        quat_list.append(_euler_z_to_quat(tang_ang.astype(np.float32)))
        amp_list.append(_inv_softplus(lum_r))
        u_spec_list.append(u_r)
        dn_list.append(np.where(u2 < 0.25, 0.18, 0.0).astype(np.float32))
        cls_list.append(np.where(u2 < 0.45, CLS_YOUNG, CLS_OLD).astype(np.int64))
        comp_list.append(np.full(n_ring, int(SplatComponent.RING), dtype=np.int64))
        flags_list.append(np.zeros(n_ring, dtype=np.int64))

    # 5. Spatial density-wave spiral disc with arm_mean(R) radial-profile normalisation
    if n_disc > 0:
        r_acc = np.zeros(n_disc, dtype=np.float32)
        th_acc = np.zeros(n_disc, dtype=np.float32)
        arm_val_acc = np.zeros(n_disc, dtype=np.float32)
        done = np.zeros(n_disc, dtype=bool)
        base_idx = np.arange(n_disc, dtype=np.uint32) + np.uint32(400_000)

        as_eff = min(max(float(p.arm_strength), 0.0), 0.94) if arms > 0 else 0.0
        t_start = float(cfg_d["taper_start_hr"])
        t_end = float(cfg_d["taper_end_hr"])
        arm_taper = float(cfg_d["arm_taper_hr"])
        arm_inner = 0.85 * arm_r0

        for attempt in range(24):
            rem = np.flatnonzero(~done)
            if rem.size == 0:
                break
            sub_idx = base_idx[rem]
            d_off = attempt * 4
            u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, sub_idx, d_off)
            u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, sub_idx, d_off + 1)
            u3 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, sub_idx, d_off + 2)
            u4 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, sub_idx, d_off + 3)

            r_cand = (-np.log(np.maximum(u1 * u2, 1e-6))).astype(np.float32)
            th_cand = (2.0 * math.pi * u3).astype(np.float32)

            in_range = r_cand <= t_end
            t_taper = np.clip((r_cand - t_start) / max(t_end - t_start, 1e-3), 0.0, 1.0)
            keep_outer = np.where(
                r_cand > t_start, 1.0 - t_taper * t_taper * (3.0 - 2.0 * t_taper), 1.0
            )

            if arms > 0 and as_eff > 0.0:
                arm_v, arm_m = _arm_profile_and_mean(
                    r_cand,
                    th_cand,
                    arms=arms,
                    base_pitch_deg=p.pitch_deg,
                    arm_width=p.arm_width,
                    flocc=p.flocc,
                    arm_r0=arm_r0,
                    arm_inner=arm_inner,
                    arm_taper=arm_taper,
                    bar_active=bar_active,
                    bar_angle_rad=bar_angle,
                    bar_tip_phase=bar_tip_phase,
                    seed=p.seed,
                    scaffold_only=p.scaffold_only,
                    var=var,
                )
                # Divide by ((1 - as) + as * arm_mean(R)) scaled conservatively so max prob <= 1
                # while keeping acceptance independent of R's arm coverage!
                denom = (1.0 - as_eff) + as_eff * arm_m
                peak_envelope = (1.0 - as_eff) + as_eff * 1.05
                prob_arm = (((1.0 - as_eff) + as_eff * arm_v) / np.maximum(denom, 0.08)) * (
                    (1.0 - as_eff + 0.25 * as_eff) / peak_envelope
                )
                prob = keep_outer * np.clip(prob_arm, 0.0, 1.0)
            else:
                arm_v = np.zeros_like(r_cand)
                prob = keep_outer

            accept = in_range & (u4 < prob)
            if attempt == 23:
                accept = np.ones_like(accept, dtype=bool)
                r_cand = np.clip(r_cand, 0.05, t_end)

            acc_global = rem[accept]
            r_acc[acc_global] = r_cand[accept]
            th_acc[acc_global] = th_cand[accept]
            arm_val_acc[acc_global] = arm_v[accept]
            done[acc_global] = True

        uz = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, base_idx, 97)
        ut = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, base_idx, 98)
        uy = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, base_idx, 99)

        thin_frac = float(cfg_d["thin_layer_fraction"])
        is_thick = ut > thin_frac
        hz_base = np.where(
            is_thick,
            float(cfg_d["thick_layer_scale_mult"]) * p.thick,
            0.65 * p.thick,
        )
        hz_loc = hz_base * (1.0 + float(cfg_d["flare_slope"]) * r_acc)
        z_sgn = np.where(uz >= 0.5, 1.0, -1.0)
        z_u = np.clip(2.0 * np.abs(uz - 0.5), 1e-4, 0.995)
        z_d = (z_sgn * (-np.log1p(-z_u)) * 0.55 * hz_loc).astype(np.float32)
        z_d = np.clip(z_d, -0.55, 0.55)

        pos_d = np.stack([r_acc * np.cos(th_acc), r_acc * np.sin(th_acc), z_d], axis=-1).astype(
            np.float32
        )

        # Align disc/arm splat major axis with local spiral tangent (or circular tangent)
        pitch_rad = math.radians(max(min(p.pitch_deg, 62.0), 4.0)) if arms > 0 else 0.0
        psi_tan = th_acc + 0.5 * math.pi - pitch_rad
        m_ref = float(cfg_d["arm_transverse_ref_m"])
        m_width_scale = min(1.0, m_ref / float(max(arms, 1))) if arms > 0 else 1.0
        on_arm = arm_val_acc > 0.35

        s_along = np.where(on_arm, 0.14 + 0.11 * r_acc, 0.16 + 0.13 * r_acc).astype(np.float32)
        s_across = np.where(
            on_arm,
            (0.065 + 0.055 * r_acc) * m_width_scale,
            0.13 + 0.10 * r_acc,
        ).astype(np.float32)
        s_z = np.clip(0.60 * hz_loc, 0.022, 0.18).astype(np.float32)
        scale_d = np.stack([s_along, s_across, s_z], axis=-1)

        lum_d = np.full(n_disc, (lum_tot * w_disc) / float(n_disc), dtype=np.float64)

        # Physical FSPS age & metallicity gradients: old inner disc -> younger blue spiral arms!
        t_rad = np.clip(r_acc / 3.2, 0.0, 1.0)
        age_disc = (1.0 - t_rad) * float(cfg_d["inner_log10_age_yr"]) + t_rad * float(
            cfg_d["outer_log10_age_yr"]
        )
        is_young_arm = (~is_thick) & (arm_val_acc > 0.48) & (uy < (0.30 + 0.55 * arm_val_acc))
        age_final = np.where(
            is_young_arm,
            float(cfg_d["young_arm_log10_age_yr"]) + 0.45 * (1.0 - arm_val_acc),
            np.where(is_thick, 9.95, age_disc),
        )
        z_met = (1.0 - t_rad) * float(cfg_d["inner_log10_z_solar"]) + t_rad * float(
            cfg_d["outer_log10_z_solar"]
        )
        u_d = np.zeros((n_disc, 4), dtype=np.float32)
        u_d[:, 0] = age_final.astype(np.float32)
        u_d[:, 1] = np.where(is_thick, -0.45, z_met).astype(np.float32)

        pos_list.append(pos_d)
        scale_list.append(scale_d)
        quat_list.append(_euler_z_to_quat(psi_tan.astype(np.float32)))
        amp_list.append(_inv_softplus(lum_d))
        u_spec_list.append(u_d)
        dn_list.append(np.where(is_young_arm, 0.14 * arm_val_acc, 0.0).astype(np.float32))
        cls_list.append(np.where(is_young_arm, CLS_YOUNG, CLS_OLD).astype(np.int64))
        comp_list.append(np.full(n_disc, int(SplatComponent.DISC), dtype=np.int64))
        flags_list.append(np.zeros(n_disc, dtype=np.int64))

    # 6. Hierarchical star-forming complexes (GMC -> H II core + sheared OB association sub-splats)
    if n_knots > 0 and n_complex > 0 and arms > 0:
        c_idx = np.arange(n_complex, dtype=np.uint32)
        cu0 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, c_idx, 0)
        cu1 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, c_idx, 1)
        cu2 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, c_idx, 2)

        arm_k_c = (c_idx % np.uint32(arms)).astype(np.int64)
        r_min_sf = max(arm_r0 * 1.02, 0.35)
        r_c = np.zeros(n_complex, dtype=np.float32)
        ph_c = np.zeros(n_complex, dtype=np.float32)
        per = (2.0 * math.pi) / float(arms)
        for k in range(arms):
            m_k = arm_k_c == k
            if not np.any(m_k):
                continue
            av = var.arms[k % len(var.arms)]
            rk = (r_min_sf + (av.rmax - r_min_sf) * (cu0[m_k] ** 0.78)).astype(np.float32)
            phk = (
                _arm_phase_vec(
                    rk, k, p.pitch_deg, arm_r0, bar_active, bar_angle, bar_tip_phase, var
                )
                + per * float(k)
                + (cu1[m_k] - 0.5) * (0.20 * min(1.0, 2.4 / float(arms)))
            )
            r_c[m_k] = rk
            ph_c[m_k] = phk

        z_c = ((cu2 - 0.5) * 0.35 * p.thick).astype(np.float32)

        # Expand each complex into n_sub sub-splats (0..1 = H II cores; 2..7 = sheared OB clusters)
        n_sub = int(cfg_sf["subsplats_per_complex"])
        s_idx = np.arange(n_knots, dtype=np.uint32) + np.uint32(10_000)
        parent_c = np.arange(n_knots, dtype=np.int64) // n_sub
        local_j = np.arange(n_knots, dtype=np.int64) % n_sub
        is_hii_core = local_j < 2

        su0 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, s_idx, 0)
        su1 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, s_idx, 1)
        su2 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, s_idx, 2)
        su3 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, s_idx, 3)
        g0 = _box_muller(su0, su1)
        g1 = _box_muller(su2, su3)

        pitch_rad = math.radians(max(min(p.pitch_deg, 62.0), 4.0))
        m_scale = min(1.0, float(cfg_d["arm_transverse_ref_m"]) / float(max(arms, 1)))
        dphi_down = np.where(
            is_hii_core,
            float(cfg_sf["hii_core_downstream_rad"]),
            float(cfg_sf["ob_assoc_downstream_rad"]),
        ).astype(np.float32)

        # Shear sub-clusters preferentially along the spiral arm tangent rather than across it!
        along_disp = g0 * np.where(is_hii_core, 0.035, 0.11).astype(np.float32)
        across_disp = g1 * np.where(is_hii_core, 0.018, 0.048).astype(np.float32) * m_scale

        rc_exp = r_c[parent_c]
        ph_exp = ph_c[parent_c] + dphi_down * m_scale
        psi_k = ph_exp + 0.5 * math.pi - pitch_rad

        tx = np.cos(psi_k)
        ty = np.sin(psi_k)
        nx_v = -ty
        ny_v = tx

        xk = rc_exp * np.cos(ph_exp) + along_disp * tx + across_disp * nx_v
        yk = rc_exp * np.sin(ph_exp) + along_disp * ty + across_disp * ny_v
        zk = z_c[parent_c] + (su2 - 0.5) * 0.22 * p.thick
        pos_k = np.stack([xk, yk, zk], axis=-1).astype(np.float32)

        # Power-law cluster luminosity draw dN/dL ~ L^-alpha
        alpha_p = max(float(cfg_sf["pareto_luminosity_alpha"]), 1.25)
        l_raw = np.power(np.clip(1.0 - 0.94 * su3, 0.05, 1.0), -1.0 / (alpha_p - 1.0))
        l_raw = np.where(is_hii_core, l_raw * 1.4, l_raw * 0.85)
        lum_k = (lum_tot * w_sf) * (l_raw / max(float(l_raw.sum()), 1e-12))

        rel_sz = np.sqrt(l_raw / max(float(np.percentile(l_raw, 95)), 1.0))
        s_along_k = np.where(is_hii_core, 0.024 + 0.025 * rel_sz, 0.055 + 0.050 * rel_sz).astype(
            np.float32
        )
        s_across_k = (
            np.where(is_hii_core, 0.018 + 0.018 * rel_sz, 0.030 + 0.028 * rel_sz) * m_scale
        ).astype(np.float32)
        s_z_k = np.full(n_knots, max(0.015, 0.22 * p.thick), dtype=np.float32)
        scale_k = np.stack([s_along_k, s_across_k, s_z_k], axis=-1)

        u_k = np.zeros((n_knots, 4), dtype=np.float32)
        u_k[:, 0] = np.where(
            is_hii_core,
            float(cfg_sf["hii_log10_age_yr"]),
            float(cfg_sf["ob_assoc_log10_age_yr"]) + 0.35 * su0,
        ).astype(np.float32)
        t_rk = np.clip(rc_exp / 3.2, 0.0, 1.0)
        u_k[:, 1] = ((1.0 - t_rk) * 0.05 + t_rk * (-0.30)).astype(np.float32)
        u_k[:, 3] = (
            np.zeros(n_knots, dtype=np.float32)
            if p.scaffold_only
            else np.where(is_hii_core, 1.05, 0.75).astype(np.float32)
        )
        f_neb_k = np.where(
            is_hii_core,
            float(cfg_sf["hii_nebular_fraction"]),
            float(cfg_sf["ob_nebular_fraction"]),
        ).astype(np.float32)
        flags_k = np.where(
            is_hii_core,
            pack_splat_flags(archetype=SplatArchetype.HII_NEBULA),
            pack_splat_flags(archetype=SplatArchetype.STAR_CLUSTER),
        ).astype(np.int64)

        pos_list.append(pos_k)
        scale_list.append(scale_k)
        quat_list.append(_euler_z_to_quat(psi_k.astype(np.float32)))
        amp_list.append(_inv_softplus(lum_k))
        u_spec_list.append(u_k)
        dn_list.append(f_neb_k)
        cls_list.append(np.full(n_knots, CLS_KNOT, dtype=np.int64))
        comp_list.append(np.full(n_knots, int(SplatComponent.CLUMP), dtype=np.int64))
        flags_list.append(flags_k)

    # Build 3D dust volume BEFORE placing G_dust so G_dust importance-samples rho_dust directly
    # and enforces 12-direction absorbed-to-IR bolometric energy balance!
    dcfg = dust_cfg or DustVolumeConfig()
    h_r_dust = float(cfg_du["h_r_dust_to_star_ratio"])
    h_z_dust = max(0.02, float(cfg_du["h_z_dust_to_thin_ratio"]) * 0.65 * p.thick)
    dust_vol = build_dust_volume(
        tau_face_on=p.dust,
        h_r_dust=h_r_dust,
        h_z_dust=h_z_dust,
        arms=arms,
        pitch_deg=p.pitch_deg,
        arm_strength=p.arm_strength,
        bar=p.bar,
        bar_len=p.bar_len,
        bar_angle_rad=bar_angle,
        ring=p.ring,
        ring_r=ring_r_eff,
        clumpiness=0.45,
        seed=p.seed,
        scaffold_only=p.scaffold_only,
        cfg=dcfg,
        device=device,
    )

    # Assemble intrinsic galaxy stellar splats to compute 12-direction absorbed bolometric power
    pos_star_np = np.concatenate(pos_list, axis=0)
    amp_star_np = np.concatenate(amp_list, axis=0)
    u_star_np = np.concatenate(u_spec_list, axis=0)
    dn_star_np = np.concatenate(dn_list, axis=0)
    lr_star = np.log1p(np.exp(np.minimum(amp_star_np.astype(np.float64), 40.0))) + np.maximum(
        amp_star_np.astype(np.float64) - 40.0, 0.0
    )
    bol_ratio = spectra.bolometric_uv_nir_per_lr(u_star_np[:, 0], u_star_np[:, 1], dn_star_np)
    lbol_star = lr_star * bol_ratio  # in 10^6 L_{sun,bol}

    absorbed_bol_tot = 0.0
    emitted_ir_tot = 0.0
    n_de = int(p.n_dust_emit) if (p.dust > 0.01 and int(p.n_dust_emit) > 0) else 0
    if p.dust > 0.01:
        pos_star_t = torch.from_numpy(pos_star_np).to(device=device, dtype=torch.float32)
        # Effective UV-optical bolometric extinction factor k_bol(age): young OB stars emit mainly
        # in FUV/NUV (k ~ 2.4 * k_V), old populations emit in optical/NIR (k ~ 0.95 * k_V).
        t_young = np.clip((9.5 - u_star_np[:, 0]) / 3.0, 0.0, 1.0)
        k_bol_eff = (0.95 + 1.45 * t_young).astype(np.float64)
        k_v_ref = float(attenuation_curve_k_lambda(np.array([0.55]))[0])
        k_bol_eff = k_bol_eff * k_v_ref

        trans_sum = np.zeros(pos_star_np.shape[0], dtype=np.float64)
        n_dirs = min(int(cfg_du["energy_balance_directions"]), len(ICOSAHEDRAL_DIRS_12))
        with torch.no_grad():
            for q_dir in range(n_dirs):
                d_vec = torch.from_numpy(ICOSAHEDRAL_DIRS_12[q_dir]).to(
                    device=device, dtype=torch.float32
                )
                tau_q = raymarch_dust_tau_dir(pos_star_t, dust_vol, d_vec, cfg=dcfg).cpu().numpy()
                trans_sum += np.exp(-k_bol_eff * tau_q.astype(np.float64))
        mean_abs_frac = np.clip(1.0 - trans_sum / float(max(n_dirs, 1)), 0.0, 1.0)
        absorbed_bol_tot = float(np.sum(lbol_star * mean_abs_frac))

    # 7. Importance-sampled Draine & Li (2007) G_dust splats matching absorbed_bol_tot!
    if n_de > 0 and absorbed_bol_tot > 1e-8:
        rho_np = dust_vol.detach().cpu().numpy().astype(np.float64)
        nz_d, ny_d, nx_d = rho_np.shape
        flat_rho = np.maximum(rho_np.reshape(-1), 0.0)
        rho_sum = float(flat_rho.sum())
        if rho_sum > 1e-12:
            cdf_d = np.cumsum(flat_rho) / rho_sum
            d_idx = np.arange(n_de, dtype=np.uint32)
            du0 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, d_idx, 0).astype(np.float64)
            du1 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, d_idx, 1)
            du2 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, d_idx, 2)
            du3 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, d_idx, 3)

            vox_lin = np.clip(np.searchsorted(cdf_d, du0, side="right"), 0, flat_rho.size - 1)
            iz_v = vox_lin // (ny_d * nx_d)
            rem_v = vox_lin % (ny_d * nx_d)
            iy_v = rem_v // nx_d
            ix_v = rem_v % nx_d

            vx_sz = (2.0 * dcfg.bounds_xy) / max(nx_d - 1, 1)
            vy_sz = (2.0 * dcfg.bounds_xy) / max(ny_d - 1, 1)
            vz_sz = (2.0 * dcfg.bounds_z) / max(nz_d - 1, 1)

            xd = -dcfg.bounds_xy + (ix_v.astype(np.float32) + (du1 - 0.5)) * vx_sz
            yd = -dcfg.bounds_xy + (iy_v.astype(np.float32) + (du2 - 0.5)) * vy_sz
            zd = -dcfg.bounds_z + (iz_v.astype(np.float32) + (du3 - 0.5)) * vz_sz
            pos_de = np.stack([xd, yd, zd], axis=-1).astype(np.float32)

            rd = np.sqrt(xd * xd + yd * yd + 1e-6)
            thd = np.arctan2(yd, xd)
            pitch_rad = math.radians(max(min(p.pitch_deg, 62.0), 4.0)) if arms > 0 else 0.0
            psi_de = thd + 0.5 * math.pi - pitch_rad

            # Local ISRF intensity U(R) falls radially and rises along spiral arms
            u_rad = float(cfg_du["umin_inner"]) * np.exp(-rd / 1.45) + float(cfg_du["umin_outer"])
            if arms > 0 and p.arm_strength > 0.0:
                arm_d, _ = _arm_profile_and_mean(
                    rd,
                    thd,
                    arms=arms,
                    base_pitch_deg=p.pitch_deg,
                    arm_width=p.arm_width,
                    flocc=p.flocc,
                    arm_r0=arm_r0,
                    arm_inner=0.85 * arm_r0,
                    arm_taper=float(cfg_d["arm_taper_hr"]),
                    bar_active=bar_active,
                    bar_angle_rad=bar_angle,
                    bar_tip_phase=bar_tip_phase,
                    seed=p.seed,
                    scaffold_only=p.scaffold_only,
                    var=var,
                )
            else:
                arm_d = np.zeros(n_de, dtype=np.float32)

            u_local = np.clip(u_rad * (1.0 + 1.8 * arm_d), 0.12, 24.0)
            # Positions are already drawn ~ rho_dust, so weighting by U_local gives L_IR ~ rho * U
            w_ir = u_local.astype(np.float64)
            lum_de = absorbed_bol_tot * (w_ir / max(float(w_ir.sum()), 1e-12))
            emitted_ir_tot = float(lum_de.sum())

            scale_de = np.stack(
                [
                    (0.14 + 0.07 * rd).astype(np.float32),
                    (0.08 + 0.04 * rd).astype(np.float32),
                    np.full(n_de, max(0.025, 1.35 * h_z_dust), dtype=np.float32),
                ],
                axis=-1,
            )
            u_de = np.zeros((n_de, 4), dtype=np.float32)
            # Slight PAH depletion in intense radiation zones
            q_pah_de = np.where(
                arm_d > 0.65,
                0.65 * float(cfg_du["default_q_pah"]) + 0.35 * float(cfg_du["hii_core_q_pah"]),
                float(cfg_du["default_q_pah"]),
            )
            u_de[:, 0] = q_pah_de.astype(np.float32)
            u_de[:, 1] = np.log10(u_local).astype(np.float32)
            tau_base = float(np.clip(p.dust * (72.0 / max(n_de, 16)), 0.04, 1.65))
            u_de[:, 2] = (tau_base * (0.7 + 0.6 * du3)).astype(np.float32)
            u_de[:, 3] = 0.0 if p.scaffold_only else 1.2
            gamma_pdr = np.where(
                arm_d > 0.45,
                float(cfg_du["pdr_gamma_arm"]) * arm_d,
                float(cfg_du["pdr_gamma_diffuse"]),
            ).astype(np.float32)
            dust_flags = pack_splat_flags(
                is_dust_emission=True,
                is_dust_extinction=True,
                archetype=SplatArchetype.FRACTAL_DUST,
            )

            pos_list.append(pos_de)
            scale_list.append(scale_de)
            quat_list.append(_euler_z_to_quat(psi_de.astype(np.float32)))
            amp_list.append(_inv_softplus(lum_de))
            u_spec_list.append(u_de)
            dn_list.append(gamma_pdr)
            cls_list.append(np.full(n_de, CLS_DUST, dtype=np.int64))
            comp_list.append(np.full(n_de, int(SplatComponent.DUST_EMISSION), dtype=np.int64))
            flags_list.append(np.full(n_de, dust_flags, dtype=np.int64))

    # 8. Foreground Milky Way test stars (for PSF & MaskBit.FOREGROUND_STAR validation)
    n_fg = max(0, int(p.n_fg_stars))
    if n_fg > 0:
        f_idx = np.arange(n_fg, dtype=np.uint32)
        fu0 = rand_f32_vec(p.seed, STREAM_PHOTO_FGSTARS, f_idx, 0)
        fu1 = rand_f32_vec(p.seed, STREAM_PHOTO_FGSTARS, f_idx, 1)
        fu2 = rand_f32_vec(p.seed, STREAM_PHOTO_FGSTARS, f_idx, 2)
        fu3 = rand_f32_vec(p.seed, STREAM_PHOTO_FGSTARS, f_idx, 3)

        # Spread foreground stars across [-2.6, +2.6]^2 in galaxy XY with z offset in front
        xf = (fu0 - 0.5) * 5.2
        yf = (fu1 - 0.5) * 5.2
        zf = np.full(n_fg, float(cfg_fg["front_z_offset_hr"]), dtype=np.float32)
        pos_fg = np.stack([xf, yf, zf], axis=-1).astype(np.float32)
        scale_fg = np.full((n_fg, 3), 0.009, dtype=np.float32)  # unresolved point source!

        f_min = float(cfg_fg["rel_flux_min"])
        f_max = float(cfg_fg["rel_flux_max"])
        lum_fg = lum_tot * (f_min * ((f_max / max(f_min, 1e-6)) ** fu2)).astype(np.float64)

        u_fg = np.zeros((n_fg, 4), dtype=np.float32)
        # Span F/G/K/M Milky Way foreground star colours via FSPS effective ages (8.5 -> 10.1)
        u_fg[:, 0] = (8.5 + 1.6 * fu3).astype(np.float32)
        u_fg[:, 1] = 0.0

        pos_list.append(pos_fg)
        scale_list.append(scale_fg)
        quat_list.append(_euler_z_to_quat(np.zeros(n_fg, dtype=np.float32)))
        amp_list.append(_inv_softplus(lum_fg))
        u_spec_list.append(u_fg)
        dn_list.append(np.zeros(n_fg, dtype=np.float32))
        cls_list.append(np.full(n_fg, CLS_FGSTAR, dtype=np.int64))
        comp_list.append(np.full(n_fg, int(SplatComponent.FOREGROUND_STAR), dtype=np.int64))
        flags_list.append(np.full(n_fg, pack_splat_flags(is_foreground_star=True), dtype=np.int64))

    pos_all = torch.from_numpy(np.concatenate(pos_list, axis=0)).to(device)
    scale_all = torch.from_numpy(np.concatenate(scale_list, axis=0)).to(device)
    quat_all = torch.from_numpy(np.concatenate(quat_list, axis=0)).to(device)
    amp_all = torch.from_numpy(np.concatenate(amp_list, axis=0)).to(device)
    u_all = torch.from_numpy(np.concatenate(u_spec_list, axis=0)).to(device)
    dn_all = torch.from_numpy(np.concatenate(dn_list, axis=0)).to(device)
    cls_all = torch.from_numpy(np.concatenate(cls_list, axis=0)).to(device)
    comp_all = torch.from_numpy(np.concatenate(comp_list, axis=0)).to(device)
    flags_all = torch.from_numpy(np.concatenate(flags_list, axis=0)).to(device)
    n_final = int(pos_all.shape[0])

    splats = RadiativeSplat3D(
        pos=pos_all,
        scale=scale_all,
        quat=quat_all,
        log_amp=amp_all,
        u_spec=u_all,
        dust_or_neb=dn_all,
        cls_id=cls_all,
        component=comp_all,
        provenance=torch.full(
            (n_final,), int(SplatProvenance.PROCEDURAL_SCAFFOLD), dtype=torch.int64, device=device
        ),
        parent_id=torch.arange(n_final, dtype=torch.int64, device=device),
        flags=flags_all,
    )

    return SplatScene(
        splats=splats,
        residual=SplatResidual.zeros_like(splats),
        dust_volume=dust_vol,
        dust_bounds_xy=dcfg.bounds_xy,
        dust_bounds_z=dcfg.bounds_z,
        seed=p.seed,
        absorbed_bol_1e6_lsun=absorbed_bol_tot,
        emitted_ir_1e6_lsun=emitted_ir_tot,
    )
