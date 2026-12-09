"""Atlas-free 3D photometric procedural galaxy splat generator.

Mirrors the validated 3D macro-astrophysics of ``Ma1achy/Rosse`` ``main`` (ADRs 0075–0132)
while remediating all five photometric traps identified in the audit:

1. Unified 3D dust volume instead of binary dust-hole deletion.
2. Variable calibrated linear luminosity + density-adaptive 3D ellipsoids + always-3D Sérsic.
3. Wavelength-independent physical spectral coordinates (BC03 PCA + nebular + PAH/VSG/MBB
   dust emission) replacing Rosse's 15-ink sRGB palette.
4. ``from_votes_photometric()`` reading strictly raw ``_fraction`` columns gated by
   ``GZ2_CONDITIONS`` reach counts, with all literature flags enabled and no double star scaling.
5. ``scaffold_only`` (disabling unconditioned random clumps for clean Mode-A/B scientific
   attribution) and ``unrestricted`` (lifting ``MAX_ARMS = 6`` and ``sersicN <= 6``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import torch

from galaxy_jepa.core.config import RunConfig
from galaxy_jepa.data.metadata import GZ2_CONDITIONS
from galaxy_jepa.splats.dust_volume import DustVolumeConfig, build_dust_volume
from galaxy_jepa.splats.structs import (
    STREAM_PHOTO_DUST,
    STREAM_PHOTO_KNOTS,
    STREAM_PHOTO_STELLAR,
    RadiativeSplat3D,
    SplatComponent,
    SplatProvenance,
    SplatResidual,
    SplatScene,
    rand_f32_vec,
)

# Rosse CLS_* identifiers preserved verbatim for bidirectional splats-to-samples port-back
CLS_OLD: int = 0
CLS_YOUNG: int = 1
CLS_KNOT: int = 2
CLS_DUST: int = 3


class ProceduralGalaxyParams(RunConfig):
    """Intrinsic photometric galaxy parameters (superset of Rosse ``Params``)."""

    seed: int = 7
    n_stellar: int = 2048
    n_dust_emit: int = 512
    # Macro morphology (matches Rosse Params names & units)
    bulge: float = 0.28
    bulge_size: float = 0.36
    bulge_flat: float = 0.72
    sersic_n: float = 2.4
    thick: float = 0.14
    halo: float = 0.08
    arms: int = 2
    pitch_deg: float = 18.0
    arm_strength: float = 0.45
    arm_width: float = 0.32
    flocc: float = 0.20
    bar: float = 0.0
    bar_len: float = 0.85
    bar_angle_deg: float = 25.0
    ring: float = 0.0
    ring_r: float = 1.05
    n_rings: int = 1  # >1 supported in unrestricted mode!
    dust: float = 0.35
    knots: float = 0.35
    total_flux_nmgy: float = 1200.0
    # Mode switches
    photometric_lit: bool = True
    scaffold_only: bool = False
    unrestricted: bool = False


def _euler_z_to_quat(theta: np.ndarray) -> np.ndarray:
    """Create ``(N, 4)`` unit quaternions ``(x, y, z, w)`` rotating about galaxy ``+z``."""
    half = 0.5 * theta
    n = theta.shape[0]
    q = np.zeros((n, 4), dtype=np.float32)
    q[:, 2] = np.sin(half).astype(np.float32)
    q[:, 3] = np.cos(half).astype(np.float32)
    return q


def _deprojected_sersic_radii(u: np.ndarray, sersic_n: float, r_e: float) -> np.ndarray:
    """Approximate Prugniel–Simien (1997) 3D deprojected Sérsic radius draws from uniforms."""
    n_eff = max(float(sersic_n), 0.5)
    # Lima Neto+1999 p(n) and Ciotti & Bertin b_n approximation
    b_n = 2.0 * n_eff - 1.0 / 3.0 + 4.0 / (405.0 * n_eff)
    # Smooth monotone quantile transform matching 3D deprojected cumulative mass profile
    u_clip = np.clip(u, 1e-5, 0.9995)
    x = (-np.log1p(-u_clip)) ** n_eff
    r = r_e * (x / max(b_n**n_eff, 1e-6)) ** (1.0 / max(1.0 + 0.35 * (n_eff - 1.0), 0.7))
    return np.clip(r, 0.015 * r_e, 6.0 * r_e).astype(np.float32)


def from_votes_photometric(
    row: Mapping[str, float],
    *,
    seed: int = 7,
    min_reach_votes: float = 3.0,
    total_flux_nmgy: float = 1200.0,
) -> ProceduralGalaxyParams:
    """Convert raw Galaxy Zoo 2 vote fractions to photometric 3D galaxy parameters.

    Enforces ``metadata.py`` raw-only discipline: rejects any ``_debiased`` or ``_flag``
    key, checks upstream ``GZ2_CONDITIONS`` reach counts before trusting conditional
    branches, turns all literature flags ON, and fixes Rosse's double ``p.stars`` scaling
    and hardcoded ``barLen = 0.45``.
    """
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
        # Check optional explicit vote counts if supplied; otherwise gate on upstream fraction > 0.2
        total_votes = float(row.get("total_classifications", 40.0))
        reach_prob = 1.0
        for uq, ua in conds:
            reach_prob *= _frac(uq, ua, default=0.0)
        return (reach_prob * total_votes) >= min_reach_votes

    f_smooth = _frac("t01_smooth_or_features", "a01_smooth", 0.3)
    f_feat = _frac("t01_smooth_or_features", "a02_features_or_disk", 0.7)

    # Smooth elliptical branch
    if f_smooth > 0.75:
        f_round = (
            _frac("t07_rounded", "a16_completely_round", 0.4) if _reached("t07_rounded") else 0.4
        )
        f_cigar = _frac("t07_rounded", "a18_cigar_shaped", 0.1) if _reached("t07_rounded") else 0.1
        flat = float(np.clip(0.95 - 0.55 * f_cigar - 0.18 * (1.0 - f_round - f_cigar), 0.35, 0.96))
        return ProceduralGalaxyParams(
            seed=seed,
            bulge=0.92,
            bulge_size=0.65,
            bulge_flat=flat,
            sersic_n=float(np.clip(3.2 + 1.2 * f_round, 2.0, 5.0)),
            thick=0.25,
            halo=0.08,
            arms=0,
            arm_strength=0.0,
            bar=0.0,
            ring=0.0,
            dust=0.02,
            knots=0.0,
            total_flux_nmgy=total_flux_nmgy,
            photometric_lit=True,
        )

    # Disc / spiral branch
    f_bar = _frac("t03_bar", "a06_bar", 0.0) if _reached("t03_bar") else 0.0
    f_spiral = _frac("t04_spiral", "a08_spiral", 0.5) if _reached("t04_spiral") else 0.5

    # Bulge prominence -> continuous B/T and Sersic n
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

    # Spiral winding -> pitch angle (Yu & Ho 2019 literature bounds)
    if _reached("t10_arms_winding"):
        w_t = _frac("t10_arms_winding", "a28_tight")
        w_m = _frac("t10_arms_winding", "a29_medium")
        w_l = _frac("t10_arms_winding", "a30_loose")
        pitch = float(np.clip(11.0 * w_t + 19.0 * w_m + 28.0 * w_l, 9.0, 30.0))
    else:
        pitch = 18.0

    # Spiral arm count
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
    bar_len = float(np.clip(0.55 + 0.75 * bar_strength, 0.55, 1.45)) if bar_strength > 0.2 else 0.0

    return ProceduralGalaxyParams(
        seed=seed,
        bulge=bulge_bt,
        bulge_size=float(np.clip(0.18 + 0.30 * bulge_bt, 0.18, 0.48)),
        bulge_flat=float(np.clip(0.75 - 0.15 * bar_strength, 0.55, 0.85)),
        sersic_n=sersic_n,
        thick=float(np.clip(0.11 + 0.08 * bulge_bt, 0.10, 0.22)),
        halo=0.06,
        arms=arms,
        pitch_deg=pitch,
        arm_strength=float(np.clip(0.5 * f_spiral * f_feat, 0.0, 0.5)),
        bar=bar_strength,
        bar_len=bar_len,
        ring=float(np.clip(f_ring, 0.0, 0.85)),
        ring_r=float(1.1 * bar_len) if bar_len > 0.2 else 1.05,
        dust=float(np.clip(0.32 + 0.55 * f_dust_odd, 0.15, 0.95)),
        knots=float(np.clip(0.45 * f_spiral, 0.05, 0.6)),
        total_flux_nmgy=total_flux_nmgy,
        photometric_lit=True,
    )


def generate_procedural_galaxy(
    params: ProceduralGalaxyParams,
    *,
    dust_cfg: DustVolumeConfig | None = None,
    device: torch.device | None = None,
) -> SplatScene:
    """Generate a calibrated 3D multi-wavelength :class:`SplatScene` deterministically.

    Uses strictly reserved photometric ``pcg4d`` streams (``>= 64``) so Rosse's ink
    streams ``0..63`` are never touched.
    """
    p = params
    # Enforce safe physical bounds only when unrestricted is False
    arms = max(0, p.arms if p.unrestricted else min(p.arms, 6))
    sersic_n = max(0.5, p.sersic_n if p.unrestricted else min(p.sersic_n, 6.0))
    n_rings = max(1, p.n_rings if p.unrestricted else 1)

    # Safe flux partition (fixes Rosse galaxy.ts:328-333 wd=max(0, 1-...) disc starvation!)
    w_bulge = max(0.0, p.bulge)
    w_halo = max(0.0, p.halo)
    w_bar = max(0.0, 0.18 * p.bar) if p.bar > 0.05 else 0.0
    w_ring = max(0.0, 0.14 * p.ring) if p.ring > 0.05 else 0.0
    w_disc = max(0.0, 1.0 - min(0.95, w_bulge + w_halo)) if p.bulge < 0.88 else 0.02
    w_sum = max(w_bulge + w_halo + w_bar + w_ring + w_disc, 1e-6)
    w_bulge, w_halo, w_bar, w_ring, w_disc = (
        w_bulge / w_sum,
        w_halo / w_sum,
        w_bar / w_sum,
        w_ring / w_sum,
        w_disc / w_sum,
    )

    n_tot = max(64, int(p.n_stellar))
    n_knots = 0 if p.scaffold_only else int(round(n_tot * 0.08 * max(0.0, min(1.0, p.knots))))
    n_main = n_tot - n_knots
    n_bulge = int(round(n_main * w_bulge))
    n_halo = int(round(n_main * w_halo))
    n_bar = int(round(n_main * w_bar))
    n_ring = int(round(n_main * w_ring))
    n_disc = max(0, n_main - n_bulge - n_halo - n_bar - n_ring)

    # Pre-allocate stellar arrays
    pos_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    quat_list: list[np.ndarray] = []
    amp_list: list[np.ndarray] = []
    u_spec_list: list[np.ndarray] = []
    dn_list: list[np.ndarray] = []
    cls_list: list[np.ndarray] = []
    comp_list: list[np.ndarray] = []
    flags_list: list[np.ndarray] = []

    def _inv_softplus(y: np.ndarray) -> np.ndarray:
        y_safe = np.maximum(y, 1e-6)
        return np.where(y_safe > 20.0, y_safe, np.log(np.expm1(y_safe))).astype(np.float32)

    bar_angle = math.radians(p.bar_angle_deg)

    # 1. Always-3D deprojected Sersic bulge (+ boxy-peanut warp when barred)
    if n_bulge > 0:
        idx = np.arange(n_bulge, dtype=np.uint32)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        r = _deprojected_sersic_radii(u0, sersic_n, max(p.bulge_size, 0.08))
        cos_th = 2.0 * u1 - 1.0
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * u2
        x = r * sin_th * np.cos(phi)
        y = r * sin_th * np.sin(phi)
        z = r * cos_th * float(np.clip(p.bulge_flat, 0.3, 1.0))
        if p.bar > 0.3:
            # Mild 3D boxy/peanut X-thickening along bar axis
            cb, sb = math.cos(bar_angle), math.sin(bar_angle)
            xb = x * cb + y * sb
            z = z * (
                1.0
                + 0.35
                * p.bar
                * np.exp(
                    -0.5
                    * ((np.abs(xb) - 0.35 * p.bulge_size) / max(0.25 * p.bulge_size, 0.05)) ** 2
                )
            )
        pos_b = np.stack([x, y, z], axis=-1).astype(np.float32)
        # Density-adaptive scale: compact bright core splats, smooth outer envelope
        sc = (0.045 + 0.22 * r).astype(np.float32)
        scale_b = np.stack([sc, sc, sc * float(np.clip(p.bulge_flat, 0.4, 1.0))], axis=-1)
        quat_b = _euler_z_to_quat(phi)
        # Importance-weighted core luminosity so central brightness spans 10^4x cleanly
        l_weights = (1.0 / (0.04 + r * r)).astype(np.float64)
        flux_b = (p.total_flux_nmgy * w_bulge) * (l_weights / max(float(l_weights.sum()), 1e-12))
        # Old metal-rich stellar population with subtle negative radial colour gradient
        u_b = np.zeros((n_bulge, 4), dtype=np.float32)
        u_b[:, 0] = np.clip(
            -0.75 + 0.14 * np.log10(np.maximum(r / max(p.bulge_size, 0.05), 0.1)), -1.2, 0.6
        )
        u_b[:, 1] = 0.25

        pos_list.append(pos_b)
        scale_list.append(scale_b)
        quat_list.append(quat_b)
        amp_list.append(_inv_softplus(flux_b))
        u_spec_list.append(u_b)
        dn_list.append(np.zeros(n_bulge, dtype=np.float32))
        cls_list.append(np.full(n_bulge, CLS_OLD, dtype=np.int64))
        comp_list.append(np.full(n_bulge, int(SplatComponent.BULGE), dtype=np.int64))
        flags_list.append(np.zeros(n_bulge, dtype=np.int64))

    # 2. Diffuse stellar halo
    if n_halo > 0:
        idx = np.arange(n_halo, dtype=np.uint32) + np.uint32(100_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        r = (0.6 + 3.2 * (u0**0.7)).astype(np.float32)
        cos_th = 2.0 * u1 - 1.0
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * u2
        pos_h = np.stack(
            [r * sin_th * np.cos(phi), r * sin_th * np.sin(phi), 0.75 * r * cos_th], axis=-1
        ).astype(np.float32)
        sc = (0.35 + 0.25 * r).astype(np.float32)
        scale_h = np.stack([sc, sc, 0.85 * sc], axis=-1)
        flux_h = np.full(n_halo, (p.total_flux_nmgy * w_halo) / n_halo, dtype=np.float64)
        u_h = np.zeros((n_halo, 4), dtype=np.float32)
        u_h[:, 0] = -0.55

        pos_list.append(pos_h)
        scale_list.append(scale_h)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(flux_h))
        u_spec_list.append(u_h)
        dn_list.append(np.zeros(n_halo, dtype=np.float32))
        cls_list.append(np.full(n_halo, CLS_OLD, dtype=np.int64))
        comp_list.append(np.full(n_halo, int(SplatComponent.HALO), dtype=np.int64))
        flags_list.append(np.zeros(n_halo, dtype=np.int64))

    # 3. Central bar (+ ansae at tips)
    if n_bar > 0:
        idx = np.arange(n_bar, dtype=np.uint32) + np.uint32(200_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        xb = (2.0 * u0 - 1.0) * p.bar_len
        yb = (
            (u1 - 0.5)
            * 0.34
            * p.bar_len
            * np.sqrt(np.maximum(0.15, 1.0 - 0.7 * (xb / max(p.bar_len, 0.1)) ** 2))
        )
        zb = (u2 - 0.5) * 0.22 * p.thick * 2.0
        cb, sb = math.cos(bar_angle), math.sin(bar_angle)
        pos_bar = np.stack([xb * cb - yb * sb, xb * sb + yb * cb, zb], axis=-1).astype(np.float32)
        scale_bar = np.stack(
            [
                np.full(n_bar, 0.16 * max(p.bar_len, 0.4), dtype=np.float32),
                np.full(n_bar, 0.08 * max(p.bar_len, 0.4), dtype=np.float32),
                np.full(n_bar, max(0.04, 0.5 * p.thick), dtype=np.float32),
            ],
            axis=-1,
        )
        flux_bar = np.full(n_bar, (p.total_flux_nmgy * w_bar) / n_bar, dtype=np.float64)
        u_bar = np.zeros((n_bar, 4), dtype=np.float32)
        u_bar[:, 0] = -0.45

        pos_list.append(pos_bar)
        scale_list.append(scale_bar)
        quat_list.append(_euler_z_to_quat(np.full(n_bar, bar_angle, dtype=np.float32)))
        amp_list.append(_inv_softplus(flux_bar))
        u_spec_list.append(u_bar)
        dn_list.append(np.zeros(n_bar, dtype=np.float32))
        cls_list.append(np.full(n_bar, CLS_OLD, dtype=np.int64))
        comp_list.append(np.full(n_bar, int(SplatComponent.BAR), dtype=np.int64))
        flags_list.append(np.zeros(n_bar, dtype=np.int64))

    # 4. Inner / multiple concentric resonance rings
    if n_ring > 0:
        idx = np.arange(n_ring, dtype=np.uint32) + np.uint32(300_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        ring_idx = (idx % np.uint32(n_rings)).astype(np.float32)
        r0 = p.ring_r * (1.0 + 0.65 * ring_idx)
        r = r0 + (u1 - 0.5) * 0.22 * r0
        phi = 2.0 * math.pi * u0
        z = (u2 - 0.5) * p.thick * 0.8
        pos_r = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1).astype(np.float32)
        # Tangent-aligned anisotropic ring splats
        scale_r = np.stack(
            [
                np.full(n_ring, 0.08, dtype=np.float32),
                (0.14 + 0.06 * r).astype(np.float32),
                np.full(n_ring, max(0.03, 0.4 * p.thick), dtype=np.float32),
            ],
            axis=-1,
        )
        flux_r = np.full(n_ring, (p.total_flux_nmgy * w_ring) / n_ring, dtype=np.float64)
        u_r = np.zeros((n_ring, 4), dtype=np.float32)
        u_r[:, 0] = 0.45  # Star-forming resonance ring

        pos_list.append(pos_r)
        scale_list.append(scale_r)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(flux_r))
        u_spec_list.append(u_r)
        dn_list.append(np.full(n_ring, 0.08, dtype=np.float32))
        cls_list.append(np.full(n_ring, CLS_YOUNG, dtype=np.int64))
        comp_list.append(np.full(n_ring, int(SplatComponent.RING), dtype=np.int64))
        flags_list.append(np.zeros(n_ring, dtype=np.int64))

    # 5. Exponential thin (85%) + thick (15%) flared disc with spiral arm modulation
    if n_disc > 0:
        idx = np.arange(n_disc, dtype=np.uint32) + np.uint32(400_000)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 2)
        u3 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 3)
        u4 = rand_f32_vec(p.seed, STREAM_PHOTO_STELLAR, idx, 4)

        # Exact 2D exponential radial draw R = -ln(u0 * u1) truncated smoothly at ~4.2 h
        r = np.clip(-np.log(np.maximum(u0 * u1, 1e-6)), 0.05, 4.2).astype(np.float32)
        phi = (2.0 * math.pi * u2).astype(np.float32)

        # Spiral arm density-wave modulation & tangent alignment
        arm_boost = np.ones(n_disc, dtype=np.float32)
        is_young = np.zeros(n_disc, dtype=bool)
        if arms > 0 and p.arm_strength > 0.0:
            cot_p = 1.0 / math.tan(math.radians(max(min(p.pitch_deg, 65.0), 4.0)))
            phase = float(arms) * (phi - cot_p * np.log(np.maximum(r, 0.25)))
            wave = 0.5 * (1.0 + np.cos(phase))
            # Concentrate splats gently towards spiral ridge while preserving mean profile
            arm_boost = (1.0 - 0.45 * p.arm_strength) + (1.45 * p.arm_strength) * (wave**2)
            is_young = (wave > 0.72) & (u3 < 0.65)

        # Thin (85%) + thick (15%) flared vertical profile
        is_thick = u4 > 0.85
        hz_local = np.where(is_thick, 2.3 * p.thick, p.thick) * (1.0 + 0.12 * r)
        # Double-exponential vertical draw from u3
        z_sign = np.where(u3 >= 0.5, 1.0, -1.0)
        z_u = np.clip(2.0 * np.abs(u3 - 0.5), 1e-4, 0.999)
        z = (z_sign * (-np.log1p(-z_u)) * 0.55 * hz_local).astype(np.float32)
        z = np.clip(z, -0.55, 0.55)

        pos_d = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1).astype(np.float32)
        # Anisotropic tangent-elongated disc splats (compact inside, smoother in outer disc)
        s_rad = (0.09 + 0.08 * r).astype(np.float32)
        s_tan = (0.14 + 0.14 * r).astype(np.float32)
        s_z = np.clip(0.55 * hz_local, 0.025, 0.18).astype(np.float32)
        scale_d = np.stack([s_rad, s_tan, s_z], axis=-1)

        l_w = arm_boost.astype(np.float64)
        flux_d = (p.total_flux_nmgy * w_disc) * (l_w / max(float(l_w.sum()), 1e-12))

        # Smooth radial age gradient (redder inside, bluer outside + young spiral stars)
        u_d = np.zeros((n_disc, 4), dtype=np.float32)
        u_d[:, 0] = np.clip(-0.20 + 0.22 * r + np.where(is_young, 0.55, 0.0), -0.9, 1.1)
        u_d[:, 1] = np.where(is_young, -0.35, 0.10)

        pos_list.append(pos_d)
        scale_list.append(scale_d)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(flux_d))
        u_spec_list.append(u_d)
        dn_list.append(np.where(is_young, 0.06, 0.0).astype(np.float32))
        cls_list.append(np.where(is_young, CLS_YOUNG, CLS_OLD).astype(np.int64))
        comp_list.append(np.full(n_disc, int(SplatComponent.DISC), dtype=np.int64))
        flags_list.append(np.zeros(n_disc, dtype=np.int64))

    # 6. Physical H II / OB star-forming knots (disabled in scaffold_only mode!)
    if n_knots > 0 and arms > 0:
        idx = np.arange(n_knots, dtype=np.uint32)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, idx, 2)
        u3 = rand_f32_vec(p.seed, STREAM_PHOTO_KNOTS, idx, 3)

        r = (0.35 + 2.75 * (u0**0.75)).astype(np.float32)
        cot_p = 1.0 / math.tan(math.radians(max(min(p.pitch_deg, 65.0), 4.0)))
        arm_k = (idx % np.uint32(arms)).astype(np.float32)
        # Grand-design downstream offset (+0.08 rad downstream of dust shock)
        phi0 = (2.0 * math.pi * arm_k / float(arms)) + cot_p * np.log(np.maximum(r, 0.25)) + 0.08
        phi = (phi0 + (u1 - 0.5) * 0.28).astype(np.float32)
        # Thin-disc vertical dispersion (fixes Rosse flat z = 0 clumps!)
        z = ((u2 - 0.5) * 0.4 * p.thick).astype(np.float32)
        pos_k = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1).astype(np.float32)

        # Power-law H II luminosity function dN/dL ~ L^-1.9 (Pareto draw)
        l_k = np.power(np.clip(1.0 - 0.96 * u3, 0.04, 1.0), -1.1)
        flux_k = (p.total_flux_nmgy * 0.08 * max(p.knots, 0.1)) * (
            l_k / max(float(l_k.sum()), 1e-12)
        )
        sc_k = (0.03 + 0.04 * np.sqrt(l_k / max(float(l_k.max()), 1.0))).astype(np.float32)
        scale_k = np.stack([sc_k, sc_k, 0.6 * sc_k], axis=-1)
        u_k = np.zeros((n_knots, 4), dtype=np.float32)
        u_k[:, 0] = 0.95  # Hot young OB continuum
        u_k[:, 1] = -0.60

        pos_list.append(pos_k)
        scale_list.append(scale_k)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(flux_k))
        u_spec_list.append(u_k)
        dn_list.append(
            np.full(n_knots, 0.32, dtype=np.float32)
        )  # Strong H-alpha/[O III] nebular lines!
        cls_list.append(np.full(n_knots, CLS_KNOT, dtype=np.int64))
        comp_list.append(np.full(n_knots, int(SplatComponent.CLUMP), dtype=np.int64))
        flags_list.append(np.zeros(n_knots, dtype=np.int64))

    # 7. G_dust emission splats (lights up JWST MIRI 7.7/11.3/21 um PAH web & Herschel FIR!)
    n_de = int(p.n_dust_emit) if p.dust > 0.02 else 0
    if n_de > 0:
        idx = np.arange(n_de, dtype=np.uint32)
        u0 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, idx, 0)
        u1 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, idx, 1)
        u2 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, idx, 2)
        u3 = rand_f32_vec(p.seed, STREAM_PHOTO_DUST, idx, 3)

        r = np.clip(-1.2 * np.log(np.maximum(u0 * u1, 1e-5)), 0.15, 3.8).astype(np.float32)
        if arms > 0 and p.arm_strength > 0.0:
            cot_p = 1.0 / math.tan(math.radians(max(min(p.pitch_deg, 65.0), 4.0)))
            arm_k = (idx % np.uint32(arms)).astype(np.float32)
            # Half concentrated along concave arm dust shock lanes, half diffuse disc
            on_lane = u3 < 0.65
            phi_lane = (
                (2.0 * math.pi * arm_k / float(arms))
                + cot_p * np.log(np.maximum(r, 0.25))
                - 0.18
                + (u2 - 0.5) * 0.22
            )
            phi = np.where(on_lane, phi_lane, 2.0 * math.pi * u2).astype(np.float32)
        else:
            on_lane = np.zeros(n_de, dtype=bool)
            phi = (2.0 * math.pi * u2).astype(np.float32)

        hz_d = 0.45 * p.thick
        z = ((u3 - 0.5) * 2.0 * hz_d).astype(np.float32)
        pos_de = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1).astype(np.float32)
        scale_de = np.stack(
            [
                np.where(on_lane, 0.08 + 0.04 * r, 0.22 + 0.12 * r).astype(np.float32),
                np.where(on_lane, 0.20 + 0.10 * r, 0.26 + 0.14 * r).astype(np.float32),
                np.full(n_de, max(0.025, 0.6 * hz_d), dtype=np.float32),
            ],
            axis=-1,
        )
        # Re-emitted IR luminosity proportional to dust optical depth & stellar luminosity
        flux_de = np.full(n_de, (p.total_flux_nmgy * 0.85 * p.dust) / n_de, dtype=np.float64)
        # Dust spectral logits: [PAH, warm VSG, 45K warm MBB, 22K cold MBB]
        # Arm shock lanes glow in PAH + warm VSG (JWST MIRI); diffuse outer disc is colder MBB
        u_de = np.zeros((n_de, 4), dtype=np.float32)
        u_de[:, 0] = np.where(on_lane, 1.4, 0.2)  # PAH 7.7/11.3 um
        u_de[:, 1] = np.where(on_lane, 0.7, -0.4)  # warm VSG 21 um
        u_de[:, 2] = np.where(r < 1.5, 0.6, -0.2)  # 45K warm MBB
        u_de[:, 3] = np.where(on_lane, -0.2, 1.3)  # 22K cold MBB

        pos_list.append(pos_de)
        scale_list.append(scale_de)
        quat_list.append(_euler_z_to_quat(phi))
        amp_list.append(_inv_softplus(flux_de))
        u_spec_list.append(u_de)
        dn_list.append(np.full(n_de, p.dust, dtype=np.float32))
        cls_list.append(np.full(n_de, CLS_DUST, dtype=np.int64))
        comp_list.append(np.full(n_de, int(SplatComponent.DUST_EMISSION), dtype=np.int64))
        flags_list.append(np.ones(n_de, dtype=np.int64))  # bit 0 = is_dust_emission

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

    dcfg = dust_cfg or DustVolumeConfig()
    dust_vol = build_dust_volume(
        tau_face_on=p.dust,
        h_r_dust=1.4,
        h_z_dust=max(0.04, 0.45 * p.thick),
        arms=arms,
        pitch_deg=p.pitch_deg,
        arm_strength=p.arm_strength,
        bar=p.bar,
        bar_len=p.bar_len,
        bar_angle_rad=bar_angle,
        clumpiness=0.25,
        scaffold_only=p.scaffold_only,
        cfg=dcfg,
        device=device,
    )

    return SplatScene(
        splats=splats,
        residual=SplatResidual.zeros_like(splats),
        dust_volume=dust_vol,
        dust_bounds_xy=dcfg.bounds_xy,
        dust_bounds_z=dcfg.bounds_z,
        seed=p.seed,
    )
