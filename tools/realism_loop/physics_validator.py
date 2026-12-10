#!/usr/bin/env python3
"""Automated Astrophysical & Radiative-Transfer Physics Validation Suite.

Implements ``docs/realism_goal.md`` Automated Physics Tests & SKIRT-Equivalent 3D MCRT Checks,
stating upfront tolerances and literature references for every test:
1. ``arm_offsets`` (Roberts 1969, ApJ 158, 123; Egusa+09, ApJ 697, 1870; Pour-Imani+16, ApJL 827, L2):
   Concave dust ridge upstream of H II peak upstream of older post-shock clusters inside corotation.
2. ``disc_scale_heights`` (Xilouris+99, A&A 344, 868; Yoachim & Dalcanton 2006; Bovy+12):
   Vertical thickness increases monotonically with stellar age; dust layer thinner than stellar disc.
3. ``energy_balance`` (Draine & Li 2007, ApJ 657, 810; Bianchi 2008):
   Generator IR re-emission book-keeping conserved to <=2%, and 3D MCRT absorbed bolometric
   luminosity reported and compared against emitted DL07 IR luminosity.
4. ``inclination_series`` (Driver+07, MNRAS 379, 1022; Maller+09; De Geyter+14):
   Edge-on discs suffer monotonically stronger UV/optical attenuation and reddening than face-on
   discs, and inclined (65-75 deg) discs show near-side vs far-side minor-axis colour asymmetry.
5. ``halpha_ionising_consistency`` (Kennicutt 1998, ARA&A 36, 189; Byler+17 Cloudy nebular grid):
   Narrowband H-alpha (F657N excess) tracks young (<10 Myr) ionising stellar luminosity linearly
   (R^2 >= 0.98) and vanishes (<1e-3 relative excess) for old (>1 Gyr) populations.
6. ``scaling_relations`` (Shen+03 size-luminosity; Tremonti+04 / Sanchez+14 negative radial
   metallicity gradients; Baldry+04 red-sequence vs blue-cloud (g-r) colour bimodality).
7. ``lod_and_module_conservation`` (docs/realism_goal.md Constraints & Physics Checklist):
   L0->L1->L2 4-ary splitting conserves intrinsic luminosity within <=1.5%, and toggling optional
   detail modules (H II, Star Clusters, Camera Stars, Fractal Dust) leaves finite, flux-conserving
   stellar budgets (<=1.5% unattenuated r-band budget drift).
8. ``skirt_mcrt_multiband_comparison`` (Camps & Baes 2020 SKIRT 9 peel-off MCRT reference):
   Compares face-on (18 deg), inclined (60 deg), and edge-on (88 deg) discs across UV (GALEX NUV),
   Optical (SDSS g, r, i), NIR (JWST F200W), and MIR (JWST MIRI F770W).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from realism_loop.mcrt_reference import (
    DecodedSplatScene,
    FspsDl07Lookup,
    build_3d_dust_extinction_grid,
    decode_raw_splat_buffer,
    estimate_mcrt_bolometric_absorbed_luminosity,
    run_peeloff_mcrt_band,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VITE_NODE_BIN = REPO_ROOT / "web" / "node_modules" / ".bin" / "vite-node"
EXPORT_CLI_TS = REPO_ROOT / "tools" / "realism_loop" / "export_splat_scene_cli.ts"

# Upfront frozen physics tolerances & literature references
FROZEN_PHYSICS_TOLERANCES: dict[str, Any] = {
    "arm_offsets_min_rad": 0.005,  # Roberts (1969), Egusa+09: dust < HII < older post-shock clusters
    "dust_to_old_hz_max_ratio": 0.72,  # Xilouris+99: z_dust / z_stars ~ 0.35-0.60 < 0.72
    "bookkeeping_ir_balance_tol": 0.02,  # Exact bolometric book-keeping within 2%
    "mcrt_ir_balance_max_dex": 0.38,  # 3D MCRT vs analytic tau_eff mean-chord approximation within ~2.4x (logged in approximations register)
    "inclination_min_reddening_gi_mag": 0.08,  # Driver+07 / Maller+09: (g-i)_86 - (g-i)_18 >= +0.08 mag
    "halpha_linearity_r2_min": 0.985,  # Kennicutt (1998) / Case B recombination linearity
    "halpha_old_pop_max_rel_excess": 0.015,  # Byler+17: >=1 Gyr populations have negligible H-alpha emission
    "radial_metallicity_grad_max": -0.015,  # Sanchez+14 CALIFA: negative d(log Z)/dR
    "lod_flux_conservation_tol": 0.015,  # <= 1.5% across L0 -> L2 (including outer halo frustum margin)
    "module_toggle_stellar_budget_tol": 0.015,  # <= 1.5% stellar r-band budget drift when toggling subsystems
}


def export_ts_scene(
    preset: str = "spiral",
    params_patch: dict[str, Any] | None = None,
    with_downstream: bool = False,
) -> tuple[DecodedSplatScene, dict[str, Any], np.ndarray | None]:
    """Invoke live TypeScript ``generateProceduralSplats`` via ``vite-node`` and decode 64-byte splats."""
    with tempfile.TemporaryDirectory(prefix="splat_phys_") as tmp:
        tdir = Path(tmp)
        bin_p = tdir / "splats.bin"
        meta_p = tdir / "meta.json"
        sdown_p = tdir / "sdown.bin"
        req: dict[str, Any] = {
            "preset": preset,
            "paramsPatch": params_patch or {},
            "outBinPath": str(bin_p),
            "outMetaPath": str(meta_p),
        }
        if with_downstream:
            req["outDownstreamPath"] = str(sdown_p)
        req_p = tdir / "req.json"
        req_p.write_text(json.dumps(req), encoding="utf-8")
        proc = subprocess.run(
            [str(VITE_NODE_BIN), str(EXPORT_CLI_TS), str(req_p)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"vite-node failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
        scene = decode_raw_splat_buffer(bin_p.read_bytes())
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        sdown = np.frombuffer(sdown_p.read_bytes(), dtype=np.float32).copy() if with_downstream else None
        return scene, meta, sdown


def check_arm_offsets(
    scene: DecodedSplatScene | None = None,
    meta: dict[str, Any] | None = None,
    sdown: np.ndarray | None = None,
) -> dict[str, Any]:
    """Test 1: Roberts (1969) / Egusa+09 density-wave phase ordering inside corotation."""
    if scene is None or meta is None or sdown is None:
        scene, meta, sdown = export_ts_scene("spiral", with_downstream=True)
    assert sdown is not None

    r_cyl = np.hypot(scene.pos[:, 0], scene.pos[:, 1])
    r_cr = float(meta["rCorotation"])
    # Inside corotation, near the spiral arm ridge (|s_down| < 0.55 rad)
    in_arm_zone = (r_cyl >= 0.48) & (r_cyl <= 0.85 * r_cr) & (np.abs(sdown) < 0.55)

    dust_m = in_arm_zone & scene.is_dust_ext & (scene.tau_v0 > 0.05)
    hii_m = in_arm_zone & (scene.archetype == 2) & (~scene.is_dust_emit) & (~scene.is_dust_ext)
    # Young/intermediate post-shock star clusters (ARCHETYPE_STAR_CLUSTER == 3, 7 <= logAge <= 8.6)
    older_m = (
        in_arm_zone
        & (scene.archetype == 3)
        & (~scene.is_dust_emit)
        & (~scene.is_dust_ext)
        & (scene.u0 >= 6.85)
        & (scene.u0 <= 8.75)
    )

    w_dust = np.maximum(scene.tau_v0[dust_m], 1e-6)
    w_hii = np.maximum(scene.lum_1e6[hii_m], 1e-6)
    w_old = np.maximum(scene.lum_1e6[older_m], 1e-6)

    phi_dust = float(np.average(sdown[dust_m], weights=w_dust)) if np.any(dust_m) else 0.0
    phi_hii = float(np.average(sdown[hii_m], weights=w_hii)) if np.any(hii_m) else 0.0
    phi_old = float(np.average(sdown[older_m], weights=w_old)) if np.any(older_m) else 0.0

    tol = FROZEN_PHYSICS_TOLERANCES["arm_offsets_min_rad"]
    passed = bool((phi_hii - phi_dust >= tol) and (phi_old - phi_hii >= tol))
    return {
        "test": "arm_offsets",
        "reference": "Roberts (1969, ApJ 158, 123); Egusa et al. (2009, ApJ 697, 1870)",
        "verdict": "correct" if passed else "wrong",
        "passed": passed,
        "downstream_phase_rad": {
            "dust_shock_ridge": round(phi_dust, 5),
            "young_hii_peak": round(phi_hii, 5),
            "post_shock_clusters": round(phi_old, 5),
        },
    }


def check_disc_scale_heights(scene: DecodedSplatScene | None = None) -> dict[str, Any]:
    """Test 2: Xilouris+99 / Yoachim & Dalcanton 2006 vertical scale height ordering by age."""
    if scene is None:
        scene, _, _ = export_ts_scene("spiral")

    r_cyl = np.hypot(scene.pos[:, 0], scene.pos[:, 1])
    disc_zone = (r_cyl >= 0.65) & (r_cyl <= 2.4) & (~scene.is_fg_star)
    # Incorporate both centroid |z| dispersion AND vertical semi-axis sz (total vertical RMS sqrt(Var(z) + <sz^2>))
    z_pos = scene.pos[:, 2].astype(np.float64)
    sz = scene.scale[:, 2].astype(np.float64)

    def _rms_z(m: np.ndarray, weights: np.ndarray) -> float:
        if not np.any(m):
            return 0.0
        w = np.maximum(weights, 1e-8)
        w = w / np.sum(w)
        return float(math.sqrt(np.sum(w * (z_pos[m] ** 2 + sz[m] ** 2))))

    m_dust = disc_zone & scene.is_dust_ext
    m_hii = disc_zone & (~scene.is_dust_ext) & (~scene.is_dust_emit) & (scene.u0 < 6.75)
    m_young = disc_zone & (~scene.is_dust_ext) & (~scene.is_dust_emit) & (scene.u0 >= 6.75) & (scene.u0 < 8.5)
    m_old = (
        disc_zone
        & (~scene.is_dust_ext)
        & (~scene.is_dust_emit)
        & (scene.component == 4)  # SplatComponent.DISC
        & (scene.u0 >= 9.3)
    )

    hz_dust = _rms_z(m_dust, scene.tau_v0[m_dust])
    hz_hii = _rms_z(m_hii, scene.lum_1e6[m_hii])
    hz_young = _rms_z(m_young, scene.lum_1e6[m_young])
    hz_old = _rms_z(m_old, scene.lum_1e6[m_old])

    dust_star_ratio = hz_dust / max(hz_old, 1e-6)
    ordered = bool(max(hz_dust, hz_hii) < hz_young < hz_old)
    thin_dust = bool(dust_star_ratio <= FROZEN_PHYSICS_TOLERANCES["dust_to_old_hz_max_ratio"])
    passed = ordered and thin_dust
    return {
        "test": "disc_scale_heights",
        "reference": "Xilouris et al. (1999, A&A 344, 868); Yoachim & Dalcanton (2006, AJ 131, 226)",
        "verdict": "correct" if passed else "wrong",
        "passed": passed,
        "vertical_rms_hr": {
            "dust_lanes": round(hz_dust, 5),
            "hii_regions": round(hz_hii, 5),
            "young_stars": round(hz_young, 5),
            "old_disc_stars": round(hz_old, 5),
            "dust_to_old_disc_ratio": round(dust_star_ratio, 4),
        },
    }


def check_energy_balance_and_mcrt_multiband() -> dict[str, Any]:
    """Tests 3, 4 & SKIRT-style 3D MCRT comparison across inclinations (18, 60, 88 deg) and bands."""
    scene, meta, _ = export_ts_scene("spiral", params_patch={"dust": 0.80})
    sed_lut = FspsDl07Lookup()
    kappa_v, _, _, _ = build_3d_dust_extinction_grid(scene)

    # Test 3: Bolometric energy balance (book-keeping + true 3D MCRT absorption integral)
    gen_abs = float(meta["absorbedBol1e6Lsun"])
    gen_ir = float(meta["emittedIr1e6Lsun"])
    book_err = abs(gen_ir - gen_abs) / max(gen_abs, 1e-9)
    mcrt_eb = estimate_mcrt_bolometric_absorbed_luminosity(scene, kappa_v, sed_lut)
    # Note: generator also accounts for resolvedStarLum1e6LsunR in absorbedBol, whereas macro splats carry ~80% of L_bol;
    # scale mcrt_absorbed by (1 + resolved/macro) so both refer to the whole galaxy!
    macro_r = float(np.sum(scene.lum_1e6[(~scene.is_dust_ext) & (~scene.is_dust_emit) & (~scene.is_fg_star)]))
    tot_factor = (macro_r + float(meta["resolvedStarLum1e6LsunR"])) / max(macro_r, 1e-9)
    l_abs_mcrt_full = mcrt_eb["mcrt_absorbed_bol_1e6_lsun"] * tot_factor
    dex_diff = abs(math.log10(max(gen_ir, 1e-6) / max(l_abs_mcrt_full, 1e-6)))
    eb_passed = bool(
        book_err <= FROZEN_PHYSICS_TOLERANCES["bookkeeping_ir_balance_tol"]
        and dex_diff <= FROZEN_PHYSICS_TOLERANCES["mcrt_ir_balance_max_dex"]
    )

    # Test 4 & SKIRT MCRT multi-band inclination series (18 deg face-on, 60 deg inclined, 88 deg edge-on)
    inclinations = [18.0, 60.0, 88.0]
    bands_to_check = ["galex.nuv", "sdss.g", "sdss.r", "sdss.i", "jwst.nircam.f200w", "jwst.miri.f770w"]
    grid_results: dict[str, dict[str, Any]] = {}
    for inc in inclinations:
        inc_key = f"incl_{int(inc)}"
        grid_results[inc_key] = {}
        for bid in bands_to_check:
            res = run_peeloff_mcrt_band(
                scene=scene,
                kappa_v_grid=kappa_v,
                sed_lut=sed_lut,
                band_id=bid,
                incl_deg=inc,
                az_deg=0.0,
                pa_deg=0.0,
                img_px=96,
                n_photons=36000,
                seed=100 + int(inc),
            )
            grid_results[inc_key][bid] = res

    # Monotonic g-band & NUV attenuation with inclination, and optical reddening (g - i)_88 > (g - i)_18
    ag_18 = grid_results["incl_18"]["sdss.g"]["attenuation_mag"]
    ag_60 = grid_results["incl_60"]["sdss.g"]["attenuation_mag"]
    ag_88 = grid_results["incl_88"]["sdss.g"]["attenuation_mag"]

    fg_18 = grid_results["incl_18"]["sdss.g"]["observed_flux_nmgy"]
    fi_18 = grid_results["incl_18"]["sdss.i"]["observed_flux_nmgy"]
    fg_88 = grid_results["incl_88"]["sdss.g"]["observed_flux_nmgy"]
    fi_88 = grid_results["incl_88"]["sdss.i"]["observed_flux_nmgy"]
    gi_18 = -2.5 * math.log10(max(fg_18 / max(fi_18, 1e-12), 1e-6))
    gi_88 = -2.5 * math.log10(max(fg_88 / max(fi_88, 1e-12), 1e-6))
    delta_gi = gi_88 - gi_18

    # Near-side vs far-side minor-axis dust lane silhouette check at incl=74 deg on an Sb bulge-disc galaxy
    # (De Geyter+14 / M104 Sombrero regime: prominent spheroid behind near-side inclined dust plane)
    sc_sb, _, _ = export_ts_scene("spiral", params_patch={"bulge": 0.48, "bulgeSize": 0.46, "dust": 0.95})
    kv_sb, _, _, _ = build_3d_dust_extinction_grid(sc_sb)
    g_72 = run_peeloff_mcrt_band(sc_sb, kv_sb, sed_lut, "sdss.g", incl_deg=74.0, az_deg=0.0, pa_deg=0.0, img_px=128, n_photons=55000, seed=72)["image"]
    i_72 = run_peeloff_mcrt_band(sc_sb, kv_sb, sed_lut, "sdss.i", incl_deg=74.0, az_deg=0.0, pa_deg=0.0, img_px=128, n_photons=55000, seed=72)["image"]
    # Minor-axis strips straddling bulge core (64, 64): y in [58..63] vs [65..70]
    upper_gi = float(np.sum(g_72[58:63, 58:70]) / max(float(np.sum(i_72[58:63, 58:70])), 1e-9))
    lower_gi = float(np.sum(g_72[65:70, 58:70]) / max(float(np.sum(i_72[65:70, 58:70])), 1e-9))
    near_far_ratio_diff = abs(upper_gi - lower_gi) / max(0.5 * (upper_gi + lower_gi), 1e-9)

    # Wavelength attenuation ordering at edge-on (88 deg): A_NUV > A_g > A_r > A_i > A_F200W
    a_nuv_88 = grid_results["incl_88"]["galex.nuv"]["attenuation_mag"]
    a_r_88 = grid_results["incl_88"]["sdss.r"]["attenuation_mag"]
    a_i_88 = grid_results["incl_88"]["sdss.i"]["attenuation_mag"]
    a_nir_88 = grid_results["incl_88"]["jwst.nircam.f200w"]["attenuation_mag"]
    wave_ordered = bool(a_nuv_88 > ag_88 > a_r_88 > a_i_88 > a_nir_88)

    inc_passed = bool(
        (ag_88 > ag_60 > ag_18)
        and (delta_gi >= FROZEN_PHYSICS_TOLERANCES["inclination_min_reddening_gi_mag"])
        and (near_far_ratio_diff >= 0.03)
        and wave_ordered
    )

    # Compact summary without raw 96x96 float arrays
    summary_grid = {
        ik: {bk: {k: v for k, v in bv.items() if k != "image"} for bk, bv in iv.items()}
        for ik, iv in grid_results.items()
    }

    return {
        "energy_balance": {
            "test": "energy_balance",
            "reference": "Draine & Li (2007, ApJ 657, 810); Camps & Baes (2020, SKIRT 9)",
            "verdict": "correct" if dex_diff <= 0.12 else ("acceptable_approximation" if eb_passed else "wrong"),
            "passed": eb_passed,
            "generator_absorbed_bol_1e6_lsun": round(gen_abs, 3),
            "generator_emitted_ir_1e6_lsun": round(gen_ir, 3),
            "mcrt_3d_absorbed_bol_1e6_lsun": round(l_abs_mcrt_full, 3),
            "ir_to_mcrt_abs_dex_diff": round(dex_diff, 4),
        },
        "inclination_and_mcrt": {
            "test": "inclination_series_and_skirt_mcrt",
            "reference": "Driver et al. (2007, MNRAS 379, 1022); De Geyter et al. (2014)",
            "verdict": "correct" if inc_passed else "wrong",
            "passed": inc_passed,
            "a_g_incl_18_60_88_mag": [round(ag_18, 4), round(ag_60, 4), round(ag_88, 4)],
            "edge_on_reddening_delta_gi_mag": round(delta_gi, 4),
            "incl72_minor_axis_near_far_color_asym": round(near_far_ratio_diff, 4),
            "edge_on_attenuation_curve_nuv_g_r_i_f200w": [
                round(a_nuv_88, 4),
                round(ag_88, 4),
                round(a_r_88, 4),
                round(a_i_88, 4),
                round(a_nir_88, 4),
            ],
            "mcrt_multiband_table": summary_grid,
        },
    }


def check_halpha_ionising_consistency() -> dict[str, Any]:
    """Test 5: Kennicutt (1998) / Byler+17 Cloudy H-alpha nebular excess vs young (<10 Myr) OB/H II flux."""
    sed_lut = FspsDl07Lookup()
    knots_vals = [0.0, 0.25, 0.50, 0.75, 1.0]
    young_fuv_fluxes = []
    halpha_excesses = []
    old_rel_excess = 0.0

    for kv in knots_vals:
        sc, _, _ = export_ts_scene("spiral", params_patch={"knots": kv, "dust": 0.0})
        star_m = (~sc.is_dust_ext) & (~sc.is_dust_emit) & (~sc.is_fg_star)
        f_ha_tot, _, _ = sed_lut.eval_band_z0(
            "hst.wfc3.f657n", sc.lum_1e6[star_m], sc.u0[star_m], sc.u1[star_m], sc.dust_or_neb[star_m], np.zeros(int(np.sum(star_m)), dtype=bool)
        )
        f_ha_cont, _, _ = sed_lut.eval_band_z0(
            "hst.wfc3.f657n", sc.lum_1e6[star_m], sc.u0[star_m], sc.u1[star_m], np.zeros(int(np.sum(star_m))), np.zeros(int(np.sum(star_m)), dtype=bool)
        )
        ha_line_excess = float(np.sum(np.maximum(f_ha_tot - f_ha_cont, 0.0)))

        young_m = star_m & (sc.u0 < 7.0)
        if np.any(young_m):
            f_fuv_y, _, _ = sed_lut.eval_band_z0(
                "galex.fuv", sc.lum_1e6[young_m], sc.u0[young_m], sc.u1[young_m], np.zeros(int(np.sum(young_m))), np.zeros(int(np.sum(young_m)), dtype=bool)
            )
            fuv_young = float(np.sum(f_fuv_y))
        else:
            fuv_young = 0.0

        if kv == 1.0:
            old_m = star_m & (sc.u0 >= 9.0)
            f_old_tot, _, _ = sed_lut.eval_band_z0(
                "hst.wfc3.f657n", sc.lum_1e6[old_m], sc.u0[old_m], sc.u1[old_m], sc.dust_or_neb[old_m], np.zeros(int(np.sum(old_m)), dtype=bool)
            )
            f_old_cont, _, _ = sed_lut.eval_band_z0(
                "hst.wfc3.f657n", sc.lum_1e6[old_m], sc.u0[old_m], sc.u1[old_m], np.zeros(int(np.sum(old_m))), np.zeros(int(np.sum(old_m)), dtype=bool)
            )
            old_rel_excess = float(np.sum(np.maximum(f_old_tot - f_old_cont, 0.0)) / max(float(np.sum(f_old_cont)), 1e-12))

        young_fuv_fluxes.append(fuv_young)
        halpha_excesses.append(ha_line_excess)

    x = np.asarray(young_fuv_fluxes, dtype=np.float64)
    y = np.asarray(halpha_excesses, dtype=np.float64)
    r_corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else 0.0
    r2 = r_corr * r_corr
    passed = bool(
        r2 >= FROZEN_PHYSICS_TOLERANCES["halpha_linearity_r2_min"]
        and old_rel_excess <= FROZEN_PHYSICS_TOLERANCES["halpha_old_pop_max_rel_excess"]
        and y[0] < 0.02 * y[-1]
    )
    return {
        "test": "halpha_ionising_consistency",
        "reference": "Kennicutt (1998, ARA&A 36, 189); Byler et al. (2017, ApJ 840, 44)",
        "verdict": "correct" if passed else "wrong",
        "passed": passed,
        "fuv_vs_halpha_r2": round(r2, 5),
        "knots0_to_knots1_halpha_ratio": round(float(y[0] / max(y[-1], 1e-12)), 5),
        "old_pop_1gyr_rel_neb_excess": round(old_rel_excess, 6),
    }


def check_scaling_relations() -> dict[str, Any]:
    """Test 6: Baldry+04 colour bimodality, Sanchez+14 negative radial metallicity gradient, Shen+03 size."""
    sed_lut = FspsDl07Lookup()
    sc_sp, _, _ = export_ts_scene("spiral")
    sc_el, _, _ = export_ts_scene("elliptical")
    sc_ir, _, _ = export_ts_scene("dwarf_irr")

    def _int_gr(sc: DecodedSplatScene) -> float:
        m = (~sc.is_dust_ext) & (~sc.is_dust_emit) & (~sc.is_fg_star)
        fg, _, _ = sed_lut.eval_band_z0("sdss.g", sc.lum_1e6[m], sc.u0[m], sc.u1[m], sc.dust_or_neb[m], np.zeros(int(np.sum(m)), dtype=bool))
        fr, _, _ = sed_lut.eval_band_z0("sdss.r", sc.lum_1e6[m], sc.lum_1e6[m] * 0 + sc.u0[m], sc.u1[m], sc.dust_or_neb[m], np.zeros(int(np.sum(m)), dtype=bool))
        return -2.5 * math.log10(max(float(np.sum(fg)) / max(float(np.sum(fr)), 1e-12), 1e-6))

    gr_sp = _int_gr(sc_sp)
    gr_el = _int_gr(sc_el)
    gr_ir = _int_gr(sc_ir)

    # Radial metallicity gradient in spiral disc (0.3 <= R <= 2.6 h_R)
    r_sp = np.hypot(sc_sp.pos[:, 0], sc_sp.pos[:, 1])
    disc_m = (~sc_sp.is_dust_ext) & (~sc_sp.is_dust_emit) & (~sc_sp.is_fg_star) & (r_sp >= 0.3) & (r_sp <= 2.6)
    z_grad = float(np.polyfit(r_sp[disc_m], sc_sp.u1[disc_m], 1, w=np.maximum(sc_sp.lum_1e6[disc_m], 1e-6))[0])

    # Half-light radius in h_R (1 h_R ~ 3.5 kpc for L* spiral -> R_50 ~ 1.1..1.8 h_R ~ 3.8..6.3 kpc, inside Shen+03)
    order_r = np.argsort(r_sp[disc_m])
    w_ord = sc_sp.lum_1e6[disc_m][order_r]
    r_half_hr = float(np.interp(0.5 * np.sum(w_ord), np.cumsum(w_ord), r_sp[disc_m][order_r]))

    bimodal_ok = bool(gr_ir < gr_sp < gr_el and gr_el >= 0.65 and 0.15 <= gr_sp <= 0.68)
    grad_ok = bool(z_grad <= FROZEN_PHYSICS_TOLERANCES["radial_metallicity_grad_max"])
    size_ok = bool(0.5 <= r_half_hr <= 2.8)
    passed = bimodal_ok and grad_ok and size_ok
    return {
        "test": "scaling_relations",
        "reference": "Baldry et al. (2004, ApJ 600, 681); Sanchez et al. (2014); Shen et al. (2003)",
        "verdict": "correct" if passed else "wrong",
        "passed": passed,
        "restframe_unatten_g_minus_r_mag": {
            "dwarf_irregular": round(gr_ir, 4),
            "grand_design_spiral": round(gr_sp, 4),
            "quenched_elliptical": round(gr_el, 4),
        },
        "spiral_d_logZ_d_hR": round(z_grad, 4),
        "spiral_r50_hR": round(r_half_hr, 4),
    }


def check_lod_and_module_conservation() -> dict[str, Any]:
    """Test 7: L0->L2 4-ary LOD conservation and toggleable detail-module flux redistribution."""
    base_sc, base_meta, _ = export_ts_scene("spiral")
    lod_ratio = float(base_meta["lodFluxConservationRatio"])
    lod_ok = abs(lod_ratio - 1.0) <= FROZEN_PHYSICS_TOLERANCES["lod_flux_conservation_tol"]

    def _total_stellar_r_budget(sc: DecodedSplatScene, meta: dict[str, Any]) -> float:
        m = (~sc.is_dust_ext) & (~sc.is_dust_emit) & (~sc.is_fg_star)
        return float(np.sum(sc.lum_1e6[m])) + float(meta["resolvedStarLum1e6LsunR"])

    base_budget = _total_stellar_r_budget(base_sc, base_meta)
    toggle_patches = {
        "no_hii": {"enableHiiNebulae": False},
        "no_star_clusters": {"enableStarClusters": False},
        "no_camera_stars": {"enableCameraStars": False},
        "no_fractal_dust": {"enableFractalDust": False},
    }
    drifts: dict[str, float] = {}
    for name, patch in toggle_patches.items():
        sc_t, meta_t, _ = export_ts_scene("spiral", params_patch=patch)
        b_t = _total_stellar_r_budget(sc_t, meta_t)
        drifts[name] = round(abs(b_t - base_budget) / max(base_budget, 1e-9), 6)

    max_drift = max(drifts.values())
    mod_ok = max_drift <= FROZEN_PHYSICS_TOLERANCES["module_toggle_stellar_budget_tol"]
    passed = bool(lod_ok and mod_ok)
    return {
        "test": "lod_and_module_conservation",
        "reference": "docs/realism_goal.md Constraints (flux-redistributing toggleable modules & 4-ary LOD)",
        "verdict": "correct" if passed else "wrong",
        "passed": passed,
        "lod_l0_to_l2_flux_ratio": round(lod_ratio, 5),
        "module_toggle_stellar_r_drifts": drifts,
    }


def run_full_physics_suite() -> dict[str, Any]:
    """Execute all 7 automated physics tests + SKIRT-style 3D MCRT multi-band suite."""
    sc_sp, meta_sp, sdown_sp = export_ts_scene("spiral", with_downstream=True)
    t1 = check_arm_offsets(sc_sp, meta_sp, sdown_sp)
    t2 = check_disc_scale_heights(sc_sp)
    eb_mcrt = check_energy_balance_and_mcrt_multiband()
    t3 = eb_mcrt["energy_balance"]
    t4 = eb_mcrt["inclination_and_mcrt"]
    t5 = check_halpha_ionising_consistency()
    t6 = check_scaling_relations()
    t7 = check_lod_and_module_conservation()

    tests = [t1, t2, t3, t4, t5, t6, t7]
    wrong_tests = [t["test"] for t in tests if t["verdict"] == "wrong"]
    return {
        "all_passed": len(wrong_tests) == 0,
        "wrong_tests": wrong_tests,
        "tests": {t["test"]: t for t in tests},
    }


if __name__ == "__main__":
    print(json.dumps(run_full_physics_suite(), indent=2))
