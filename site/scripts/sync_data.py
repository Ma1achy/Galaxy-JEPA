"""Sync experimental JSON data and WebP figures into site/public/ for Vite / GitHub Pages."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "docs" / "exp_v1"
FIG_DIR = ROOT / "assets" / "exp_v1"
PUB_DATA = ROOT / "site" / "public" / "data"
PUB_FIGS = ROOT / "site" / "public" / "figures"


def main() -> None:
    PUB_DATA.mkdir(parents=True, exist_ok=True)
    PUB_FIGS.mkdir(parents=True, exist_ok=True)

    # 1. Build compact core summary payload for Chapters 1–3 & 5
    p2 = json.loads((EXP_DIR / "phase2_pooling_baselines.json").read_text())
    p2_rows = {(r["model"], r["readout"]): r for r in p2["summary_table"]}

    arms = ["c4_lejepa_d4", "b1_beta0", "c1_ijepa_d4", "b2_beta05", "c2_moco_d4", "c3_mae_d4", "b3_sigreg"]
    trajectories = {}
    for arm in arms:
        tr = json.loads((EXP_DIR / f"{arm}_trajectory.json").read_text())
        trajectories[arm] = {
            "epochs": [round(float(s["epoch"]), 2) for s in tr["segments"]],
            "mean_b11": [round(float(s["probe"]["readouts"]["mean_b11"]["median_binary_auc"]), 4) for s in tr["segments"]],
            "gmask15_b11": [round(float(s["probe"]["readouts"]["gmask15_b11"]["median_binary_auc"]), 4) for s in tr["segments"]],
        }

    ax = json.loads((EXP_DIR / "phase6_axes_h2a_and_circuits.json").read_text())
    p7 = json.loads((EXP_DIR / "phase7_platos_key.json").read_text())
    p9 = json.loads((EXP_DIR / "phase9_subspace.json").read_text())
    shapes3d = json.loads((EXP_DIR / "phase9b_axis_shapes_3d.json").read_text())
    p10 = json.loads((EXP_DIR / "phase10_flagship5.json").read_text())
    p11 = json.loads((EXP_DIR / "phase11_semantic_mechanics.json").read_text())

    core = {
        "trajectories": trajectories,
        "baselines": {
            "supervised_vit": round(float(p2_rows[("supervised_vit_s16", "gmask25_b11_e2e")]["median_binary_auc"]), 4),
            "tabular_sdss": round(float(p2_rows[("tabular_photometry_hgb", "sdss_15feat")]["median_binary_auc"]), 4),
            "untrained_mean": round(float(p2_rows[("untrained_s0", "mean_b11")]["median_binary_auc"]), 4),
            "untrained_gmask": round(float(p2_rows[("untrained_s0", "gmask15_b11")]["median_binary_auc"]), 4),
        },
        "depth_medians": ax["medians_by_kind"],
        "phase7": {
            "models": p7["models"],
            "native": p7["native_scores"],
            "cka": p7["cka"],
            "xfer8": p7["platos_key_transfer_8"],
        },
        "phase9_sweep": p9["pillar12_rank_sweep"]["pair_sweeps"],
        "shapes3d": shapes3d,
        "phase10_tomo": p10["exp1_spectral_tomography"],
        "phase11": p11,
    }
    (PUB_DATA / "core.json").write_text(json.dumps(core, separators=(",", ":")))

    # 2. Copy Phase 11F Goodfire Microscope (34,828-galaxy firing spectrum + thumbnails)
    for fname in [
        "phase11f_goodfire_microscope.json",
        "phase11g_full384_deep_dive.json",
        "phase11h_geometric_wheels.json",
        "phase12a_computational_equiv.json",
        "phase12b_commutation_and_dynamics.json",
        "phase12c_all9_manifolds.json",
    ]:
        src = EXP_DIR / fname
        if src.exists():
            shutil.copy2(src, PUB_DATA / fname)
            print(f"  Copied {fname} ({src.stat().st_size / 1024:.1f} KB)")

    # 3. Convert curated archival figures to crisp WebP (for collapsible archival drawers & key visual panels)
    keep_figs = [
        "fig0_galaxy_cutouts_and_sky_tokens.png",
        "fig1_pooling_and_ssl_families.png",
        "fig4_geometry_cka_and_span.png",
        "fig9_phase7_decals_referee.png",
        "fig10_found_directions_strips.png",
        "fig12_artefact_clusters.png",
        "fig16_phase10_anatomy.png",
        "fig20_spatial_maps_attention_and_patching.png",
        "fig24_neuron_feature_visualization.png",
    ]
    for fn in keep_figs:
        p = FIG_DIR / fn
        if not p.exists():
            continue
        out = PUB_FIGS / fn.replace(".png", ".webp")
        im = Image.open(p).convert("RGB")
        im.save(out, format="WEBP", quality=88, method=4)
    print(f"Synced core.json + {len(list(PUB_FIGS.glob('*.webp')))} WebP figures to site/public/.")


if __name__ == "__main__":
    main()
