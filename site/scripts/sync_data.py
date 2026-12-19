"""Sync all experimental JSON data into site/public/data/ for full interactive HTML figures (zero hidden static figures)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "docs" / "exp_v1"
PUB_DATA = ROOT / "site" / "public" / "data"


def main() -> None:
    PUB_DATA.mkdir(parents=True, exist_ok=True)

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
    lad = json.loads((EXP_DIR / "phase6_ladder_summary.json").read_text())
    p7 = json.loads((EXP_DIR / "phase7_platos_key.json").read_text())
    dec = json.loads((EXP_DIR / "phase7_decals_referee.json").read_text())
    art = json.loads((EXP_DIR / "phase7_artefact_clusters.json").read_text())
    p9 = json.loads((EXP_DIR / "phase9_subspace.json").read_text())
    p10 = json.loads((EXP_DIR / "phase10_flagship5.json").read_text())
    p11 = json.loads((EXP_DIR / "phase11_semantic_mechanics.json").read_text())

    encs_5 = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"]
    tags = {
        "c4_lejepa_d4": "C4_LEJEPA_D4",
        "c2_moco_d4": "C2_MOCO_D4",
        "b1_beta0": "B1_BETA0",
        "c1_ijepa_d4": "C1_IJEPA_D4",
        "c3_mae_d4": "C3_MAE_D4",
    }

    ladder_rows = []
    for fk, fd in lad["c4_lejepa_d4"]["E5_ladder"]["per_feature_full"].items():
        ladder_rows.append(
            {
                "feature": fk,
                "group": fk.split("_")[0],
                "bar": fd["bar"],
                "models": {
                    e: {
                        "auc": round(float(lad[e]["E5_ladder"]["per_feature_full"][fk]["auc"]), 4),
                        "rung": lad[e]["E5_ladder"]["per_feature_full"][fk]["rung"],
                    }
                    for e in encs_5
                },
            }
        )

    sae_cards = []
    for enc in encs_5:
        dd = lad[enc]["E24_dd"]
        tag = tags[enc]
        for cfg in ["b6_x8", "b6_x16", "b11_x8", "b11_x16"]:
            c = dd["S3_configs"][f"{tag}_{cfg}"]
            layer, mult = cfg.split("_")
            sae_cards.append(
                {
                    "enc": enc,
                    "layer": layer,
                    "mult": mult,
                    "latents": 3072 if mult == "x8" else 6144,
                    "state": c["state"],
                    "ve": round(c["variance_explained"] * 100, 1),
                    "dead": round(c["dead_frac"] * 100, 1),
                    "mean_drop": round(c["mean_drop"], 4),
                }
            )

    label_eff = {
        enc: {
            "n90": lad[enc]["E20_aa1"]["n90_lit_med"],
            "n95": lad[enc]["E20_aa1"]["n95_lit_med"],
            "full_med_auc": round(float(lad[enc]["E5_ladder"]["full_median_auc"]), 4),
        }
        for enc in encs_5
    }

    core = {
        "pooling_table": p2["summary_table"],
        "trajectories": trajectories,
        "baselines": {
            "supervised_vit": round(float(p2_rows[("supervised_vit_s16", "gmask25_b11_e2e")]["median_binary_auc"]), 4),
            "tabular_sdss": round(float(p2_rows[("tabular_photometry_hgb", "sdss_15feat")]["median_binary_auc"]), 4),
            "untrained_mean": round(float(p2_rows[("untrained_s0", "mean_b11")]["median_binary_auc"]), 4),
        },
        "depth_medians": ax["medians_by_kind"],
        "depth_targets": ax["targets"],
        "ladder_rows": ladder_rows,
        "sae_cards": sae_cards,
        "label_eff": label_eff,
        "decals": dec,
        "artefacts": art["part2_controlled_injection"],
        "phase7": {
            "models": p7["models"],
            "native": p7["native_scores"],
            "cka": p7["cka"],
            "xfer8": p7["platos_key_transfer_8"],
        },
        "phase9_sweep": p9["pillar12_rank_sweep"]["pair_sweeps"],
        "phase10_tomo": p10["exp1_spectral_tomography"],
        "phase10_nuisance": p10["exp2_nuisance_conditioned_platos_key"],
        "phase10_consensus": p10["exp3_multi_model_consensus"],
        "phase11": p11,
    }
    (PUB_DATA / "core.json").write_text(json.dumps(core, separators=(",", ":")))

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
    print("Synced expanded core.json + all JSON datasets to site/public/data/.")


if __name__ == "__main__":
    main()
