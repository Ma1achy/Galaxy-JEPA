# ruff: noqa: E501
"""Build the interactive, LaTeX-styled HTML manuscript for the Galaxy-JEPA exp_v1 programme.

Reads committed JSON artefacts under ``docs/exp_v1/`` and writes a self-contained,
offline-capable interactive HTML paper to ``docs/exp_v1/exp_v1_paper.html``.
"""

from __future__ import annotations

import base64
import io
import json
import pathlib
import re

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "exp_v1"
OUT_HTML = EXP_DIR / "exp_v1_paper.html"


def _load(name: str) -> dict:
    return json.loads((EXP_DIR / name).read_text())


def _build_payload() -> dict:
    """Extract a compact JSON payload for all interactive browser widgets."""
    p2 = _load("phase2_pooling_baselines.json")
    p2_rows = {(r["model"], r["readout"]): r for r in p2["summary_table"]}

    # 1. Trajectories for all 7 arms across 3 readouts (binary AUC & physical partial rho)
    arms = [
        "c4_lejepa_d4",
        "b1_beta0",
        "c1_ijepa_d4",
        "b2_beta05",
        "c2_moco_d4",
        "c3_mae_d4",
        "b3_sigreg",
    ]
    trajectories: dict[str, dict] = {}
    for arm in arms:
        tr = _load(f"{arm}_trajectory.json")
        epochs = [round(float(s["epoch"]), 2) for s in tr["segments"]]
        ro_map: dict[str, dict[str, list[float]]] = {}
        for ro in ["mean_b11", "gmask15_b11"]:
            ro_map[ro] = {
                "binary": [
                    round(float(s["probe"]["readouts"][ro]["median_binary_auc"]), 4)
                    for s in tr["segments"]
                ],
                "phys": [
                    round(float(s["probe"]["readouts"][ro]["median_physical_partial"]), 4)
                    for s in tr["segments"]
                ],
            }
        trajectories[arm] = {"epochs": epochs, "readouts": ro_map}

    baselines = {
        "supervised_binary": round(
            float(p2_rows[("supervised_vit_s16", "gmask25_b11_e2e")]["median_binary_auc"]), 4
        ),
        "supervised_phys": round(
            float(p2_rows[("supervised_vit_s16", "gmask25_b11_e2e")]["median_physical_partial"]), 4
        ),
        "tabular_binary": round(
            float(p2_rows[("tabular_photometry_hgb", "sdss_15feat")]["median_binary_auc"]), 4
        ),
        "untrained": {
            ro: {
                "binary": round(float(p2_rows[("untrained_s0", ro)]["median_binary_auc"]), 4),
                "phys": round(float(p2_rows[("untrained_s0", ro)]["median_physical_partial"]), 4),
            }
            for ro in ["mean_b11", "gmask15_b11"]
        },
    }

    # 2. 12-block Axes H2a + EFIGI OOD (all 41 targets + 3 kind medians)
    ax = _load("phase6_axes_h2a_and_circuits.json")
    models_6 = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4", "A1"]
    axes_targets: dict[str, dict] = {}
    for kind, label in [
        ("binary", "MEDIAN: All 30 GZ2 Binary Targets (AUC)"),
        ("ordinal", "MEDIAN: All 4 GZ2 Ordinal Targets (Kendall τ)"),
        ("efigi", "MEDIAN: All 7 EFIGI OOD Targets (Kendall τ)"),
    ]:
        axes_targets[f"__median_{kind}"] = {
            "kind": f"median_{kind}",
            "label": label,
            "metric": "AUC" if kind == "binary" else "Kendall τ",
            "curves": {
                m: [round(float(v), 4) for v in ax["medians_by_kind"][kind][m]]
                for m in [*models_6, "untrained_max"]
            },
        }
    for tk, tv in ax["targets"].items():
        curves = {
            m: [round(float(v), 4) for v in tv["metric_by_block"][m]]
            for m in models_6
            if m in tv["metric_by_block"]
        }
        curves["untrained_max"] = [round(float(v), 4) for v in tv["untrained_max_by_block"]]
        axes_targets[tk] = {
            "kind": tv["kind"],
            "label": f"[{tv['kind'].upper()}] {tv.get('label', tk)}",
            "metric": "AUC" if tv["kind"] == "binary" else "Kendall τ",
            "curves": curves,
        }

    # 3. 37-answer E5 P2 ladder + E24 20-SAE matrix
    lad = _load("phase6_ladder_summary.json")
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
        qgroup = fk.split("_")[0]
        row = {
            "feature": fk,
            "group": qgroup,
            "bar": fd["bar"],
            "models": {
                e: {
                    "auc": lad[e]["E5_ladder"]["per_feature_full"][fk]["auc"],
                    "rung": lad[e]["E5_ladder"]["per_feature_full"][fk]["rung"],
                }
                for e in encs_5
            },
        }
        ladder_rows.append(row)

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
                    "ve": round(c["variance_explained"] * 100, 2),
                    "dead": round(c["dead_frac"] * 100, 1),
                    "mean_drop": round(c["mean_drop"], 4),
                    "max_drop": round(c["max_drop"], 4),
                    "n_powered": c["n_powered"],
                    "s1_max_rho": round(dd["part4b"]["max_abs_rho"], 4),
                    "s1_cand": dd["part4b"]["n_candidates"],
                }
            )

    p7 = _load("phase7_platos_key.json")
    dec = _load("phase7_decals_referee.json")
    dirs = _load("phase7_directions_and_shapes.json")
    p9 = _load("phase9_subspace.json")
    shapes3d = _load("phase9b_axis_shapes_3d.json")
    p10 = _load("phase10_flagship5.json")
    atlas11b = _load("phase11b_neuron_atlas.json")
    thumbs11b = _load("phase11b_neuron_thumbs.json")
    wheels11d = _load("phase11d_goodfire_wheels.json") if (EXP_DIR / "phase11d_goodfire_wheels.json").exists() else None
    p12a = _load("phase12a_computational_equiv.json") if (EXP_DIR / "phase12a_computational_equiv.json").exists() else None

    return {
        "trajectories": trajectories,
        "baselines": baselines,
        "axes_targets": axes_targets,
        "ladder_rows": ladder_rows,
        "sae_cards": sae_cards,
        "phase7": {
            "models": p7["models"],
            "native": p7["native_scores"],
            "cka": p7["cka"],
            "mknn10": p7["mutual_knn_10"],
            "xfer8": p7["platos_key_transfer_8"],
            "xfer37": p7["platos_key_transfer_37"],
        },
        "decals": dec,
        "directions": dirs,
        "phase9_sweep": p9["pillar12_rank_sweep"]["pair_sweeps"],
        "shapes3d": shapes3d,
        "phase10_tomo": p10["exp1_spectral_tomography"],
        "neuron_atlas": atlas11b["neurons"],
        "neuron_thumbs": thumbs11b,
        "goodfire_wheels": wheels11d,
        "phase12a": p12a,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Galaxy-JEPA exp_v1 — Self-Supervised Galaxy Morphology &amp; Mechanistic Circuits</title>
<style>
  :root {
    --bg: #f4f3ef;
    --paper: #ffffff;
    --ink: #1a1a1a;
    --muted: #555555;
    --rule: #222222;
    --soft-rule: #d8d6cf;
    --accent: #005b96;
    --accent-soft: #eef5fa;
    --callout-bg: #f8f9fb;
    --code-bg: #f3f4f6;
    --shadow: 0 4px 28px rgba(0, 0, 0, 0.08);
    --sidebar-w: 256px;
  }
  [data-theme="sepia"] {
    --bg: #eae2d0;
    --paper: #faf5e8;
    --ink: #2b241c;
    --muted: #65594a;
    --rule: #3a2f22;
    --soft-rule: #d9ceb8;
    --accent: #0c4d7a;
    --accent-soft: #eee7d4;
    --callout-bg: #f4ecda;
    --code-bg: #efe6d3;
  }
  [data-theme="dark"] {
    --bg: #111317;
    --paper: #191d24;
    --ink: #e7e9ee;
    --muted: #9aa3b2;
    --rule: #c5ccd8;
    --soft-rule: #2d3442;
    --accent: #66b2ff;
    --accent-soft: #1f2a38;
    --callout-bg: #1e242e;
    --code-bg: #232a36;
    --shadow: 0 6px 32px rgba(0, 0, 0, 0.45);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "STIX Two Text", "Latin Modern Roman", "CMU Serif", "Computer Modern Serif", Georgia, "Times New Roman", serif;
    font-size: 16.5px;
    line-height: 1.62;
    -webkit-font-smoothing: antialiased;
  }

  /* Top control bar */
  .topbar {
    position: fixed; top: 0; left: 0; right: 0; height: 46px; z-index: 100;
    background: var(--paper); border-bottom: 1px solid var(--soft-rule);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 18px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12.5px;
  }
  .topbar-left { display: flex; align-items: center; gap: 12px; font-weight: 600; color: var(--ink); }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); font-size: 11px; font-weight: 600;
  }
  .topbar-right { display: flex; align-items: center; gap: 8px; }
  .btn {
    border: 1px solid var(--soft-rule); background: var(--paper); color: var(--ink);
    padding: 4px 10px; border-radius: 5px; cursor: pointer; font-size: 12px;
    font-family: inherit; transition: all 0.15s;
  }
  .btn:hover, .btn.active { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }

  /* Sidebar TOC */
  .sidebar {
    position: fixed; top: 46px; left: 0; bottom: 0; width: var(--sidebar-w);
    background: var(--paper); border-right: 1px solid var(--soft-rule);
    padding: 18px 16px; overflow-y: auto; z-index: 90;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12.5px; transition: transform 0.2s ease;
  }
  .sidebar.collapsed { transform: translateX(-100%); }
  .sidebar h4 {
    margin: 0 0 10px 0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted);
  }
  .toc-list { list-style: none; padding: 0; margin: 0; }
  .toc-list li { margin: 4px 0; }
  .toc-list a {
    display: block; padding: 4px 8px; border-radius: 4px; color: var(--muted); text-decoration: none;
    border-left: 2px solid transparent; transition: all 0.12s;
  }
  .toc-list a:hover { color: var(--ink); background: var(--callout-bg); }
  .toc-list a.active { color: var(--accent); border-left-color: var(--accent); background: var(--accent-soft); font-weight: 600; }
  .toc-sub { padding-left: 14px; font-size: 11.8px; }

  /* Main LaTeX Page */
  .shell {
    margin-left: var(--sidebar-w); padding: 74px 28px 64px 28px;
    transition: margin-left 0.2s ease;
  }
  .shell.wide { margin-left: 0; }
  .paper {
    max-width: 920px; margin: 0 auto; background: var(--paper);
    padding: 58px 68px 72px 68px; box-shadow: var(--shadow);
    border: 1px solid var(--soft-rule); border-radius: 3px;
  }

  /* Running header */
  .running-head {
    display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted);
    letter-spacing: 0.04em; text-transform: uppercase;
    border-bottom: 0.75px solid var(--soft-rule); padding-bottom: 8px; margin-bottom: 28px;
  }

  /* Title block */
  .title-block { text-align: center; margin-bottom: 30px; }
  .title-block h1 {
    font-size: 26.5px; line-height: 1.24; font-weight: 700; margin: 0 0 12px 0; letter-spacing: -0.01em;
  }
  .authors { font-size: 15px; margin: 6px 0; }
  .affil { font-size: 13px; color: var(--muted); font-style: italic; margin: 4px 0 12px 0; }
  .meta-strip {
    display: inline-flex; flex-wrap: wrap; gap: 10px; justify-content: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 11.5px; color: var(--muted); margin-top: 6px;
  }
  .meta-strip span { background: var(--callout-bg); border: 1px solid var(--soft-rule); padding: 2px 9px; border-radius: 4px; }

  /* Abstract */
  .abstract {
    margin: 26px 34px 32px 34px; padding: 16px 22px;
    border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
    font-size: 14.8px; text-align: justify; hyphens: auto;
  }
  .abstract-title {
    text-align: center; font-weight: 700; font-size: 13.5px;
    text-transform: uppercase; letter-spacing: 0.09em; margin-bottom: 8px;
  }

  /* Headings */
  h2 {
    font-size: 19px; font-weight: 700; margin: 38px 0 12px 0; padding-bottom: 4px;
    border-bottom: 1px solid var(--soft-rule); scroll-margin-top: 64px;
  }
  h3 {
    font-size: 16px; font-weight: 700; margin: 24px 0 8px 0; scroll-margin-top: 64px;
  }
  p { margin: 0 0 13px 0; text-align: justify; hyphens: auto; }
  code {
    font-family: "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace;
    font-size: 0.84em; background: var(--code-bg); padding: 1px 5px; border-radius: 3px;
  }
  .sec-num { color: var(--accent); margin-right: 7px; }

  /* KPI strip */
  .kpi-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 22px 0 26px 0;
  }
  .kpi {
    background: var(--callout-bg); border: 1px solid var(--soft-rule); border-top: 3px solid var(--accent);
    padding: 12px 13px; border-radius: 3px;
  }
  .kpi-val { font-size: 22px; font-weight: 700; color: var(--accent); line-height: 1.15; font-variant-numeric: tabular-nums; }
  .kpi-lbl { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 11.5px; color: var(--muted); margin-top: 4px; line-height: 1.3; }

  /* Theorem / Finding callout */
  .finding {
    margin: 18px 0 22px 0; padding: 13px 18px;
    background: var(--callout-bg); border-left: 3.5px solid var(--accent);
    border-radius: 0 4px 4px 0; font-size: 15.2px;
  }
  .finding-head { font-weight: 700; font-style: italic; color: var(--accent); margin-right: 6px; }
  .tldr {
    margin: 14px 0 20px 0; padding: 12px 16px;
    background: #f2f9f6; border-left: 4px solid #009E73; border-radius: 0 5px 5px 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13.5px; line-height: 1.55; color: #1b2e26;
  }
  [data-theme="dark"] .tldr { background: #162620; color: #d4ece2; }
  .tldr strong { color: #007a59; }
  [data-theme="dark"] .tldr strong { color: #4fd1a5; }
  .matrix-cell {
    text-align: center; padding: 5px 4px; font-size: 11px; cursor: pointer;
    border: 1px solid rgba(255,255,255,0.2); font-variant-numeric: tabular-nums;
    transition: transform 0.1s;
  }
  .matrix-cell:hover { outline: 2px solid #111; z-index: 2; position: relative; }

  /* Booktabs LaTeX Tables */
  .table-wrap { overflow-x: auto; margin: 20px 0 24px 0; }
  table.booktabs {
    width: 100%; border-collapse: collapse; font-size: 13.5px;
    font-variant-numeric: tabular-nums;
    border-top: 2px solid var(--rule); border-bottom: 2px solid var(--rule);
  }
  table.booktabs caption {
    caption-side: top; text-align: left; font-size: 13.5px; margin-bottom: 8px; color: var(--ink);
  }
  table.booktabs th {
    text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--rule); font-weight: 700;
  }
  table.booktabs th.num, table.booktabs td.num { text-align: right; }
  table.booktabs td { padding: 6px 8px; border-bottom: 0.5px solid var(--soft-rule); }
  table.booktabs tr:last-child td { border-bottom: none; }
  table.booktabs tr.hero { background: var(--accent-soft); font-weight: 600; }

  /* Figures & Diagrams */
  figure {
    margin: 24px 0 28px 0; padding: 14px; background: var(--paper);
    border: 1px solid var(--soft-rule); border-radius: 4px;
  }
  figure img {
    display: block; width: 100%; height: auto; border-radius: 2px; cursor: zoom-in;
    background: white;
  }
  figcaption {
    margin-top: 10px; font-size: 13.6px; color: var(--muted); line-height: 1.5; text-align: justify;
  }
  figcaption strong { color: var(--ink); }

  /* Interactive Widgets */
  .widget {
    margin: 24px 0 28px 0; padding: 18px 20px;
    background: var(--callout-bg); border: 1px solid var(--soft-rule);
    border-top: 3px solid var(--accent); border-radius: 4px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .widget-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 14px;
  }
  .widget-title { font-size: 14px; font-weight: 700; color: var(--ink); }
  .widget-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  select, input[type="text"] {
    padding: 5px 9px; border: 1px solid var(--soft-rule); border-radius: 5px;
    background: var(--paper); color: var(--ink); font-size: 12.5px; font-family: inherit;
  }
  .svg-stage {
    width: 100%; background: var(--paper); border: 1px solid var(--soft-rule);
    border-radius: 4px; padding: 8px; position: relative;
  }
  .tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 30;
    background: rgba(20, 24, 31, 0.94); color: #fff; padding: 7px 10px;
    border-radius: 5px; font-size: 11.5px; line-height: 1.45; box-shadow: 0 4px 14px rgba(0,0,0,0.28);
    max-width: 260px;
  }

  /* Ladder interactive list */
  .ladder-list { max-height: 410px; overflow-y: auto; border: 1px solid var(--soft-rule); background: var(--paper); border-radius: 4px; }
  .ladder-row {
    display: grid; grid-template-columns: 210px 1fr 110px; align-items: center; gap: 10px;
    padding: 6px 10px; border-bottom: 1px solid var(--soft-rule); font-size: 12px;
  }
  .ladder-row:last-child { border-bottom: none; }
  .ladder-row:hover { background: var(--accent-soft); }
  .rung-pill {
    display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 10.5px; font-weight: 700;
  }
  .rung-R1 { background: #d4f4e2; color: #0b5d33; }
  .rung-R2 { background: #dceeff; color: #0b4a7d; }
  .rung-R4 { background: #f8dddd; color: #8c1d18; }

  /* SAE Cards */
  .sae-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 10px; }
  .sae-card {
    background: var(--paper); border: 1px solid var(--soft-rule); border-radius: 5px;
    padding: 10px 11px; cursor: pointer; transition: all 0.14s;
  }
  .sae-card:hover, .sae-card.selected { border-color: var(--accent); box-shadow: 0 2px 10px rgba(0, 91, 150, 0.16); }
  .sae-pass { color: #0b7a44; font-weight: 700; }
  .sae-fail { color: #b83227; font-weight: 700; }
  .sae-detail {
    margin-top: 12px; padding: 11px 14px; background: var(--paper);
    border: 1px solid var(--soft-rule); border-radius: 4px; font-size: 12.5px;
  }

  .tldr {
    margin: 14px 0 18px 0; padding: 13px 16px;
    background: var(--accent-soft); border-left: 4px solid var(--accent);
    border-radius: 0 6px 6px 0; font-size: 14.5px; line-height: 1.55;
  }
  .tldr strong.tldr-tag {
    display: inline-block; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--accent); margin-right: 6px;
  }
  .digest-card {
    margin: 22px 0 26px 0; padding: 18px 22px;
    background: var(--callout-bg); border: 1px solid var(--soft-rule);
    border-radius: 6px; font-size: 14.8px; line-height: 1.58;
  }
  .digest-card h3 {
    margin: 0 0 10px 0; font-size: 15.5px; color: var(--accent);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    letter-spacing: 0.01em;
  }
  .digest-list { margin: 0; padding-left: 20px; }
  .digest-list li { margin-bottom: 7px; }
  .glossary-details {
    margin-top: 12px; padding-top: 10px; border-top: 1px dashed var(--soft-rule);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12.8px;
  }
  .glossary-details summary { cursor: pointer; font-weight: 600; color: var(--accent); }
  .glossary-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 10px; margin-top: 10px;
  }
  .glossary-item {
    background: var(--paper); border: 1px solid var(--soft-rule);
    border-radius: 5px; padding: 8px 10px; line-height: 1.45;
  }
  .glossary-item b { color: var(--ink); }

  /* Lightbox */
  .lightbox {
    position: fixed; inset: 0; background: rgba(10, 12, 16, 0.88); z-index: 200;
    display: none; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 96vw; max-height: 92vh; background: white; border-radius: 4px; box-shadow: 0 12px 48px rgba(0,0,0,0.6); }

  /* Responsive & Print */
  @media (max-width: 1024px) {
    .sidebar { transform: translateX(-100%); }
    .sidebar.open { transform: translateX(0); }
    .shell { margin-left: 0; padding: 66px 14px 40px 14px; }
    .paper { padding: 32px 24px 44px 24px; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .abstract { margin: 20px 6px; }
  }
  @media print {
    .topbar, .sidebar, .lightbox, .controls { display: none !important; }
    .shell { margin-left: 0 !important; padding: 0 !important; }
    .paper { box-shadow: none !important; border: none !important; padding: 0 !important; max-width: 100% !important; }
    body { background: white !important; color: black !important; font-size: 11pt; }
    figure, .widget { break-inside: avoid; }
  }
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-left">
    <button class="btn" id="tocToggle" title="Toggle Table of Contents">☰ Contents</button>
    <span>Galaxy-JEPA &middot; <code>exp_v1</code> Interactive Manuscript</span>
    <span class="badge">Phases 1–11E &middot; 14 Interactive Explorers &middot; 25 Figures</span>
  </div>
  <div class="topbar-right">
    <button class="btn active" data-theme-btn="light">LaTeX White</button>
    <button class="btn" data-theme-btn="sepia">Warm Paper</button>
    <button class="btn" data-theme-btn="dark">Dark</button>
    <button class="btn" onclick="window.print()">Print / PDF</button>
  </div>
</div>

<nav class="sidebar" id="sidebar">
  <h4>Contents</h4>
  <ul class="toc-list" id="tocList">
    <li><a href="#sec-abstract">Abstract</a></li>
    <li><a href="#sec-1">1. Introduction &amp; Motivation</a></li>
    <li><a href="#sec-2">2. Audit, Registered Bands &amp; Data</a></li>
    <li class="toc-sub"><a href="#sec-2-1">2.1 Fourier Band Registration</a></li>
    <li class="toc-sub"><a href="#sec-2-2">2.2 Sky-Token Dilution (Phase 2)</a></li>
    <li><a href="#sec-3">3. Four SSL Families (Phases 3–5)</a></li>
    <li class="toc-sub"><a href="#sec-3-1">3.1 Objective Architecture</a></li>
    <li class="toc-sub"><a href="#sec-3-2">3.2 Interactive Trajectories</a></li>
    <li><a href="#sec-4">4. Depth Emergence &amp; OOD (Stage 6A)</a></li>
    <li class="toc-sub"><a href="#sec-4-1">4.1 Interactive 41-Target Explorer</a></li>
    <li class="toc-sub"><a href="#sec-4-2">4.2 Geometry &amp; Capacity Law</a></li>
    <li><a href="#sec-5">5. Full Ladder &amp; SAEs (Stage 6B)</a></li>
    <li class="toc-sub"><a href="#sec-5-1">5.1 Interactive 37-Answer Ladder</a></li>
    <li class="toc-sub"><a href="#sec-5-2">5.2 40× Label Efficiency (E20)</a></li>
    <li class="toc-sub"><a href="#sec-5-3">5.3 Interactive 20-SAE Matrix</a></li>
    <li><a href="#sec-6">6. Plato's Key &amp; External Models</a></li>
    <li class="toc-sub"><a href="#sec-6-1">6.1 Interactive 9×9 Plato's Key</a></li>
    <li class="toc-sub"><a href="#sec-6-2">6.2 Mid-Layer Causal Patching</a></li>
    <li class="toc-sub"><a href="#sec-6-3">6.3 DECaLS Depth Referee</a></li>
    <li><a href="#sec-7">7. Found Directions &amp; Manifolds</a></li>
    <li class="toc-sub"><a href="#sec-7-1">7.1 Real Galaxy Traversals</a></li>
    <li class="toc-sub"><a href="#sec-7-2">7.2 Interactive 2D Manifold</a></li>
    <li class="toc-sub"><a href="#sec-7-3">7.3 Interactive 1D Axis Shapes</a></li>
    <li class="toc-sub"><a href="#sec-7-4">7.4 Cosine Circuit Web</a></li>
    <li><a href="#sec-8">8. "Already Clean" &amp; Artefact Clusters</a></li>
    <li class="toc-sub"><a href="#sec-8-1">8.1 Goodfire Clean-Basis Audit</a></li>
    <li class="toc-sub"><a href="#sec-8-2">8.2 Observational Artefacts</a></li>
    <li><a href="#sec-9">9. Phase 9: The 16D Platonic Subspace</a></li>
    <li class="toc-sub"><a href="#sec-9-1">9.1 Interactive Rank Sweep</a></li>
    <li class="toc-sub"><a href="#sec-9-2">9.2 All 37 Shapes &amp; Pure Axes</a></li>
    <li><a href="#sec-10">10. Phase 10: Anatomy (H1&ndash;H4)</a></li>
    <li class="toc-sub"><a href="#sec-10-1">10.1 Verdicts on H1&ndash;H4</a></li>
    <li class="toc-sub"><a href="#sec-10-2">10.2 Interactive Tomography</a></li>
    <li class="toc-sub"><a href="#sec-10-3">10.3 Nuisance &amp; Goodfire Nulls</a></li>
    <li class="toc-sub"><a href="#sec-10-4">10.4 Live b6 Causal Proof</a></li>
    <li class="toc-sub"><a href="#sec-10-5">10.5 Artefact Directions</a></li>
    <li><a href="#sec-11">11. Phase 11: Semantic Mechanics</a></li>
    <li class="toc-sub"><a href="#sec-11-1">11.1 Neuron Poles &amp; Recursive Maps</a></li>
    <li class="toc-sub"><a href="#sec-11-2">11.2 Interactive 384-Neuron Browser</a></li>
    <li class="toc-sub"><a href="#sec-11-3">11.3 Spatial Maps &amp; Attention Heads</a></li>
    <li class="toc-sub"><a href="#sec-11-4">11.4 Goodfire Maps &amp; Feature Viz</a></li>
    <li><a href="#sec-12">12. Conclusion &amp; Phase 8 Scale-Up</a></li>
  </ul>
</nav>

<div class="shell" id="shell">
<article class="paper">
  <div class="running-head">
    <span>Galaxy-JEPA &mdash; exp_v1 Programme Report</span>
    <span>PRs #4–#9 &middot; pretrain_v2 (246d8de6ba9a)</span>
  </div>

  <header class="title-block" id="sec-abstract">
    <h1>Labels as a Read-Out Key: Self-Supervised Galaxy Morphology, Capacity Allocation, and Sparse Circuits Across Four SSL Families</h1>
    <div class="authors">Malachy Doherty &mdash; Galaxy-JEPA Research Programme (<code>exp_v1</code>)</div>
    <div class="affil">SDSS DR7 Native FITS (<code>pretrain_v2</code>, N = 809,620) &middot; Galaxy Zoo 2 (N = 74,825) &middot; EFIGI Expert OOD (N = 1,245)</div>
    <div class="meta-strip">
      <span>Phases 1–7 Complete (Phase 8 Running)</span>
      <span>Stage 6B: 206 / 206 &middot; 20 TopK SAEs</span>
      <span>9 Models &middot; 19,264 DECaLS Referee</span>
      <span>19 Dec 2026</span>
    </div>
  </header>

  <section class="abstract">
    <div class="abstract-title">Abstract</div>
    We present the complete six-phase <code>exp_v1</code> experimental programme of <strong>Galaxy-JEPA</strong>, testing whether self-supervised Vision Transformers trained without human labels learn linearly nameable, physically grounded galaxy morphology at native SDSS DR7 FITS fidelity. Following a 22-mutant statistical audit (PR #4) and Fourier sub-pixel band registration (<code>pretrain_v2</code>, 809,620 galaxies), we first show that <strong>sky-token dilution</strong> (83.6% pure sky tokens in 2.5&thinsp;<em>R</em><sub>petro</sub> cutouts) explains the historical performance gap between contrastive and masked-prediction encoders (Phase 2). Training four self-supervised families (<strong>I-JEPA</strong>, <strong>MoCo-v3</strong>, <strong>MAE</strong>, and <strong>True LeJEPA</strong>) under identical 4.0-epoch, <em>D</em><sub>4</sub>-augmented conditions (Phases 3–5), we find that <strong>True LeJEPA</strong> (multi-view invariance + SIGReg, no EMA, no predictor) reaches <strong>0.8765</strong> median binary AUC on plain global average pooling (within <strong>0.0042</strong> of a from-scratch Supervised ViT-S/16 ceiling of 0.8807) and eliminates sky-token dilution natively. Across 12-block <code>Axes H2a</code> emergence, out-of-distribution EFIGI expert classifications (0.6661 median Kendall &tau;, 5/7 clearing untrained bounds), and all <strong>206 / 206</strong> Stage 6B Nameability Ladder + 20 TopK Sparse Autoencoder (SAE) evaluations, we uncover a universal <strong>capacity-allocation law</strong>: downstream 37-answer ladder AUC scales monotonically with morphological span ratio (<code>gram_erank / emb_erank</code>), rising from 21.1% in MAE (0.6964) to 60.6% in True LeJEPA (0.7874), driving a <strong>40&times; low-label efficiency jump</strong>. Finally, all five <code>pretrain_v2</code> encoders contain <strong>zero</strong> residual band-misregistration latents (<code>S1 = 0/5</code>), every encoder passes sparse reconstruction fidelity at mid-depth (<code>b6</code>, 10/10 configs), and <code>MoCo-v3</code> is uniquely sparse-decomposable at the final block (<code>b11</code>, 4/4 configs).
  </section>

  <section class="digest-card" id="sec-digest">
    <h3>In Plain English: What Did We Actually Discover? (60-Second Summary)</h3>
    <ol class="digest-list">
      <li><strong>No labels needed to learn galaxy physics:</strong> A Vision Transformer trained <em>purely by looking at unlabelled galaxy images</em> (<strong>True LeJEPA</strong>) reaches <strong>0.8765</strong> binary AUC — within 0.004 of a supervised ViT trained on 52,000 human Galaxy Zoo labels — and even beats supervised <strong>Zoobot MaxViT-Small</strong> and Meta's <strong>DINOv2</strong> on real SDSS cutouts.</li>
      <li><strong>Why earlier JEPA runs looked weak (Sky-Token Dilution):</strong> 83.6% of pixels in a galaxy cutout are empty black sky. Average-pooling diluted galaxy features in I-JEPA and MAE; True LeJEPA's multi-view invariance + SIGReg fixes this automatically.</li>
      <li><strong>One universal "Platonic" galaxy map across models (<a href="#sec-6">Section 6</a>):</strong> Despite totally different architectures and training data, LeJEPA, Zoobot (ConvNeXt/MaxViT), and DINOv2 learn the <em>same</em> 16-dimensional core galaxy geometry. A single unsupervised rotation matrix (<strong>Plato's Key</strong>) translates human labels zero-shot between them — and even lets us transplant mid-layer activations from one model into another with 82–88% accuracy!</li>
      <li><strong>Real physics, not just human quirks (<a href="#sec-6-3">Section 6.3</a>):</strong> When SDSS images are too blurry for human volunteers to tell if a galaxy is edge-on or barred, deeper DECaLS imaging settles the truth — and LeJEPA predicts the hidden DECaLS truth at <strong>0.843 AUC</strong> (while other SSL models are at random chance).</li>
      <li><strong>Clean directions, curved manifolds, and sparse circuits (<a href="#sec-7">Section 7</a>):</strong> Galaxy concepts like <em>Smooth&harr;Featured</em>, <em>Edge-On</em>, <em>Bar</em>, and <em>Spiral</em> live as straight, traversable directions inside a low-dimensional manifold, while correlated concepts (like spiral arms &amp; winding) share overlapping subspaces — which you can spin, filter, and inspect in the <strong>8 interactive explorers</strong> below.</li>
    </ol>
    <details class="glossary-details">
      <summary>10-Second Jargon Glossary (click to expand)</summary>
      <div class="glossary-grid">
        <div class="glossary-item"><b>True LeJEPA:</b> Self-supervised ViT trained with multi-view invariance + SIGReg Gaussian regularisation. No human labels, no EMA teacher, no predictor head.</div>
        <div class="glossary-item"><b>Plato's Key (Procrustes):</b> An orthogonal rotation matrix <i>R</i> learned from 5,000 <em>unlabelled</em> galaxies that aligns two different AI models' embedding spaces so labels transfer zero-shot.</div>
        <div class="glossary-item"><b>CKA &amp; Mutual-kNN:</b> Measures of whether two models organise galaxies in the same geometric neighbourhood (0 = unrelated, 1 = identical).</div>
        <div class="glossary-item"><b>Nameability Ladder (R1/R2/R4):</b> Our strict test of how cleanly a concept lives in a model: <b>R1</b> = isolated single direction, <b>R2</b> = real linear direction entangled with correlated features, <b>R4</b> = missing/unnameable.</div>
        <div class="glossary-item"><b>DD TopK SAE:</b> Sparse Autoencoder that decomposes dense 384-D neuron activations into 3,072–6,144 sparse, interpretable "dictionary circuits" (only top-<i>K</i> fire per galaxy).</div>
        <div class="glossary-item"><b>DECaLS Referee:</b> Deeper telescope survey used as an independent ground-truth tie-breaker on galaxies where shallow SDSS images left human volunteers uncertain (0.4–0.6 vote fraction).</div>
      </div>
    </details>
  </section>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-val">0.8765</div>
      <div class="kpi-lbl">True LeJEPA global <code>mean_b11</code> AUC (Supervised ceiling: 0.8807)</div>
    </div>
    <div class="kpi">
      <div class="kpi-val">60.6%</div>
      <div class="kpi-lbl">Morphological span ratio (<code>29.5 / 48.7</code>) vs 21–33% for other families</div>
    </div>
    <div class="kpi">
      <div class="kpi-val">40&times;</div>
      <div class="kpi-lbl">Label efficiency: LeJEPA @ 1k labels (0.729) &approx; I-JEPA/MAE @ 40k</div>
    </div>
    <div class="kpi">
      <div class="kpi-val">0 / 5</div>
      <div class="kpi-lbl">Encoders with band-offset SAE latents after <code>pretrain_v2</code> registration</div>
    </div>
  </div>

  <!-- SECTION 1 -->
  <h2 id="sec-1"><span class="sec-num">1.</span>Introduction &amp; Scientific Premise</h2>
  <p>Crowdsourced morphology catalogues such as Galaxy Zoo 2 (GZ2) have transformed extragalactic astronomy, yet upcoming synoptic surveys such as Rubin/LSST (~30&thinsp;TB/night) render human labelling impossible at scale. Moreover, supervised classifiers trained directly on crowdsourced vote fractions couple two distinct processes: <em>learning what galaxies look like</em> and <em>fitting volunteer disagreement</em>. On ambiguous features such as spiral arm winding and arm count, supervised networks inherit human confusion matrices verbatim.</p>
  <p><strong>Galaxy-JEPA</strong> decouples representation learning from label noise through a strict two-stage contract enforced through disk: (1) an encoder is trained purely self-supervised on native-resolution SDSS DR7 FITS stamps with zero labels; (2) the encoder is frozen and Galaxy Zoo 2 votes are introduced solely as a <em>read-out key</em> to measure whether each morphological concept exists as a clean linear direction (<strong>R1</strong>), an entangled linear direction (<strong>R2</strong>), a nonlinear manifold (<strong>R3</strong>), or is unrecoverable at SDSS resolution (<strong>R4</strong>) relative to a <em>K</em> = 30 untrained ViT-S/16 bank.</p>

  <!-- TIKZ-STYLE DIAGRAM 1 -->
  <figure>
    <svg viewBox="0 0 860 255" width="100%" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;border-radius:3px;">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#2c3e50"/>
        </marker>
        <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0072B2"/>
        </marker>
      </defs>
      <text x="430" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="bold" fill="#1a1a1a">Diagram 1. Two-Stage Frozen-Probe Architecture &amp; Four Matched SSL Objective Families</text>

      <!-- Stage 1 box -->
      <rect x="14" y="34" width="465" height="206" rx="6" fill="#f7f9fc" stroke="#b8c9dc" stroke-width="1.3"/>
      <text x="26" y="54" font-family="sans-serif" font-size="11" font-weight="bold" fill="#005b96">STAGE 1: LABEL-FREE PRETRAINING (pretrain_v2, 809,620 Fourier-registered FITS)</text>

      <!-- 4 SSL boxes -->
      <rect x="26" y="66" width="212" height="72" rx="5" fill="#ffffff" stroke="#009E73" stroke-width="1.5"/>
      <text x="36" y="84" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#007a59">I-JEPA (B1, B2, C1)</text>
      <text x="36" y="100" font-family="sans-serif" font-size="9.8" fill="#444">Context → Predictor → EMA Target</text>
      <text x="36" y="114" font-family="sans-serif" font-size="9.8" fill="#444">Mid-depth peak (b6–b9); span 30%</text>
      <text x="36" y="128" font-family="sans-serif" font-size="9.5" fill="#666">gmask15 AUC: 0.8210 (B1)</text>

      <rect x="252" y="66" width="214" height="72" rx="5" fill="#ffffff" stroke="#E69F00" stroke-width="1.5"/>
      <text x="262" y="84" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#b37400">MoCo-v3 + D4 (C2)</text>
      <text x="262" y="100" font-family="sans-serif" font-size="9.8" fill="#444">Two views + InfoNCE contrastive</text>
      <text x="262" y="114" font-family="sans-serif" font-size="9.8" fill="#444">Monotonic to b12; uniquely b11-SAE PASS</text>
      <text x="262" y="128" font-family="sans-serif" font-size="9.5" fill="#666">mean_b11 AUC: 0.7975 (span 32.7%)</text>

      <rect x="26" y="150" width="212" height="76" rx="5" fill="#ffffff" stroke="#D55E00" stroke-width="1.5"/>
      <text x="36" y="168" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#a84700">MAE + D4 (C3)</text>
      <text x="36" y="184" font-family="sans-serif" font-size="9.8" fill="#444">75% mask → Pixel Decoder MSE</text>
      <text x="36" y="198" font-family="sans-serif" font-size="9.8" fill="#444">Delayed b8 emergence; high-rank b11 (120)</text>
      <text x="36" y="212" font-family="sans-serif" font-size="9.5" fill="#666">gmask15 AUC: 0.7729 (span 21.1%)</text>

      <rect x="252" y="150" width="214" height="76" rx="5" fill="#eef6fc" stroke="#0072B2" stroke-width="2.2"/>
      <text x="262" y="168" font-family="sans-serif" font-size="11.5" font-weight="bold" fill="#005b96">True LeJEPA + D4 (C4) ★</text>
      <text x="262" y="184" font-family="sans-serif" font-size="9.8" fill="#222">Multi-view invariance + SIGReg (no EMA)</text>
      <text x="262" y="198" font-family="sans-serif" font-size="9.8" fill="#222">Compact erank 10.4; span 60.6%; 0 sky loss</text>
      <text x="262" y="212" font-family="sans-serif" font-size="9.8" font-weight="bold" fill="#005b96">mean_b11 AUC: 0.8765 (≈ Supervised 0.881)</text>

      <!-- Disk firewall -->
      <line x1="498" y1="36" x2="498" y2="238" stroke="#992200" stroke-width="2" stroke-dasharray="6,4"/>
      <text x="502" y="142" font-family="sans-serif" font-size="9.5" font-weight="bold" fill="#992200" transform="rotate(-90 502 142)" text-anchor="middle">FROZEN ON DISK</text>
      <line x1="479" y1="138" x2="522" y2="138" stroke="#0072B2" stroke-width="2.2" marker-end="url(#arrBlue)"/>

      <!-- Stage 2 box -->
      <rect x="528" y="34" width="318" height="206" rx="6" fill="#fcfaf5" stroke="#d4c4a1" stroke-width="1.3"/>
      <text x="540" y="54" font-family="sans-serif" font-size="11" font-weight="bold" fill="#7a5600">STAGE 2: FROZEN MEASUREMENT (NO WEIGHT UPDATES)</text>

      <rect x="542" y="68" width="290" height="44" rx="4" fill="#ffffff" stroke="#c8b998"/>
      <text x="552" y="86" font-family="sans-serif" font-size="10.8" font-weight="bold" fill="#222">1. Axes H2a &amp; EFIGI OOD (41 targets × 12 blocks)</text>
      <text x="552" y="102" font-family="sans-serif" font-size="9.6" fill="#555">Depth emergence, expert transfer, b11 CKA &amp; erank</text>

      <rect x="542" y="122" width="290" height="46" rx="4" fill="#ffffff" stroke="#c8b998"/>
      <text x="552" y="140" font-family="sans-serif" font-size="10.8" font-weight="bold" fill="#222">2. Nameability Ladder (E1–E26, K=30 untrained bar)</text>
      <text x="552" y="156" font-family="sans-serif" font-size="9.6" fill="#555">R1 / R2 / R3 / R4 rungs, nuisance matching, E20 efficiency</text>

      <rect x="542" y="178" width="290" height="48" rx="4" fill="#ffffff" stroke="#c8b998"/>
      <text x="552" y="196" font-family="sans-serif" font-size="10.8" font-weight="bold" fill="#222">3. Mechanistic Circuits (20 DD TopK SAEs)</text>
      <text x="552" y="212" font-family="sans-serif" font-size="9.6" fill="#555">S1 band-offset = 0/5, S2 trail = 0/5, S3 fidelity at b6 &amp; b11</text>
    </svg>
    <figcaption><strong>Diagram 1.</strong> Separation of label-free self-supervised representation learning (Stage 1) from frozen measurement (Stage 2) across the four matched ViT-S/16 SSL families in <code>exp_v1</code>. Every encoder passes through the exact same frozen evaluation battery.</figcaption>
  </figure>

  <!-- SECTION 2 -->
  <h2 id="sec-2"><span class="sec-num">2.</span>Audit, Fourier-Registered Data &amp; Sky-Token Dilution</h2>

  <h3 id="sec-2-1"><span class="sec-num">2.1</span>Closing v1 Artefacts: 22-Mutant Audit &amp; <code>pretrain_v2</code></h3>
  <p>Prior to launching <code>exp_v1</code>, a complete codebase and statistical audit (PR #4, verified by 22 synthetic mutants with 5/5 CI green) locked down split membership hashes, replaced known-&sigma; multipliers with exact 1-df plug-in calibration (<code>k_plugin_95 = 5.7967</code>), and built fresh PR #4-compliant <em>K</em> = 30 untrained banks for both full (<code>a2586f88800110ef</code>) and conditional (<code>9a86d5395d5b2d64</code>) populations. In Phase 1 errata reruns, only two historical headline calls flipped (<code>C3</code>), while all 18 physical probes remained <code>STRONG</code>.</p>
  <p>Simultaneously, v1 mechanistic analysis had revealed that the legacy encoder spent <strong>37% of its variance (PC1–PC2)</strong> tracking sub-pixel (&plusmn;0.5&thinsp;px) misregistration between SDSS <em>g</em>, <em>r</em>, and <em>i</em> CCD frames. In <code>pretrain_v2</code> (809,620 galaxies, norm hash <code>246d8de6ba9a</code>), <em>g</em> and <em>i</em> bands are aligned onto <em>r</em> via a Fourier sub-pixel shift (preserving full power below Nyquist) and the top 0.1% bad-run outliers are trimmed. As confirmed in Section 5.3, this drives residual band-offset SAE latents to <strong>0 / 5 encoders</strong>.</p>

  __FIG0_BLOCK__

  <h3 id="sec-2-2"><span class="sec-num">2.2</span>Sky-Token Dilution Explains the Historical MoCo–JEPA Gap (Phase 2)</h3>
  <p>In 2.5&thinsp;<em>R</em><sub>petro</sub> cutouts (256&times;256 pixels, 16&times;16 ViT-S/16 patch tokens), the galaxy itself occupies only <strong>42.0 / 256 (16.4%)</strong> tokens within 2.5&thinsp;<em>R</em><sub>petro</sub> and <strong>16.4 / 256 (6.4%)</strong> within 1.5&thinsp;<em>R</em><sub>petro</sub> — leaving <strong>83.6% pure sky</strong> in global average pooling (<code>mean_b11</code>). Switching from <code>mean_b11</code> to zero-parameter galaxy-masked pooling (<code>gmask15_b11</code>) lifts legacy <code>A1</code> by <strong>+0.0781</strong> AUC (0.7089 &rarr; 0.7870) and <code>mae_s0</code> by <strong>+0.0927</strong> (0.7047 &rarr; 0.7974); under <code>attentive_b11</code>, both surpass <code>moco_s0</code> (0.8051 and 0.8073 vs 0.8005). A from-scratch Supervised ViT-S/16 establishes the 256<sup>2</sup> ceiling at <strong>0.8807</strong> median binary AUC (physical partial &rho; = <strong>0.9091</strong>), while 15-feature SDSS tabular photometry (HGB) sets the non-image floor at <strong>0.8094</strong>.</p>

  <figure>
    <img src="../../assets/exp_v1/fig1_pooling_and_ssl_families.png" alt="Sky-token dilution and complete SSL family comparison" />
    <figcaption><strong>Figure 1.</strong> <em>Left:</em> Phase 2 sky-token dilution across legacy encoders vs native resolution in True LeJEPA (<code>c4_lejepa_d4</code>), where plain global <code>mean_b11</code> (0.8765) slightly exceeds both <code>gmask15_b11</code> and <code>attentive_b11</code>. <em>Right:</em> Complete <code>exp_v1</code> comparison across all seven 4.0-epoch SSL arms, untrained ViT, SDSS tabular HGB floor, and Supervised ViT-S/16 ceiling.</figcaption>
  </figure>

  <!-- SECTION 3 -->
  <h2 id="sec-3"><span class="sec-num">3.</span>Clean I-JEPA Redo &amp; Matched 4-Family SSL (Phases 3–5)</h2>

  <h3 id="sec-3-1"><span class="sec-num">3.1</span>Ablations &amp; Cross-Family Comparison at 4.0 Epochs</h3>
  <p>Seven ViT-S/16 encoders were trained for exactly 4.0 epochs on <code>pretrain_v2</code> with identical hygiene (<code>grad_clip = 1.0</code>, completed cosine schedules, 0.5-epoch probe checkpoints). Three sharp conclusions emerged:</p>
  <div class="finding"><span class="finding-head">Finding 1 (Uniform Targeting &amp; SIGReg Coupling).</span> Uniform target block sampling (<code>b1_beta0</code>, &beta; = 0.0) beats Petrosian bbox-biased targeting (<code>b2_beta05</code>, &beta; = 0.5) on <strong>14/14</strong> targets under <code>gmask15_b11</code> (0.8210 vs 0.8068) and <code>mean_b11</code> (0.7777 vs 0.7405). Conversely, bolting SIGReg onto EMA I-JEPA (<code>b3_sigreg</code>) produces textbook "isotropic-but-empty" failure (<code>erank = 51.65</code>, attentive AUC 0.6961 &lt; untrained 0.7592).</div>
  <div class="finding"><span class="finding-head">Finding 2 (True LeJEPA Matches the Supervised Ceiling).</span> Removing EMA and the predictor and combining multi-view <em>D</em><sub>4</sub> invariance with SIGReg (<strong>True LeJEPA</strong>, <code>c4_lejepa_d4</code>) wins <strong>14/14</strong> targets across every readout, reaching <strong>0.8765</strong> global <code>mean_b11</code> AUC and <strong>0.9059</strong> attentive physical partial &rho; — within 0.0042 AUC and 0.0032 &rho; of the Supervised ViT-S/16 ceiling, while closing the sky-token dilution gap natively.</div>

  <div class="table-wrap">
    <table class="booktabs">
      <caption><strong>Table 1.</strong> Complete 4.0-epoch <code>exp_v1</code> pretraining arms evaluated on <code>probe_v2</code> (8 binary GZ2 targets &amp; 6 physical targets).</caption>
      <thead>
        <tr>
          <th>Arm</th>
          <th>Objective Family</th>
          <th class="num"><code>mean_b11</code> AUC</th>
          <th class="num"><code>gmask15</code> AUC</th>
          <th class="num"><code>attentive</code> AUC</th>
          <th class="num">Phys Partial &rho;</th>
          <th class="num"><code>t01</code> AUC</th>
        </tr>
      </thead>
      <tbody>
        <tr class="hero">
          <td><code>c4_lejepa_d4</code></td><td>True LeJEPA (<em>D</em><sub>4</sub> + SIGReg, no EMA)</td>
          <td class="num">0.8765</td><td class="num">0.8730</td><td class="num">0.8711</td><td class="num">0.9059</td><td class="num">0.9409</td>
        </tr>
        <tr>
          <td><code>b1_beta0</code></td><td>Clean I-JEPA (&beta; = 0.0, no <em>D</em><sub>4</sub>)</td>
          <td class="num">0.7777</td><td class="num">0.8210</td><td class="num">0.8231</td><td class="num">0.8548</td><td class="num">0.8965</td>
        </tr>
        <tr>
          <td><code>c1_ijepa_d4</code></td><td>Clean I-JEPA (&beta; = 0.0, <em>D</em><sub>4</sub>)</td>
          <td class="num">0.7681</td><td class="num">0.8147</td><td class="num">0.8172</td><td class="num">0.8516</td><td class="num">0.8932</td>
        </tr>
        <tr>
          <td><code>b2_beta05</code></td><td>Clean I-JEPA (&beta; = 0.5 bbox bias)</td>
          <td class="num">0.7405</td><td class="num">0.8068</td><td class="num">0.8094</td><td class="num">0.8376</td><td class="num">0.8806</td>
        </tr>
        <tr>
          <td><code>c2_moco_d4</code></td><td>MoCo-v3 + <em>D</em><sub>4</sub></td>
          <td class="num">0.7975</td><td class="num">0.7865</td><td class="num">0.8010</td><td class="num">0.8380</td><td class="num">0.9041</td>
        </tr>
        <tr>
          <td><code>c3_mae_d4</code></td><td>MAE + <em>D</em><sub>4</sub></td>
          <td class="num">0.7140</td><td class="num">0.7729</td><td class="num">0.8097</td><td class="num">0.8404</td><td class="num">0.8842</td>
        </tr>
        <tr>
          <td><code>b3_sigreg</code></td><td>EMA I-JEPA + bolted-on SIGReg</td>
          <td class="num">0.6600</td><td class="num">0.7093</td><td class="num">0.6961</td><td class="num">0.6305</td><td class="num">0.8224</td>
        </tr>
        <tr>
          <td><em>Ceiling</em></td><td><em>Supervised ViT-S/16 (from scratch)</em></td>
          <td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">0.8807</td><td class="num">0.9091</td><td class="num">0.9447</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- INTERACTIVE WIDGET 1: TRAJECTORIES -->
  <div class="widget" id="sec-3-2">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 1 &mdash; Pretraining Trajectories (0.5 &rarr; 4.0 Epochs)</div>
        <div class="widget-sub">Switch readout pooling and metric to see how sky-token dilution affects each SSL family over training.</div>
      </div>
      <div class="controls">
        <button class="btn active" data-traj-ro="mean_b11">mean_b11 (83.6% sky)</button>
        <button class="btn" data-traj-ro="gmask15_b11">gmask15_b11 (galaxy-masked)</button>
        <select id="trajMetric">
          <option value="binary">Median Binary AUC</option>
          <option value="phys">Physical Partial ρ</option>
        </select>
      </div>
    </div>
    <div class="svg-stage">
      <svg id="trajSvg" viewBox="0 0 820 310" width="100%"></svg>
      <div class="tooltip" id="trajTip"></div>
    </div>
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig2_training_trajectories.png" alt="Pretraining trajectories across all seven exp_v1 arms" />
    <figcaption><strong>Figure 2.</strong> Static publication view of 0.5–4.0 epoch trajectories across all seven <code>exp_v1</code> arms under galaxy-masked (<code>gmask15_b11</code>) and global (<code>mean_b11</code>) readouts. True LeJEPA separates by epoch 0.5 and climbs smoothly to the supervised ceiling.</figcaption>
  </figure>

  <!-- SECTION 4 -->
  <h2 id="sec-4"><span class="sec-num">4.</span>12-Block Depth Emergence, EFIGI OOD &amp; Geometry (Stage 6A)</h2>
  <p>We probed all 12 ViT blocks (<code>b1..b12</code>) across the 76,070-galaxy <code>Axes H</code> union (30 GZ2 binary targets, 4 GZ2 ordinal questions, and 7 out-of-distribution <strong>EFIGI</strong> expert morphological classifications, <em>n</em> = 1,245). The depth profile is governed directly by the pretraining objective: multi-view invariance (<code>c4_lejepa_d4</code>, <code>c2_moco_d4</code>) improves monotonically to <code>b12</code>, patch-predictive I-JEPA peaks in mid-to-upper blocks (<code>b6–b9</code>), and MAE exhibits delayed binary emergence (<code>b8</code>). On EFIGI OOD, <code>c4_lejepa_d4</code> reaches <strong>0.6661</strong> median Kendall &tau; (<code>B/T = 0.791</code>, <code>inc = 0.765</code>, <code>armS = 0.682</code>, <code>floc = 0.666</code>, <code>vDust = 0.620</code>), clearing the untrained CI bar on <strong>5 / 7</strong> targets versus 2–3 / 7 for every other model.</p>

  <!-- INTERACTIVE WIDGET 2: 12-BLOCK DEPTH EXPLORER -->
  <div class="widget" id="sec-4-1">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 2 &mdash; 12-Block Depth Emergence (All 41 Axes H2a &amp; EFIGI Targets)</div>
        <div class="widget-sub">Select any GZ2 binary, GZ2 ordinal, or EFIGI OOD target and hover over blocks b1–b12 to inspect exact scores.</div>
      </div>
      <div class="controls">
        <select id="axesSelect" style="max-width:340px;"></select>
      </div>
    </div>
    <div class="svg-stage">
      <svg id="axesSvg" viewBox="0 0 820 310" width="100%"></svg>
      <div class="tooltip" id="axesTip"></div>
    </div>
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig3_depth_emergence_and_efigi_ood.png" alt="12-block depth emergence and EFIGI OOD generalisation" />
    <figcaption><strong>Figure 3.</strong> <em>Left:</em> 12-block median binary AUC across all 30 GZ2 targets. <em>Right:</em> Peak Kendall &tau; on all 7 out-of-distribution EFIGI expert morphological traits (<em>n</em> = 1,245).</figcaption>
  </figure>

  <h3 id="sec-4-2"><span class="sec-num">4.2</span>Representation Geometry &amp; the Capacity-Allocation Law</h3>
  <p>Linear CKA at block 11 (<em>n</em> = 8,000 test galaxies) shows that all three I-JEPA checkpoints cluster tightly (<code>CKA = 0.70–0.85</code>), whereas <code>c4_lejepa_d4</code> occupies a distinct, compact manifold (<code>erank = 10.4</code> vs <code>19.6–31.1</code>; <code>CKA = 0.52</code> with MoCo-v3, <code>0.34–0.43</code> with clean I-JEPA, <code>0.20–0.21</code> with MAE/A1). Pairing these geometry measurements with the 37-answer Nameability Ladder reveals a striking monotonic law: downstream morphological AUC tracks the <strong>morphological span ratio</strong> (<code>gram_erank / emb_erank</code>), from 21.1% in MAE (0.6964) to <strong>60.6%</strong> in True LeJEPA (<strong>0.7874</strong>).</p>

  <figure>
    <img src="../../assets/exp_v1/fig4_geometry_cka_and_span.png" alt="Cross-family b11 Linear CKA and morphological span ratio capacity law" />
    <figcaption><strong>Figure 4.</strong> <em>Left:</em> Pairwise Linear CKA at block 11 across all 6 encoders. <em>Right:</em> 37-answer Nameability Ladder median AUC vs morphological span ratio (<code>gram_erank / emb_erank</code>), sized by morphological Gram effective rank.</figcaption>
  </figure>

  <!-- SECTION 5 -->
  <h2 id="sec-5"><span class="sec-num">5.</span>Full Nameability Ladder (206 / 206) &amp; 20-SAE Circuits (Stage 6B)</h2>
  <p>All <strong>206 / 206</strong> Stage 6B entries completed with zero failures across all five clean <code>exp_v1</code> encoders (<code>c4_lejepa_d4</code> full <code>E1–E26</code> 66/66 + matched 35/35 cores on <code>b1_beta0</code>, <code>c1_ijepa_d4</code>, <code>c2_moco_d4</code>, and <code>c3_mae_d4</code>). For every encoder, all 37 full-population and 37 conditional-population rungs were <strong>100% identical</strong> across <code>P2</code>, <code>S2</code> (fresh noise draw), and <code>T1</code> (independent replication). On nuisance matching (<code>E7 r0</code>), every powered answer (32/32 full, 27/27 conditional) survives size, magnitude, and redshift matching on all four non-MAE encoders (0 collapses; MAE has 1).</p>

  <div class="table-wrap">
    <table class="booktabs">
      <caption><strong>Table 2.</strong> Cross-family Stage 6B Ladder v2 (<code>E5</code>, <code>E7</code>, <code>E12</code>, <code>E20</code>) and DD TopK SAE (<code>E24</code>) summary across all 5 clean <code>exp_v1</code> encoders vs historical <code>A1</code>.</caption>
      <thead>
        <tr>
          <th>Encoder</th>
          <th class="num"><code>E5</code> Med AUC</th>
          <th class="num">Full / Cond Rungs</th>
          <th class="num">Span Ratio</th>
          <th class="num"><code>E12</code> Graded</th>
          <th class="num"><code>E20</code> 1k / 40k</th>
          <th class="num"><code>S3</code> b6 / b11</th>
          <th class="num"><code>S1</code> Offset</th>
        </tr>
      </thead>
      <tbody>
        <tr class="hero">
          <td><code>c4_lejepa_d4</code></td><td class="num">0.7874</td><td class="num">36/37 &middot; 33/37</td><td class="num">60.6%</td><td class="num">4 / 4</td><td class="num">0.729 / 0.903</td><td class="num">PASS / FAIL</td><td class="num">0 (0.043)</td>
        </tr>
        <tr>
          <td><code>c2_moco_d4</code></td><td class="num">0.7258</td><td class="num">36/37 &middot; 33/37</td><td class="num">32.7%</td><td class="num">4 / 4</td><td class="num">0.648 / 0.803</td><td class="num"><strong>PASS / PASS</strong></td><td class="num">0 (0.051)</td>
        </tr>
        <tr>
          <td><code>b1_beta0</code></td><td class="num">0.7242</td><td class="num">36/37 &middot; 29/37</td><td class="num">29.9%</td><td class="num">3 / 4</td><td class="num">0.626 / 0.762</td><td class="num">PASS / FAIL</td><td class="num">0 (0.050)</td>
        </tr>
        <tr>
          <td><code>c1_ijepa_d4</code></td><td class="num">0.7118</td><td class="num">35/37 &middot; 30/37</td><td class="num">30.3%</td><td class="num">4 / 4</td><td class="num">0.619 / 0.733</td><td class="num">PASS / FAIL</td><td class="num">0 (0.052)</td>
        </tr>
        <tr>
          <td><code>c3_mae_d4</code></td><td class="num">0.6964</td><td class="num">33/37 &middot; 29/37</td><td class="num">21.1%</td><td class="num">4 / 4</td><td class="num">0.591 / 0.731</td><td class="num">PASS / FAIL</td><td class="num">0 (0.056)</td>
        </tr>
        <tr>
          <td><code>A1</code> (v1 legacy)</td><td class="num">0.7009</td><td class="num">33/37 &middot; 27/37</td><td class="num">23.3%</td><td class="num">3 / 4</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">37% PC1-2</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- INTERACTIVE WIDGET 3: 37-ANSWER LADDER -->
  <div class="widget" id="sec-5-1">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 3 &mdash; All 37 Galaxy Zoo 2 Answers on the Nameability Ladder (E5 P2)</div>
        <div class="widget-sub">Grey tick = K=30 untrained bar; dots = MAE (orange), I-JEPA (green), MoCo (amber), True LeJEPA (blue).</div>
      </div>
      <div class="controls">
        <input type="text" id="ladderSearch" placeholder="Filter feature (e.g. bar, spiral, ring)..." />
        <select id="ladderSort">
          <option value="lejepa">Sort: True LeJEPA AUC</option>
          <option value="gain">Sort: Gain over Untrained</option>
          <option value="delta">Sort: LeJEPA − I-JEPA Gap</option>
          <option value="name">Sort: GZ2 Tree Order</option>
        </select>
      </div>
    </div>
    <div class="ladder-list" id="ladderList"></div>
  </div>

  <h3 id="sec-5-2"><span class="sec-num">5.2</span>40&times; Label Efficiency &amp; Vote-Independent Physics</h3>
  <p>On <code>E20</code> (<code>aa1_label_efficiency</code>), <code>c4_lejepa_d4</code> is the <strong>only</strong> encoder whose catalogue verdict shifts from <code>CONTRADICTED</code> to <strong><code>MIXED</code></strong> (12 small-<em>N</em> peaks vs 4–7 for other families). With just <strong>1,000 labels</strong>, <code>c4_lejepa_d4</code> achieves 0.7289 median AUC across all 37 GZ2 answers — matching <code>c1_ijepa_d4</code> (0.7327) and <code>c3_mae_d4</code> (0.7309) trained on <strong>40,000 labels</strong>. On vote-independent physical benchmarks, <code>c4_lejepa_d4</code> reaches <strong>0.9517 / 0.9585</strong> Spearman &rho; on SDSS <code>expAB_r / deVAB_r</code> axis ratios (<code>E14</code>, vs 0.49–0.51 for <code>A1</code>), <strong>2.1&times;</strong> independent spiral pitch signal (<code>0.2997</code> vs <code>0.1401</code>, <code>E18</code>), robust Simard <em>B/T</em> (<code>flag_sensitive = False</code>, <code>E19</code>), and native <em>D</em><sub>4</sub> winding retention (<code>74.2%</code> single-view = <code>74.4%</code> 8-view, <code>E23</code>).</p>

  <figure>
    <img src="../../assets/exp_v1/fig5_ladder_and_label_efficiency.png" alt="37-answer nameability ladder highlights and E20 label efficiency" />
    <figcaption><strong>Figure 5.</strong> <em>Left:</em> Representative GZ2 features from their <em>K</em> = 30 untrained bar to each clean <code>exp_v1</code> encoder. <em>Right:</em> Frozen-probe label efficiency across all 37 GZ2 answers showing the 40&times; low-label advantage of True LeJEPA.</figcaption>
  </figure>

  <h3 id="sec-5-3"><span class="sec-num">5.3</span>Mechanistic Interpretability: 20 Trained DD TopK SAEs (<code>E24</code>)</h3>
  <p>Four TopK Sparse Autoencoders (<code>b6&times;8</code>, <code>b6&times;16</code>, <code>b11&times;8</code>, <code>b11&times;16</code>; 3,072 and 6,144 dictionary latents) were trained and evaluated on each of the five clean encoders (20 trained SAEs total). Every clean <code>pretrain_v2</code> encoder has <strong>0 band-misregistration latents</strong> (<code>S1</code> max |&rho;| = 0.043–0.056) and <strong>0 satellite-trail detectors</strong> (<code>S2 = 0/5</code>). At mid-depth (<code>b6</code>), <strong>all 5 encoders PASS <code>S3</code></strong> (10/10 configs). At the final block (<code>b11</code>), <strong><code>c2_moco_d4</code></strong> is uniquely sparse-decomposable (4/4 <code>PASS</code>, mean drop 0.014–0.018), <code>c4_lejepa_d4</code> reaches 99.14% variance explained with 58.8–63.6% dead latents (reflecting its ultra-compact manifold), and <code>c3_mae_d4</code> suffers a catastrophic sparse bottleneck (mean drop 0.092, max drop 0.267) caused by its high-rank (120.0) pixel-reconstruction final block.</p>

  <!-- INTERACTIVE WIDGET 4: 20-SAE MATRIX -->
  <div class="widget">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 4 &mdash; 20 DD TopK Sparse Autoencoders (E24)</div>
        <div class="widget-sub">Filter by layer or click any SAE card to inspect exact reconstruction fidelity, dead fraction, and S1/S2 checks.</div>
      </div>
      <div class="controls">
        <button class="btn active" data-sae-layer="all">All 20 SAEs</button>
        <button class="btn" data-sae-layer="b6">Mid-Depth (b6 &mdash; 10/10 PASS)</button>
        <button class="btn" data-sae-layer="b11">Final Block (b11 &mdash; MoCo PASS)</button>
      </div>
    </div>
    <div class="sae-grid" id="saeGrid"></div>
    <div class="sae-detail" id="saeDetail">Click any SAE card above to inspect its full mechanistic diagnostics.</div>
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig6_dd_sae_circuits.png" alt="20 DD TopK SAE morphological fidelity and compactness" />
    <figcaption><strong>Figure 6.</strong> <em>Left:</em> Mean AUC drop across 28–31 powered GZ2 answers under TopK SAE reconstruction. <em>Right:</em> Variance explained vs dead-latent fraction from <code>b6&times;8</code> (hollow) to <code>b11&times;8</code> (filled), with the universal <code>S1 = 0/5</code> band-misregistration verification.</figcaption>
  </figure>

  <!-- SECTION 6: PHASE 7 PLATO'S KEY & DECALS -->
  <h2 id="sec-6"><span class="sec-num">6.</span>Phase 7: Plato's Key, External Galaxy Models &amp; DECaLS Referee</h2>
  <div class="tldr">
    <strong>In Plain English &mdash; What is "Plato's Key"?</strong> Even when two neural networks have completely different architectures (say, a Vision Transformer trained with zero labels vs a ConvNeXt CNN trained on millions of Galaxy Zoo labels), the <em>Platonic Representation Hypothesis</em> predicts they are looking at the same underlying "shapes" of galaxies from different rotated angles. <strong>Plato's Key</strong> tests this directly: fit one simple rotation + scale matrix on 5,000 unlabelled galaxies (no retraining, no labels), rotate Model A's brain into Model B's coordinate system, and see if Model B's frozen probes &mdash; or even Model B's own frozen upper transformer layers &mdash; can read Model A's thoughts!
  </div>

  <p>We benchmarked all five clean <code>exp_v1</code> SSL ViT-S/16 encoders alongside four external pretrained models on <code>probe_v2</code> (5,000 unlabelled Procrustes anchors + 5,000 held-out test, exact 37 raw GZ2 vote fractions): supervised <strong>Zoobot ConvNeXt-Nano</strong> (640-D), <strong>Zoobot ConvNeXt-Small</strong> (768-D), <strong>Zoobot MaxViT-Small</strong> (768-D), and natural-image <strong>DINOv2 ViT-S/14</strong> (384-D, 142M non-astronomy images). Label-free <strong>True LeJEPA</strong> (<code>0.9510</code> 8-target / <code>0.7951</code> 37-answer AUC) outperforms supervised <code>Zoobot MaxViT-Small</code> (<code>0.9120 / 0.7365</code>) and natural-image <code>DINOv2</code> (<code>0.8977 / 0.6941</code>), sitting within 0.022 AUC of supervised <code>Zoobot ConvNeXt-Small</code> (<code>0.9729</code>) — and aligns <strong>3&times;&ndash;8&times; closer</strong> to <code>Zoobot ConvNeXt-Small</code> (<code>CKA = 0.4753</code>) than any other SSL family.</p>

  <!-- INTERACTIVE WIDGET 5: 9x9 PLATO'S KEY MATRIX -->
  <div class="widget" id="sec-6-1">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 5 &mdash; 9&times;9 Plato's Key &amp; PRH Alignment Matrix</div>
        <div class="widget-sub">Switch metric and click any Donor &rarr; Recipient cell to inspect cross-model transfer, CKA, and Mutual-kNN.</div>
      </div>
      <div class="controls">
        <button class="btn active" data-p7-mode="xfer8">Plato's Key Transfer (8-target AUC)</button>
        <button class="btn" data-p7-mode="xfer37">Plato's Key (37-answer AUC)</button>
        <button class="btn" data-p7-mode="cka">Linear CKA</button>
        <button class="btn" data-p7-mode="mknn10">Mutual-kNN (k=10)</button>
      </div>
    </div>
    <div id="p7MatrixWrap" style="overflow-x:auto;"></div>
    <div class="sae-detail" id="p7Detail">Click any cell above to inspect that exact Donor &rarr; Recipient pair.</div>
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig7_phase7_prh_and_platos_key.png" alt="9x9 Linear CKA PRH alignment and Plato's Key zero-shot transfer" />
    <figcaption><strong>Figure 7.</strong> <em>Left:</em> 9&times;9 Linear CKA showing label-free True LeJEPA converging closer to supervised Zoobot ConvNeXt (0.48) than any other SSL family (0.06&ndash;0.17). <em>Right:</em> Plato's Key zero-shot transfer via closed-form orthogonal Procrustes rotation + scale (<code>True LeJEPA &rarr; DINOv2 = 0.915</code> beats DINOv2's own native <code>0.898</code>).</figcaption>
  </figure>

  <h3 id="sec-6-2"><span class="sec-num">6.2</span>Mid-Layer Causal Activation Patching &amp; the <em>k</em> = 16 Platonic Subspace</h3>
  <p>Injecting Procrustes-rotated donor <strong>block 6</strong> token streams <code>(600, 256, 384)</code> directly into a completely different model's frozen upper transformer blocks (<code>b7..b11</code>) achieves <strong>88.0%</strong> above-chance retention on <code>True LeJEPA &rarr; Clean I-JEPA</code> (0.8287 vs native 0.8735; unrotated control 0.4735) and <strong>82.2%</strong> on <code>True LeJEPA &rarr; MoCo-v3</code> (0.8245 vs 0.8946; unrotated 0.4239). Furthermore, compressing both spaces to just their top <strong><em>k</em> = 16 principal components</strong> before Procrustes alignment boosts <code>Zoobot-Small &rarr; True LeJEPA</code> transfer from 0.8219 to <strong>0.9552</strong> (exceeding True LeJEPA's own native 0.9510!), revealing that the shared Platonic galaxy morphology subspace is inherently ~16-dimensional. Sequential 2-hop chaining (<code>A &rarr; B &rarr; C</code>) retains <strong>97.4%&ndash;100.3%</strong> of direct transfer.</p>

  <figure>
    <img src="../../assets/exp_v1/fig8_phase7_causal_patching_and_pca.png" alt="Mid-layer b6 causal activation patching and PCA k=16 Platonic subspace peak" />
    <figcaption><strong>Figure 8.</strong> <em>Left:</em> True mid-layer (<code>b6</code>) causal activation patching into frozen recipient blocks <code>b7..b11</code>. <em>Right:</em> PCA rank compression sweep showing the sharp <em>k</em> = 16 Platonic subspace peak.</figcaption>
  </figure>

  <h3 id="sec-6-3"><span class="sec-num">6.3</span>DECaLS Imaging-Depth Referee (<em>n</em> = 19,264 Crossmatched Galaxies)</h3>
  <div class="tldr">
    <strong>In Plain English &mdash; The Deeper-Telescope Referee:</strong> Sometimes SDSS images are too shallow for volunteers to tell whether a galaxy has a bar, spiral arms, or an edge-on disc (they split ~50/50). Deeper DECaLS imaging settles those galaxies clearly. When we show our label-free True LeJEPA <strong>only the shallow SDSS image</strong>, it still predicts what the deeper DECaLS telescope sees (<strong>0.843 AUC</strong> on edge-on discs where every other SSL family is at 0.39&ndash;0.44 random chance!) and tracks independent DECaLS spiral winding at &rho; = <strong>0.519</strong> with <strong>100% retention beyond visibility</strong>.
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig9_phase7_decals_referee.png" alt="DECaLS winding referee and paired sign-test AUC on SDSS-uncertain galaxies" />
    <figcaption><strong>Figure 9.</strong> <em>Left:</em> DECaLS winding referee (<em>n</em> = 1,454; 100% visibility-controlled retention). <em>Right:</em> AUC against deeper DECaLS volunteer truth on galaxies where SDSS volunteers split 40&ndash;60%.</figcaption>
  </figure>

  <!-- SECTION 7: FAT DEEP-DIVE ON FOUND DIRECTIONS, MANIFOLDS & CIRCUITS -->
  <h2 id="sec-7"><span class="sec-num">7.</span>Deep Dive: Found Directions, Latent Manifolds &amp; Circuit Geometry</h2>
  <div class="tldr">
    <strong>How to Read the Geometry of a Galaxy Brain (4 Concepts in 30 Seconds):</strong><br>
    &bull; <strong>Linear Direction:</strong> A single straight arrow in 384-D space. Sliding a galaxy along that arrow acts like a physical dial (e.g. "more edge-on", "stronger spiral arms").<br>
    &bull; <strong>Manifold Shape &amp; Effective Rank (<code>erank</code>):</strong> Galaxies don't fill all 384 dimensions randomly &mdash; they sit on a smooth, low-dimensional sheet. True LeJEPA packs 37 morphological traits into a tight <strong>~10&ndash;16D manifold</strong> (60.6% span), whereas MAE spreads into 120 noisy pixel dimensions (21.1% span).<br>
    &bull; <strong>Circuit Web (Cosine Entanglement):</strong> Directions aren't 90&deg; apart because galaxy physics itself is correlated &mdash; <code>Edge-On</code> and <code>Cigar-Shaped</code> point almost identically (+0.96), while <code>Smooth</code> and <code>Featured</code> point opposite.<br>
    &bull; <strong>Uncertainty Geometry:</strong> Even though probes are fit ONLY on clear-cut galaxies (&ge;80% vs &le;20% agreement), ambiguous galaxies land right in the middle along the arrow in exact proportion to human vote fraction.
  </div>

  <h3 id="sec-7-1"><span class="sec-num">7.1</span>Real SDSS Galaxies Ordered Along Single Linear Directions</h3>
  <figure>
    <img src="../../assets/exp_v1/fig10_found_directions_strips.png" alt="20 real SDSS galaxies ordered from 5th to 95th percentile along 4 single linear directions in True LeJEPA" />
    <figcaption><strong>Figure 10.</strong> <em>Visual proof of linear concept directions:</em> 20 real held-out SDSS DR7 galaxies sampled at the 5th, 25th, 50th, 75th, and 95th percentiles along four single straight vectors found inside label-free <code>c4_lejepa_d4</code> (no labels seen during pretraining). Moving left to right smoothly morphs smooth ellipticals into spirals, face-on discs into razor-thin edge-on discs, and featureless cores into grand-design spiral arms.</figcaption>
  </figure>

  <!-- INTERACTIVE WIDGET 6: 2D MANIFOLD & CONCEPT ARROWS -->
  <div class="widget" id="sec-7-2">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 6 &mdash; 2D Galaxy Manifold &amp; Found Concept Arrows (1,000 Real Test Galaxies)</div>
        <div class="widget-sub">Choose any X/Y axes (Principal Components or Found Directions), colour by any human vote fraction, and overlay the found concept arrows!</div>
      </div>
      <div class="controls">
        <label style="font-size:11.5px;">X: <select id="scX"></select></label>
        <label style="font-size:11.5px;">Y: <select id="scY"></select></label>
        <label style="font-size:11.5px;">Color: <select id="scColor"></select></label>
        <label style="font-size:11.5px;display:inline-flex;align-items:center;gap:4px;"><input type="checkbox" id="scArrows" checked /> Concept Arrows</label>
      </div>
    </div>
    <div class="svg-stage">
      <svg id="scatterSvg" viewBox="0 0 820 400" width="100%"></svg>
      <div class="tooltip" id="scatterTip"></div>
    </div>
  </div>

  <!-- INTERACTIVE WIDGET 7: 1D AXIS SHAPE & UNCERTAINTY GEOMETRY -->
  <div class="widget" id="sec-7-3">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 7 &mdash; 1D Found-Direction Shapes &amp; Uncertainty Geometry</div>
        <div class="widget-sub">Pick any of the 11 found directions to see how High-Consensus Positives, Ambiguous Middle galaxies, and Negatives separate &mdash; plus the dashed mean human vote-fraction curve.</div>
      </div>
      <div class="controls">
        <select id="distSel"></select>
      </div>
    </div>
    <div class="svg-stage">
      <svg id="distSvg" viewBox="0 0 820 300" width="100%"></svg>
    </div>
  </div>

  <!-- INTERACTIVE WIDGET 8: COSINE CIRCUIT RING -->
  <div class="widget" id="sec-7-4">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 8 &mdash; Found-Direction Cosine Circuit Web (Why R2 Entanglement Happens)</div>
        <div class="widget-sub">Click or hover any of the 11 found concept directions around the ring to light up its aligned (green) and anti-aligned (red) partners in True LeJEPA's 384-D latent space.</div>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:14px;align-items:center;">
      <div class="svg-stage">
        <svg id="ringSvg" viewBox="0 0 460 400" width="100%"></svg>
      </div>
      <div class="sae-detail" id="ringDetail" style="margin-top:0;min-height:220px;">
        <strong>Hover or click any direction node</strong> on the circle to inspect its exact cosine geometry and strongest neighbours.
      </div>
    </div>
  </div>

  <!-- SECTION 8: PHASE 7C ALREADY CLEAN & PHASE 7D ARTEFACT CLUSTERS -->
  <h2 id="sec-8"><span class="sec-num">8.</span>Are Galaxy Networks "Already Clean" &amp; Do Artefacts Cluster? (Phases 7C &amp; 7D)</h2>
  <div class="tldr">
    <strong class="tldr-tag">Plain-English TL;DR</strong>
    <strong>1. Goodfire's "Already Clean" hypothesis (Phase 7C):</strong> Native neurons <em>do</em> beat our trained TopK SAEs head-to-head on single-unit morphology readout (<code>0.838</code> vs <code>0.808</code> in LeJEPA), and <code>97.9%–100%</code> of neuron poles have a coherent primary job (AUC &ge; 0.65). <strong>The twist:</strong> a Haar-random orthogonal rotation of the exact same space <em>also</em> gives <code>98.0%–99.9%</code> coherent poles! Why? Because the galaxy manifold is so low-rank (~16D) that almost any random vector projects onto it. Only ConvNeXt channels (<code>+0.014</code>) and LeJEPA's final GELU MLP (<code>b11_mlp +0.010</code>) show a modest genuine privileged basis.<br/>
    <strong>2. Observational artefacts (Phase 7D):</strong> On real SDSS cutouts, LeJEPA clusters <code>star_or_artifact</code> <strong>71.8&times;</strong> above base rate (<code>0.9037</code> AUC) and <code>petrorad_suspect</code> at <code>0.9742</code> AUC. Under controlled injection of 6 artefact types (bright star + spikes, satellite trail, cosmic ray, optical ghost, CCD bleed column, dead column), <strong>DINOv2</strong> isolates every artefact into tight islands (<code>89.6%</code> 7-way acc), whereas <strong>True LeJEPA</strong> suppresses micro-artefacts (cosmic rays, dead columns) while tightly clustering macro-artefacts (<code>optical_ghost 0.73</code>, <code>bright_star 0.63</code>).
  </div>

  <h3 id="sec-8-1"><span class="sec-num">8.1</span>Testing "Neural Networks Are Already Clean" Across 9 Models, SAEs &amp; ViT MLPs</h3>
  <figure>
    <img src="../../assets/exp_v1/fig11_already_clean_audit.png" alt="Phase 7C Already Clean audit across 9 galaxy models, SAEs, ViT GELU MLPs, and causal pole ablations" />
    <figcaption><strong>Figure 11.</strong> <em>Testing Cammarata's "Neural Networks Are Already Clean" (Goodfire, Oct 2026) on 9 galaxy models:</em> <strong>(A)</strong> Best single native neuron vs. Haar-random orthogonal rotation vs. full linear probe. <strong>(B)</strong> Coherent-pole rate (AUC &ge; 0.65): native poles match random rotations (98–100%) due to low-rank manifold geometry. <strong>(C)</strong> Native neurons beat trained DD TopK SAEs (<code>b11_x8</code>, <code>b11_x16</code>) head-to-head; <code>b11</code> GELU MLP hidden units (1,536-D) show a genuine <code>+0.010</code> privileged-basis lift. <strong>(D)</strong> Causal top-3 pole clamping ("Santa test") barely shifts continuous galaxy traits because morphology is redundantly distributed across the 16D subspace.</figcaption>
  </figure>

  <h3 id="sec-8-2"><span class="sec-num">8.2</span>Observational Artefact Clustering &amp; Displacement Geometry</h3>
  <figure>
    <img src="../../assets/exp_v1/fig12_artefact_clusters.png" alt="Phase 7D observational artefact clustering across 6 models and 6 injected artefact types" />
    <figcaption><strong>Figure 12.</strong> <em>Observational artefact clustering (Phase 7D):</em> Top: clean real SDSS galaxy + 6 physically distinct injected artefacts. Bottom-left: 2D PCA of <code>c4_lejepa_d4</code> displacement vectors &Delta;z showing distinct islands for optical ghosts, CCD bleed columns, and bright stars. Bottom-middle: 7-way accuracy, raw 10-NN purity, and &Delta;z silhouette across 6 models (DINOv2 highest at 89.6% / 74.7%; LeJEPA most invariant in raw 10-NN at 18.1%). Bottom-right: within-type &Delta;z directional coherence heatmap.</figcaption>
  </figure>

  <!-- SECTION 9: PHASE 9 16D PLATONIC SUBSPACE -->
  <h2 id="sec-9"><span class="sec-num">9.</span>Phase 9: The 16-Dimensional Platonic Galaxy Subspace</h2>
  <div class="tldr">
    <strong class="tldr-tag">Plain-English TL;DR</strong>
    Why did compressing to 16 dimensions boost cross-model transfer? Our full <code>k = 1..384</code> rank sweep reveals that <strong>every</strong> Procrustes transfer pair out of True LeJEPA peaks sharply at <strong>k = 12&ndash;14</strong> (<code>+0.072</code> to <code>+0.092</code> AUC over full 384D!), matching its measured intrinsic dimensionality (<code>erank = 12.3</code>, TwoNN ID = <code>8.9</code>; top 16D hold <strong>96.5% of variance</strong> and <strong>93.8% of 10-nearest neighbours</strong>). Replacing orthogonal Procrustes with Ridge regression removes the high-<i>k</i> drop &mdash; separating the <em>physical low-rank core</em> from <em>orthogonal conditioning</em>. Decomposing <code>z = z_shared(16D) + z_residual</code> shows that in Zoobot, 16D beats full 768D on both common and rare morphology while pipeline flags (<code>petrorad_suspect</code>) live in the 752D residual; in LeJEPA, <code>mergers</code> carry extra signal in the 368D residual. Finally, across training (<code>ep 0.5 &rarr; 4.0</code>), the 16D subspace locks in by <strong>Epoch 2.0 (95.7% overlap)</strong> while unsupervised CKA with supervised Zoobot climbs monotonically from <code>0.235 &rarr; 0.331</code>.
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig13_phase9_platonic_subspace.png" alt="Phase 9 16-dimensional Platonic galaxy subspace rank sweep, residual decomposition, CCA basis, and training evolution" />
    <figcaption><strong>Figure 13.</strong> <em>Phase 9 &mdash; The 16D Platonic Galaxy Subspace:</em> <strong>(A)</strong> Full rank sweep (<code>k = 1..384</code>): Procrustes transfer out of True LeJEPA peaks at <code>k = 12&ndash;14</code> across Zoobot-S, DINOv2, and MoCo-v3, while Ridge alignment rises monotonically. <strong>(B)</strong> Residual decomposition (<code>z = z_shared(16D) + z_residual</code>) across common morphology, rare anomalies, and pipeline flags. <strong>(C)</strong> Top 16 CCA canonical correlations between unlabelled LeJEPA and supervised Zoobot-S (<code>&rho; = 0.954, 0.928, 0.890</code>: inclination, size/mag, SNR &amp; spiral structure) + TwoNN intrinsic dimensionality. <strong>(D)</strong> Training-time principal-angle convergence of the 16D subspace (95.7% locked by Epoch 2.0) alongside rising unsupervised alignment with Zoobot-S.</figcaption>
  </figure>

  <!-- INTERACTIVE WIDGET 9: PHASE 9 RANK SWEEP -->
  <div class="widget" id="sec-9-1">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 9 &mdash; Phase 9 Subspace Rank Sweep (k = 1 &rarr; 384)</div>
        <div class="widget-sub">Hover any rank k to compare zero-shot Procrustes transfer, native compressed AUC, and Ridge-regularised control across model pairs.</div>
      </div>
      <div class="controls">
        <select id="p9Pair">
          <option value="c4_lejepa_d4_to_zoobot_convnext_small">LeJEPA &rarr; Zoobot-S (peak k=14)</option>
          <option value="c4_lejepa_d4_to_dinov2_vits14">LeJEPA &rarr; DINOv2 (peak k=13)</option>
          <option value="c4_lejepa_d4_to_c2_moco_d4">LeJEPA &rarr; MoCo-v3 (peak k=12)</option>
          <option value="zoobot_convnext_small_to_c4_lejepa_d4">Zoobot-S &rarr; LeJEPA (+ Ridge control)</option>
        </select>
      </div>
    </div>
    <div class="svg-stage">
      <svg id="p9Svg" viewBox="0 0 820 310" width="100%"></svg>
      <div class="tooltip" id="p9Tip"></div>
    </div>
  </div>

  <h3 id="sec-9-2"><span class="sec-num">9.2</span>Do All 37 Morphologies Live on Lines? Pure Conditional Physical Axes (Phase 9B)</h3>
  <div class="tldr">
    <strong class="tldr-tag">Plain-English TL;DR</strong>
    Testing 5 geometric families (Linear 1D, 1D Band/Slab, Radial Outlier Shell, 2D Curved Surface, and 32D Nonlinear MLP) across all <strong>37 raw GZ2 answers</strong> in <code>c4_lejepa_d4</code> reveals that <strong>31 / 37 (83.8%) are already pure 1D linear directions</strong> (MLP adds &le; 0.015). Only <strong>3 / 37</strong> are genuinely nonlinear: <code>4 arms</code> (+0.035), <code>dust_lane</code> (+0.033, an AND-gate of edge-on disc + absorption band), and <code>in_between</code> roundness (+0.016, the middle slab between round and cigar). The final <strong>3 / 37</strong> (<code>3 arms</code>, <code>more_than_4</code>, <code>boxy</code> bulge) are SDSS resolution-limited &mdash; though a <strong>1D Band/Slab</strong> beats linear on <code>3 arms</code> by +0.039! Conditioning on the right parent branch extracts <strong>nearly orthogonal pure physical axes</strong> (<code>bulge &harr; winding cos = &minus;0.02</code>, <code>winding &harr; brightness cos = 0.00</code>, <code>arm_count &harr; inclination cos = &minus;0.03</code>): <strong>Ellipticity &amp; Inclination</strong> are razor-straight 1D lines (straightness 0.87, PC1 93%), <strong>Bulge, Size &amp; Redshift</strong> are gentle 1D curves (0.73&ndash;0.76), and <strong>Spiral Winding &amp; Arm Count</strong> form curved 2D arcs (0.37&ndash;0.49).
  </div>
  <figure>
    <img src="../../assets/exp_v1/fig14_shapes_and_pure_directions.png" alt="Phase 9B exhaustive geometry of all 37 GZ2 morphologies and pure conditional physical directions" />
    <figcaption><strong>Figure 14.</strong> <em>Exhaustive geometry of all 37 GZ2 morphologies &amp; pure conditional physical axes (Phase 9B):</em> <strong>(A)</strong> Pure 1D linear AUC vs. 32D nonlinear MLP ceiling across all 37 raw GZ2 answers (31/37 lie on the diagonal). <strong>(B)</strong> Single-direction Spearman |&rho;| and centroid-path straightness for 8 pure conditional physical &amp; ordinal scales. <strong>Bottom:</strong> 4&times;5 real SDSS galaxy traversal strips along Pure Bulge Prominence, Pure Spiral Winding, Pure Arm Count, and Pure Smooth Ellipticity.</figcaption>
  </figure>

  <figure>
    <img src="../../assets/exp_v1/fig15_axis_shapes_3d_2d.png" alt="3D and 2D visualisations of the shapes of found galaxy directions in True LeJEPA" />
    <figcaption><strong>Figure 15.</strong> <em>3D &amp; 2D Shapes of Found Galaxy Directions in True LeJEPA:</em> <strong>(A&ndash;C)</strong> 3D trajectories in PC1&ndash;PC3 showing straight 1D lines (Ellipticity, Inclination), gentle 1D curves (Bulge, Size, Redshift), and curved 2D arcs / horseshoes (Spiral Winding, Arm Count, Brightness). <strong>(D)</strong> 2D slice showing <code>in_between</code> roundness as a middle band/slab. <strong>(E)</strong> Direct normalised 2D curvature comparison across pure physical axes. <strong>(F)</strong> 2D radial shell showing stars/artefacts (median r = 5.9 vs 3.6 normal) living on the outer halo.</figcaption>
  </figure>

  <!-- INTERACTIVE WIDGET 10: ROTATABLE 3D MANIFOLD & AXIS-SHAPES EXPLORER -->
  <div class="widget" id="sec-9-3">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 10 &mdash; Rotatable 3D Galaxy Manifold &amp; Axis Shapes (Drag to Spin!)</div>
        <div class="widget-sub">Click and drag anywhere on the canvas to rotate the 3D PC1&ndash;PC3 galaxy cloud and inspect the exact 3D shapes of all 8 pure physical/ordinal curves.</div>
      </div>
      <div class="controls">
        <label style="font-size:11.5px;">Curves:
          <select id="rot3dGroup">
            <option value="all">All 8 Pure Axes</option>
            <option value="straight">Straight 1D Lines (Ellipticity, Inclination)</option>
            <option value="gentle">Gentle 1D Curves (Bulge, Size, Redshift)</option>
            <option value="arc">Curved Arcs (Winding, Arm Count, Brightness)</option>
          </select>
        </label>
        <label style="font-size:11.5px;">Cloud colour:
          <select id="rot3dColor">
            <option value="f">Featured</option>
            <option value="e">Edge-On</option>
            <option value="s">Spiral</option>
            <option value="b">Bar</option>
          </select>
        </label>
        <button class="btn" id="rot3dReset" type="button">Reset View</button>
      </div>
    </div>
    <div class="svg-stage" style="text-align:center;">
      <canvas id="rot3dCanvas" width="800" height="440" style="width:100%;max-width:800px;height:auto;cursor:grab;border-radius:4px;"></canvas>
      <div id="rot3dLegend" style="display:flex;flex-wrap:wrap;justify-content:center;gap:10px;margin-top:6px;font-size:11.5px;"></div>
    </div>
  </div>

  <!-- SECTION 10: PHASE 10 ANATOMY OF THE PLATONIC SUBSPACE -->
  <h2 id="sec-10"><span class="sec-num">10.</span>Phase 10: Anatomy of the Platonic Subspace (H1&ndash;H4)</h2>
  <div class="tldr">
    <strong class="tldr-tag">Plain-English TL;DR</strong>
    Under a strict locked 3-way split (2,500 Anchor / 2,500 Train-Discovery / 5,000 Locked Confirm), our five flagship Phase 10 experiments decisively test <strong>H1&ndash;H4</strong>:
    <strong>H1 (Universality):</strong> All 9 models align into a single 16D consensus space (<code>0.877</code> AUC), Leave-One-Model-Out holds out Zoobot-S (<code>0.899</code>) or LeJEPA (<code>0.847</code>) with &lt;0.01 drop, and just <strong>256 unlabelled anchors</strong> recovers 99% of full alignment (<code>0.849</code>).
    <strong>H2 (Physical Grounding):</strong> Stripping PSF, SNR, magnitude, redshift, <em>and</em> size still leaves <code>LeJEPA &rarr; Zoobot-S = 0.850</code> (beating native <code>0.816</code>, <code>CKA = 0.425</code>).
    <strong>H3 (Causal Necessity):</strong> Ablating the 16D token subspace at mid-layer <code>b6</code> collapses frozen <code>b7..b10</code> accuracy by <strong>&minus;0.216</strong> (vs <code>&minus;0.011</code> for a random rank-16 subspace &mdash; a <strong>20&times; causal specificity ratio</strong>), and swapping <code>b6 Core16</code> transfers Donor morphology (<code>r = 0.602</code>) while swapping <code>Res368</code> keeps Recipient morphology (<code>r = 0.640</code>).
    <strong>H4 (Distributed Semantics):</strong> A synthetic Low-Rank-16 Gaussian null reproduces <strong>99%</strong> of Goodfire-style clean neuron poles (LeJEPA: Native <code>87.4%</code> &approx; Haar <code>87.2%</code> &approx; Null <code>86.3%</code>; Zoobot-S: <code>98.2% &approx; 98.0% &approx; 97.9%</code>), while PCA whitening collapses both to <strong>0.8% / 1.5%</strong>!
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig16_phase10_anatomy.png" alt="Phase 10 Anatomy of the Platonic Subspace: 6-panel flagship results" />
    <figcaption><strong>Figure 16.</strong> <em>Phase 10 &mdash; Anatomy of the Platonic Subspace (Locked 3-Way Split):</em> <strong>(A)</strong> 7-band Spectral Information Tomography of <code>c4_lejepa_d4</code>. <strong>(B)</strong> Nuisance-Conditioned Plato's Key (<code>N0</code> raw &rarr; <code>N3</code> stripping PSF, SNR, mag, redshift, and size). <strong>(C)</strong> 9-Model Consensus Anchor Efficiency (<code>N = 16..2,500</code>) &amp; Leave-One-Model-Out (LOMO). <strong>(D)</strong> Goodfire Null Hierarchy showing low-rank variance anisotropy explains ~99% of clean neuron poles (collapsing to 0.8%/1.5% under PCA whitening). <strong>(E)</strong> Live mid-layer <code>b6</code> causal subspace ablation (Core16 vs. Random16: 20&times; drop). <strong>(F)</strong> Live <code>b6</code> Core16 vs. Res368 interchange double dissociation.</figcaption>
  </figure>

  <h3 id="sec-10-1"><span class="sec-num">10.1</span>Executive Verdict on Hypotheses H1&ndash;H4 (Locked 3-Way Split)</h3>
  <p>To eliminate any discovery-split overfitting, Phase 10 enforces a strict non-overlapping 3-way protocol across 10,000 galaxies: <strong>Anchor (2,500)</strong> exclusively for PCA, Generalised Procrustes Alignment (GPA), nuisance residualisation, and <code>b6</code> token bases; <strong>Train / Discovery (2,500)</strong> for frozen linear probes and neuron-pole concept selection; and <strong>Locked Confirm (5,000)</strong> for final evaluation only.</p>
  <table>
    <thead>
      <tr><th>Hypothesis</th><th>Flagship Test</th><th>Verdict</th><th>Locked Confirm Evidence</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>H1 &mdash; Universality</strong></td><td>9-Model GPA, LOMO, Cycle Consistency, Anchor Efficiency (<code>P10.1&ndash;P10.4</code>)</td><td><strong>Confirmed</strong></td><td>9-model consensus = <code>0.8770</code> AUC; <strong>LOMO</strong> holds out Zoobot-S (<code>0.8988</code>) or LeJEPA (<code>0.8470</code>) with &lt;0.01 drop; just <strong>256 unlabelled anchors</strong> reaches <code>0.849</code> (saturating at 1,024).</td></tr>
      <tr><td><strong>H2 &mdash; Physical Grounding</strong></td><td>Nuisance-Conditioned Plato's Key (<code>P10.26</code>)</td><td><strong>Confirmed</strong></td><td>Stripping PSF + SNR (<code>N1</code>) <em>raises</em> CKA (<code>0.464 &rarr; 0.479</code>); even under maximal removal (<code>N3</code>: &minus;PSF, SNR, mag, <em>z</em>, size), <code>LeJEPA &rarr; Zoobot-S = 0.8504</code> (beating native <code>0.8159</code>, <code>CCA4 = 0.767</code>).</td></tr>
      <tr><td><strong>H3 &mdash; Causal Necessity</strong></td><td>Live <code>b6</code> Token-Level Subspace Ablation &amp; Interchange (<code>P10.11&ndash;P10.12</code>)</td><td><strong>Confirmed</strong></td><td>Ablating <code>b6 Core16</code> collapses frozen <code>b7..b10</code> output from <code>0.9240 &rarr; 0.7081</code> (<code>&minus;0.216</code>) vs. <code>&minus;0.011</code> for a random 16D subspace (<strong>20&times; causal specificity</strong>). Swapping <code>Core16</code> shifts predictions to Donor (<code>r = 0.602</code>); swapping <code>Res368</code> keeps Recipient (<code>r = 0.640</code>).</td></tr>
      <tr><td><strong>H4 &mdash; Distributed Semantics</strong></td><td>Goodfire Null Hierarchy w/ Discovery&rarr;Confirm validation (<code>P10.15&ndash;P10.17</code>)</td><td><strong>Confirmed</strong></td><td>Synthetic <strong>LowRank-16 Gaussian Null</strong> reproduces ~99% of clean neuron poles (LeJEPA: Native <code>87.4%</code> &approx; Haar <code>87.2%</code> &approx; Null <code>86.3%</code>; Zoobot-S: <code>98.2% &approx; 98.0% &approx; 97.9%</code>); <strong>PCA whitening collapses both to 0.8% / 1.5%</strong>.</td></tr>
    </tbody>
  </table>

  <!-- INTERACTIVE WIDGET 11: PHASE 10 SPECTRAL INFORMATION TOMOGRAPHY -->
  <div class="widget" id="sec-10-2">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 11 &mdash; Spectral Information Tomography Across All 7 PCA Bands (P10.8)</div>
        <div class="widget-sub">Switch between True LeJEPA and Supervised Zoobot-S, and toggle Independent Band vs. Cumulative spectrum to see where common morphology, mergers, and pipeline flags live.</div>
      </div>
      <div class="controls">
        <select id="p10Model">
          <option value="c4_lejepa_d4">True LeJEPA (384D)</option>
          <option value="zoobot_convnext_small">Zoobot ConvNeXt-Small (768D)</option>
        </select>
        <select id="p10Mode">
          <option value="independent_bands">Independent Band Probes</option>
          <option value="cumulative_bands">Cumulative Spectrum (1..k)</option>
        </select>
      </div>
    </div>
    <div class="svg-stage">
      <svg id="p10Svg" viewBox="0 0 820 310" width="100%"></svg>
      <div class="tooltip" id="p10Tip"></div>
    </div>
  </div>

  <h3 id="sec-10-3"><span class="sec-num">10.3</span>Nuisance Conditioning (P10.26) &amp; Goodfire Null Hierarchy (P10.15&ndash;P10.17)</h3>
  <p>A critical alternative explanation for cross-model alignment is that independently trained encoders simply share observational shortcuts (seeing, noise, apparent magnitude, redshift, or angular size). Residualising all embeddings against progressively stricter nuisance sets fitted exclusively on the Anchor split disproves this:</p>
  <table>
    <thead>
      <tr><th>Conditioning Level</th><th>Removed Variables</th><th>LeJEPA &rarr; Zoobot-S (16D Xfer / Native)</th><th>CKA (16D)</th><th>CCA Top-4</th><th>LeJEPA &rarr; DINOv2 (16D)</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>N0 (Raw)</strong></td><td>None</td><td><code>0.9036</code> / <code>0.8790</code></td><td><code>0.4639</code></td><td><code>0.8341</code></td><td><code>0.7431</code></td></tr>
      <tr><td><strong>N1 (Obs Only)</strong></td><td><code>psfWidth_r</code>, <code>snr_r</code></td><td><code>0.9025</code> / <code>0.8770</code></td><td><strong><code>0.4788</code></strong></td><td><code>0.8111</code></td><td><strong><code>0.7532</code></strong></td></tr>
      <tr><td><strong>N2 (+ Phot &amp; z)</strong></td><td><code>+ modelMag_r, specz</code></td><td><code>0.8556</code> / <code>0.8206</code></td><td><code>0.4266</code></td><td><code>0.7899</code></td><td><code>0.6889</code></td></tr>
      <tr><td><strong>N3 (Maximal)</strong></td><td><code>+ petroRad_r</code></td><td><strong><code>0.8504</code></strong> / <code>0.8159</code></td><td><strong><code>0.4253</code></strong></td><td><strong><code>0.7668</code></strong></td><td><code>0.6832</code></td></tr>
    </tbody>
  </table>
  <p>Similarly, testing Goodfire's "Already Clean" hypothesis under strict Discovery&rarr;Confirm pole validation against a hierarchy of null models proves that apparent ~90&ndash;98% single-pole cleanliness is an emergent consequence of <strong>low-rank variance anisotropy</strong> (96.5% of variance inside 16 dimensions), not an axis-aligned privileged basis:</p>
  <table>
    <thead>
      <tr><th>Representation / Null Model</th><th>True LeJEPA (384D) Confirm &ge; 0.65</th><th>Zoobot-S (768D) Confirm &ge; 0.65</th><th>Mechanistic Interpretation</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>Native Neurons</strong></td><td><code>87.4%</code></td><td><code>98.2%</code></td><td>Observed single-pole coherence on locked confirm split</td></tr>
      <tr><td><strong>Haar-Random Orthogonal Rotation</strong></td><td><code>87.2%</code></td><td><code>98.0%</code></td><td>Arbitrary basis matches native pole cleanliness</td></tr>
      <tr><td><strong>Synthetic LowRank-16 Gaussian Null</strong></td><td><strong><code>86.3%</code></strong></td><td><strong><code>97.9%</code></strong></td><td>16D core + isotropic Gaussian noise reproduces ~99% of clean poles</td></tr>
      <tr><td><strong>PCA-Whitened + Rotated</strong></td><td><strong><code>0.8%</code></strong></td><td><strong><code>1.5%</code></strong></td><td>Destroying variance anisotropy collapses pole cleanliness completely</td></tr>
      <tr><td><strong>Label-Permuted Chance</strong></td><td><code>8.2%</code></td><td><code>18.7%</code></td><td>Finite-sample chance floor</td></tr>
    </tbody>
  </table>

  <!-- INTERACTIVE WIDGET 13: LOW-RANK TOY MODEL SIMULATOR (H4) -->
  <div class="widget" id="sec-10-3b">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 13 &mdash; Low-Rank Anisotropy Toy Model (Why Arbitrary Neurons Look "Already Clean")</div>
        <div class="widget-sub">Drag Ambient Dimension <em>D</em>, Semantic Subspace Rank <em>r</em>, and Core Variance Fraction, or toggle <strong>PCA Whitening</strong> to see why ~87&ndash;98% of random axes appear clean in anisotropic spaces and collapse to ~1% under whitening.</div>
      </div>
      <div class="controls" style="flex-wrap:wrap;">
        <label style="font-size:12px;">Dim <em>D</em>=<b id="toyDVal">384</b> <input type="range" id="toyD" min="32" max="768" step="32" value="384" style="width:90px;vertical-align:middle;" /></label>
        <label style="font-size:12px;">Rank <em>r</em>=<b id="toyRVal">16</b> <input type="range" id="toyR" min="2" max="64" step="2" value="16" style="width:90px;vertical-align:middle;" /></label>
        <label style="font-size:12px;">Core Var=<b id="toyVVal">96%</b> <input type="range" id="toyV" min="10" max="99" step="1" value="96" style="width:90px;vertical-align:middle;" /></label>
        <label style="font-size:12px;cursor:pointer;padding:3px 8px;border:1px solid var(--soft-rule);border-radius:4px;background:var(--paper);"><input type="checkbox" id="toyWhiten" /> PCA Whiten</label>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:2fr 1fr;gap:14px;align-items:center;">
      <svg id="toySvg" class="chart-svg" viewBox="0 0 600 220" style="width:100%;height:auto;"></svg>
      <div id="toyStats" class="sae-detail" style="margin:0;font-size:12.5px;line-height:1.55;"></div>
    </div>
  </div>

  <h3 id="sec-10-4"><span class="sec-num">10.4</span>Live Mid-Layer (<code>b6</code>) Causal Necessity &amp; Double Dissociation (P10.11&ndash;P10.12)</h3>
  <p>Fitting a dedicated <strong>token-level PCA basis</strong> on <code>blocks[6]</code> patch tokens of <code>c4_lejepa_d4</code> and intervening live before running frozen <code>blocks[7..10]</code> forward proves that downstream transformer computation causally relies on the 16D subspace: clean <code>b6</code> achieves <strong><code>0.9240</code></strong> 6-target AUC; ablating a random rank-16 subspace drops it by only <code>&minus;0.0107</code> (<code>0.9133</code>); keeping <em>only</em> <code>Core16</code> retains <code>0.8557</code> (<code>Keep Core32 = 0.903</code>); whereas <strong>ablating <code>Core16</code> collapses output AUC to <code>0.7081</code> (<code>&minus;0.2159</code>, a 20&times; larger drop)</strong>. Swapping <code>b6 Core16</code> between real galaxy pairs transfers the Donor's morphology (<code>r = 0.602</code> vs. Recipient <code>0.232</code>), while swapping all 368 residual dimensions leaves the Recipient's morphology intact (<code>r = 0.640</code> vs. Donor <code>0.215</code>).</p>

  <h3 id="sec-10-5"><span class="sec-num">10.5</span>Are Observational Artefacts Individual 1D Directions? (Phase 7D Geometry)</h3>
  <p>Across 6 physically distinct SDSS artefacts injected onto 80 clean real galaxies (Phase 7D), <strong>macro-artefacts form clean 1D displacement vectors</strong> (&Delta;z = <em>f</em>(<em>x</em> + art) &minus; <em>f</em>(<em>x</em>)) in True LeJEPA, whereas micro-artefacts are suppressed; by contrast, natural-image DINOv2 turns 5 of 6 artefacts into razor-sharp separate 1D directions:</p>
  <table>
    <thead>
      <tr><th>Artefact Type</th><th>True LeJEPA (1vR AUC / Within-Cos / Shift)</th><th>Zoobot-S (AUC / Within-Cos)</th><th>DINOv2 (AUC / Within-Cos)</th><th>Geometric Structure in LeJEPA</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>Optical Ghost</strong></td><td><code>0.984</code> / <strong><code>+0.73</code></strong> / <code>51.8%</code></td><td><code>1.000</code> / <strong><code>+0.71</code></strong></td><td><code>1.000</code> / <strong><code>+0.66</code></strong></td><td>Strongest clean 1D direction</td></tr>
      <tr><td><strong>Bright Star (+ Spikes)</strong></td><td><code>0.916</code> / <strong><code>+0.63</code></strong> / <code>8.5%</code></td><td><code>0.992</code> / <strong><code>+0.61</code></strong></td><td><code>1.000</code> / <strong><code>+0.73</code></strong></td><td>Clean 1D direction (<code>cos = +0.76</code> w/ ghost)</td></tr>
      <tr><td><strong>CCD Bleed Column</strong></td><td><code>0.951</code> / <code>+0.38</code> / <code>7.9%</code></td><td><code>0.993</code> / <code>+0.37</code></td><td><code>1.000</code> / <strong><code>+0.63</code></strong></td><td>Moderate 1D direction (orthogonal to star/ghost, <code>+0.15</code>)</td></tr>
      <tr><td><strong>Satellite Trail</strong></td><td><code>0.894</code> / <code>+0.16</code> / <code>12.7%</code></td><td><code>0.992</code> / <strong><code>+0.46</code></strong></td><td><code>1.000</code> / <strong><code>+0.64</code></strong></td><td>Multi-angle / multi-band cone (not 1D)</td></tr>
      <tr><td><strong>Cosmic Ray</strong></td><td><code>0.776</code> / <code>+0.12</code> / <strong><code>0.26%</code></strong></td><td><code>0.845</code> / <code>+0.07</code></td><td><code>0.952</code> / <code>+0.15</code></td><td>Practically invariant (<code>0.26%</code> shift)</td></tr>
      <tr><td><strong>Dead Column</strong></td><td><code>0.777</code> / <code>+0.09</code> / <code>7.4%</code></td><td><code>0.903</code> / <code>+0.30</code></td><td><code>1.000</code> / <strong><code>+0.58</code></strong></td><td>Weakly opposite to extra-flux artefacts (<code>&minus;0.49</code> vs. ghost)</td></tr>
    </tbody>
  </table>

  <!-- SECTION 11: PHASE 11 SEMANTIC MECHANICS -->
  <h2 id="sec-11"><span class="sec-num">11.</span>Phase 11: Semantic Mechanics &mdash; Controls, Causal Rank &amp; Cross-Model Concept Transplantation</h2>
  <div class="tldr">
    <strong class="tldr-tag">Plain-English TL;DR</strong>
    Phase 11 closes Phase 10's energy/norm loopholes and tests whether <em>individual physical concepts</em> are causally transferable between independently trained networks at mid-layer <code>blocks[6]</code>:
    <strong>(1) Energy &amp; Norm Controls:</strong> Restoring exact token L2 norms after removing <code>Core16</code> still collapses AUC to <code>0.692</code> (ruling out magnitude artefacts), and removing the exact same <code>84.7%</code> energy uniformly via isotropic attenuation only drops AUC to <code>0.864</code> (vs <code>0.705</code> for <code>Core16</code>) &mdash; while matching <code>Core16</code>'s energy with random axes requires <strong>326 of 384 dimensions</strong> (20.4&times; energy concentration).
    <strong>(2) Causal Dimensionality (P11.1):</strong> Live <code>b6</code> causal rank sweep gives <strong><code>d_causal(S &ge; 90%) = 24</code></strong> and <strong><code>d_causal(S &ge; 95%) = 48</code></strong> &mdash; 1.5&ndash;3&times; wider than final pooled alignment rank (12&ndash;16) because mid-layer tokens still carry intermediate spatial features.
    <strong>(3) Cross-Model Rank-1 Concept Transplantation (P11.5):</strong> Extracting <em>only</em> a single rank-1 concept delta from <code>LeJEPA</code> at <code>b6</code>, translating via unlabelled orthogonal Procrustes into <code>MoCo-v3</code>, and running frozen <code>MoCo b7..b10</code> bridges <strong>75.3% of the Donor&ndash;Recipient gap for <code>edge_on</code></strong> (<code>&Delta;P = +0.370</code> vs <code>+0.190</code> random control, <code>0.098</code> off-target) and <strong>39.7% for <code>round</code></strong> (<code>&Delta;P = +0.115</code> vs <code>&minus;0.002</code> random control!). The reverse direction (<code>MoCo &rarr; LeJEPA</code>) is near zero (&lt;0.006), exposing an asymmetry in mid-layer SNR and perturbation robustness.
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig17_phase11_semantic_mechanics.png" alt="Phase 11 Semantic Mechanics: energy controls, causal rank sweep, 5x5 C_ij, and cross-model concept transplantation" />
    <figcaption><strong>Figure 17.</strong> <em>Phase 11 &mdash; Semantic Mechanics (Priorities 1&ndash;4, live <code>blocks[6]</code> interventions through frozen <code>blocks[7..10]</code>):</em> <strong>(A)</strong> Energy-matched &amp; norm-preserving causal controls (<code>Core16</code> holds 84.7% of <code>b6</code> token energy, equivalent to 326 random dims; norm-restored ablation still collapses AUC to 0.692). <strong>(B)</strong> Causal Sufficiency <em>S</em>(<em>k</em>) and Necessity <em>N</em>(<em>k</em>) across <code>k = 1..128</code> (<code>d_causal(90%) = 24</code>, <code>d_causal(95%) = 48</code>). <strong>(C)</strong> Within-LeJEPA 5&times;5 rank-1 Causal Interaction Matrix <em>C<sub>ij</sub></em>. <strong>(D)</strong> Cross-model rank-1 concept transplantation (<code>LeJEPA &rarr; MoCo-v3</code> via unlabelled <code>b6</code> Plato's Key): 75% gap bridged on <code>edge_on</code> and 40% on <code>round</code> (vs 0% random control).</figcaption>
  </figure>

  <h3 id="sec-11-1"><span class="sec-num">11.1</span>Individual Neuron Poles, Maximally Activating Galaxies &amp; Recursive Generalisation (Phase 11B)</h3>
  <p>Inspired by <code>already-clean.goodfire.com</code>, we audited every single one of True LeJEPA's 384 native neurons for its maximally activating (<code>+</code> pole) and minimally activating (<code>&minus;</code> pole) real SDSS galaxies, overlaid each neuron's 16&times;16 spatial activation map, and tracked the <strong>exact same neuron indices</strong> across training (<code>ep 0.5 &rarr; 1.0 &rarr; 2.0 &rarr; 4.0</code>) and across network depth (<code>Block 1 &rarr; 4 &rarr; 7 &rarr; 10</code>). Across training, <strong>68 neurons (17.7%) recursively generalise upward</strong> from Photometry/Scale at <code>ep 0.5</code> into Global Shape (24) and Disc/Bulge (36) by <code>ep 4.0</code>, while <strong>56.8%</strong> stay locked on their tier; across depth, Global Shape neurons expand <strong>9&times;</strong> from Block 1 (8 neurons) to Block 10 (72 neurons).</p>
  <figure>
    <img src="../../assets/exp_v1/fig18_neuron_pole_gallery.png" alt="Maximally and minimally activating real SDSS galaxies for 6 standout native neurons with 16x16 spatial activation overlays" />
    <figcaption><strong>Figure 18.</strong> <em>Maximally &amp; Minimally Activating Real SDSS Galaxies for 6 Native Neurons:</em> Each row displays a native neuron's <code>+</code> pole top-3 galaxies (with 16&times;16 spatial activation heatmap overlay), <code>&minus;</code> pole top-3 galaxies, AUCs, and exact <code>ep 0.5 &rarr; 4.0</code> recursive evolution (e.g., Neuron #45: Edge-On Disc <code>0.927</code> vs. Bright Face-On Spiral <code>0.921</code>; Neuron #242: Large vs. Compact Size <code>0.983</code>).</figcaption>
  </figure>
  <figure>
    <img src="../../assets/exp_v1/fig19_recursive_generalisation_map.png" alt="Recursive generalisation across training epochs and depth-wise compositional hierarchy across blocks 1 to 10" />
    <figcaption><strong>Figure 19.</strong> <em>Recursive Generalisation Maps:</em> <strong>(A&ndash;B)</strong> Tracking the exact same 384 neurons from <code>ep 0.5 &rarr; 4.0</code> reveals 68 upward-generalising neurons migrating from Photometry/Scale into Global Shape and Disc/Bulge. <strong>(C)</strong> Depth-wise abstraction flow from Block 1 to Block 10 (Global Shape expands 9&times; from 2.1% to 18.8%).</figcaption>
  </figure>

  <!-- INTERACTIVE WIDGET 12: SEARCHABLE 384-NEURON BROWSER -->
  <div class="widget" id="sec-11-2">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 12 &mdash; Searchable 384-Neuron Atlas &amp; Recursive Generalisation Browser</div>
        <div class="widget-sub">Filter all 384 native neurons in True LeJEPA by job, tier, or evolution (Upward Generalised / Stable), and click any neuron to inspect its exact <code>ep 0.5 &rarr; 1.0 &rarr; 2.0 &rarr; 4.0</code> trajectory!</div>
      </div>
      <div class="controls">
        <input type="text" id="neuronSearch" placeholder="Search job or #id (e.g. Edge-On, Spiral, 45)..." style="width:230px;" />
        <select id="neuronEvol">
          <option value="all">All 384 Neurons</option>
          <option value="generalised_up">Generalised Upward (68)</option>
          <option value="stable_tier">Stable Tier (218)</option>
          <option value="shifted_lower">Shifted Lower (98)</option>
        </select>
      </div>
    </div>
    <div class="ladder-list" id="neuronList" style="max-height:310px;"></div>
    <div class="sae-detail" id="neuronDetail"><strong>Click any neuron row above</strong> to inspect its <code>+</code> / <code>&minus;</code> pole jobs and exact <code>ep 0.5 &rarr; 1.0 &rarr; 2.0 &rarr; 4.0</code> recursive generalisation path.</div>
  </div>

  <h3 id="sec-11-3"><span class="sec-num">11.3</span>Spatial Semantic Maps, 6-Head Attention Heatmaps &amp; Spatially Restricted Causal Patching (Phase 11C)</h3>
  <p>Inspecting all 6 self-attention heads explains <em>mechanistically</em> why True LeJEPA eliminates Sky-Token Dilution: by <code>blocks[10]</code>, <strong>four of the 6 attention heads put 96.7%&ndash;98.2% of ALL attention mass onto the central 8&times;8 galaxy</strong> (vs. 25% area base rate), ignoring foreground stars while Head 5 wraps specifically around the outer spiral arms! Spatially restricted causal patching at <code>blocks[6]</code> confirms the circuit: patching <strong>only the central 4&times;4 = 16 tokens (6.25% of the image)</strong> transfers Donor morphology at <strong><code>r = 0.513</code></strong> (<code>edge_on = 0.712</code>, <code>spiral = 0.679</code>), whereas patching a random 16 tokens transfers <strong><code>r = 0.001</code></strong> (Recipient <code>0.997</code>) and patching all 192 outer sky tokens (75% of the image!) leaves the Recipient dominant (<code>r = 0.624</code>).</p>
  <figure>
    <img src="../../assets/exp_v1/fig20_spatial_maps_attention_and_patching.png" alt="Spatial semantic maps, 6-head attention heatmaps on real SDSS galaxies, and spatially restricted causal patching at b6" />
    <figcaption><strong>Figure 20.</strong> <em>Spatial Semantics &amp; Self-Attention Mechanics (Phase 11C):</em> <strong>Top-left:</strong> Real SDSS galaxies with concept spatial maps (<em>M<sub>c</sub></em> = <em>v<sub>c</sub></em><sup>T</sup><em>z<sub>ij</sub></em>) and <code>b6</code>/<code>b10</code> attention overlays (tracing the exact spine of edge-on discs and ignoring foreground stars). <strong>Top-right:</strong> All 6 individual <code>b10</code> attention heads on a Grand Spiral (Heads 0&ndash;4 lock onto core/disc at 79%&ndash;98% mass; Head 5 traces the outer spiral ring). <strong>Bottom (C&ndash;D):</strong> Spatially restricted <code>b6</code> causal patching proving the central 4&times;4 tokens (6% of image) drive Donor transfer (<code>r = 0.51</code>) while 16 random tokens give <code>r = 0.00</code>.</figcaption>
  </figure>

  <h3 id="sec-11-4"><span class="sec-num">11.4</span>Goodfire-Style Radial Firing Maps, Circuit Comparisons &amp; Synthetic Feature Visualisations (Phases 11D&ndash;11E)</h3>
  <p>To directly parallel the mechanistic visualisations of <code>already-clean.goodfire.com</code> on astronomical data, we constructed three signature diagnostics across True LeJEPA, supervised Zoobot-CNX-S, and natural-image DINOv2-S/14: <strong>(1) Radial Neuron Firing Maps</strong> plotting every strong galaxy firing radially by fraction of maximum activation (centre = 100% max; concentric rings at 50%, 20%, 10%, 5%) and angularly by mutually exclusive morphological story wedges; <strong>(2) Side-by-Side Circuit Comparisons</strong> contrasting sparse DD TopK SAE feature circuits against native ViT neuron circuits; and <strong>(3) Synthetic Fourier-Ascent Feature Visualisations</strong> optimising 256&times;256 <em>gri</em> images directly in frequency space to maximise or minimise individual native neurons and comparing them against real maximally activating SDSS galaxies.</p>

  <!-- INTERACTIVE WIDGET 14: GOODFIRE RADIAL NEURON FIRING WHEEL -->
  <div class="widget" id="sec-11-4-wheel">
    <div class="widget-head">
      <div>
        <div class="widget-title">Interactive Explorer 14 &mdash; Goodfire-Style Radial Neuron Firing Map (Hover Stories to Isolate)</div>
        <div class="widget-sub">Select any mapped neuron across True LeJEPA, Zoobot-CNX-S, or DINOv2-S/14. Centre = 100% max activation; rings = 50% / 20% / 10% / 5%. Hover a morphology story pill on the right to isolate its firing wedge!</div>
      </div>
      <div class="controls">
        <select id="wheelSel"></select>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:16px;align-items:center;">
      <div style="position:relative;display:flex;justify-content:center;">
        <svg id="wheelSvg" viewBox="-1.22 -1.22 2.44 2.44" style="width:100%;max-width:410px;height:auto;"></svg>
      </div>
      <div id="wheelInfo" style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:12.5px;"></div>
    </div>
  </div>

  <figure>
    <img src="../../assets/exp_v1/fig21_goodfire_radial_neuron_maps.png" alt="Goodfire-style radial neuron firing maps across True LeJEPA, Zoobot-CNX-S, and DINOv2-S/14" />
    <figcaption><strong>Figure 21.</strong> <em>Goodfire-Style Radial Neuron Firing Maps (Phase 11D):</em> Every strong firing (&ge;5% of neuron max) across 10 standout neurons in <strong>True LeJEPA</strong> (top row), <strong>Zoobot-CNX-S</strong> (bottom left, reaching AUC 0.936 on Edge-On #486 and 0.821 on Grand Spiral #197), and <strong>DINOv2-S/14</strong> (bottom right). Each angular wedge is a mutually exclusive galaxy morphology story; radius encodes log-scaled fraction of maximum firing.</figcaption>
  </figure>

  <figure>
    <img src="../../assets/exp_v1/fig22_goodfire_circuit_comparison.png" alt="Side-by-side comparison of SAE feature circuits versus native ViT neuron circuits" />
    <figcaption><strong>Figure 22.</strong> <em>The Same Galaxy Circuit, in SAE Features vs. Native Neurons:</em> Side-by-side mechanistic flow from low-level spatial cues (<code>b1&ndash;b3</code>) through intermediate morphological concepts (<code>b6</code>) to final readout (<code>b11</code>) comparing DD TopK SAE latents (left) against native LeJEPA neurons (right).</figcaption>
  </figure>

  <figure>
    <img src="../../assets/exp_v1/fig23_goodfire_residual_stream_flow.png" alt="12-block residual stream information flow and causal patching efficiency" />
    <figcaption><strong>Figure 23.</strong> <em>Residual Stream Flow Across All 12 ViT Blocks:</em> Depth-wise emergence of morphological linear separability, attention concentration on the central galaxy, and mid-layer <code>b6</code> causal patching efficiency across True LeJEPA.</figcaption>
  </figure>

  <figure>
    <img src="../../assets/exp_v1/fig24_neuron_feature_visualization.png" alt="Synthetic Fourier-ascent feature visualisations compared with real maximally activating SDSS galaxies" />
    <figcaption><strong>Figure 24.</strong> <em>Synthetic Feature Visualisations vs. Real Maximally Activating Galaxies (Phase 11E):</em> Frequency-parameterised <em>gri</em> activation maximisation (with 1/<em>f</em><sup>&alpha;</sup> pink-noise regularisation, jitter, and <em>D</em><sub>4</sub> equivariance) for the <code>+</code> and <code>&minus;</code> poles of four standout native LeJEPA neurons, shown alongside their top real SDSS exemplars. Smooth/compact poles synthesise warm golden concentrated cores, while featured/spiral poles synthesise cool blue-cyan extended structures.</figcaption>
  </figure>

  <!-- SECTION 12 -->
  <h2 id="sec-12"><span class="sec-num">12.</span>Conclusion &amp; Phase 8 Scale-Up</h2>
  <p>Across Phases 1&ndash;7, the <code>exp_v1</code> programme establishes that a label-free Vision Transformer trained with multi-view invariance and SIGReg (<strong>True LeJEPA</strong>) on Fourier-registered native FITS stamps matches a supervised ViT-S/16 ceiling (0.8765 vs 0.8807), eliminates sky-token dilution and band-misregistration artefacts completely (<code>S1 = 0/5</code>), requires 40&times; fewer labels than I-JEPA or MAE, sees past shallow SDSS volunteer uncertainty into deeper DECaLS structure (0.843 AUC on uncertain edge-on discs), and shares a low-rank (~16-D) <strong>Platonic morphology subspace</strong> with supervised Zoobot that supports 88% causal mid-layer activation patching into frozen upper ViT layers.</p>
  <p><strong>Phase 8 (Active):</strong> A 3&times; longer-horizon scaled-up True LeJEPA run (<code>d1_lejepa_12ep</code>, 12.0 epochs / 303,600 steps, probing every 1.0 epoch via <code>artifacts/exp_phase8_lejepa_scale.py</code>) is now training on <code>pretrain_v2</code> to test whether label-free True LeJEPA breaks past the 0.8807 Supervised ViT-S/16 ceiling and closes the remaining 0.022 gap to supervised Zoobot ConvNeXt-Small.</p>
</article>
</div>

<div class="lightbox" id="lightbox" title="Click anywhere to close">
  <img id="lightboxImg" src="" alt="Zoomed figure" />
</div>

<!-- GOODFIRE-STYLE CLICKABLE GALAXY INSPECTOR DRAWER -->
<div id="galaxyDrawer" style="display:none;position:fixed;inset:0;z-index:950;background:rgba(15,18,24,0.62);backdrop-filter:blur(2px);align-items:center;justify-content:center;padding:20px;">
  <div style="background:var(--paper);color:var(--ink);border:1px solid var(--soft-rule);border-radius:10px;max-width:560px;width:100%;padding:20px 22px;box-shadow:0 18px 48px rgba(0,0,0,0.35);font-family:-apple-system,BlinkMacSystemFont,sans-serif;max-height:86vh;overflow-y:auto;">
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--soft-rule);padding-bottom:10px;margin-bottom:14px;">
      <strong id="gdTitle" style="font-size:15px;color:var(--accent);">Galaxy Inspector</strong>
      <button id="gdClose" class="btn" style="padding:3px 10px;">Close &times;</button>
    </div>
    <div style="display:grid;grid-template-columns:190px 1fr;gap:16px;align-items:start;">
      <img id="gdImg" src="" alt="Inspected SDSS galaxy" style="width:190px;height:190px;border-radius:6px;border:2px solid var(--accent);display:block;image-rendering:auto;" />
      <div id="gdMeta" style="font-size:12.5px;line-height:1.55;"></div>
    </div>
    <div id="gdNeurons" style="margin-top:14px;border-top:1px solid var(--soft-rule);padding-top:12px;font-size:12px;"></div>
  </div>
</div>

<script id="exp-data" type="application/json">__JSON_PAYLOAD__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("exp-data").textContent);

  const COLORS = {
    c4_lejepa_d4: "#0072B2", c2_moco_d4: "#E69F00", b1_beta0: "#009E73",
    c1_ijepa_d4: "#56B4E9", b2_beta05: "#88CCEE", c3_mae_d4: "#D55E00",
    b3_sigreg: "#CC79A7", A1: "#666666", untrained_max: "#999999"
  };
  const NAMES = {
    c4_lejepa_d4: "True LeJEPA (D4)", c2_moco_d4: "MoCo-v3 (D4)", b1_beta0: "Clean I-JEPA (β=0)",
    c1_ijepa_d4: "Clean I-JEPA (D4)", b2_beta05: "Clean I-JEPA (β=0.5)", c3_mae_d4: "MAE (D4)",
    b3_sigreg: "I-JEPA + SIGReg", A1: "Legacy A1 (v1)", untrained_max: "Untrained ViT (max)"
  };

  // Theme & Sidebar & Lightbox
  document.querySelectorAll("[data-theme-btn]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-theme-btn]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const t = btn.getAttribute("data-theme-btn");
      document.documentElement.setAttribute("data-theme", t === "light" ? "" : t);
    });
  });
  const sidebar = document.getElementById("sidebar");
  const shell = document.getElementById("shell");
  document.getElementById("tocToggle").addEventListener("click", () => {
    if (window.innerWidth <= 1024) sidebar.classList.toggle("open");
    else { sidebar.classList.toggle("collapsed"); shell.classList.toggle("wide"); }
  });

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightboxImg");
  document.querySelectorAll("figure img").forEach(img => {
    img.addEventListener("click", () => { lbImg.src = img.src; lb.classList.add("open"); });
  });
  lb.addEventListener("click", () => lb.classList.remove("open"));
  document.addEventListener("keydown", e => { if (e.key === "Escape") lb.classList.remove("open"); });

  // TOC Scroll Spy
  const tocLinks = Array.from(document.querySelectorAll("#tocList a"));
  const sections = tocLinks.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  window.addEventListener("scroll", () => {
    let cur = sections[0];
    for (const s of sections) {
      if (s.getBoundingClientRect().top <= 110) cur = s;
    }
    tocLinks.forEach(a => a.classList.toggle("active", cur && a.getAttribute("href") === "#" + cur.id));
  }, { passive: true });

  // Helper SVG line chart renderer
  function renderLineChart(svgEl, tipEl, config) {
    const W = 820, H = 310, pad = { l: 56, r: 165, t: 20, b: 42 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const { xs, xLabels, series, refLines, yMin, yMax, yTitle, xTitle } = config;
    const xPos = i => pad.l + (i / (xs.length - 1)) * pw;
    const yPos = v => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

    let html = "";
    // Grid lines
    const nTicks = 5;
    for (let i = 0; i <= nTicks; i++) {
      const val = yMin + (i / nTicks) * (yMax - yMin);
      const y = yPos(val);
      html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e2e5ea" stroke-dasharray="3,3"/>`;
      html += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#666">${val.toFixed(2)}</text>`;
    }
    xs.forEach((x, i) => {
      const px = xPos(i);
      html += `<line x1="${px}" y1="${pad.t}" x2="${px}" y2="${H - pad.b}" stroke="#f0f2f5"/>`;
      html += `<text x="${px}" y="${H - pad.b + 16}" text-anchor="middle" font-size="11" fill="#666">${xLabels[i]}</text>`;
    });
    // Axes
    html += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#333" stroke-width="1.2"/>`;
    html += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#333" stroke-width="1.2"/>`;
    html += `<text x="${pad.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="11.5" fill="#444" font-weight="600">${xTitle}</text>`;
    html += `<text x="16" y="${pad.t + ph / 2}" text-anchor="middle" font-size="11.5" fill="#444" font-weight="600" transform="rotate(-90 16 ${pad.t + ph / 2})">${yTitle}</text>`;

    // Ref lines
    (refLines || []).forEach(r => {
      if (r.val < yMin || r.val > yMax) return;
      const y = yPos(r.val);
      html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${r.color}" stroke-dasharray="${r.dash || '4,3'}" stroke-width="1.4"/>`;
      html += `<text x="${W - pad.r + 6}" y="${y + 4}" font-size="10.2" fill="${r.color}" font-weight="600">${r.label}</text>`;
    });

    // Series
    series.forEach((s, si) => {
      const pts = s.vals.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
      html += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2.1}" stroke-dasharray="${s.dash || ''}" points="${pts}"/>`;
      s.vals.forEach((v, i) => {
        html += `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="${s.r || 3.8}" fill="${s.color}" stroke="#fff" stroke-width="1"/>`;
      });
      // Legend item on right
      const ly = pad.t + 14 + si * 19;
      html += `<line x1="${W - pad.r + 10}" y1="${ly - 3}" x2="${W - pad.r + 26}" y2="${ly - 3}" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${s.dash || ''}"/>`;
      html += `<text x="${W - pad.r + 31}" y="${ly}" font-size="10.8" fill="#333" font-weight="${si === 0 ? '700' : '400'}">${s.label}</text>`;
    });

    // Interactive hover columns
    xs.forEach((x, i) => {
      const px = xPos(i);
      const cw = pw / xs.length;
      html += `<rect class="hover-col" data-idx="${i}" x="${(px - cw/2).toFixed(1)}" y="${pad.t}" width="${cw.toFixed(1)}" height="${ph}" fill="transparent" style="cursor:crosshair;"/>`;
    });

    svgEl.innerHTML = html;
    svgEl.querySelectorAll(".hover-col").forEach(col => {
      col.addEventListener("mousemove", e => {
        const idx = Number(col.getAttribute("data-idx"));
        const lines = [`<strong>${xTitle.split(" ")[0]}: ${xLabels[idx]}</strong>`];
        series.forEach(s => lines.push(`<span style="color:${s.color}">●</span> ${s.label}: <b>${s.vals[idx].toFixed(4)}</b>`));
        tipEl.innerHTML = lines.join("<br>");
        tipEl.style.display = "block";
        const rect = svgEl.parentElement.getBoundingClientRect();
        let lx = e.clientX - rect.left + 14;
        if (lx + 210 > rect.width) lx = e.clientX - rect.left - 220;
        tipEl.style.left = Math.max(6, lx) + "px";
        tipEl.style.top = Math.max(6, e.clientY - rect.top - 10) + "px";
      });
      col.addEventListener("mouseleave", () => { tipEl.style.display = "none"; });
    });
  }

  // WIDGET 1: Trajectories
  let curTrajRo = "mean_b11";
  const trajMetricEl = document.getElementById("trajMetric");
  function drawTraj() {
    const metric = trajMetricEl.value;
    const arms = ["c4_lejepa_d4", "b1_beta0", "c1_ijepa_d4", "b2_beta05", "c2_moco_d4", "c3_mae_d4", "b3_sigreg"];
    const eps = DATA.trajectories.c4_lejepa_d4.epochs;
    const series = arms.map(a => ({
      label: NAMES[a], color: COLORS[a],
      vals: DATA.trajectories[a].readouts[curTrajRo][metric],
      width: a === "c4_lejepa_d4" ? 3.0 : 2.0,
      dash: a === "b3_sigreg" ? "5,3" : (a === "c1_ijepa_d4" ? "6,2" : "")
    }));
    const allV = series.flatMap(s => s.vals);
    const refLines = [];
    if (metric === "binary") {
      refLines.push({ val: DATA.baselines.supervised_binary, color: "#111", dash: "2,2", label: `Sup ViT (${DATA.baselines.supervised_binary})` });
      refLines.push({ val: DATA.baselines.untrained[curTrajRo].binary, color: "#888", dash: "5,3", label: `Untrained (${DATA.baselines.untrained[curTrajRo].binary})` });
    } else {
      refLines.push({ val: DATA.baselines.supervised_phys, color: "#111", dash: "2,2", label: `Sup ViT (${DATA.baselines.supervised_phys})` });
    }
    const lo = Math.min(...allV, ...refLines.map(r => r.val)) - 0.025;
    const hi = Math.max(...allV, ...refLines.map(r => r.val)) + 0.02;
    renderLineChart(document.getElementById("trajSvg"), document.getElementById("trajTip"), {
      xs: eps, xLabels: eps.map(e => `${e} ep`),
      series, refLines,
      yMin: Math.floor(lo * 20) / 20, yMax: Math.ceil(hi * 20) / 20,
      yTitle: metric === "binary" ? `Median Binary AUC (${curTrajRo})` : `Physical Partial ρ (${curTrajRo})`,
      xTitle: "Pretraining Epochs (pretrain_v2)"
    });
  }
  document.querySelectorAll("[data-traj-ro]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-traj-ro]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      curTrajRo = btn.getAttribute("data-traj-ro");
      drawTraj();
    });
  });
  trajMetricEl.addEventListener("change", drawTraj);
  drawTraj();

  // WIDGET 2: 12-Block Axes H2a & EFIGI OOD
  const axesSel = document.getElementById("axesSelect");
  Object.entries(DATA.axes_targets).forEach(([k, v]) => {
    const opt = document.createElement("option");
    opt.value = k; opt.textContent = v.label;
    axesSel.appendChild(opt);
  });
  function drawAxes() {
    const t = DATA.axes_targets[axesSel.value];
    const order = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4", "A1", "untrained_max"];
    const series = order.filter(m => t.curves[m]).map(m => ({
      label: NAMES[m], color: COLORS[m], vals: t.curves[m],
      width: m === "c4_lejepa_d4" ? 3.0 : (m === "untrained_max" ? 1.5 : 2.0),
      dash: m === "untrained_max" ? "5,3" : (m === "A1" ? "2,2" : "")
    }));
    const allV = series.flatMap(s => s.vals);
    const lo = Math.min(...allV) - 0.025, hi = Math.max(...allV) + 0.025;
    const bs = [1,2,3,4,5,6,7,8,9,10,11,12];
    renderLineChart(document.getElementById("axesSvg"), document.getElementById("axesTip"), {
      xs: bs, xLabels: bs.map(b => `b${b}`),
      series, refLines: [],
      yMin: Math.floor(lo * 20) / 20, yMax: Math.ceil(hi * 20) / 20,
      yTitle: t.metric, xTitle: "Transformer Block Depth"
    });
  }
  axesSel.addEventListener("change", drawAxes);
  drawAxes();

  // WIDGET 3: 37-Answer Nameability Ladder
  const ladderList = document.getElementById("ladderList");
  const ladderSearch = document.getElementById("ladderSearch");
  const ladderSort = document.getElementById("ladderSort");
  function drawLadder() {
    const q = ladderSearch.value.trim().toLowerCase();
    const mode = ladderSort.value;
    let rows = DATA.ladder_rows.filter(r => !q || r.feature.toLowerCase().includes(q));
    if (mode === "lejepa") rows.sort((a, b) => b.models.c4_lejepa_d4.auc - a.models.c4_lejepa_d4.auc);
    else if (mode === "gain") rows.sort((a, b) => (b.models.c4_lejepa_d4.auc - b.bar) - (a.models.c4_lejepa_d4.auc - a.bar));
    else if (mode === "delta") rows.sort((a, b) => (b.models.c4_lejepa_d4.auc - b.models.b1_beta0.auc) - (a.models.c4_lejepa_d4.auc - a.models.b1_beta0.auc));

    const pct = v => Math.max(0, Math.min(100, ((v - 0.45) / 0.55) * 100)).toFixed(1);
    ladderList.innerHTML = rows.map(r => {
      const le = r.models.c4_lejepa_d4, mo = r.models.c2_moco_d4, b1 = r.models.b1_beta0, ma = r.models.c3_mae_d4;
      const nice = r.feature.replace(/^t\d+_/, "").replace(/_a\d+_/, ": ").replace(/_/g, " ");
      return `<div class="ladder-row">
        <div title="${r.feature}" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"><strong>${r.group}</strong> ${nice}</div>
        <div style="position:relative;height:18px;background:var(--callout-bg);border-radius:3px;">
          <div style="position:absolute;left:${pct(0.7267)}%;top:0;bottom:0;border-left:1px dotted #888;"></div>
          <div style="position:absolute;left:${pct(r.bar)}%;width:${Math.max(0, pct(le.auc) - pct(r.bar))}%;top:7px;height:4px;background:#cbd5e1;border-radius:2px;"></div>
          <div title="Untrained K=30 bar: ${r.bar}" style="position:absolute;left:${pct(r.bar)}%;top:2px;bottom:2px;width:2px;background:#777;"></div>
          <div title="MAE: ${ma.auc}" style="position:absolute;left:${pct(ma.auc)}%;top:5px;width:8px;height:8px;margin-left:-4px;border-radius:50%;background:${COLORS.c3_mae_d4};"></div>
          <div title="Clean I-JEPA: ${b1.auc}" style="position:absolute;left:${pct(b1.auc)}%;top:5px;width:8px;height:8px;margin-left:-4px;border-radius:50%;background:${COLORS.b1_beta0};"></div>
          <div title="MoCo-v3: ${mo.auc}" style="position:absolute;left:${pct(mo.auc)}%;top:5px;width:8px;height:8px;margin-left:-4px;border-radius:50%;background:${COLORS.c2_moco_d4};"></div>
          <div title="True LeJEPA: ${le.auc} (${le.rung})" style="position:absolute;left:${pct(le.auc)}%;top:3px;width:12px;height:12px;margin-left:-6px;border-radius:50%;background:${COLORS.c4_lejepa_d4};border:1.5px solid #fff;box-shadow:0 0 0 1px #111;"></div>
        </div>
        <div style="text-align:right;font-variant-numeric:tabular-nums;"><b>${le.auc.toFixed(3)}</b> <span class="rung-pill rung-${le.rung}">${le.rung}</span></div>
      </div>`;
    }).join("");
  }
  ladderSearch.addEventListener("input", drawLadder);
  ladderSort.addEventListener("change", drawLadder);
  drawLadder();

  // WIDGET 4: 20-SAE Mechanistic Matrix
  let curSaeLayer = "all";
  const saeGrid = document.getElementById("saeGrid");
  const saeDetail = document.getElementById("saeDetail");
  function drawSae() {
    const cards = DATA.sae_cards.filter(c => curSaeLayer === "all" || c.layer === curSaeLayer);
    saeGrid.innerHTML = cards.map((c, idx) => `
      <div class="sae-card" data-sae-idx="${idx}">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
          <span style="font-size:11.5px;font-weight:700;color:${COLORS[c.enc]}">${NAMES[c.enc].split(" (")[0]}</span>
          <span class="${c.state === 'PASS' ? 'sae-pass' : 'sae-fail'}" style="font-size:11px;">${c.state}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:4px;"><code>${c.layer} &times; ${c.mult.slice(1)}</code> (${c.latents} latents)</div>
        <div style="font-size:11.5px;font-variant-numeric:tabular-nums;">
          VE: <b>${c.ve}%</b> &middot; Dead: <b>${c.dead}%</b><br>
          Mean &Delta;AUC: <b>${c.mean_drop.toFixed(4)}</b>
        </div>
      </div>`).join("");
    saeGrid.querySelectorAll(".sae-card").forEach(el => {
      el.addEventListener("click", () => {
        saeGrid.querySelectorAll(".sae-card").forEach(x => x.classList.remove("selected"));
        el.classList.add("selected");
        const c = cards[Number(el.getAttribute("data-sae-idx"))];
        saeDetail.innerHTML = `<strong>${NAMES[c.enc]} &mdash; <code>${c.layer} ${c.mult}</code> (${c.latents} TopK latents)</strong>:
          <code>S3</code> verdict <span class="${c.state === 'PASS' ? 'sae-pass' : 'sae-fail'}">${c.state}</span> |
          Variance explained <b>${c.ve}%</b> | Dead latents <b>${c.dead}%</b> |
          Mean AUC drop <b>${c.mean_drop.toFixed(4)}</b> (max <b>${c.max_drop.toFixed(4)}</b> across ${c.n_powered}/36 powered answers) |
          <code>S1</code> band-offset candidates: <b>${c.s1_cand}</b> (max |&rho;| = ${c.s1_max_rho}, <code>dd_part4b = INAPPLICABLE</code>) |
          <code>S2</code> satellite trails: <b>0</b>.`;
      });
    });
  }
  document.querySelectorAll("[data-sae-layer]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-sae-layer]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      curSaeLayer = btn.getAttribute("data-sae-layer");
      drawSae();
    });
  });
  drawSae();

  // WIDGET 5: 9x9 Plato's Key & PRH Matrix
  const P7_SHORT = {
    zoobot_convnext_small: "Zoobot-S", zoobot_convnext_nano: "Zoobot-N", zoobot_maxvit_small: "Zoobot-MV",
    c4_lejepa_d4: "True LeJEPA", c2_moco_d4: "MoCo-v3", b1_beta0: "I-JEPA(B1)",
    c1_ijepa_d4: "I-JEPA(D4)", c3_mae_d4: "MAE(D4)", dinov2_vits14: "DINOv2"
  };
  const P7_ORDER = [
    "zoobot_convnext_small", "zoobot_convnext_nano", "zoobot_maxvit_small",
    "c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4", "dinov2_vits14"
  ];
  let curP7Mode = "xfer8";
  function heatColor(v, lo, hi) {
    const t = Math.max(0, Math.min(1, (v - lo) / Math.max(hi - lo, 1e-6)));
    const r = Math.round(30 + 220 * Math.pow(t, 0.85));
    const g = Math.round(25 + 190 * Math.pow(t, 1.3));
    const b = Math.round(85 + 90 * (1 - Math.abs(t - 0.5) * 2));
    return { bg: `rgb(${r},${g},${b})`, fg: t > 0.62 ? "#111" : "#fff" };
  }
  function drawP7Matrix() {
    const mat = DATA.phase7[curP7Mode];
    const [lo, hi] = curP7Mode === "mknn10" ? [0.02, 0.45] : (curP7Mode === "cka" ? [0.05, 0.95] : [0.55, 0.98]);
    let html = `<table style="width:100%;border-collapse:collapse;font-size:11px;"><thead><tr><th style="text-align:left;padding:4px 6px;">Donor \\ Recip</th>`;
    P7_ORDER.forEach(m => { html += `<th style="padding:4px 3px;text-align:center;">${P7_SHORT[m]}</th>`; });
    html += `</tr></thead><tbody>`;
    P7_ORDER.forEach(r => {
      html += `<tr><td style="font-weight:700;padding:4px 6px;white-space:nowrap;">${P7_SHORT[r]}</td>`;
      P7_ORDER.forEach(c => {
        const v = mat[r][c];
        const { bg, fg } = heatColor(v, lo, hi);
        html += `<td class="matrix-cell" data-d="${r}" data-r="${c}" style="background:${bg};color:${fg};font-weight:${r===c?'700':'500'}">${v.toFixed(2)}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    const wrap = document.getElementById("p7MatrixWrap");
    wrap.innerHTML = html;
    wrap.querySelectorAll(".matrix-cell").forEach(cell => {
      cell.addEventListener("click", () => {
        const d = cell.getAttribute("data-d"), r = cell.getAttribute("data-r");
        const x8 = DATA.phase7.xfer8[d][r], x37 = DATA.phase7.xfer37[d][r];
        const cka = DATA.phase7.cka[d][r], mk = DATA.phase7.mknn10[d][r];
        const natR = DATA.phase7.native[r].headline_8_med_auc;
        const note = (d !== r && x8 > natR) ? ` <span style="color:#0b7a44;font-weight:700;">★ Beats recipient native (${natR})!</span>` : "";
        document.getElementById("p7Detail").innerHTML =
          `<strong>${P7_SHORT[d]} &rarr; ${P7_SHORT[r]}</strong>: Plato's Key Zero-Shot AUC = <b>${x8.toFixed(4)}</b> (8-target) / <b>${x37.toFixed(4)}</b> (37-answer) vs recipient native <b>${natR.toFixed(4)}</b>${note} &nbsp;|&nbsp; Linear CKA = <b>${cka.toFixed(4)}</b> &nbsp;|&nbsp; Mutual-10NN = <b>${mk.toFixed(4)}</b>.`;
      });
    });
  }
  document.querySelectorAll("[data-p7-mode]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-p7-mode]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      curP7Mode = btn.getAttribute("data-p7-mode");
      drawP7Matrix();
    });
  });
  drawP7Matrix();

  // WIDGET 6: 2D Latent Manifold & Concept-Vector Scatter Explorer
  const SC_AXES = [
    ["pc1", "PC1 (Top Manifold Axis)"], ["pc2", "PC2 (2nd Manifold Axis)"], ["pc3", "PC3 (3rd Manifold Axis)"],
    ["p_featured", "Found Dir: Smooth ↔ Featured"], ["p_edge_on", "Found Dir: Edge-On Disc"],
    ["p_bar", "Found Dir: Central Bar"], ["p_spiral", "Found Dir: Spiral Arms"],
    ["p_round", "Found Dir: Completely Round"], ["p_no_bulge", "Found Dir: No Bulge"], ["p_merger", "Found Dir: Merger"]
  ];
  const SC_COLS = [
    ["v_featured", "Vote: Featured / Disk"], ["v_edge_on", "Vote: Edge-On Disc"],
    ["v_spiral", "Vote: Spiral Arms"], ["v_bar", "Vote: Central Bar"],
    ["v_round", "Vote: Completely Round"], ["v_cigar", "Vote: Cigar-Shaped"],
    ["v_no_bulge", "Vote: No Bulge"], ["v_ring", "Vote: Ring"], ["v_merger", "Vote: Merger"]
  ];
  const scX = document.getElementById("scX"), scY = document.getElementById("scY"), scC = document.getElementById("scColor"), scArr = document.getElementById("scArrows");
  SC_AXES.forEach(([k, l]) => { scX.add(new Option(l, k)); scY.add(new Option(l, k)); });
  SC_COLS.forEach(([k, l]) => scC.add(new Option(l, k)));
  scX.value = "pc1"; scY.value = "pc2"; scC.value = "v_featured";

  function viridis(t) {
    t = Math.max(0, Math.min(1, t));
    const r = Math.round(68 + 185 * Math.pow(t, 1.5));
    const g = Math.round(1 + 225 * Math.pow(t, 0.85));
    const b = Math.round(84 + 100 * Math.sin(t * Math.PI) - 60 * t);
    return `rgb(${r},${g},${Math.max(20, b)})`;
  }
  function drawScatter() {
    const svg = document.getElementById("scatterSvg"), tip = document.getElementById("scatterTip");
    const xk = scX.value, yk = scY.value, ck = scC.value;
    const pts = DATA.directions.scatter_points;
    const W = 820, H = 400, pad = { l: 54, r: 120, t: 20, b: 42 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xs = pts.map(p => p[xk]), ys = pts.map(p => p[yk]);
    const xmin = Math.min(-2.8, ...xs), xmax = Math.max(2.8, ...xs);
    const ymin = Math.min(-2.8, ...ys), ymax = Math.max(2.8, ...ys);
    const px = v => pad.l + ((v - xmin) / (xmax - xmin)) * pw;
    const py = v => pad.t + (1 - (v - ymin) / (ymax - ymin)) * ph;

    let html = `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="#fbfcfe" stroke="#dde2ea"/>`;
    html += `<line x1="${px(0)}" y1="${pad.t}" x2="${px(0)}" y2="${H-pad.b}" stroke="#cbd5e1" stroke-dasharray="3,3"/>`;
    html += `<line x1="${pad.l}" y1="${py(0)}" x2="${W-pad.r}" y2="${py(0)}" stroke="#cbd5e1" stroke-dasharray="3,3"/>`;
    pts.forEach((p, idx) => {
      const cv = p[ck];
      const col = cv === null ? "#d1d5db" : viridis(cv);
      html += `<circle class="sc-pt" data-i="${idx}" cx="${px(p[xk]).toFixed(1)}" cy="${py(p[yk]).toFixed(1)}" r="3.4" fill="${col}" fill-opacity="0.82"/>`;
    });

    // Concept vector overlay when both axes are PCs
    if (scArr.checked && xk.startsWith("pc") && yk.startsWith("pc")) {
      const xi = Number(xk[2]) - 1, yi = Number(yk[2]) - 1;
      const ox = px(0), oy = py(0);
      DATA.directions.directions.slice(0, 8).forEach(d => {
        const vx = d.pc_vec[xi] * 3.8, vy = d.pc_vec[yi] * 3.8;
        const ex = px(vx), ey = py(vy);
        html += `<line x1="${ox}" y1="${oy}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" stroke="#111" stroke-width="1.8" opacity="0.88"/>`;
        html += `<circle cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" r="3.2" fill="#e11d48"/>`;
        html += `<text x="${(ex + (vx >= 0 ? 5 : -5)).toFixed(1)}" y="${(ey + (vy >= 0 ? -4 : 11)).toFixed(1)}" text-anchor="${vx >= 0 ? 'start' : 'end'}" font-size="10.2" font-weight="700" fill="#111" style="paint-order:stroke;stroke:#fff;stroke-width:3px;">${d.label}</text>`;
      });
    }

    // Colorbar on right
    for (let i = 0; i <= 40; i++) {
      const t = i / 40;
      html += `<rect x="${W - pad.r + 18}" y="${pad.t + (1 - t) * (ph - 10)}" width="14" height="${(ph / 40) + 1}" fill="${viridis(t)}"/>`;
    }
    html += `<text x="${W - pad.r + 38}" y="${pad.t + 10}" font-size="10.5" fill="#333">1.0 (High)</text>`;
    html += `<text x="${W - pad.r + 38}" y="${pad.t + ph/2}" font-size="10.5" fill="#333">0.5 (Unsure)</text>`;
    html += `<text x="${W - pad.r + 38}" y="${H - pad.b}" font-size="10.5" fill="#333">0.0 (Low)</text>`;
    html += `<text x="${pad.l + pw/2}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#333">${scX.options[scX.selectedIndex].text}</text>`;
    html += `<text x="16" y="${pad.t + ph/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#333" transform="rotate(-90 16 ${pad.t + ph/2})">${scY.options[scY.selectedIndex].text}</text>`;
    svg.innerHTML = html;

    svg.querySelectorAll(".sc-pt").forEach(el => {
      el.addEventListener("mousemove", e => {
        const p = pts[Number(el.getAttribute("data-i"))];
        tip.innerHTML = `<strong>Real Held-Out Galaxy</strong><br>Featured: <b>${p.v_featured ?? '—'}</b> &middot; Edge-on: <b>${p.v_edge_on ?? '—'}</b><br>Bar: <b>${p.v_bar ?? '—'}</b> &middot; Spiral: <b>${p.v_spiral ?? '—'}</b><br>Round: <b>${p.v_round ?? '—'}</b> &middot; Merger: <b>${p.v_merger ?? '—'}</b>`;
        tip.style.display = "block";
        const rect = svg.parentElement.getBoundingClientRect();
        tip.style.left = Math.min(rect.width - 210, Math.max(6, e.clientX - rect.left + 12)) + "px";
        tip.style.top = Math.max(6, e.clientY - rect.top - 12) + "px";
      });
      el.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    });
  }
  [scX, scY, scC, scArr].forEach(el => el.addEventListener("change", drawScatter));
  drawScatter();

  // WIDGET 7: 1D Direction Shape & Uncertainty Geometry
  const distSel = document.getElementById("distSel");
  DATA.directions.directions.forEach(d => distSel.add(new Option(`${d.label} (AUC ${d.auc})`, d.key)));
  function drawDist() {
    const key = distSel.value;
    const h = DATA.directions.distributions[key];
    const svg = document.getElementById("distSvg");
    const W = 820, H = 300, pad = { l: 52, r: 58, t: 22, b: 42 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const ymax = Math.max(...h.pos, ...h.amb, ...h.neg) * 1.15;
    const px = v => pad.l + ((v + 3) / 6) * pw;
    const py = v => pad.t + (1 - v / ymax) * ph;
    const pyV = v => pad.t + (1 - v) * ph;

    function areaPath(vals) {
      const pts = h.centers.map((c, i) => `${px(c).toFixed(1)},${py(vals[i]).toFixed(1)}`).join(" L ");
      return `M ${px(h.centers[0]).toFixed(1)},${(H - pad.b).toFixed(1)} L ${pts} L ${px(h.centers[h.centers.length-1]).toFixed(1)},${(H - pad.b).toFixed(1)} Z`;
    }
    let html = `<line x1="${pad.l}" y1="${H-pad.b}" x2="${W-pad.r}" y2="${H-pad.b}" stroke="#333"/>`;
    html += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H-pad.b}" stroke="#333"/>`;
    html += `<path d="${areaPath(h.neg)}" fill="#94a3b8" fill-opacity="0.32" stroke="#64748b" stroke-width="1.8"/>`;
    html += `<path d="${areaPath(h.amb)}" fill="#f59e0b" fill-opacity="0.30" stroke="#d97706" stroke-width="1.8"/>`;
    html += `<path d="${areaPath(h.pos)}" fill="#0072B2" fill-opacity="0.35" stroke="#005b96" stroke-width="2.1"/>`;

    // Mean vote-fraction response curve (right axis)
    const vPts = [];
    h.centers.forEach((c, i) => { if (h.mean_vote[i] !== null) vPts.push(`${px(c).toFixed(1)},${pyV(h.mean_vote[i]).toFixed(1)}`); });
    if (vPts.length > 1) html += `<polyline fill="none" stroke="#111" stroke-width="2.4" stroke-dasharray="6,3" points="${vPts.join(' ')}"/>`;

    [-3, -2, -1, 0, 1, 2, 3].forEach(z => {
      html += `<text x="${px(z)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="11" fill="#555">${z >= 0 ? '+' + z : z}σ</text>`;
    });
    [0, 0.5, 1.0].forEach(v => {
      html += `<text x="${W - pad.r + 8}" y="${pyV(v) + 4}" font-size="10.5" fill="#111">${v.toFixed(1)}</text>`;
    });
    html += `<text x="${pad.l + pw/2}" y="${H - 6}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#333">Projection Along Unsupervised Linear Direction (z-score)</text>`;
    html += `<text x="15" y="${pad.t + ph/2}" text-anchor="middle" font-size="11" font-weight="600" fill="#555" transform="rotate(-90 15 ${pad.t + ph/2})">Galaxy Density</text>`;
    html += `<text x="${W - 14}" y="${pad.t + ph/2}" text-anchor="middle" font-size="11" font-weight="600" fill="#111" transform="rotate(90 ${W - 14} ${pad.t + ph/2})">Mean Human Vote</text>`;
    // Legend
    html += `<rect x="${pad.l + 10}" y="${pad.t + 6}" width="12" height="10" fill="#0072B2" fill-opacity="0.55"/><text x="${pad.l + 26}" y="${pad.t + 15}" font-size="10.5" fill="#222">Positive ≥0.8 (n=${h.n_pos})</text>`;
    html += `<rect x="${pad.l + 165}" y="${pad.t + 6}" width="12" height="10" fill="#f59e0b" fill-opacity="0.55"/><text x="${pad.l + 181}" y="${pad.t + 15}" font-size="10.5" fill="#222">Ambiguous 0.2–0.8 (n=${h.n_amb})</text>`;
    html += `<rect x="${pad.l + 355}" y="${pad.t + 6}" width="12" height="10" fill="#94a3b8" fill-opacity="0.55"/><text x="${pad.l + 371}" y="${pad.t + 15}" font-size="10.5" fill="#222">Negative ≤0.2 (n=${h.n_neg})</text>`;
    html += `<line x1="${pad.l + 520}" y1="${pad.t + 11}" x2="${pad.l + 542}" y2="${pad.t + 11}" stroke="#111" stroke-width="2.2" stroke-dasharray="5,3"/><text x="${pad.l + 547}" y="${pad.t + 15}" font-size="10.5" fill="#111">Mean Vote</text>`;
    svg.innerHTML = html;
  }
  distSel.addEventListener("change", drawDist);
  drawDist();

  // WIDGET 8: Interactive Cosine Circuit Web Ring
  function drawRing(activeKey) {
    const svg = document.getElementById("ringSvg");
    const dirs = DATA.directions.directions;
    const cos = DATA.directions.cosine_matrix;
    const cx = 230, cy = 200, R = 135;
    const pos = {};
    dirs.forEach((d, i) => {
      const ang = (i / dirs.length) * Math.PI * 2 - Math.PI / 2;
      pos[d.key] = { x: cx + R * Math.cos(ang), y: cy + R * Math.sin(ang), lx: cx + (R + 22) * Math.cos(ang), ly: cy + (R + 22) * Math.sin(ang), ang };
    });

    let html = "";
    // Edges
    for (let i = 0; i < dirs.length; i++) {
      for (let j = i + 1; j < dirs.length; j++) {
        const k1 = dirs[i].key, k2 = dirs[j].key, c = cos[k1][k2];
        if (Math.abs(c) < 0.20) continue;
        const isHi = !activeKey || activeKey === k1 || activeKey === k2;
        const col = c > 0 ? "#009E73" : "#D55E00";
        const w = isHi ? (1.2 + Math.abs(c) * 4.0) : 0.7;
        const op = isHi ? (0.35 + Math.abs(c) * 0.65) : 0.08;
        html += `<path d="M ${pos[k1].x.toFixed(1)} ${pos[k1].y.toFixed(1)} Q ${cx} ${cy} ${pos[k2].x.toFixed(1)} ${pos[k2].y.toFixed(1)}" fill="none" stroke="${col}" stroke-width="${w.toFixed(1)}" opacity="${op.toFixed(2)}"/>`;
      }
    }
    // Nodes
    dirs.forEach(d => {
      const p = pos[d.key], sel = activeKey === d.key;
      const anc = Math.cos(p.ang) > 0.2 ? "start" : (Math.cos(p.ang) < -0.2 ? "end" : "middle");
      html += `<g class="ring-node" data-k="${d.key}" style="cursor:pointer;">`;
      html += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${sel ? 9 : 6.5}" fill="${sel ? '#0072B2' : '#334155'}" stroke="#fff" stroke-width="2"/>`;
      html += `<text x="${p.lx.toFixed(1)}" y="${(p.ly + 4).toFixed(1)}" text-anchor="${anc}" font-size="10.2" font-weight="${sel ? '700' : '500'}" fill="${sel ? '#005b96' : '#333'}">${d.label}</text>`;
      html += `</g>`;
    });
    svg.innerHTML = html;
    svg.querySelectorAll(".ring-node").forEach(g => {
      g.addEventListener("click", () => selectRing(g.getAttribute("data-k")));
      g.addEventListener("mouseenter", () => selectRing(g.getAttribute("data-k")));
    });
  }
  function selectRing(key) {
    drawRing(key);
    const dirs = DATA.directions.directions;
    const dObj = dirs.find(d => d.key === key);
    const cos = DATA.directions.cosine_matrix[key];
    const pairs = dirs.filter(d => d.key !== key).map(d => ({ label: d.label, c: cos[d.key] })).sort((a, b) => Math.abs(b.c) - Math.abs(a.c));
    const rows = pairs.slice(0, 6).map(p => `<div style="display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid var(--soft-rule);"><span>${p.label}</span><b style="color:${p.c > 0 ? '#007a59' : '#b83227'}">${p.c >= 0 ? '+' : ''}${p.c.toFixed(3)}</b></div>`).join("");
    document.getElementById("ringDetail").innerHTML = `<div style="font-size:13.5px;font-weight:700;color:var(--accent);margin-bottom:6px;">${dObj.label} (AUC ${dObj.auc})</div><div style="font-size:11.5px;color:var(--muted);margin-bottom:8px;">Strongest cosine couplings in True LeJEPA's 384-D space (green = aligned, red = anti-aligned):</div>${rows}`;
  }
  selectRing("featured");

  // WIDGET 9: Phase 9 Subspace Rank Sweep (k = 1..384)
  const p9PairEl = document.getElementById("p9Pair");
  function drawP9() {
    const rows = DATA.phase9_sweep[p9PairEl.value] || [];
    // Sample a clean 22-point subset across k=1..384 so hover columns stay crisp
    const pick = new Set([1, 2, 3, 4, 6, 8, 10, 12, 13, 14, 16, 20, 24, 32, 48, 64, 80, 96, 128, 192, 256, 384]);
    const sub = rows.filter(r => pick.has(r.k));
    const series = [
      { label: "Procrustes Transfer", color: "#0072B2", vals: sub.map(r => r.procrustes_xfer_auc), width: 2.8, r: 4.0 },
      { label: "Native Compressed", color: "#555555", vals: sub.map(r => r.native_auc), width: 1.9, dash: "5,3", r: 3.0 }
    ];
    if (sub[0] && sub[0].ridge_xfer_auc !== undefined) {
      series.push({ label: "Ridge Control", color: "#009E73", vals: sub.map(r => r.ridge_xfer_auc), width: 2.2, dash: "3,2", r: 3.2 });
    }
    const allV = series.flatMap(s => s.vals);
    renderLineChart(document.getElementById("p9Svg"), document.getElementById("p9Tip"), {
      xs: sub.map(r => r.k),
      xLabels: sub.map(r => String(r.k)),
      series,
      refLines: [],
      yMin: Math.max(0.40, Math.min(...allV) - 0.03),
      yMax: Math.min(1.00, Math.max(...allV) + 0.03),
      yTitle: "8-Target ROC-AUC",
      xTitle: "Subspace Rank k"
    });
  }
  p9PairEl.addEventListener("change", drawP9);
  drawP9();

  // WIDGET 10: Interactive Rotatable 3D Manifold & Axis-Shapes Canvas
  (function initRot3D() {
    const canvas = document.getElementById("rot3dCanvas");
    if (!canvas || !DATA.shapes3d) return;
    const ctx = canvas.getContext("2d");
    const grpSel = document.getElementById("rot3dGroup");
    const colSel = document.getElementById("rot3dColor");
    const legEl = document.getElementById("rot3dLegend");
    const cloud = DATA.shapes3d.cloud;
    const curves = DATA.shapes3d.curves;
    const curveColors = {
      smooth_ellipticity: "#e74c3c", inclination: "#005b96",
      bulge_prominence: "#16a085", angular_size: "#8e44ad", redshift: "#d35400",
      spiral_winding: "#c0392b", arm_count: "#2980b9", brightness: "#f39c12"
    };
    let yaw = -0.75, pitch = 0.42, dragging = false, lx = 0, ly = 0;

    function project(x, y, z) {
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const x1 = x * cy - y * sy;
      const y1 = x * sy + y * cy;
      const y2 = y1 * cp - z * sp;
      const z2 = y1 * sp + z * cp;
      const fov = 560, dist = 48;
      const sc = fov / (dist + z2);
      return [canvas.width * 0.5 + x1 * sc, canvas.height * 0.52 - y2 * sc, z2];
    }

    function draw3D() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      ctx.fillStyle = isDark ? "#141820" : "#fafbfc";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Draw 3D coordinate axes
      const o = project(0, 0, 0);
      [["PC1", 14, 0, 0], ["PC2", 0, 14, 0], ["PC3", 0, 0, 14]].forEach(([lbl, ax, ay, az]) => {
        const p = project(ax, ay, az);
        ctx.strokeStyle = isDark ? "#3c4658" : "#cbd2da";
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
        ctx.fillStyle = isDark ? "#9aa3b2" : "#555";
        ctx.font = "11px sans-serif";
        ctx.fillText(lbl, p[0] + 4, p[1] + 4);
      });

      // Project & depth-sort cloud points
      const ck = colSel.value;
      const pts = cloud.map(pt => {
        const [px, py, pz] = project(pt.x, pt.y, pt.z);
        return { px, py, pz, v: pt[ck] };
      });
      pts.sort((a, b) => b.pz - a.pz);
      for (const p of pts) {
        const r = Math.round(52 + p.v * 185);
        const g = Math.round(120 - p.v * 55);
        const b = Math.round(215 - p.v * 175);
        ctx.fillStyle = `rgba(${r},${g},${b},0.34)`;
        ctx.beginPath(); ctx.arc(p.px, p.py, 2.7, 0, Math.PI * 2); ctx.fill();
      }

      // Draw selected 3D axis trajectories
      const grp = grpSel.value;
      const legItems = [];
      Object.entries(curves).forEach(([k, info]) => {
        if (grp !== "all" && info.group !== grp) return;
        const col = curveColors[k] || "#111";
        const projPts = info.pts_3d.map(([x, y, z]) => project(x, y, z));
        ctx.strokeStyle = col;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        projPts.forEach(([px, py], i) => { if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
        ctx.stroke();
        projPts.forEach(([px, py], i) => {
          ctx.fillStyle = col;
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.arc(px, py, i === projPts.length - 1 ? 6.2 : 3.8, 0, Math.PI * 2);
          ctx.fill(); ctx.stroke();
        });
        const end = projPts[projPts.length - 1];
        ctx.fillStyle = col;
        ctx.font = "bold 11px sans-serif";
        ctx.fillText(info.label.split("(")[0].trim(), end[0] + 7, end[1] + 3);
        legItems.push(`<span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:50%;background:${col};display:inline-block;"></span>${info.label} (str=${info.straightness})</span>`);
      });
      legEl.innerHTML = legItems.join("");
    }

    canvas.addEventListener("mousedown", e => { dragging = true; lx = e.clientX; ly = e.clientY; canvas.style.cursor = "grabbing"; });
    window.addEventListener("mouseup", () => { dragging = false; canvas.style.cursor = "grab"; });
    window.addEventListener("mousemove", e => {
      if (!dragging) return;
      yaw += (e.clientX - lx) * 0.008;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
      lx = e.clientX; ly = e.clientY;
      draw3D();
    });
    grpSel.addEventListener("change", draw3D);
    colSel.addEventListener("change", draw3D);
    document.getElementById("rot3dReset").addEventListener("click", () => { yaw = -0.75; pitch = 0.42; draw3D(); });
    draw3D();
  })();

  // WIDGET 11: Phase 10 Spectral Information Tomography (7 PCA Bands)
  const p10ModelEl = document.getElementById("p10Model");
  const p10ModeEl = document.getElementById("p10Mode");
  function drawP10() {
    if (!DATA.phase10_tomo) return;
    const rows = DATA.phase10_tomo[p10ModelEl.value][p10ModeEl.value] || [];
    const labels = rows.map(r => r.band.replace(/^b\d+_/, "").replace("_", "–"));
    const series = [
      { label: "Common Morph (AUC)", color: "#0072B2", vals: rows.map(r => r.common_auc), width: 2.8, r: 4.2 },
      { label: "Rare Morph (AUC)", color: "#009E73", vals: rows.map(r => r.rare_auc), width: 2.2, r: 3.6 },
      { label: "Merger (AUC)", color: "#D55E00", vals: rows.map(r => r.merger_auc), width: 2.2, dash: "5,3", r: 3.6 },
      { label: "PetroSuspect (AUC)", color: "#CC79A7", vals: rows.map(r => r.petro_suspect_auc), width: 2.0, dash: "3,2", r: 3.4 },
      { label: "expAB_r (R²)", color: "#E69F00", vals: rows.map(r => Math.max(0, r.expAB_r)), width: 1.9, r: 3.2 },
      { label: "SNR_r (R²)", color: "#555555", vals: rows.map(r => Math.max(0, r.snr_r)), width: 1.8, dash: "2,2", r: 3.0 }
    ];
    renderLineChart(document.getElementById("p10Svg"), document.getElementById("p10Tip"), {
      xs: rows.map((_, i) => i),
      xLabels: labels,
      series,
      refLines: [],
      yMin: 0.0,
      yMax: 1.0,
      yTitle: "Score (AUC or R²)",
      xTitle: p10ModeEl.value === "independent_bands" ? "Independent PCA Band" : "Cumulative Spectrum (1..k)"
    });
  }
  p10ModelEl.addEventListener("change", drawP10);
  p10ModeEl.addEventListener("change", drawP10);
  drawP10();

  // WIDGET 12: Searchable 384-Neuron Atlas & Recursive Generalisation Browser
  (function initNeuronBrowser() {
    const listEl = document.getElementById("neuronList");
    const detEl = document.getElementById("neuronDetail");
    const qEl = document.getElementById("neuronSearch");
    const evEl = document.getElementById("neuronEvol");
    if (!listEl || !DATA.neuron_atlas) return;
    const allN = DATA.neuron_atlas;

    function showDetail(n) {
      const steps = n.trajectory.map(t => `<span style="padding:3px 7px;border-radius:4px;background:var(--accent-soft);font-size:11.5px;"><b>ep ${t.ep}</b>: ${t.job} <span style="color:var(--muted);">(${t.tier}, ${t.auc.toFixed(3)})</span></span>`).join(" &rarr; ");
      let stripsHtml = "";
      if (DATA.neuron_thumbs && DATA.neuron_thumbs.neuron_top && DATA.neuron_thumbs.neuron_top[String(n.neuron)]) {
        const nt = DATA.neuron_thumbs.neuron_top[String(n.neuron)];
        const th = DATA.neuron_thumbs.thumbs;
        const makeRow = (arr, color, title) => {
          const cards = arr.map(([gid, zval]) => `<div class="gal-thumb-card" data-gid="${gid}" data-z="${zval}" data-from="${n.neuron}" title="Click to inspect Galaxy #${gid}" style="text-align:center;cursor:pointer;"><img src="data:image/webp;base64,${th[String(gid)]}" style="width:76px;height:76px;border-radius:4px;border:2px solid ${color};display:block;transition:transform 0.12s;" /><span style="font-size:10px;color:var(--muted);">z=${zval >= 0 ? '+' : ''}${zval}</span></div>`).join("");
          return `<div style="margin-top:8px;"><div style="font-size:11.5px;font-weight:700;color:${color};margin-bottom:4px;">${title} <span style="font-weight:400;color:var(--muted);">(click any galaxy to inspect)</span></div><div style="display:flex;gap:8px;flex-wrap:wrap;">${cards}</div></div>`;
        };
        stripsHtml = `<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:8px;">` +
          makeRow(nt.pos, "#005b96", `+ Pole Top-5 Maximally Activating Galaxies (${n.pos_job})`) +
          makeRow(nt.neg, "#b83227", `&minus; Pole Top-5 Minimally Activating Galaxies (${n.neg_job})`) +
          `</div>`;
      }
      detEl.innerHTML = `<div style="font-size:13.5px;font-weight:700;color:var(--accent);margin-bottom:5px;">Native Neuron #${n.neuron} &mdash; Peak AUC ${n.peak_auc.toFixed(4)} (${n.evolution.replace("_", " ")})</div>` +
        `<div style="margin-bottom:6px;"><b>+ Pole:</b> ${n.pos_job} (AUC ${n.pos_auc.toFixed(3)}) &nbsp;&middot;&nbsp; <b>&minus; Pole:</b> ${n.neg_job} (AUC ${n.neg_auc.toFixed(3)})</div>` +
        `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">${steps}</div>${stripsHtml}`;
      detEl.querySelectorAll(".gal-thumb-card").forEach(card => {
        card.addEventListener("click", () => {
          openGalaxyDrawer(Number(card.getAttribute("data-gid")), Number(card.getAttribute("data-from")), Number(card.getAttribute("data-z")));
        });
      });
    }

    // Build reverse index: galaxy_id -> all neurons where it appears in top-5 + or - poles
    const galToNeurons = {};
    if (DATA.neuron_thumbs && DATA.neuron_thumbs.neuron_top) {
      Object.entries(DATA.neuron_thumbs.neuron_top).forEach(([nidStr, poles]) => {
        const nid = Number(nidStr);
        (poles.pos || []).forEach(([gid, z]) => {
          (galToNeurons[gid] = galToNeurons[gid] || []).push({ nid, pole: "+", z });
        });
        (poles.neg || []).forEach(([gid, z]) => {
          (galToNeurons[gid] = galToNeurons[gid] || []).push({ nid, pole: "−", z });
        });
      });
    }
    const drawer = document.getElementById("galaxyDrawer");
    const gdImg = document.getElementById("gdImg");
    const gdTitle = document.getElementById("gdTitle");
    const gdMeta = document.getElementById("gdMeta");
    const gdNeurons = document.getElementById("gdNeurons");
    function closeDrawer() { if (drawer) drawer.style.display = "none"; }
    if (document.getElementById("gdClose")) document.getElementById("gdClose").addEventListener("click", closeDrawer);
    if (drawer) drawer.addEventListener("click", e => { if (e.target === drawer) closeDrawer(); });
    window.addEventListener("keydown", e => { if (e.key === "Escape") closeDrawer(); });

    function openGalaxyDrawer(gid, fromNid, fromZ) {
      if (!drawer || !DATA.neuron_thumbs || !DATA.neuron_thumbs.thumbs[String(gid)]) return;
      gdTitle.textContent = `SDSS Test Galaxy #${gid}`;
      gdImg.src = `data:image/webp;base64,${DATA.neuron_thumbs.thumbs[String(gid)]}`;
      const hits = (galToNeurons[gid] || []).slice().sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
      gdMeta.innerHTML = `<div><strong>Selected via:</strong> Native Neuron #${fromNid} (<code>z = ${fromZ >= 0 ? "+" : ""}${fromZ}</code>)</div>` +
        `<div style="margin-top:6px;"><strong>Cross-Atlas Extremal Count:</strong> Appears in the Top-5 extremal poles of <strong>${hits.length}</strong> distinct native neurons across True LeJEPA's 384D final representation.</div>` +
        `<div style="margin-top:6px;color:var(--muted);">Click any neuron badge below to jump directly to that neuron's microscope without losing your place.</div>`;
      const badges = hits.slice(0, 24).map(h => {
        const nObj = allN.find(x => x.neuron === h.nid);
        const job = nObj ? (h.pole === "+" ? nObj.pos_job : nObj.neg_job) : "";
        const col = h.pole === "+" ? "#005b96" : "#b83227";
        return `<button class="btn gd-jump" data-nid="${h.nid}" style="margin:3px 4px 3px 0;border-color:${col};color:${col};font-size:11px;"><b>#${h.nid}</b> (${h.pole}, z=${h.z}) &middot; ${job}</button>`;
      }).join("");
      gdNeurons.innerHTML = `<div style="font-weight:700;margin-bottom:6px;">Top Activating / Suppressing Native Neurons for Galaxy #${gid}:</div><div>${badges || "None"}</div>`;
      gdNeurons.querySelectorAll(".gd-jump").forEach(btn => {
        btn.addEventListener("click", () => {
          const nid = Number(btn.getAttribute("data-nid"));
          const found = allN.find(x => x.neuron === nid);
          if (found) { showDetail(found); closeDrawer(); }
        });
      });
      drawer.style.display = "flex";
    }

    function renderList() {
      const q = (qEl.value || "").trim().toLowerCase();
      const ev = evEl.value;
      const filt = allN.filter(n => {
        if (ev !== "all" && n.evolution !== ev) return false;
        if (!q) return true;
        return (`#${n.neuron} ${n.pos_job} ${n.neg_job} ${n.tier_ep4}`).toLowerCase().includes(q);
      });
      listEl.innerHTML = filt.slice(0, 120).map(n => {
        const badgeCls = n.evolution === "generalised_up" ? "rung-R1" : (n.evolution === "stable_tier" ? "rung-R2" : "rung-R4");
        const badgeTxt = n.evolution === "generalised_up" ? "UP" : (n.evolution === "stable_tier" ? "STABLE" : "LOWER");
        return `<div class="ladder-row" data-nid="${n.neuron}" style="cursor:pointer;grid-template-columns:82px 1fr 1fr 90px;">` +
          `<b>#${n.neuron}</b>` +
          `<span><span style="color:#005b96;font-weight:600;">+</span> ${n.pos_job} (${n.pos_auc.toFixed(3)})</span>` +
          `<span><span style="color:#b83227;font-weight:600;">&minus;</span> ${n.neg_job} (${n.neg_auc.toFixed(3)})</span>` +
          `<span class="rung-pill ${badgeCls}" style="text-align:center;">${badgeTxt}</span></div>`;
      }).join("");
      listEl.querySelectorAll(".ladder-row").forEach(row => {
        row.addEventListener("click", () => {
          const nid = Number(row.getAttribute("data-nid"));
          const found = allN.find(x => x.neuron === nid);
          if (found) showDetail(found);
        });
      });
    }
    qEl.addEventListener("input", renderList);
    evEl.addEventListener("change", renderList);
    renderList();
    if (allN.length) showDetail(allN[0]);
  })();

  // WIDGET 13: Interactive Low-Rank Anisotropy Toy Model (H4 Simulator)
  (function initToyModel() {
    const svg = document.getElementById("toySvg");
    const statsEl = document.getElementById("toyStats");
    const dEl = document.getElementById("toyD");
    const rEl = document.getElementById("toyR");
    const vEl = document.getElementById("toyV");
    const wEl = document.getElementById("toyWhiten");
    if (!svg || !dEl) return;

    function gauss(seedObj) {
      seedObj.s = (seedObj.s * 1664525 + 1013904223) >>> 0;
      const u1 = Math.max(1e-7, seedObj.s / 4294967296);
      seedObj.s = (seedObj.s * 1664525 + 1013904223) >>> 0;
      const u2 = seedObj.s / 4294967296;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    function updateToy() {
      const D = Number(dEl.value);
      const r = Math.min(D - 1, Number(rEl.value));
      const coreVar = Number(vEl.value) / 100;
      const whiten = wEl.checked;
      document.getElementById("toyDVal").textContent = D;
      document.getElementById("toyRVal").textContent = r;
      document.getElementById("toyVVal").textContent = Math.round(coreVar * 100) + "%";

      // Analytic + Monte Carlo distribution of max cosine alignment (and mapped AUC) for D random axes
      // In an anisotropic space with variance coreVar in r semantic dims and (1-coreVar) in (D-r) noise dims:
      // Each semantic axis j=1..r has variance coreVar/r; noise dims have (1-coreVar)/(D-r).
      // Under PCA whitening, all D dims have equal variance 1/D.
      const sigCore = whiten ? (1 / D) : (coreVar / r);
      const sigNoise = whiten ? (1 / D) : ((1 - coreVar) / Math.max(1, D - r));
      const rng = { s: 421337 };
      const nDraws = 400;
      const aucs = [];
      let clean65 = 0;
      for (let i = 0; i < nDraws; i++) {
        // Draw random unit axis u in R^D; semantic signal variance along u vs total variance along u
        let maxCorr = 0;
        let coreSumSq = 0;
        for (let j = 0; j < r; j++) {
          const g = gauss(rng);
          const g2 = g * g;
          coreSumSq += g2;
          if (Math.abs(g) > maxCorr) maxCorr = Math.abs(g);
        }
        // Approximate chi-sq(D-r) via Wilson-Hilferty / normal approx for fast interactive slider response
        const k = Math.max(1, D - r);
        const z = gauss(rng);
        const noiseSumSq = Math.max(0.1, k * Math.pow(1 - 2 / (9 * k) + z * Math.sqrt(2 / (9 * k)), 3));
        const totalVar = sigCore * coreSumSq + sigNoise * noiseSumSq;
        const bestR = Math.sqrt((sigCore * maxCorr * maxCorr) / Math.max(1e-9, totalVar));
        // Exact Gaussian-binary AUC mapping: AUC = Phi(r / sqrt(1 - r^2) * 1.15)
        const snr = (bestR / Math.sqrt(Math.max(1e-4, 1 - bestR * bestR))) * 1.15;
        const erfApprox = Math.tanh(0.79788456 * (snr + 0.044715 * snr * snr * snr));
        const auc = 0.5 + 0.5 * erfApprox;
        aucs.push(auc);
        if (auc >= 0.65) clean65++;
      }
      const pctClean = (100 * clean65 / nDraws);
      const meanAuc = aucs.reduce((a, b) => a + b, 0) / nDraws;

      // Render histogram into SVG (0.50 -> 1.00)
      const nBins = 20;
      const bins = new Array(nBins).fill(0);
      aucs.forEach(a => {
        const b = Math.min(nBins - 1, Math.max(0, Math.floor((a - 0.5) / 0.5 * nBins)));
        bins[b]++;
      });
      const maxB = Math.max(1, ...bins);
      const W = 600, H = 220, padL = 42, padR = 16, padT = 18, padB = 34;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const xOf = v => padL + ((v - 0.5) / 0.5) * plotW;
      let html = `<rect x="0" y="0" width="${W}" height="${H}" fill="transparent"/>`;
      // Grid & threshold line at 0.65
      const x65 = xOf(0.65);
      html += `<rect x="${x65}" y="${padT}" width="${W - padR - x65}" height="${plotH}" fill="${whiten ? 'rgba(184,50,39,0.06)' : 'rgba(0,91,150,0.07)'}"/>`;
      html += `<line x1="${x65}" y1="${padT}" x2="${x65}" y2="${H - padB}" stroke="#b83227" stroke-width="1.6" stroke-dasharray="4,3"/>`;
      html += `<text x="${x65 + 4}" y="${padT + 12}" font-size="10.5" fill="#b83227" font-family="sans-serif" font-weight="700">Clean threshold (0.65)</text>`;
      // Bars
      const bw = plotW / nBins;
      bins.forEach((cnt, idx) => {
        const bh = (cnt / maxB) * (plotH - 12);
        const x = padL + idx * bw;
        const y = H - padB - bh;
        const binMid = 0.5 + (idx + 0.5) * (0.5 / nBins);
        const col = binMid >= 0.65 ? (whiten ? "#b83227" : "#005b96") : "#9ca3af";
        html += `<rect x="${x + 1.5}" y="${y}" width="${Math.max(2, bw - 3)}" height="${bh}" rx="2" fill="${col}" fill-opacity="0.82"/>`;
      });
      // Axes & ticks
      html += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--rule)" stroke-width="1.2"/>`;
      [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(t => {
        const tx = xOf(t);
        html += `<text x="${tx}" y="${H - padB + 15}" font-size="10.5" text-anchor="middle" fill="var(--muted)" font-family="sans-serif">${t.toFixed(1)}</text>`;
      });
      html += `<text x="${padL + plotW / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--ink)" font-family="sans-serif">Best Semantic Pole AUC of a Haar-Random Axis</text>`;
      svg.innerHTML = html;

      statsEl.innerHTML = `<div><strong>Simulated Clean Axes (&ge; 0.65):</strong> <span style="font-size:15px;font-weight:700;color:${pctClean > 50 ? 'var(--accent)' : '#b83227'};">${pctClean.toFixed(1)}%</span></div>` +
        `<div style="margin-top:4px;"><strong>Mean Random-Axis AUC:</strong> <code>${meanAuc.toFixed(3)}</code></div>` +
        `<div style="margin-top:8px;padding-top:8px;border-top:1px solid var(--soft-rule);"><strong>Real Empirical Benchmarks (Locked Confirm):</strong><br/>` +
        `&bull; True LeJEPA (384D, 96.5% in 16D): <code>87.4%</code> native / <code>0.8%</code> whitened<br/>` +
        `&bull; Zoobot-CNX-S (768D): <code>98.2%</code> native / <code>1.5%</code> whitened</div>`;
    }
    [dEl, rEl, vEl, wEl].forEach(el => el.addEventListener("input", updateToy));
    updateToy();
  })();

  // WIDGET 14: Interactive Goodfire-Style Radial Neuron Firing Wheel
  (function initGoodfireWheel() {
    const sel = document.getElementById("wheelSel");
    const svg = document.getElementById("wheelSvg");
    const info = document.getElementById("wheelInfo");
    if (!sel || !svg || !DATA.goodfire_wheels) return;
    const gw = DATA.goodfire_wheels;
    const stories = gw.stories;
    let isolatedStory = null;

    gw.wheels.forEach((w, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `${w.model}: ${w.title} (${w.subtitle})`;
      sel.appendChild(opt);
    });

    function drawWheel() {
      const w = gw.wheels[Number(sel.value) || 0];
      const rings = [[0.23, "50%"], [0.54, "20%"], [0.77, "10%"], [1.0, "5%"]];
      let s = `<circle cx="0" cy="0" r="1.03" fill="var(--paper)" stroke="var(--soft-rule)" stroke-width="0.008"/>`;
      rings.forEach(([r, lbl]) => {
        s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--soft-rule)" stroke-width="0.007" stroke-dasharray="${r === 1.0 ? 'none' : '0.02,0.02'}"/>`;
        s += `<text x="0.02" y="${-r + 0.045}" font-size="0.068" fill="var(--muted)" font-family="sans-serif">${lbl}</text>`;
      });
      s += `<text x="0" y="0.02" font-size="0.07" text-anchor="middle" fill="var(--muted)" font-family="sans-serif" font-weight="700">max</text>`;
      w.points.forEach(([x, y, sidx, frac]) => {
        const col = stories[sidx].color;
        const dim = isolatedStory !== null && isolatedStory !== sidx;
        const op = dim ? 0.07 : (0.35 + 0.62 * frac);
        const rad = dim ? 0.010 : (0.011 + 0.015 * frac);
        s += `<circle cx="${x}" cy="${-y}" r="${rad.toFixed(3)}" fill="${col}" fill-opacity="${op.toFixed(2)}"><title>${stories[sidx].name} (${(frac * 100).toFixed(1)}% of max)</title></circle>`;
      });
      svg.innerHTML = s;

      // Render story legend & hover isolation
      const topHtml = w.top_stories.map(ts => `<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px dashed var(--soft-rule);"><span><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${ts.color};margin-right:6px;"></span><b>${ts.story}</b></span><span style="color:var(--muted);">n=${ts.count} &middot; p95=${(ts.p95_frac * 100).toFixed(0)}%</span></div>`).join("");
      const pills = stories.map((st, idx) => {
        const active = isolatedStory === idx;
        return `<button class="btn wheel-pill" data-sidx="${idx}" style="margin:3px 4px 3px 0;border-color:${st.color};background:${active ? st.color : 'var(--paper)'};color:${active ? '#fff' : 'var(--ink)'};font-size:11px;padding:3px 8px;">${st.name}</button>`;
      }).join("");
      info.innerHTML = `<div style="font-size:15px;font-weight:700;color:var(--accent);">${w.title}</div>` +
        `<div style="color:var(--muted);margin-bottom:10px;">${w.model} &middot; ${w.subtitle}</div>` +
        `<div style="font-weight:700;margin-bottom:4px;">Top-3 Strongly Firing Galaxy Stories:</div>${topHtml}` +
        `<div style="margin-top:12px;font-weight:700;margin-bottom:4px;">Isolate Story Wedge (click or hover):</div><div>${pills}</div>` +
        `<div style="margin-top:8px;font-size:11px;color:var(--muted);">Showing ${w.points.length} sampled strong firings (&ge;5% of neuron max). Hover any dot for exact firing fraction.</div>`;

      info.querySelectorAll(".wheel-pill").forEach(btn => {
        const idx = Number(btn.getAttribute("data-sidx"));
        btn.addEventListener("mouseenter", () => { isolatedStory = idx; drawWheel(); });
        btn.addEventListener("click", () => { isolatedStory = (isolatedStory === idx ? null : idx); drawWheel(); });
      });
      info.addEventListener("mouseleave", () => { if (isolatedStory !== null) { isolatedStory = null; drawWheel(); } }, { once: true });
    }
    sel.addEventListener("change", () => { isolatedStory = null; drawWheel(); });
    drawWheel();
  })();
})();
</script>
</body>
</html>
"""


def main() -> None:
    payload = _build_payload()
    fig0_path = ROOT / "assets" / "exp_v1" / "fig0_galaxy_cutouts_and_sky_tokens.png"
    if fig0_path.exists():
        fig0_block = (
            "<figure>\n"
            '  <img src="../../assets/exp_v1/fig0_galaxy_cutouts_and_sky_tokens.png" '
            'alt="Real SDSS DR7 Fourier-registered cutouts and ViT sky-token footprint" />\n'
            "  <figcaption><strong>Figure 0 (Real SDSS Imagery).</strong> Six high-consensus "
            "galaxies from the Fourier-registered <code>pretrain_v2 / probe_v2</code> corpus "
            "(256&times;256 <em>gri</em>). The top-left panel overlays the 16&times;16 ViT-S/16 "
            "patch grid with the 1.5&thinsp;<em>R</em><sub>petro</sub> (cyan dashed, 6.4% of "
            "tokens) and 2.5&thinsp;<em>R</em><sub>petro</sub> (amber solid, 16.4% of tokens) "
            "footprints, illustrating why 83.6% of global <code>mean_b11</code> tokens are pure "
            "sky.</figcaption>\n"
            "</figure>"
        )
    else:
        fig0_block = ""

    html = HTML_TEMPLATE.replace("__JSON_PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    html = html.replace("__FIG0_BLOCK__", fig0_block)

    # Inline all 17 figures as crisp WebP data URIs so the HTML is 100% self-contained
    # and every figure renders regardless of where the HTML file is opened or copied.
    def _inline_img(match: re.Match[str]) -> str:
        rel = match.group(1)
        img_path = (OUT_HTML.parent / rel).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Missing figure referenced in HTML: {rel} -> {img_path}")
        im = Image.open(img_path).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=88, method=4)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f'src="data:image/webp;base64,{b64}"'

    html = re.sub(r'src="(\.\./\.\./assets/exp_v1/[^"]+\.png)"', _inline_img, html)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained {OUT_HTML} ({OUT_HTML.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
