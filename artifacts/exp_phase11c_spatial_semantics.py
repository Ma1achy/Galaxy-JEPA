"""Phase 11C — Spatial Semantic Maps (P11.14), Multi-Head Attention Heatmaps,
and Spatially Restricted Causal Patching (P11.15) in True LeJEPA (c4_lejepa_d4).

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase11c_spatial_and_attention.json
  assets/exp_v1/fig20_spatial_maps_attention_and_patching.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11c_spatial_and_attention.json"
OUT_FIG = ROOT / "assets/exp_v1/fig20_spatial_maps_attention_and_patching.png"

CONCEPTS = [
    ("smooth", "t01_smooth_or_features_a01_smooth"),
    ("edge_on", "t02_edgeon_a04_yes"),
    ("bar", "t03_bar_a06_bar"),
    ("spiral", "t04_spiral_a08_spiral"),
    ("round", "t07_rounded_a16_completely_round"),
]
CONCEPT_KEYS = [c[0] for c in CONCEPTS]
SEED = 20261218


def _lupton_rgb(raw: np.ndarray) -> np.ndarray:
    g, r, i_b = raw[0], raw[1], raw[2]
    g, r, i_b = g - np.median(g), r - np.median(r), i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    return np.clip(rgb / (float(np.percentile(rgb, 99.85)) + 1e-6), 0.0, 1.0)


def _extract_attention_weights(enc: torch.nn.Module, imgs: torch.Tensor, block_idx: int) -> np.ndarray:
    """Compute exact (B, heads, 256, 256) attention weights at block_idx without modifying model."""
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 32):
            h = enc.patch_embed_tokens(imgs[s : s + 32])
            for bi in range(block_idx):
                h = enc.blocks[bi](h)
            blk = enc.blocks[block_idx]
            x = blk.norm1(h)
            b, n, c = x.shape
            attn = blk.attn
            qkv = attn.qkv(x).reshape(b, n, 3, attn.heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            scores = (q @ k.transpose(-2, -1)) * (attn.head_dim**-0.5)
            w = F.softmax(scores, dim=-1)  # (b, heads, 256, 256)
            out.append(w.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED + 113)

    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    tr5 = np.sort(np.random.default_rng(SEED).choice(39997, size=5000, replace=False))
    te5 = np.sort(39997 + np.random.default_rng(SEED).choice(len(ids) - 39997, size=5000, replace=False))
    sel_idx = np.concatenate([tr5, te5])
    sel_ids = ids[sel_idx]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(sel_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    sub_df = meta.loc[sel_ids].copy()

    # Fit final probes on TRAIN split [2500:5000]
    X_tr_pool = z["real"][sel_idx[2500:5000]].astype(np.float32)
    sc_p = StandardScaler().fit(X_tr_pool)
    X_tr_s = sc_p.transform(X_tr_pool)
    tr_df = sub_df.iloc[2500:5000]
    probes, unit_dirs = {}, {}
    for short, col in CONCEPTS:
        v = tr_df[f"{col}_fraction"].to_numpy(np.float32)
        m = (v >= 0.7) | (v <= 0.3)
        y = (v[m] >= 0.5).astype(int)
        clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs").fit(X_tr_s[m], y)
        probes[short] = clf
        w_raw = (clf.coef_[0] / (sc_p.scale_ + 1e-8)).astype(np.float32)
        unit_dirs[short] = w_raw / (np.linalg.norm(w_raw) + 1e-8)

    # Load 240 confirm FITS stamps with exact pretrain_v2.yaml norm
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    oids = sub_df["object_id"].to_numpy() if "object_id" in sub_df.columns else sub_df.index.to_numpy()
    raw_list, img_list, pos_list = [], [], []
    for pos in range(5000, 5400):
        fp = PROBE_DIR / f"{int(oids[pos])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        x = np.arcsinh(q * raw) / asinh_q
        raw_list.append(raw)
        img_list.append(((x - norm_mean) / norm_std).astype(np.float32))
        pos_list.append(pos)
        if len(img_list) >= 240:
            break

    X_img = torch.from_numpy(np.stack(img_list, axis=0))
    cf_df = sub_df.iloc[pos_list].copy()

    enc = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu")
    enc.eval()

    # Extract b6 and b10 tokens
    H_b6_l, H_b10_l = [], []
    with torch.no_grad():
        for s in range(0, len(X_img), 32):
            layers = enc.layer_tokens(X_img[s : s + 32])
            H_b6_l.append(layers[6])
            H_b10_l.append(layers[-2])  # blocks[10]
    H_b6 = torch.cat(H_b6_l, dim=0)    # (240, 256, 384)
    H_b10 = torch.cat(H_b10_l, dim=0)  # (240, 256, 384)

    # Spatial region masks on 16x16 grid
    gy, gx = np.mgrid[0:16, 0:16]
    core_mask = ((gy >= 6) & (gy <= 9) & (gx >= 6) & (gx <= 9)).reshape(-1)       # 16 tokens (6.25%)
    ring_mask = ((gy >= 4) & (gy <= 11) & (gx >= 4) & (gx <= 11)).reshape(-1) & (~core_mask)  # 48 tokens (18.75%)
    sky_mask = ~(core_mask | ring_mask)                                            # 192 tokens (75%)
    rand16_mask = np.zeros(256, dtype=bool)
    rand16_mask[rng.choice(256, size=16, replace=False)] = True

    # =========================================================================
    # PART 1 (P11.14): SPATIAL SEMANTIC MAPS & RADIAL LOCALISATION
    # =========================================================================
    print("[Phase 11C / P11.14] Computing 16x16 Spatial Semantic Maps...")
    H10_np = H_b10.numpy()
    spatial_localisation = {}
    for short, col in CONCEPTS:
        v = cf_df[f"{col}_fraction"].to_numpy(np.float32)
        pos_idx = np.where(v >= (0.50 if short == "bar" else 0.70))[0]
        # Token-wise concept projection M_c(i,j) = v_c^T z_{ij}
        M = np.einsum("ntd,d->nt", H10_np[pos_idx], unit_dirs[short])  # (N_pos, 256)
        M_abs = np.abs(M - M.mean(axis=1, keepdims=True))
        c_mean = float(M_abs[:, core_mask].mean())
        r_mean = float(M_abs[:, ring_mask].mean())
        s_mean = float(M_abs[:, sky_mask].mean())
        spatial_localisation[short] = {
            "core_4x4_strength": round(c_mean, 4),
            "mid_disc_ring_strength": round(r_mean, 4),
            "outer_sky_strength": round(s_mean, 4),
            "core_to_sky_ratio": round(c_mean / max(s_mean, 1e-6), 2),
            "ring_to_sky_ratio": round(r_mean / max(s_mean, 1e-6), 2),
        }
        print(
            f"  {short:8s}: Core/Sky={spatial_localisation[short]['core_to_sky_ratio']:4.2f}x | "
            f"Ring/Sky={spatial_localisation[short]['ring_to_sky_ratio']:4.2f}x"
        )

    # =========================================================================
    # PART 2: MULTI-HEAD SELF-ATTENTION HEATMAPS (6 HEADS AT b6 & b10)
    # =========================================================================
    print("[Phase 11C] Extracting 6-head attention heatmaps at b6 & b10...")
    attn_b6 = _extract_attention_weights(enc, X_img[:64], block_idx=6)    # (64, 6, 256, 256)
    attn_b10 = _extract_attention_weights(enc, X_img[:64], block_idx=10)  # (64, 6, 256, 256)

    # Compute per-head galaxy-focus (attention mass directed to central 8x8 = core|ring) & mean radius
    gal8_mask = core_mask | ring_mask
    rad_grid = np.sqrt((gy - 7.5) ** 2 + (gx - 7.5) ** 2).reshape(-1)
    head_stats = {}
    for bname, A in [("b6", attn_b6), ("b10", attn_b10)]:
        # Mean attention received by each key token (averaged over all queries & 64 galaxies)
        recv = A.mean(axis=(0, 2))  # (6, 256)
        h_list = []
        for hi in range(6):
            gal_mass = float(recv[hi, gal8_mask].sum())
            core_mass = float(recv[hi, core_mask].sum())
            mean_r = float((recv[hi] * rad_grid).sum())
            h_list.append(
                {
                    "head": hi,
                    "galaxy_8x8_mass_pct": round(gal_mass * 100, 1),
                    "core_4x4_mass_pct": round(core_mass * 100, 1),
                    "mean_attn_radius_tokens": round(mean_r, 2),
                }
            )
        head_stats[bname] = h_list
        print(f"  {bname} 6-head galaxy focus (% mass on central 8x8, base=25%): {[h['galaxy_8x8_mass_pct'] for h in h_list]}")

    # =========================================================================
    # PART 3 (P11.15): SPATIALLY RESTRICTED CAUSAL PATCHING AT blocks[6]
    # =========================================================================
    print("[Phase 11C / P11.15] Spatially Restricted Causal Patching at b6 (Core vs Ring vs Sky)...")

    def _run_from_b6(tok: torch.Tensor) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(tok), 32):
                h = tok[s : s + 32]
                for blk in enc.blocks[7:-1]:
                    h = blk(h)
                out.append(h.mean(dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)

    E_clean = sc_p.transform(_run_from_b6(H_b6))
    base_probs = {c: probes[c].predict_proba(E_clean)[:, 1] for c in CONCEPT_KEYS}

    perm = rng.permutation(len(H_b6))
    H_donor = H_b6[perm]
    mask_specs = [
        ("core_4x4_16tok", torch.from_numpy(core_mask)),
        ("mid_ring_48tok", torch.from_numpy(ring_mask)),
        ("galaxy_8x8_64tok", torch.from_numpy(gal8_mask)),
        ("outer_sky_192tok", torch.from_numpy(sky_mask)),
        ("random_16tok", torch.from_numpy(rand16_mask)),
    ]
    spatial_patching = {}
    for mname, tmask in mask_specs:
        H_mod = H_b6.clone()
        H_mod[:, tmask, :] = H_donor[:, tmask, :]
        E_mod = sc_p.transform(_run_from_b6(H_mod))
        per_c = {}
        for c in CONCEPT_KEYS:
            p_a = base_probs[c]
            p_b = p_a[perm]
            p_m = probes[c].predict_proba(E_mod)[:, 1]
            per_c[c] = {
                "corr_with_donor": round(float(np.corrcoef(p_m, p_b)[0, 1]), 4),
                "corr_with_recip": round(float(np.corrcoef(p_m, p_a)[0, 1]), 4),
            }
        mean_d = float(np.mean([v["corr_with_donor"] for v in per_c.values()]))
        mean_r = float(np.mean([v["corr_with_recip"] for v in per_c.values()]))
        spatial_patching[mname] = {
            "n_tokens": int(tmask.sum()),
            "pct_image": round(float(tmask.sum()) / 256.0 * 100, 1),
            "mean_corr_donor": round(mean_d, 4),
            "mean_corr_recip": round(mean_r, 4),
            "per_concept": per_c,
        }
        print(
            f"  Patch {mname:18s} ({int(tmask.sum()):3d} tok): "
            f"Donor r={mean_d:.3f} (bar={per_c['bar']['corr_with_donor']:.3f}, "
            f"spi={per_c['spiral']['corr_with_donor']:.3f}, edge={per_c['edge_on']['corr_with_donor']:.3f}) | "
            f"Recip r={mean_r:.3f}"
        )

    # =========================================================================
    # FIGURE 20: SPATIAL SEMANTIC MAPS + ATTENTION HEATMAPS + SPATIAL PATCHING
    # =========================================================================
    fig = plt.figure(figsize=(16.0, 11.2), dpi=165)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], hspace=0.32, wspace=0.24)

    # Top-left (nested 3x4): 3 exemplar galaxies (Barred, Spiral, Edge-On) x [RGB, Semantic Map, b6 Attn, b10 Attn]
    gs_tl = gs[0, 0].subgridspec(3, 4, wspace=0.05, hspace=0.10)
    exemplars = [
        ("Barred Spiral", "bar", int(np.argmax(cf_df["t03_bar_a06_bar_fraction"].to_numpy()[:64]))),
        ("Grand Spiral", "spiral", int(np.argmax(cf_df["t04_spiral_a08_spiral_fraction"].to_numpy()[:64]))),
        ("Edge-On Disc", "edge_on", int(np.argmax(cf_df["t02_edgeon_a04_yes_fraction"].to_numpy()[:64]))),
    ]
    for ri, (etitle, ckey, gidx) in enumerate(exemplars):
        rgb = _lupton_rgb(raw_list[gidx])[32:224, 32:224]
        # Col 0: Raw SDSS RGB
        ax = fig.add_subplot(gs_tl[ri, 0])
        ax.imshow(rgb, origin="lower")
        ax.set_ylabel(etitle, fontsize=8.2, fontweight="bold")
        if ri == 0:
            ax.set_title("Real SDSS", fontsize=8.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        # Col 1: Spatial Semantic Map M_c(i,j)
        ax = fig.add_subplot(gs_tl[ri, 1])
        ax.imshow(rgb, origin="lower")
        m16 = np.einsum("td,d->t", H10_np[gidx], unit_dirs[ckey]).reshape(16, 16)
        mup = zoom(m16, 16.0, order=1)[32:224, 32:224]
        lo, hi = np.percentile(mup, 55), np.percentile(mup, 99)
        mn = np.clip((mup - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        ax.imshow(mn, origin="lower", cmap="magma", alpha=mn * 0.65)
        if ri == 0:
            ax.set_title("Concept Map\n(M_c = v_cᵀ z_ij)", fontsize=8.2, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        # Col 2 & 3: Mean Attention Heatmap at b6 and b10 (attention from centre tokens to image)
        for ci_a, (A_arr, atitle) in enumerate([(attn_b6, "b6 Attention\n(6-head mean)"), (attn_b10, "b10 Attention\n(6-head mean)")]):
            ax = fig.add_subplot(gs_tl[ri, 2 + ci_a])
            ax.imshow(rgb, origin="lower")
            amap = A_arr[gidx, :, core_mask, :].mean(axis=(0, 1)).reshape(16, 16)
            aup = zoom(amap, 16.0, order=1)[32:224, 32:224]
            alo, ahi = np.percentile(aup, 40), np.percentile(aup, 99)
            an = np.clip((aup - alo) / max(ahi - alo, 1e-6), 0.0, 1.0)
            ax.imshow(an, origin="lower", cmap="viridis", alpha=an * 0.65)
            if ri == 0:
                ax.set_title(atitle, fontsize=8.2, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    # Top-right: All 6 Individual Attention Heads at b10 on the Grand Spiral exemplar!
    gs_tr = gs[0, 1].subgridspec(2, 3, wspace=0.06, hspace=0.18)
    g_spi = exemplars[1][2]
    rgb_spi = _lupton_rgb(raw_list[g_spi])[32:224, 32:224]
    for hi in range(6):
        ax = fig.add_subplot(gs_tr[hi // 3, hi % 3])
        ax.imshow(rgb_spi, origin="lower")
        hmap = attn_b10[g_spi, hi, core_mask, :].mean(axis=0).reshape(16, 16)
        hup = zoom(hmap, 16.0, order=1)[32:224, 32:224]
        hlo, hhi = np.percentile(hup, 45), np.percentile(hup, 99)
        hn = np.clip((hup - hlo) / max(hhi - hlo, 1e-6), 0.0, 1.0)
        ax.imshow(hn, origin="lower", cmap="plasma", alpha=hn * 0.68)
        hs = head_stats["b10"][hi]
        ax.set_title(f"b10 Head {hi} (Gal={hs['galaxy_8x8_mass_pct']:.0f}%)", fontsize=8.2, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom-left: P11.15 Spatially Restricted Causal Patching at b6 (Donor vs Recipient r)
    ax3 = fig.add_subplot(gs[1, 0])
    m_order = ["core_4x4_16tok", "mid_ring_48tok", "galaxy_8x8_64tok", "outer_sky_192tok", "random_16tok"]
    m_lbls = ["Core 4×4\n(16 tok, 6%)", "Mid-Disc Ring\n(48 tok, 19%)", "Full Galaxy 8×8\n(64 tok, 25%)", "Outer Sky\n(192 tok, 75%!)", "Random\n(16 tok, 6%)"]
    x3 = np.arange(len(m_order))
    w3 = 0.34
    d_r = [spatial_patching[m]["mean_corr_donor"] for m in m_order]
    r_r = [spatial_patching[m]["mean_corr_recip"] for m in m_order]
    b1 = ax3.bar(x3 - w3 / 2, d_r, w3, label="Follows Donor (B)", color="#e67e22")
    b2 = ax3.bar(x3 + w3 / 2, r_r, w3, label="Keeps Recipient (A)", color="#005b96")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(m_lbls, fontsize=8.0)
    ax3.set_ylim(0, 1.12)
    ax3.set_ylabel("Downstream Prob. Correlation (r)")
    ax3.set_title("C. Spatially Restricted Causal Patching at b6 (P11.15)", fontweight="bold", fontsize=9.8)
    ax3.legend(fontsize=7.8, loc="upper right")
    ax3.grid(axis="y", alpha=0.25)

    # Bottom-right: Per-Concept Spatial Breakdown (Core 4x4 vs Mid-Disc Ring vs Outer Sky Donor Transfer!)
    ax4 = fig.add_subplot(gs[1, 1])
    x4 = np.arange(len(CONCEPT_KEYS))
    w4 = 0.26
    c_core = [spatial_patching["core_4x4_16tok"]["per_concept"][c]["corr_with_donor"] for c in CONCEPT_KEYS]
    c_ring = [spatial_patching["mid_ring_48tok"]["per_concept"][c]["corr_with_donor"] for c in CONCEPT_KEYS]
    c_sky = [spatial_patching["outer_sky_192tok"]["per_concept"][c]["corr_with_donor"] for c in CONCEPT_KEYS]
    ax4.bar(x4 - w4, c_core, w4, label="Patch Core 4×4 (6% img)", color="#c0392b")
    ax4.bar(x4, c_ring, w4, label="Patch Mid-Disc Ring (19%)", color="#16a085")
    ax4.bar(x4 + w4, c_sky, w4, label="Patch Outer Sky (75% img!)", color="#7f8c8d")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(CONCEPT_KEYS, fontsize=8.8)
    ax4.set_ylim(0, 1.05)
    ax4.set_ylabel("Donor Morphology Transfer (r)")
    ax4.set_title("D. Where Each Concept Lives Causally: Core vs. Ring vs. Sky", fontweight="bold", fontsize=9.8)
    ax4.legend(fontsize=7.8, loc="upper right")
    ax4.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 11C: Spatial Semantic Maps (P11.14), 6-Head Attention Heatmaps & Spatially Restricted Causal Patching (P11.15)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "meta": {"encoder": "c4_lejepa_d4", "n_confirm": len(X_img), "elapsed_s": round(time.time() - t0, 1)},
        "p11_14_spatial_localisation": spatial_localisation,
        "attention_head_stats": head_stats,
        "p11_15_spatial_causal_patching": spatial_patching,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[Phase 11C] Saved {OUT_FIG} & {OUT_JSON} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
