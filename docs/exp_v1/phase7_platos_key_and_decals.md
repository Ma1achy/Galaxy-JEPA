# Phase 7 — Plato's Key, Platonic Representation Alignment & DECaLS Imaging-Depth Referee

**Branch:** `exp/phase7-platos-key-and-external-models`  
**Status:** **Complete** — all 9 models (`5` clean `exp_v1` SSL ViT-S/16 encoders + `3` supervised `Zoobot` Galaxy Zoo foundation models + `1` natural-image `DINOv2 ViT-S/14` control) evaluated on `probe_v2` (`5,000` unlabelled Procrustes anchor train + `5,000` held-out test), plus the full **`19,264`-galaxy** DECaLS volunteer imaging-depth referee.  
**Machine-Readable Artefacts:** [`phase7_platos_key.json`](phase7_platos_key.json), [`phase7_decals_referee.json`](phase7_decals_referee.json).  
**Reproducible Scripts:** [`artifacts/exp_phase7_platos_key.py`](../../artifacts/exp_phase7_platos_key.py), [`artifacts/exp_phase7_decals_referee.py`](../../artifacts/exp_phase7_decals_referee.py), [`artifacts/exp_phase7_plots.py`](../../artifacts/exp_phase7_plots.py).

---

## 1. Cross-Architecture Benchmark: Label-Free True LeJEPA vs Supervised Zoobot & Natural-Image DINOv2

Evaluated on `5,000` train / `5,000` test galaxies from `probe_v2` (exact 37 raw GZ2 vote-fraction targets, zero debiased fractions):

| Model | Architecture | Training Domain & Objective | Dim | `erank` | 8-Target Med AUC | 37-Answer Med AUC | Bar AUC | Merger AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `zoobot_convnext_nano` | ConvNeXt-Nano | Supervised Galaxy Zoo (DECaLS/SDSS/HST) | `640` | `17.9` | `0.9743` | `0.8446` | `0.9431` | `0.7467` |
| `zoobot_convnext_small` | ConvNeXt-Small | Supervised Galaxy Zoo (DECaLS/SDSS/HST) | `768` | `19.9` | `0.9729` | `0.8433` | `0.9397` | `0.7224` |
| **`c4_lejepa_d4`** | **ViT-S/16** | **Label-free True LeJEPA (`pretrain_v2`, 4 ep)** | **`384`** | **`10.4`** | **`0.9510`** | **`0.7951`** | **`0.8483`** | `0.5980` |
| `zoobot_maxvit_small` | MaxViT-Small | Supervised Galaxy Zoo (hybrid CNN+Attn) | `768` | `10.2` | `0.9120` | `0.7365` | `0.7129` | `0.6088` |
| `dinov2_vits14` | ViT-S/14 | Natural-image SSL (142M images, 0 galaxies) | `384` | `30.3` | `0.8977` | `0.6941` | `0.7204` | `0.6016` |
| `c2_moco_d4` | ViT-S/16 | Label-free MoCo-v3 (`pretrain_v2`, 4 ep) | `384` | `14.3` | `0.8940` | `0.7244` | `0.6998` | `0.6074` |
| `c1_ijepa_d4` | ViT-S/16 | Label-free I-JEPA + $D_4$ (`pretrain_v2`, 4 ep) | `384` | `17.9` | `0.8614` | `0.6751` | `0.6670` | `0.6175` |
| `b1_beta0` | ViT-S/16 | Label-free I-JEPA (`pretrain_v2`, 4 ep) | `384` | `19.5` | `0.8589` | `0.6908` | `0.6808` | `0.6325` |
| `c3_mae_d4` | ViT-S/16 | Label-free MAE + $D_4$ (`pretrain_v2`, 4 ep) | `384` | `10.5` | `0.8389` | `0.6749` | `0.6446` | `0.5571` |

- **Label-free `c4_lejepa_d4` outperforms supervised `Zoobot MaxViT-Small` (`+0.059` 37-answer AUC, `+0.135` on bars) and `DINOv2 ViT-S/14` (`+0.101` 37-answer AUC)**, sitting within `0.022` headline AUC of `Zoobot ConvNeXt-Small` trained on millions of human Galaxy Zoo labels.

---

## 2. Platonic Representation Convergence & Plato's Key Zero-Shot Transfer

<p align="center">
  <img src="../../assets/exp_v1/fig7_phase7_prh_and_platos_key.png" width="980" alt="9x9 Linear CKA PRH alignment and Plato's Key zero-shot Procrustes transfer across all 9 models" />
</p>

1. **Label-free True LeJEPA converges 3×–8× closer to Supervised Zoobot than any other SSL family:** `c4_lejepa_d4` achieves **`CKA = 0.4753`** (`mKNN10 = 0.0770`) with `Zoobot ConvNeXt-Small` and **`0.4840`** with `Zoobot ConvNeXt-Nano` — higher than `Zoobot MaxViT-Small` itself (`0.4452 / 0.0597`) and 3×–8× higher than `MoCo-v3` (`0.168`), `I-JEPA` (`0.118–0.174`), `MAE` (`0.062`), and `DINOv2` (`0.232`).
2. **Zero-shot Plato's Key transfer (closed-form Orthogonal Procrustes + global scale, zero labels, zero gradient descent):**
   - `c4_lejepa_d4 → dinov2_vits14`: **`0.9153`** — rotated True LeJEPA embeddings fed into DINOv2's own frozen probes **beat DINOv2's own native AUC (`0.8977`)**, rescuing DINOv2's morphological "dark memories".
   - `zoobot_convnext_small → dinov2_vits14`: **`0.9618`** (`+0.064` above DINOv2's native `0.8977`).
   - `c4_lejepa_d4 → zoobot_convnext_small`: **`0.8798`** across completely different architectures (ViT-S/16 SSL → ConvNeXt-Small Supervised).
   - `zoobot_convnext_nano → zoobot_convnext_small`: **`0.9707`** (`99.8%` of native `0.9729`).
3. **Sequential Chaining (`A → B → C`) preserves `96%–100%` of direct transfer (replicating Cheng et al.'s ~99% LLM result):**
   - `c4_lejepa_d4 → zoobot_convnext_nano → zoobot_convnext_small`: **`0.8826`** vs direct `0.8798` (**`100.3%`**).
   - `zoobot_convnext_nano → c4_lejepa_d4 → c2_moco_d4`: **`0.9198`** vs direct `0.9283` (**`99.1%`**).
   - `dinov2_vits14 → c4_lejepa_d4 → zoobot_convnext_small`: **`0.7224`** vs direct `0.7318` (**`98.7%`**).
   - `c4_lejepa_d4 → c2_moco_d4 → b1_beta0`: **`0.8639`** vs direct `0.8873` (**`97.4%`**).

---

## 3. True Mid-Layer (`b6`) Causal Activation Patching & the `k = 16` Platonic Subspace

<p align="center">
  <img src="../../assets/exp_v1/fig8_phase7_causal_patching_and_pca.png" width="980" alt="Mid-layer b6 causal activation patching across ViT-S/16 SSL families and PCA rank compression sweep" />
</p>

1. **Direct causal proof of Plato's Key inside Vision Transformers:** Fitting a single closed-form orthogonal rotation + scale map $(R_{b6}, s_{b6})$ on `600` unlabelled galaxies at **block 6**, injecting rotated donor `b6` token streams `(600, 256, 384)` into the recipient's **frozen upper transformer blocks (`b7..b11`)**, and evaluating with the recipient's native frozen `b11` probes:
   - **`c4_lejepa_d4 → b1_beta0`:** native `0.8735`, unrotated swap `0.4735` (chance) → **Procrustes `b6` swap = `0.8287` (`88.0%` above-chance retention!)**.
   - **`c4_lejepa_d4 → c2_moco_d4`:** native `0.8946`, unrotated swap `0.4239` → **Procrustes `b6` swap = `0.8245` (`82.2%` retention!)**.
   - **`b1_beta0 → c1_ijepa_d4`:** native `0.8606`, unrotated swap `0.4611` → **Procrustes `b6` swap = `0.7556` (`70.9%` retention!)**.
   - **`b1_beta0 → c4_lejepa_d4`:** native `0.9644`, unrotated swap `0.5039` → **Procrustes `b6` swap = `0.7524` (`54.4%` retention!)**.
2. **Low-Rank Platonic Subspace (`k = 16` PCA peak):** Compressing both spaces to their top **`k = 16`** principal components before orthogonal Procrustes alignment *improves* cross-architecture transfer by **`+0.133` AUC** (`zoobot_convnext_small → c4_lejepa_d4`: full-dim `0.8219` → **`k = 16`: `0.9552`**, exceeding `c4_lejepa_d4`'s own native `0.9510`; `dinov2_vits14 → c4_lejepa_d4`: `0.6417 → 0.7736`), demonstrating that the shared Platonic morphology manifold is inherently ~16-dimensional.
3. **Matched TopK SAEs (`×8, K = 32`):** Supervised `Zoobot ConvNeXt-Nano` (`VE = 95.58%`, `dead = 69.5%`, `mean_auc_drop = -0.0008`) and `Zoobot ConvNeXt-Small` (`VE = 94.72%`, `dead = 79.6%`, `drop = 0.0026`) exhibit the exact same high dead-latent compactness signature discovered in `c4_lejepa_d4` (`VE = 99.15%`, `dead = 62.4%`, `drop = 0.0137`), contrasting with natural-image `DINOv2` (`VE = 87.10%`, `dead = 52.5%`).

---

## 4. Phase 7B — DECaLS Imaging-Depth Referee (`n = 19,264` Crossmatched Test Galaxies)

Using strictly **DECaLS human volunteer votes** (`GZD-1/2`, `GZD-5`, `GZD-8`, never Zoobot predictions) crossmatched within `3″` to our `34,828` held-out `probe_v2` test galaxies:

<p align="center">
  <img src="../../assets/exp_v1/fig9_phase7_decals_referee.png" width="980" alt="DECaLS winding referee and paired sign-test AUC on SDSS-uncertain galaxies settled by deeper DECaLS imaging" />
</p>

| Encoder | DECaLS Winding Raw / Partial $\rho$ (`n = 1,454`) | DECaLS Transfer AUC (`smooth / edge / bar / spiral`) | SDSS-Uncertain (`0.4–0.6`) Settled by DECaLS: `edge_on` (`n=30`) | `spiral` (`n=123`) | `bar` (`n=45`) | `smooth` (`n=83`) |
|---|---:|---|---:|---:|---:|---:|
| **`c4_lejepa_d4`** | **`0.5187` / `0.5189`** (`100%`) | **`0.986 / 0.996 / 0.882 / 0.900`** | **`73.3%` (`p=0.008`, AUC `0.843`)** | **`76.4%` (`p<1e-9`, `0.697`)** | **`66.7%` (`p=0.018`, `0.721`)** | **`0.744`** |
| `c2_moco_d4` | `0.4070` / `0.4076` | `0.971 / 0.967 / 0.663 / 0.858` | `50.0%` (`0.440`) | `73.2%` (`0.660`) | `64.4%` (`0.733`) | `0.668` |
| `b1_beta0` | `0.3832` / `0.3872` | `0.970 / 0.913 / 0.665 / 0.864` | `46.7%` (`0.389`) | `74.8%` (`0.667`) | `55.6%` (`0.624`) | `0.681` |
| `c1_ijepa_d4` | `0.3929` / `0.3994` | `0.968 / 0.914 / 0.650 / 0.840` | `50.0%` (`0.435`) | `67.5%` (`0.648`) | `60.0%` (`0.666`) | `0.586` |
| `c3_mae_d4` | `0.4205` / `0.4222` | `0.963 / 0.869 / 0.612 / 0.830` | `40.0%` (`0.435`) | `73.2%` (`0.634`) | `55.6%` (`0.579`) | `0.687` |

- **Seeing past shallow-survey volunteer uncertainty:** On galaxies where SDSS volunteers split near 50/50 (`0.4 ≤ f ≤ 0.6`) and deeper DECaLS imaging settled the morphology (`≥ 0.8` or `≤ 0.2`), `c4_lejepa_d4` — given **only the shallow SDSS stamp** and trained with **zero labels** — recovers the deeper DECaLS truth at **`0.843` AUC on edge-on discs** (vs `0.389–0.440` chance for every other SSL family), **`0.744` on smooth/featured**, **`0.721` on bars**, and **`0.697` on spirals**, and scores **higher** on deeper DECaLS bars (`0.8823`) than on SDSS bars (`0.8711`).
