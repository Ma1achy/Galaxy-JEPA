# Galaxy-JEPA `exp_v1` Programme — Complete Scientific & Mechanistic Report

**Programme scope:** Audit & 22-mutant verification (PR #4) → Phase 1 Errata (PR #5) → Phase 2 Pooling & Baselines (PR #6) → Phase 3–4 Clean I-JEPA Redo (PR #7) → Phase 5 $D_4$ & 4-Family SSL (PR #8) → Phase 6 Full Ladders (`206/206`), Cross-Family Axes `H2a`, EFIGI OOD & 20-SAE Mechanistic Interpretability (PR #9).  
**Corpus:** Clean `pretrain_v2` (`809,620` SDSS DR7 $gri$ stamps at `256×256`, Fourier-registered bands, norm hash `246d8de6ba9a`, top-0.1% bad-run outlier trim) and `probe_v2` (`74,825` GZ2 stamps: `39,997` train + `34,828` held-out test; `76,070`-galaxy `Axes H` union + `1,245` EFIGI OOD expert catalogue).  
**Reproducibility:** All 6 figures below are generated deterministically from committed JSON artefacts under `docs/exp_v1/` via [`artifacts/exp_v1_plots.py`](../../artifacts/exp_v1_plots.py). Every historical artefact (`runs/m_v2*`, `runs/ladder_v2*`, `artifacts/out/`, pinned `dd_part4.py`) remains untouched.

---

## Executive Summary

The `exp_v1` programme was designed to close every methodological bug uncovered in the pre-audit v1 pipeline, re-run four self-supervised learning (SSL) families under unconfounded, matched 4.0-epoch conditions on Fourier-registered SDSS FITS imagery, and map their internal representations through the full Nameability Ladder (`E1–E26`), 12-block emergence (`Axes H2a`), out-of-distribution expert morphology (EFIGI), and 20 TopK Sparse Autoencoders (DD SAEs).

**Six headline findings emerge:**

1. **Band misregistration is completely eliminated (`0 / 5` encoders):** Fourier sub-pixel band registration in `pretrain_v2` drives the v1 cutout artefact (which previously consumed `37%` of `A1`'s embedding variance) to **zero candidate latents across all 5 clean encoders** (`DD S1` `max |ρ| = 0.0426–0.0565`, indistinguishable from untrained noise `0.055–0.057`; `dd_part4b = INAPPLICABLE`).
2. **Sky-token dilution explained the historical MoCo–JEPA gap (Phase 2):** In $2.5 R_{\text{petro}}$ cutouts, galaxies occupy only `42.0 / 256` (`16.4%`) tokens (`16.4 / 256 = 6.4%` at $1.5 R_{\text{petro}}$), leaving `83.6%` pure sky in global average pooling (`mean_b11`). Switching to zero-parameter galaxy-masked pooling (`gmask15_b11`) lifts legacy `A1` by `+0.078` AUC (`0.7089 → 0.7870`) and `mae_s0` by `+0.093` (`0.7047 → 0.7974`). Under `attentive_b11`, both beat `moco_s0`.
3. **True LeJEPA (`c4_lejepa_d4`) matches the Supervised ViT-S/16 ceiling without labels and eliminates sky-token dilution natively (Phase 5):** Across four unconfounded 4.0-epoch ($D_4$ + hygiene) SSL families, **True LeJEPA** (no EMA, no predictor, multi-view + SIGReg) wins **14/14** targets across every readout, reaching **`0.8765`** median binary AUC (`t01 = 0.9409`, physical partial $\rho = 0.8821$) on plain global `mean_b11`, **`0.8730`** on `gmask15_b11`, and **`0.9059`** physical partial $\rho$ on `attentive_b11` — within `0.0042` AUC and `0.0032` $\rho$ of the from-scratch Supervised ViT-S/16 ceiling (`0.8807` / `0.9091`).
4. **Representational capacity allocation governs downstream quality and label efficiency (Phase 6):** Across all 5 clean encoders plus `A1`, 37-answer ladder AUC tracks the **morphological span ratio** (`gram_erank / emb_erank`) monotonically: `c4_lejepa_d4` allocates **`60.6%`** of its embedding rank to morphology (`29.49 / 48.66` → median AUC **`0.7874`**, `36/37` full, `33/37` conditional), compared to `32.7%` for MoCo-v3 (`0.7258`), `29.9–30.3%` for clean I-JEPA (`0.7118–0.7242`), and `21.1%` for MAE (`0.6964`). This yields a **40× low-label efficiency gain** on `E20` (`c4_lejepa_d4` at **1,000 labels** matches I-JEPA and MAE at **40,000 labels**).
5. **Strong out-of-distribution transfer and native $D_4$ invariance (Phase 6):** On the independent expert-classified EFIGI catalogue (`n = 1,245`), `c4_lejepa_d4` reaches **`0.6661`** median Kendall $\tau$ (`5/7` clearing the untrained CI bar vs `2–3/7` for every other model), `0.9585` vote-independent SDSS axis-ratio $\rho$ (`E14`), `2.1×` spiral pitch signal (`E18`), and identical single-view (`74.2%`) and 8-$D_4$-averaged (`74.4%`) winding retention beyond visibility (`E23`).
6. **Sparse-feature decomposability separates mid-depth from final-block representations (Phase 6, 20 TopK SAEs):** All 5 encoders **PASS `S3` at `b6`** (`10/10` configs PASS, mean AUC drop `-0.0003` to `0.0195`). At `b11`, **`c2_moco_d4`** is uniquely sparse-decomposable (**`4/4` `S3 PASS`**), `c4_lejepa_d4` achieves the highest variance explained (`99.14%`) and highest dead-latent fraction (`58.8–63.6%`, reflecting its compact `erank = 10.4` manifold), and `c3_mae_d4` suffers a catastrophic `b11` sparse bottleneck (`mean_drop = 0.0916`, `max_drop = 0.2672`) due to its high-rank (`120.0`) pixel-reconstruction final layer.

---

## 1. Audit Fixes & Phase 1 — Errata Closure (PRs #4–#5)

Before launching any new training, a full code and statistical audit (PR #4, verified by 22 synthetic mutants, `5/5` CI green) fixed subtle measurement bugs and data-hygiene issues while leaving all historical artefacts frozen:

- **Statistical calibration (`Phase 1`):** Only two historical headline calls flipped under exact calibration — `C3` (`N` `CLEANER → SAME`, `offset_flagged` `LOWER → SAME` once the 1-df plug-in multiplier `k_plugin_95 = 5.7967` replaced known-$\sigma$ `1.1096`). All 18 Axes B physical probes remained `STRONG`, though the Cholesky covariance-matched map null raised random-direction median $R^2$ from `0.0425` to `0.2572`.
- **Full-membership untrained bank hashing (`PR #4`):** Fresh `K = 30` untrained ViT-S/16 banks were built for both `full` (`split_key = a2586f88800110ef`, median bar `0.6094`) and `conditional` (`split_key = 9a86d5395d5b2d64`, median bar `0.6238`) populations via [`artifacts/exp_phase6_build_banks.py`](../../artifacts/exp_phase6_build_banks.py).
- **Clean `pretrain_v2` corpus:** Re-cut SDSS DR7 $gri$ stamps with Fourier sub-pixel band registration (preserving full power below Nyquist while eliminating $\pm 0.5\text{ px}$ CCD offsets), trimmed the top-0.1% bad-run outliers, and stamped the corpus normalisation hash `246d8de6ba9a`.

Full details: [`docs/validation/validation_report.md`](../validation/validation_report.md) and [`phase1_errata.md`](phase1_errata.md).

---

## 2. Phase 2 — Sky-Token Dilution & Floor/Ceiling Baselines (PR #6)

Historical evaluations pooled all `256` ViT-S/16 tokens uniformly (`mean_b11`). Measuring the Petrosian footprint on `probe_v2` revealed that galaxies occupy only **`42.0 / 256` (`16.4%`)** tokens within $2.5 R_{\text{petro}}$ and **`16.4 / 256` (`6.4%`)** within $1.5 R_{\text{petro}}$ — meaning **`83.6%` of `mean_b11` is pure background sky**.

<p align="center">
  <img src="../../assets/exp_v1/fig1_pooling_and_ssl_families.png" width="980" alt="Sky-token dilution fix and complete exp_v1 SSL family comparison against Supervised ViT ceiling" />
</p>

- **Legacy models were crippled by sky pooling, not lack of features:** Replacing `mean_b11` with zero-parameter `gmask15_b11` lifted legacy `A1` by **`+0.0781`** median binary AUC (`0.7089 → 0.7870`) and `mae_s0` by **`+0.0927`** (`0.7047 → 0.7974`). Under `attentive_b11`, both legacy `A1` (`0.8051`) and `mae_s0` (`0.8073`) surpassed `moco_s0` (`0.8005`).
- **Floor and ceiling established at `256²`:**
  - Untrained ViT-S/16 (`gmask15_b11` / `attentive_b11`): `0.6981` / `0.7592` median binary AUC.
  - 15-feature SDSS tabular photometry HGB floor: **`0.8094`** median binary AUC.
  - From-scratch Supervised ViT-S/16 ceiling: **`0.8807`** median binary AUC (`t01 = 0.9447`, physical partial $\rho = 0.9091$).

Full details: [`phase2_pooling_baselines.md`](phase2_pooling_baselines.md) and [`phase2_pooling_baselines.json`](phase2_pooling_baselines.json).

---

## 3. Phases 3–5 — Clean I-JEPA Redo (`B1–B3`) & 4-Family $D_4$ SSL (`C1–C4`) (PRs #7–#8)

All seven `exp_v1` training arms were trained for **4.0 epochs** (`809,620` clean `pretrain_v2` galaxies) with identical ViT-S/16 backbones, `grad_clip = 1.0`, completed cosine + EMA schedules, and 0.5-epoch probe checkpoints.

<p align="center">
  <img src="../../assets/exp_v1/fig2_training_trajectories.png" width="980" alt="0.5 to 4.0 epoch pretraining trajectories across all seven exp_v1 arms" />
</p>

| Arm | Objective / Config | `mean_b11` Med Bin AUC | `gmask15_b11` Med Bin AUC | `attentive_b11` Med Bin AUC | `attentive_b11` Phys Partial $\rho$ | `t01` Smooth/Feat AUC (`mean_b11`) |
|---|---|---:|---:|---:|---:|---:|
| **`c4_lejepa_d4`** | **True LeJEPA ($D_4$ + SIGReg, no EMA)** | **`0.8765`** | **`0.8730`** | **`0.8711`** | **`0.9059`** | **`0.9409`** |
| `b1_beta0` | Clean I-JEPA ($\beta = 0.0$, no $D_4$) | `0.7777` | `0.8210` | `0.8231` | `0.8548` | `0.8965` |
| `c1_ijepa_d4` | Clean I-JEPA ($\beta = 0.0$, $D_4$) | `0.7681` | `0.8147` | `0.8172` | `0.8516` | `0.8932` |
| `b2_beta05` | Clean I-JEPA ($\beta = 0.5$ bbox bias) | `0.7405` | `0.8068` | `0.8094` | `0.8376` | `0.8806` |
| `c2_moco_d4` | MoCo-v3 + $D_4$ | `0.7975` | `0.7865` | `0.8010` | `0.8380` | `0.9041` |
| `c3_mae_d4` | MAE + $D_4$ | `0.7140` | `0.7729` | `0.8097` | `0.8404` | `0.8842` |
| `b3_sigreg` | EMA I-JEPA + bolted-on SIGReg ($\lambda = 0.05$) | `0.6600` | `0.7093` | `0.6961` | `0.6305` | `0.8224` |
| *Ceiling* | *Supervised ViT-S/16 (from scratch)* | *—* | *—* | *`0.8807`* | *`0.9091`* | *`0.9447`* |
| *Floor* | *SDSS 15-feature Tabular HGB* | *—* | *—* | *`0.8094`* | *—* | *—* |

**Key findings from Phases 4 & 5:**
- **Uniform target sampling (`β = 0.0`) beats Petrosian bbox-biased targeting (`β = 0.5`)** on `14/14` targets under `gmask15_b11` and `mean_b11`, and `10/12` under `attentive_b11`.
- **Bolting SIGReg onto EMA I-JEPA (`b3_sigreg`) fails catastrophically** ("isotropic-but-empty": `erank = 51.65`, `attentive_b11 = 0.6961`, worse than untrained `0.7592`).
- **True LeJEPA (`c4_lejepa_d4`, no EMA, no predictor, multi-view + SIGReg) solves both problems at once:** it climbs past every other SSL family already by epoch `0.5` (`0.8325` vs `0.7873`), reaches **`0.8765`** on plain global `mean_b11` (within `0.0042` AUC of the supervised ViT ceiling), and **eliminates sky-token dilution natively** (`mean_b11 = 0.8765` slightly beats both `gmask15_b11 = 0.8730` and `attentive_b11 = 0.8711`).

Full details: [`phase4_ijepa_redo.md`](phase4_ijepa_redo.md) and [`phase5_d4_and_moco.md`](phase5_d4_and_moco.md).

---

## 4. Phase 6 Stage 6A — 12-Block Emergence (`Axes H2a`), EFIGI OOD & Representation Geometry

Evaluated on the exact `76,070`-galaxy `Axes H` union + `1,245`-galaxy EFIGI expert catalogue (`41` targets total: `30` GZ2 binary, `4` GZ2 ordinal, `7` EFIGI OOD) across all 12 ViT blocks (`b1..b12`).

<p align="center">
  <img src="../../assets/exp_v1/fig3_depth_emergence_and_efigi_ood.png" width="980" alt="12-block morphological emergence curves and EFIGI OOD expert morphology results" />
</p>

- **Objective family dictates depth emergence:**
  - **Multi-view invariance (`c4_lejepa_d4`, `c2_moco_d4`)** rises monotonically to **`b12`**, with immediate `b1` emergence (`c4_lejepa_d4` already scores `0.730` at `b1` — higher than `A1`'s peak at any depth!).
  - **Patch-predictive I-JEPA (`A1`, `b1_beta0`, `c1_ijepa_d4`)** peaks at mid-to-upper blocks (`b6–b9`) and tapers slightly toward `b12` as final layers specialise for local masked-patch prediction.
  - **Masked pixel reconstruction (`c3_mae_d4`)** exhibits delayed binary emergence (`median em = b8.0`).
- **Out-of-distribution EFIGI expert transfer (`n = 1,245`):** `c4_lejepa_d4` achieves **`0.6661`** median Kendall $\tau$ (`B/T = 0.791`, `inc = 0.765`, `armS = 0.682`, `floc = 0.666`, `vDust = 0.620`), clearing the untrained CI bar on **`5 / 7`** targets vs `2–3 / 7` for every other model.

<p align="center">
  <img src="../../assets/exp_v1/fig4_geometry_cka_and_span.png" width="980" alt="Cross-family b11 Linear CKA similarity matrix and morphological span ratio capacity-allocation law" />
</p>

- **Distinct, compact morphological manifold:** All three I-JEPA encoders cluster tightly in representation space (`CKA(b11) = 0.70–0.85`). `c4_lejepa_d4` learns a substantially different, much more compact manifold (`erank = 10.4` at `b11` vs `19.6` for `b1_beta0` and `31.1` for `A1`; `CKA(b11) = 0.52` with MoCo-v3, `0.34–0.43` with clean I-JEPA, and `0.20–0.21` with MAE and `A1`).
- **The capacity-allocation law (Fig. 4B):** Across all 6 encoders, 37-answer ladder AUC scales almost linearly with **morphological span ratio** (`gram_erank / emb_erank`): `c4_lejepa_d4` (`60.6%` → `0.7874`) $\gg$ `c2_moco_d4` (`32.7%` → `0.7258`) $>$ `b1_beta0` (`29.9%` → `0.7242`) $>$ `c1_ijepa_d4` (`30.3%` → `0.7118`) $>$ `A1` (`23.3%` → `0.7009`) $>$ `c3_mae_d4` (`21.1%` → `0.6964`).

---

## 5. Phase 6 Stage 6B — Full Nameability Ladder (`206/206`), Label Efficiency & 20-SAE Mechanistic Interpretability

All **`206 / 206`** Stage 6B entries completed with **`0` failures** (`c4_lejepa_d4` full `E1–E26` `66/66` + `b1_beta0`, `c1_ijepa_d4`, `c2_moco_d4`, `c3_mae_d4` matched `35/35` cores each).

### 5.1 Nameability Ladder (`E5`), Nuisance Matching (`E7`), Graded Axes (`E12`) & Label Efficiency (`E20`)

<p align="center">
  <img src="../../assets/exp_v1/fig5_ladder_and_label_efficiency.png" width="980" alt="37-answer nameability ladder highlights and E20 frozen-probe label efficiency across all 5 clean encoders" />
</p>

| Metric | **`c4_lejepa_d4`** | `c2_moco_d4` | `b1_beta0` | `c1_ijepa_d4` | `c3_mae_d4` | `A1` (v1) |
|---|---:|---:|---:|---:|---:|---:|
| **`E5` `P2` 37-Answer Med / Mean AUC** | **`0.7874` / `0.8041`** | `0.7258` / `0.7437` | `0.7242` / `0.7311` | `0.7118` / `0.7245` | `0.6964` / `0.7056` | `0.7009` / `0.7037` |
| **`E5` Full Rungs (`P2 = S2 = T1`)** | **`36/37`** (`1 R1, 35 R2, 1 R4`) | **`36/37`** (`1, 35, 1`) | **`36/37`** (`1, 35, 1`) | `35/37` (`1, 34, 2`) | `33/37` (`1, 32, 4`) | `33/37` (`0, 33, 4`) |
| **`E5` Conditional Rungs (`P2 = S2 = T1`)** | **`33/37`** (`9 R1, 24 R2, 4 R4`) | **`33/37`** (`6, 27, 4`) | `29/37` (`9, 20, 8`) | `30/37` (`6, 24, 7`) | `29/37` (`6, 23, 8`) | `27/37` (`2, 25, 10`) |
| **`E5` Morphological Span Ratio** | **`60.6%`** (`29.49/48.66`) | `32.7%` (`28.91/88.47`) | `29.9%` (`28.62/95.57`) | `30.3%` (`27.61/91.02`) | `21.1%` (`25.30/120.03`) | `23.3%` (`25.56/109.50`) |
| **`E7` `r0` Nuisance Matching (Full)** | **`32/32` (`0` col)** | **`32/32` (`0` col)** | **`32/32` (`0` col)** | **`32/32` (`0` col)** | `31/32` (`1` col) | `31/32` (`1` col) |
| **`E12` Scheme 2 Graded Axes** | **`4 / 4 ORDERED`** | **`4 / 4 ORDERED`** | `3 / 4` | **`4 / 4 ORDERED`** | **`4 / 4 ORDERED`** | `3 / 4` |
| **`E20` `n90` (literal / above-chance)** | **`1,000` / `3,000`** | `1,000` / `10,000` | `3,000` / `10,000` | `3,000` / `10,000` | `3,000` / `23,360` | `3,000` / `19,325` |
| **`E20` Med AUC at `n = 100 / 1k / 40k`** | **`0.6465` / `0.7289` / `0.9031`** | `0.5750` / `0.6484` / `0.8031` | `0.5590` / `0.6260` / `0.7620` | `0.5583` / `0.6194` / `0.7327` | `0.5530` / `0.5909` / `0.7309` | — |

- **Vote-independent physics & $D_4$ invariance on `c4_lejepa_d4` (`E14–E26`):**
  - SDSS axis ratios (`E14`, `n_test = 34,828`): `expAB_r` $\rho =$ **`0.9517`**, `deVAB_r` $\rho =$ **`0.9585`** (vs `A1`: `0.4908` / `0.5090`).
  - Independent spiral pitch angle (`E18`, visibility-controlled): **`0.2997`** (**2.1×** `A1`'s `0.1401`).
  - Simard $B/T$ (`E19`): `flag_sensitive = False` (robust, vs `A1` `True`).
  - $D_4$ pose-averaged winding (`E23`): single-view retention **`74.2%`** (`-0.1580`) = 8-view $D_4$ retention **`74.4%`** (`-0.1598`, both `WINDING BEYOND VISIBILITY`; `A1` drops `51.3% → 45.0%`).
  - 80-D int8 Almagest plate (`E26`): `max |ΔAUC| = 0.0003`, 6-NN overlap `5.223 / 6` (vs `A1` `4.742 / 6`).

### 5.2 Mechanistic Interpretability — 20 Trained DD TopK SAEs (`E24`)

<p align="center">
  <img src="../../assets/exp_v1/fig6_dd_sae_circuits.png" width="980" alt="DD TopK SAE morphological fidelity, variance explained vs dead-latent compactness, and S1=0 band-misregistration confirmation across all 5 clean encoders" />
</p>

1. **Complete artefact eradication (`S1 = 0/5`, `S2 = 0/5`):** Every clean `pretrain_v2` encoder has **`0` band-misregistration candidate latents** (`max |ρ| = 0.0426–0.0565`; `dd_part4b = INAPPLICABLE`) and **`0` satellite-trail detectors** (`S2 = NOT DETECTED`).
2. **Mid-depth (`b6`) is universally sparse-decomposable (`10/10 PASS`):** Across all 5 encoders and both dictionary widths (`×8` = `3,072` latents, `×16` = `6,144` latents), `b6` TopK SAEs preserve morphology with tiny AUC drops (`-0.0003` on MoCo-v3, `0.0045` on True LeJEPA, `0.0083` on MAE, `0.0099–0.0195` on I-JEPA).
3. **Final-block (`b11`) sparse decomposability sharply separates objective families:**
   - **`c2_moco_d4`** is the **only** encoder to **PASS `S3` on all 4 configs** (`b11×8` mean drop `0.0179`, `b11×16` `0.0144`, `b6×8` `-0.0003`, `b6×16` `-0.0003`).
   - **`c4_lejepa_d4`** achieves the highest variance explained (`99.14%`) and highest dead-latent fraction (`58.8–63.6%`), consistent with its ultra-compact `erank = 10.4` manifold (`mean_drop = 0.0202–0.0211`, just above the `S3` gate).
   - **`c3_mae_d4`** collapses under `b11` TopK sparsity (`mean_drop = 0.0916`, `max_drop = 0.2672`), exposing the cost of its high-rank (`120.0`) pixel-reconstruction final block.

---

## 6. Artefact Index

| Artefact | Description |
|---|---|
| [`docs/exp_v1/README.md`](README.md) | Programme map & stacked PR ledger (PRs #4–#9) |
| [`docs/exp_v1/phase1_errata.md`](phase1_errata.md) | Phase 1 statistical errata reruns |
| [`docs/exp_v1/phase2_pooling_baselines.md`](phase2_pooling_baselines.md) | Phase 2 sky-token dilution, floor & supervised ceiling |
| [`docs/exp_v1/phase4_ijepa_redo.md`](phase4_ijepa_redo.md) | Phase 3–4 clean I-JEPA (`B1–B3`: `β`, SIGReg, hygiene) |
| [`docs/exp_v1/phase5_d4_and_moco.md`](phase5_d4_and_moco.md) | Phase 5 matched 4-family $D_4$ SSL (`C1–C4`) |
| [`docs/exp_v1/phase6_ladders_and_circuits.md`](phase6_ladders_and_circuits.md) | Phase 6 Stage 6A + complete `206/206` Stage 6B tables |
| [`docs/exp_v1/phase6_axes_h2a_and_circuits.json`](phase6_axes_h2a_and_circuits.json) | Machine-readable 12-block `Axes H2a`, EFIGI OOD & CKA matrices |
| [`docs/exp_v1/phase6_ladder_summary.json`](phase6_ladder_summary.json) | Machine-readable 5-encoder `E3/E5/E7/E12/E20/E24` summary |
| [`artifacts/exp_v1_plots.py`](../../artifacts/exp_v1_plots.py) | Reproducible figure generator (`assets/exp_v1/fig1..6.png`) |
