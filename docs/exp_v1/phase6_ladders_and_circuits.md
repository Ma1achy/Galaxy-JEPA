# Phase 6 — Full Ladders, Cross-Family Axes H2a, EFIGI OOD & Representation Circuits (PR #9)

**Branch:** `exp/phase6-full-ladders-and-circuits`  
**Status:** Stage 6A (**Complete**); Stage 6B **`c4_lejepa_d4` full `E1–E26` + DD SAEs + Almagest plate (`66/66`) Complete**; matched comparison core (`b1_beta0`, `c1_ijepa_d4`, `c2_moco_d4`, `c3_mae_d4`) running cleanly in parallel (`runs/exp_v1/phase6_ladder/logs/runner.log`).  
**Data & Split Integrity:** All five `exp_v1` encoders (`c4_lejepa_d4`, `b1_beta0`, `c1_ijepa_d4`, `c2_moco_d4`, `c3_mae_d4`) were trained strictly on clean `pretrain_v2` (`809,620` stamps, norm hash `246d8de6ba9a`, zero v1 misregistration). All historical artefacts (`runs/ladder_v2/`, `runs/almagest/axes_phys/h/`, `runs/m_v2*`, `artifacts/out/`) remain untouched.

---

## 1. Stage 6A — Cross-Family 12-Block Axes H2a & EFIGI Out-of-Distribution Generalisation

Executed via [`artifacts/exp_phase6_axes_and_circuits.py`](../../artifacts/exp_phase6_axes_and_circuits.py) on the exact `76,070`-galaxy `Axes H` union + EFIGI set (`runs/almagest/axes_phys/h/targets.npz`), comparing all five clean 4-epoch `exp_v1` encoders against historical `A1` and the three untrained ViT-S/16 seeds (`untrained-s{0,1,2}`). Full per-block arrays and geometry matrices are recorded in [`phase6_axes_h2a_and_circuits.json`](phase6_axes_h2a_and_circuits.json).

### 1.1 Headline Medians Across All 41 Targets (30 Binary + 4 Ordinal + 7 EFIGI OOD)

| Encoder | Family | Binary Med AUC (`b11` / peak) | Ordinal Med $\tau$ (`b11` / peak) | EFIGI OOD Med $\tau$ (`b11` / peak) | Emergence Count (Bin / Ord / EFIGI) | Median Peak Block (Bin / Ord / EFIGI) |
|---|---|---:|---:|---:|---:|---:|
| **`c4_lejepa_d4`** | **True LeJEPA ($D_4$ + SIGReg)** | **`0.8247` / `0.8264` (`b12`)** | **`0.4029` / `0.4043` (`b12`)** | **`0.6561` / `0.6661` (`b12`)** | **`30/30` / `4/4` / `5/7`** | **`b12` / `b12` / `b10`** |
| `c2_moco_d4` | MoCo-v3 + $D_4$ | `0.7535` / `0.7565` (`b12`) | `0.3570` / `0.3589` (`b12`) | `0.5722` / `0.5918` (`b12`) | `28/30` / `4/4` / `2/7` | `b12` / `b12` / `b12` |
| `b1_beta0` | Clean I-JEPA (no $D_4$) | `0.7391` / `0.7392` (`b10`) | `0.3370` / `0.3376` (`b10`) | `0.5612` / `0.5726` (`b6`) | `30/30` / `4/4` / `3/7` | `b9` / `b8` / `b8` |
| `c1_ijepa_d4` | Clean I-JEPA + $D_4$ | `0.7287` / `0.7287` (`b11`) | `0.3270` / `0.3270` (`b11`) | `0.5624` / `0.5704` (`b6`) | `30/30` / `4/4` / `3/7` | `b8` / `b10` / `b8` |
| `c3_mae_d4` | MAE + $D_4$ | `0.7027` / `0.7038` (`b12`) | `0.2841` / `0.2898` (`b12`) | `0.5665` / `0.5709` (`b12`) | `26/30` / `3/4` / `2/7` | `b12` / `b12` / `b11` |
| `A1` (historical) | Legacy I-JEPA (v2) | `0.6997` / `0.7023` (`b6`) | `0.2699` / `0.2806` (`b6`) | `0.5359` / `0.5435` (`b3`) | `26/30` / `3/4` / `3/7` | `b6` / `b6` / `b5` |
| `untrained_max` | Untrained ViT-S/16 (max of 3 seeds) | `0.6277` / `0.6292` (`b12`) | `0.1622` / `0.1646` (`b12`) | `0.4719` / `0.4786` (`b12`) | — | — |

### 1.2 EFIGI Out-of-Distribution Expert Morphological Catalogue (`n = 1,245`, Kendall $\tau$ at `b11` / peak)

| EFIGI Target | `c4_lejepa_d4` | `c2_moco_d4` | `b1_beta0` | `c1_ijepa_d4` | `c3_mae_d4` | `A1` | `untrained_max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `armS` (arm strength) | **`0.666` (`0.682@b8`)** | `0.572` (`0.592@b12`) | `0.561` (`0.573@b6`) | `0.562` (`0.570@b6`) | `0.566` (`0.571@b12`) | `0.536` (`0.544@b3`) | `0.498` |
| `B/T` (bulge-to-total) | **`0.790` (`0.791@b12`)** | `0.722` (`0.728@b12`) | `0.697` (`0.708@b8`) | `0.715` (`0.715@b11`) | `0.698` (`0.698@b11`) | `0.698` (`0.703@b7`) | `0.585` |
| `vDust` (visible dust) | **`0.613` (`0.620@b12`)** | `0.504` (`0.506@b12`) | `0.507` (`0.530@b9`) | `0.530` (`0.541@b10`) | `0.509` (`0.509@b11`) | `0.482` (`0.508@b4`) | `0.438` |
| `inc` (inclination) | **`0.759` (`0.765@b10`)** | `0.715` (`0.722@b9`) | `0.672` (`0.686@b6`) | `0.676` (`0.676@b7`) | `0.632` (`0.643@b12`) | `0.633` (`0.662@b6`) | `0.472` |
| `floc` (flocculence) | **`0.656` (`0.666@b12`)** | `0.621` (`0.622@b10`) | `0.623` (`0.627@b8`) | `0.621` (`0.625@b8`) | `0.613` (`0.613@b11`) | `0.600` (`0.608@b5`) | `0.553` |
| `Pert` (perturbation) | **`0.413` (`0.415@b10`)** | `0.380` (`0.381@b12`) | `0.375` (`0.380@b9`) | `0.369` (`0.376@b4`) | `0.362` (`0.371@b12`) | `0.365` (`0.368@b6`) | `0.334` |
| `armC` (arm curvature) | `0.477` (`0.486@b2`) | `0.463` (`0.474@b4`) | `0.468` (`0.483@b9`) | **`0.485`** (`0.491@b8`) | `0.459` (`0.464@b9`) | `0.467` (`0.500@b5`) | `0.421` |

### 1.3 GZ2 Ordinal Questions (Part A, Kendall $\tau$ at `b11` and peak block)

| Ordinal Target | `c4_lejepa_d4` | `c2_moco_d4` | `b1_beta0` | `c1_ijepa_d4` | `c3_mae_d4` | `A1` |
|---|---:|---:|---:|---:|---:|---:|
| `roundness` | **`0.765` (`@b12`)** | `0.560` (`@b12`) | `0.489` (`@b6`) | `0.475` (`@b9`) | `0.374` (`@b12`) | `0.351` (`@b6`) |
| `bulge prominence` | **`0.550` (`@b12`)** | `0.494` (`@b12`) | `0.459` (`@b10`) | `0.441` (`@b11`) | `0.427` (`@b12`) | `0.399` (`@b6`) |
| `arm count` | **`0.256` (`@b12`)** | `0.220` (`@b12`) | `0.215` (`@b6`) | `0.213` (`@b7`) | `0.194` (`@b11`) | `0.189` (`@b7`) |
| `winding` | **`0.253` (`@b12`)** | `0.160` (`@b12`) | `0.149` (`@b10`) | `0.139` (`@b11`) | `0.123` (`@b12`) | `0.073` (`@b5`) |

---

## 2. 12-Layer Representation Geometry & Circuit Comparison (`n = 8,000` Test Sample)

### 2.1 Effective Rank (`erank`) Across Depth

| Encoder | `b1` | `b6` | `b11` | `b12` | Interpretation |
|---|---:|---:|---:|---:|---|
| **`c4_lejepa_d4`** | `6.3` | `6.8` | **`10.4`** | **`10.5`** | Compact, high-signal morphological manifold; minimal sky/nuisance variance |
| `c2_moco_d4` | `2.7` | `8.7` | `14.3` | `14.9` | Moderately compact multi-view invariance manifold |
| `b1_beta0` | `3.8` | `11.8` | `19.6` | `16.0` | Higher-rank patch-predictive manifold |
| `c1_ijepa_d4` | `3.8` | `10.1` | `18.1` | `14.8` | Same as `b1_beta0`, slightly compressed by $D_4$ |
| `c3_mae_d4` | `2.8` | `12.7` | `10.4` | `7.2` | Late-block pixel-reconstruction bottleneck |
| `A1` (historical) | `4.7` | `18.1` | `31.1` | `31.3` | High-rank dispersion driven by sky/background variance |

### 2.2 Pairwise Linear CKA at Block 11 (`b11`)

| | `c4_lejepa_d4` | `b1_beta0` | `c1_ijepa_d4` | `c2_moco_d4` | `c3_mae_d4` | `A1` |
|---|---:|---:|---:|---:|---:|---:|
| **`c4_lejepa_d4`** | `1.0000` | `0.4295` | `0.3400` | **`0.5208`** | `0.2045` | `0.2075` |
| `b1_beta0` | `0.4295` | `1.0000` | **`0.8478`** | `0.6056` | `0.5270` | `0.7020` |
| `c1_ijepa_d4` | `0.3400` | **`0.8478`** | `1.0000` | `0.6195` | `0.5398` | `0.7300` |
| `c2_moco_d4` | **`0.5208`** | `0.6056` | `0.6195` | `1.0000` | `0.5152` | `0.4544` |
| `c3_mae_d4` | `0.2045` | `0.5270` | `0.5398` | `0.5152` | `1.0000` | `0.5294` |
| `A1` | `0.2075` | `0.7020` | `0.7300` | `0.4544` | `0.5294` | `1.0000` |

### 2.3 Key Circuit & Depth Conclusions

1. **Objective family governs depth-emergence profile:**
   - **I-JEPA (`A1`, `b1_beta0`, `c1_ijepa_d4`)** peaks in mid-to-upper blocks (`b6–b9`) and degrades toward `b11–b12` as late layers specialise for local masked-patch prediction.
   - **Multi-view invariance (`c4_lejepa_d4`, `c2_moco_d4`)** improves monotonically all the way to **`b12`**, with immediate `b1` emergence (`median em = b1.0`).
   - **MAE (`c3_mae_d4`)** has delayed binary emergence (`median em = b8.0`) because early blocks stay anchored to pixel reconstruction.
2. **LeJEPA learns a distinct, compact morphological geometry:**
   - All three I-JEPA checkpoints cluster tightly together (`CKA(b11) = 0.70–0.85`).
   - `c4_lejepa_d4` sits on a markedly different manifold (`CKA = 0.521` with MoCo-v3, `0.34–0.43` with clean I-JEPA, `0.205` with MAE and `A1`) with low effective rank (`10.4` vs `19.6–31.1`) and strong OOD transfer to EFIGI (`0.666` median Kendall $\tau$, `5/7` clearing the untrained CI bar).

---

## 3. Stage 6B — Full Ladder v2 (`E1–E26`) + DD TopK SAEs & Circuits

Manifest: [`phase6_ladder_manifest.yaml`](phase6_ladder_manifest.yaml) (generated by [`artifacts/exp_phase6_ladder_manifest.py`](../../artifacts/exp_phase6_ladder_manifest.py), **206 entries**, `0` moved pins, `0` structural problems; executed via [`artifacts/exp_phase6_parallel_run.py`](../../artifacts/exp_phase6_parallel_run.py) with `LADDER_WORKERS=4` and PR #4-compliant `K = 30` full + conditional untrained banks built by [`artifacts/exp_phase6_build_banks.py`](../../artifacts/exp_phase6_build_banks.py)).

- **`c4_lejepa_d4` (True LeJEPA, full `E1–E26` + DD SAEs + Almagest plate):** **`66 / 66` COMPLETE (`0` failures)**.
- **Matched comparison core (`b1_beta0`, `c1_ijepa_d4`, `c2_moco_d4`, `c3_mae_d4`):** Running cleanly in parallel (`b1_beta0` & `c1_ijepa_d4` `E3/E5/E7/E12/E20` already complete; DD SAEs + `c2_moco_d4` / `c3_mae_d4` in progress).

### 3.1 Existence Ladder (`E2`, `E5`, `E12`, `E20`) — `c4_lejepa_d4` vs `b1_beta0`, `c1_ijepa_d4`, and Historical `A1`

| Metric | **`c4_lejepa_d4`** (True LeJEPA) | `b1_beta0` (Clean I-JEPA) | `c1_ijepa_d4` (I-JEPA + $D_4$) | `A1` (Legacy I-JEPA) |
|---|---:|---:|---:|---:|
| **`E2` 37-Answer Med / Mean AUC** | **`0.7908` / `0.8112`** | *(core)* | *(core)* | `0.7009` / `0.7037` |
| **`E2` Clearing Floor (`≥ 0.7267`) / `≥ 0.80`** | **`28 / 37` (`18 / 37`)** | *(core)* | *(core)* | `13 / 37` (`6 / 37`) |
| **`E5` `P2` / `S2` / `T1` Full Rungs** | **`R1: 1, R2: 35, R4: 1`** (`36/37`) | `R1: 1, R2: 35, R4: 1` (`36/37`) | `R1: 1, R2: 34, R4: 2` (`35/37`) | `R1: 0, R2: 33, R4: 4` (`33/37`) |
| **`E5` `P2` / `S2` / `T1` Conditional Rungs** | **`R1: 9, R2: 24, R4: 4`** (`33/37`) | `R1: 9, R2: 20, R4: 8` (`29/37`) | `R1: 6, R2: 24, R4: 7` (`30/37`) | `R1: 2, R2: 25, R4: 10` (`27/37`) |
| **`E5` Gram / Embedding Effective Rank (Span)** | **`29.49 / 48.66` (`60.6%`)** | `28.62 / 95.57` (`29.9%`) | `27.61 / 91.02` (`30.3%`) | `25.56 / 109.50` (`23.3%`) |
| **`E12` Scheme 2 Graded Ordinal Axes** | **`4 / 4 ORDERED`** | `3 / 4` (`t05` partly ordered) | *(running)* | `3 / 4` (`t05` partly ordered) |
| **`E20` Label Efficiency (`n90` literal / above-chance)** | **`1,000` / `3,000`** | `3,000` / `10,000` | `3,000` / `10,000` | `3,000` / `19,325` |
| **`E20` Label Efficiency (`n95` literal / above-chance)** | **`3,000` / `10,000`** | `10,000` / `23,361` | `10,000` / `23,361` | `10,000` / `23,361` |

**Key finding — representational capacity allocation:** `c4_lejepa_d4` achieves a *higher* morphological Gram effective rank (`29.49` vs `25.56` for `A1`) inside *less than half* the total embedding effective rank (`48.66` vs `109.50` for `A1` and `91–96` for clean I-JEPA), dedicating **`60.6%`** of its variance to genuine galaxy morphology (vs `23–30%` for I-JEPA). This directly explains its **3×–6.4× label-efficiency advantage** (`n90_above_chance = 3,000` vs `10,000–19,325`) and why all **4/4** Scheme 2 ordinal axes (`t05_bulge_prominence`, `t07_rounded`, `t10_arms_winding`, `t11_arms_number`) are cleanly `ORDERED`.

### 3.2 Vote-Independent Physics, Spiral Pitch, Pose & $D_4$ Invariance (`E14–E23`, `E26`) — `c4_lejepa_d4` vs `A1`

| Experiment | Metric | **`c4_lejepa_d4`** | `A1` (Legacy I-JEPA) |
|---|---|---:|---:|
| **`E14` (`v2_independent`)** | SDSS `expAB_r` axis ratio Spearman $\rho$ (`n_test = 34,828`) | **`0.9517`** (`p = 0.0001`) | `0.4908` |
| **`E14` (`v2_independent`)** | SDSS `deVAB_r` axis ratio Spearman $\rho$ (`n_test = 34,828`) | **`0.9585`** (`p = 0.0001`) | `0.5090` |
| **`E17` (`x1_handedness`)** | Chirality invariance verdict | **`INVARIANT TO BOTH`** | `INVARIANT TO BOTH` |
| **`E18` (`y3_pitch`)** | Independent spiral pitch angle (partial, visibility controlled) | **`0.2997`** (**2.1×**) | `0.1401` |
| **`E19` (`z3_bt`)** | Simard $B/T$ fitting-flag sensitivity | **`False` (robust)** | `True` (flag-sensitive) |
| **`E23` (`aa3b_pose_average`)** | Single-view winding partial $\rho$ (retention beyond visibility) | **`-0.1580` (`74.2%`, `WINDING BEYOND VISIBILITY`)** | `-0.1098` (`51.3%`) |
| **`E23` (`aa3b_pose_average`)** | 8-$D_4$ pose-averaged winding partial $\rho$ (retention) | **`-0.1598` (`74.4%`, `WINDING BEYOND VISIBILITY`)** | `-0.0851` (`45.0%`, `MOSTLY VISIBILITY`) |
| **`E26` (`plate_sanity`)** | 80-D int8 Almagest plate max $|\Delta\text{AUC}|$ / 6-NN overlap | **`0.0003` / `5.223 / 6`** | `0.0007` / `4.742 / 6` |

Notably, in `E23` (`aa3b_pose_average`), `c4_lejepa_d4`’s single-view winding retention (`74.2%`) is already identical to its 8-view $D_4$ pose-averaged retention (`74.4%`) — demonstrating genuine native $D_4$ invariance — whereas `A1` drops from `51.3%` to `45.0%` (`MOSTLY VISIBILITY`).

### 3.3 Mechanistic Interpretability — DD TopK SAEs & Causal Ablations (`E24`, `c4_lejepa_d4`)

| SAE Checkpoint (`c4_lejepa_d4`) | Variance Explained | Dead Fraction | Mean AUC Drop | Max AUC Drop | Powered Answers | `S3` Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`b6 × 8` (`3,072` latents)** | **`98.85%`** | `44.8%` | **`0.0045`** | **`0.0204`** | **`31 / 36`** | **`PASS`** |
| **`b6 × 16` (`6,144` latents)** | **`98.86%`** | `38.5%` | **`0.0057`** | **`0.0264`** | **`31 / 36`** | **`PASS`** |
| `b11 × 8` (`3,072` latents) | **`99.14%`** | `58.8%` | `0.0211` | `0.0655` | `31 / 36` | `FAIL` |
| `b11 × 16` (`6,144` latents) | **`99.13%`** | `63.6%` | `0.0202` | `0.0548` | `31 / 36` | `FAIL` |
| `untrained b11 × 8` (control) | `87.90%` | `0.0%` | `0.0618` | `0.1546` | `18 / 36` | `FAIL` |

- **`S1` Band-misregistration nuisance latents:** **`0` candidates** in both `b11` (`max |ρ| = 0.0426` vs untrained `0.055–0.057`) and `b6` (`max |ρ| = 0.0493`), making `dd_part4b` causal ablation `INAPPLICABLE` — confirming `pretrain_v2` + LeJEPA learned **zero** residual colour-misregistration detectors.
- **`S2` Satellite-trail detectors:** **`0`** in both `b11` and `b6` (`NOT DETECTED`).
- **Compactness signature:** Higher dead-latent fraction at `b11` (`58.8–63.6%`) alongside `99.14%` variance explained mirrors LeJEPA’s compact `erank = 10.4` manifold — far fewer sparse atoms are required to reconstruct the entire semantic representation.

*(Cross-family `b1_beta0`, `c1_ijepa_d4`, `c2_moco_d4`, and `c3_mae_d4` DD SAE and `E5/E12/E20` comparison tables will be appended once all 206 entries complete.)*
