# Phase 5 — $D_4$ Augmentation, True LeJEPA & Unconfounded 4-Family SSL Comparison (PR #8)

**Branch / PR:** `exp/phase5-d4-and-moco` (PR #8, stacked on `exp/phase3-4-ijepa-redo`)  
**Status:** **COMPLETE** — All four matched ViT-S/16 SSL arms (`c1_ijepa_d4`, `c2_moco_d4`, `c3_mae_d4`, `c4_lejepa_d4`) completed 4.0 epochs (`101,200` steps) cleanly on `pretrain_v2` / `probe_v2` (`246d8de6ba9a`) with full 8-point trajectories and final `attentive_b11` probes.

---

## 1. Experimental Protocol (Unconfounded 4-Family Comparison)

All four Phase 5 arms share the exact post-audit `pretrain_v2` / `probe_v2` recipe established in Phases 3–4 (driver: [artifacts/exp_phase5_ssl.py](../../artifacts/exp_phase5_ssl.py), pinned to `configs/pretrain_v2.yaml` / norm hash `246d8de6ba9a`):

- **Identical backbone & data:** ViT-S/16 at native `256×256` (`256` tokens), identical `seed_init = 0`, identical clean `pretrain_v2` corpus (`809,620` train stamps after deterministic `0.10%` / `871`-stamp extreme-energy bad-run trim), identical batch order, `grad_clip = 1.0`, MPS `bf16` autocast, and completed 4.0-epoch (`101,200`-step) cosine schedule.
- **Deterministic per-step $D_4$ augmentation:** Applied uniformly across all four arms (exact 8-element dihedral group of 90° rotations and flips, zero interpolation blur).
- **Four SSL families:**
  1. **`c1_ijepa_d4`** — Corrected independent-block I-JEPA ($\beta = 0.0$, $\lambda_{\text{SIGReg}} = 0.0$) + $D_4$ (direct paired $D_4$ ablation against Phase 4's no-$D_4$ `b1_beta0`).
  2. **`c2_moco_d4`** — Matched MoCo v2/v3 + $D_4$.
  3. **`c3_mae_d4`** — Matched MAE (75% mask, norm-pix) + $D_4$.
  4. **`c4_lejepa_d4`** — **True LeJEPA** (`src/galaxy_jepa/objectives/lejepa.py`: **no EMA, no predictor**, 2 global + 2 local $D_4$ views + exact Epps–Pulley SIGReg, direct paired comparison against Phase 4's failed `b3_sigreg` EMA+SIGReg hybrid).

---

## 2. Headline Ep-4.0 Comparison Across All SSL Families, Floor & Ceiling

| Model | Horizon | $D_4$ | `mean_b11` med AUC (`phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) | `attentive_b11` med AUC (`t01` / `phys ρ`) | `erank` |
|---|---:|:---:|---:|---:|---:|---:|
| `untrained_s0` *(Phase 2 ref)* | 0 ep | — | `0.6270` (`0.3925`) | `0.6981` (`0.8662` / `0.6558`) | `0.7592` (`0.8371` / `0.7433`) | — |
| Tabular SDSS HGB *(15 feat floor)* | — | — | — | `0.8094` (`0.9293` / `0.8943`) | — | — |
| `b3_sigreg` *(EMA I-JEPA + SIGReg)* | 4.0 ep | No | `0.6602` (`0.4057`) | `0.7093` (`0.8656` / `0.6591`) | `0.6961` (`0.8670` / `0.6785`) | `51.65` |
| `c3_mae_d4` *(MAE + $D_4$)* | 4.0 ep | Yes | `0.7142` (`0.6599`) | `0.7729` (`0.8990` / `0.7442`) | `0.8097` (`0.8960` / `0.8254`) | `27.10` |
| `c2_moco_d4` *(MoCo + $D_4$)* | 4.0 ep | Yes | `0.7973` (`0.7568`) | `0.7865` (`0.9063` / `0.7751`) | `0.8010` (`0.9042` / `0.8383`) | `30.90` |
| `c1_ijepa_d4` *(Clean I-JEPA + $D_4$)* | 4.0 ep | Yes | `0.7680` (`0.6626`) | `0.8147` (`0.9092` / `0.7713`) | `0.7722` (`0.8984` / `0.8481`) | `37.53` |
| `b1_beta0` *(Clean I-JEPA, no $D_4$)* | 4.0 ep | No | `0.7777` (`0.6927`) | `0.8210` (`0.9109` / `0.7805`) | `0.8231` (`0.9084` / `0.8548`) | `38.60` |
| **`c4_lejepa_d4` (True LeJEPA + $D_4$)** | **4.0 ep** | **Yes** | **`0.8765`** (**`0.8821`**) | **`0.8730`** (**`0.9390`** / **`0.8798`**) | **`0.8707`** (**`0.9359`** / **`0.9059`**) | **`34.11`** |
| *Supervised ViT-S/16 ceiling (Phase 2)* | — | — | — | — | *`0.8807` (`0.9447` / `0.9091`)* | — |

---

## 3. Full 0.5-Epoch Trajectories (Arms C1–C4)

### Arm C4 — True LeJEPA + $D_4$ (`c4_lejepa_d4`, `config_hash = 395b5e8c075dc8e1...`)
- **Artefact:** [c4_lejepa_d4_trajectory.json](c4_lejepa_d4_trajectory.json) · **Checkpoint:** `runs/exp_v1/c4_lejepa_d4/encoder.pt`

| Epoch | Step | `loss_200` (`pred` / `sigreg`) | `erank` | `mean_b11` med AUC (`t01` / `phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) |
|---:|---:|---:|---:|---:|---:|
| `0.5` | `12,650` | `0.1035` (`0.0233` / `1.626`) | `24.38` | `0.8274` (`0.9125` / `0.8177`) | `0.8333` (`0.9161` / `0.8205`) |
| `1.0` | `25,300` | `0.0869` (`0.0166` / `1.423`) | `28.81` | `0.8533` (`0.9246` / `0.8529`) | `0.8528` (`0.9252` / `0.8577`) |
| `1.5` | `37,950` | `0.0812` (`0.0156` / `1.328`) | `31.08` | `0.8625` (`0.9312` / `0.8653`) | `0.8594` (`0.9312` / `0.8692`) |
| `2.0` | `50,600` | `0.0773` (`0.0139` / `1.281`) | `32.55` | `0.8660` (`0.9346` / `0.8730`) | `0.8637` (`0.9340` / `0.8738`) |
| `2.5` | `63,250` | `0.0758` (`0.0135` / `1.260`) | `33.11` | `0.8711` (`0.9371` / `0.8779`) | `0.8678` (`0.9358` / `0.8773`) |
| `3.0` | `75,900` | `0.0722` (`0.0114` / `1.228`) | `33.96` | `0.8753` (`0.9397` / `0.8800`) | `0.8720` (`0.9377` / `0.8786`) |
| `3.5` | `88,550` | `0.0734` (`0.0124` / `1.232`) | `34.02` | `0.8763` (`0.9407` / `0.8818`) | `0.8729` (`0.9390` / `0.8796`) |
| **`4.0`** | **`101,200`** | **`0.0727`** (`0.0125` / `1.217`) | **`34.11`** | **`0.8765`** (`0.9409` / **`0.8821`**) | **`0.8730`** (`0.9390` / **`0.8798`**) |

### Arm C1 — Clean I-JEPA + $D_4$ (`c1_ijepa_d4`, `config_hash = cf96d05093191a7c...`)
- **Artefact:** [c1_ijepa_d4_trajectory.json](c1_ijepa_d4_trajectory.json) · **Checkpoint:** `runs/exp_v1/c1_ijepa_d4/encoder.pt`

| Epoch | Step | `loss_200` | `erank` | `mean_b11` med AUC (`t01` / `phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) |
|---:|---:|---:|---:|---:|---:|
| `0.5` | `12,650` | `0.2244` | `20.36` | `0.7617` (`0.8840` / `0.6174`) | `0.7796` (`0.8998` / `0.7333`) |
| `1.0` | `25,300` | `0.1737` | `28.02` | `0.7814` (`0.8914` / `0.6771`) | `0.8137` (`0.9042` / `0.7573`) |
| `1.5` | `37,950` | `0.1505` | `29.74` | `0.7837` (`0.8988` / `0.7000`) | `0.8208` (`0.9078` / `0.7781`) |
| `2.0` | `50,600` | `0.1540` | `33.29` | `0.7708` (`0.8937` / `0.6628`) | `0.8128` (`0.9089` / `0.7619`) |
| `2.5` | `63,250` | `0.1522` | `35.65` | `0.7663` (`0.8939` / `0.6631`) | `0.8120` (`0.9084` / `0.7703`) |
| `3.0` | `75,900` | `0.1538` | `37.50` | `0.7662` (`0.8924` / `0.6595`) | `0.8137` (`0.9089` / `0.7712`) |
| `3.5` | `88,550` | `0.1478` | `37.60` | `0.7678` (`0.8933` / `0.6613`) | `0.8146` (`0.9089` / `0.7712`) |
| **`4.0`** | **`101,200`** | **`0.1466`** | **`37.53`** | **`0.7680`** (`0.8938` / **`0.6626`**) | **`0.8147`** (`0.9092` / **`0.7713`**) |

### Arm C2 — Matched MoCo + $D_4$ (`c2_moco_d4`, `config_hash = 8f200482293a79bc...`)
- **Artefact:** [c2_moco_d4_trajectory.json](c2_moco_d4_trajectory.json) · **Checkpoint:** `runs/exp_v1/c2_moco_d4/encoder.pt`

| Epoch | Step | `loss_200` | `erank` | `mean_b11` med AUC (`t01` / `phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) |
|---:|---:|---:|---:|---:|---:|
| `0.5` | `12,650` | `6.7791` | `22.17` | `0.7621` (`0.8963` / `0.7107`) | `0.7543` (`0.8980` / `0.7380`) |
| `1.0` | `25,300` | `6.4995` | `26.24` | `0.7840` (`0.9028` / `0.7378`) | `0.7713` (`0.9029` / `0.7579`) |
| `1.5` | `37,950` | `6.3975` | `28.22` | `0.7911` (`0.9044` / `0.7453`) | `0.7782` (`0.9046` / `0.7659`) |
| `2.0` | `50,600` | `6.3509` | `29.35` | `0.7940` (`0.9049` / `0.7505`) | `0.7821` (`0.9054` / `0.7707`) |
| `2.5` | `63,250` | `6.3198` | `30.09` | `0.7961` (`0.9054` / `0.7546`) | `0.7848` (`0.9060` / `0.7735`) |
| `3.0` | `75,900` | `6.3015` | `30.42` | `0.7965` (`0.9055` / `0.7553`) | `0.7855` (`0.9062` / `0.7742`) |
| `3.5` | `88,550` | `6.3005` | `30.74` | `0.7973` (`0.9056` / `0.7568`) | `0.7865` (`0.9063` / `0.7752`) |
| **`4.0`** | **`101,200`** | **`6.2938`** | **`30.90`** | **`0.7973`** (`0.9056` / **`0.7568`**) | **`0.7865`** (`0.9063` / **`0.7751`**) |

### Arm C3 — Matched MAE + $D_4$ (`c3_mae_d4`, `config_hash = 3af319bbba216635...`)
- **Artefact:** [c3_mae_d4_trajectory.json](c3_mae_d4_trajectory.json) · **Checkpoint:** `runs/exp_v1/c3_mae_d4/encoder.pt`

| Epoch | Step | `loss_200` | `erank` | `mean_b11` med AUC (`t01` / `phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) |
|---:|---:|---:|---:|---:|---:|
| `0.5` | `12,650` | `0.9539` | `23.87` | `0.6999` (`0.8746` / `0.6327`) | `0.7190` (`0.8834` / `0.6998`) |
| `1.0` | `25,300` | `0.9449` | `25.06` | `0.7083` (`0.8817` / `0.6543`) | `0.7411` (`0.8899` / `0.7205`) |
| `1.5` | `37,950` | `0.9451` | `26.13` | `0.7148` (`0.8840` / `0.6622`) | `0.7545` (`0.8937` / `0.7315`) |
| `2.0` | `50,600` | `0.9405` | `26.72` | `0.7169` (`0.8853` / `0.6643`) | `0.7642` (`0.8965` / `0.7367`) |
| `2.5` | `63,250` | `0.9421` | `27.03` | `0.7146` (`0.8865` / `0.6584`) | `0.7698` (`0.8979` / `0.7410`) |
| `3.0` | `75,900` | `0.9433` | `27.01` | `0.7148` (`0.8870` / `0.6615`) | `0.7716` (`0.8988` / `0.7430`) |
| `3.5` | `88,550` | `0.9419` | `27.16` | `0.7143` (`0.8873` / `0.6592`) | `0.7728` (`0.8990` / `0.7440`) |
| **`4.0`** | **`101,200`** | **`0.9416`** | **`27.10`** | **`0.7142`** (`0.8872` / **`0.6599`**) | **`0.7729`** (`0.8990` / **`0.7442`**) |

---

## 4. Per-Target Ep-4.0 Breakdown (Best Readout Highlighted; `mean_b11 / gmask15_b11 / attentive_b11`)

### Binary Morphology Targets (ROC-AUC)

| Target | `b1_beta0` (I-JEPA) | `c1_ijepa_d4` | `c2_moco_d4` | `c3_mae_d4` | **`c4_lejepa_d4` (True LeJEPA)** |
|---|---:|---:|---:|---:|---:|
| `t01_smooth_or_features` | `0.8980 / 0.9109 / 0.9084` | `0.8938 / 0.9092 / 0.8984` | `0.9056 / 0.9063 / 0.9042` | `0.8872 / 0.8990 / 0.8960` | **`0.9409`** / `0.9390 / 0.9359` |
| `t02_edgeon` | `0.8553 / 0.9155 / 0.9276` | `0.8543 / 0.9136 / 0.9324` | `0.9061 / 0.9011 / 0.9162` | `0.8029 / 0.8829 / 0.9237` | **`0.9487`** / `0.9475 / 0.9470` |
| `t03_bar` | `0.6872 / 0.7171 / 0.6823` | `0.6800 / 0.7105 / 0.6638` | `0.6793 / 0.6857 / 0.6950` | `0.6477 / 0.6769 / 0.6209` | **`0.8039`** / `0.8004 / 0.8038` |
| `t04_spiral` | `0.8260 / 0.8357 / 0.8342` | `0.8239 / 0.8344 / 0.8398` | `0.8255 / 0.8274 / 0.8263` | `0.8128 / 0.8210 / 0.8308` | **`0.8515`** / `0.8490 / 0.8446` |
| `t06_odd` | `0.7442 / 0.8064 / 0.8119` | `0.7327 / 0.7950 / 0.7046` | `0.7691 / 0.7606 / 0.7757` | `0.6987 / 0.7666 / 0.7887` | **`0.9016`** / `0.8969 / 0.8968` |
| `t07_rounded` | `0.8112 / 0.8574 / 0.8509` | `0.8034 / 0.8534 / 0.8594` | `0.8389 / 0.8125 / 0.9006` | `0.7296 / 0.7793 / 0.8635` | **`0.9575`** / `0.9563 / 0.9510` |
| `t08_merger` | `0.6696 / 0.6978 / 0.6542` | `0.6698 / 0.6991 / 0.7010` | `0.6883 / 0.6810 / 0.6756` | `0.6543 / 0.6846 / 0.6724` | **`0.7296`** / `0.7237 / 0.7042` |
| `t10_arms_winding_tight` | `0.6116 / 0.6247 / 0.6169` | `0.6093 / 0.6236 / 0.6096` | `0.6125 / 0.6028 / 0.6109` | `0.6000 / 0.6095 / 0.5866` | **`0.6873`** / `0.6812 / 0.6715` |

### Continuous Physical Targets (Partial Spearman $\rho$)

| Target | `b1_beta0` (I-JEPA) | `c1_ijepa_d4` | `c2_moco_d4` | `c3_mae_d4` | **`c4_lejepa_d4` (True LeJEPA)** |
|---|---:|---:|---:|---:|---:|
| `Simard B/T r` | `0.6816 / 0.7835 / 0.8144` | `0.6501 / 0.7768 / 0.8224` | `0.7592 / 0.7716 / 0.7615` | `0.6414 / 0.7458 / 0.7660` | `0.8599 / 0.8594` / **`0.8639`** |
| `Simard disc inclination` | `0.6683 / 0.7696 / 0.8398` | `0.6477 / 0.7592 / 0.8233` | `0.7424 / 0.7124 / 0.8340` | `0.5063 / 0.6423 / 0.7924` | **`0.9156`** / `0.9095 / 0.9117` |
| `concentration R90/R50` | `0.7675 / 0.8428 / 0.8698` | `0.7389 / 0.8322 / 0.8730` | `0.8206 / 0.8384 / 0.8425` | `0.7313 / 0.8112 / 0.8585` | `0.9131` / **`0.9203`** / `0.9150` |
| `g-r, k-corrected z=0` | `0.7568 / 0.8443 / 0.8935` | `0.7219 / 0.8251 / 0.8931` | `0.8321 / 0.8419 / 0.8542` | `0.7174 / 0.8207 / 0.8977` | **`0.9043`** / `0.9001 / 0.9001` |
| `statmorph gini` | `0.7038 / 0.7775 / —` | `0.6751 / 0.7659 / —` | `0.7545 / 0.7787 / —` | `0.6784 / 0.7427 / —` | `0.8555` / **`0.8571`** / `—` |
| `statmorph asymmetry` | `0.4607 / 0.4640 / —` | `0.4336 / 0.4378 / —` | `0.4216 / 0.4013 / —` | `0.4126 / 0.4272 / —` | **`0.5840`** / `0.5384 / —` |

---

## 5. Key Scientific Takeaways

1. **True LeJEPA (`c4_lejepa_d4`) is a decisive breakthrough, winning 14/14 targets (8/8 binary + 6/6 physical) across all readouts:**
   - Reaches **`0.8765`** median binary AUC (`t01 = 0.9409`) on zero-parameter **`mean_b11`** and **`0.9059`** physical partial $\rho$ on **`attentive_b11`** — within **`0.0042` AUC** and **`0.0032` $\rho$** of the from-scratch Supervised ViT-S/16 ceiling (`0.8807` / `0.9091`), and `+5.3` to `+7.5` AUC above every other SSL family (`I-JEPA`, `MoCo`, `MAE`).
   - Already by **epoch 0.5** (`12,650` steps), `c4_lejepa_d4` (`gmask15 = 0.8333`, `mean = 0.8274`) surpassed every other SSL arm's final epoch-4.0 score.
   - Largest morphological jumps occur on fine-grained / rare structure: **bars** (`t03_bar`: `0.8039` vs `0.7171` best other, **`+8.68` AUC**), **odd / disturbed features** (`t06_odd`: `0.9016` vs `0.8119`, **`+8.97` AUC**), **ellipticity** (`t07_rounded`: `0.9575` vs `0.9006`, **`+5.69` AUC**), **arm winding** (`t10_tight`: `0.6873` vs `0.6247`, **`+6.26` AUC**), **disc inclination** (`0.9156` vs `0.8398`, **`+0.0758` $\rho$**), and **asymmetry** (`0.5840` vs `0.4640`, **`+0.1200` $\rho$**).
2. **True LeJEPA eliminates sky-token dilution in global pooling:**
   - Whereas masked-patch objectives (`I-JEPA`, `MAE`) lose `4.3–5.9` AUC points under `mean_b11` vs `gmask15_b11` due to `~84%` sky tokens, `c4_lejepa_d4`'s multi-view global+local invariance + SIGReg isotropic regularisation makes **`mean_b11` (`0.8765`) slightly outperform both `gmask15_b11` (`0.8730`) and `attentive_b11` (`0.8707`)**!
3. **Architecture-objective coupling explains B3 vs C4 (`+18.0` AUC swing):**
   - Bolting SIGReg onto EMA I-JEPA (`b3_sigreg`, `0.6961`) caused isotropic-but-empty collapse, whereas removing EMA + predictor and pairing SIGReg with multi-view invariance (`c4_lejepa_d4`, `0.8765`) unlocks the exact Balestriero & LeCun mechanism (`pred = 0.0125`, `sigreg = 1.217`, `erank = 34.11`).
4. **$D_4$ augmentation at 4.0 epochs slightly regresses single-view masked objectives (`c1_ijepa_d4` vs `b1_beta0`):**
   - Adding $D_4$ to clean I-JEPA (`c1_ijepa_d4`) lowers `gmask15_b11` from `0.8210 → 0.8147` (`−0.0063`) and `attentive_b11` from `0.8231 → 0.7722` (`−0.0509`) over the fixed 4-epoch budget, indicating that $D_4$ slows masked-prediction convergence without a multi-view invariance term.
5. **Next step (Phase 6 / PR #9):** Run the full evaluation ladders, Axes (`A–H`), and multi-layer depth/circuit analyses across `c4_lejepa_d4`, `b1_beta0`, `c1_ijepa_d4`, `c2_moco_d4`, and `c3_mae_d4` to test how LeJEPA's near-supervised representation behaves under nuisance controls, resolution deciles, EFIGI out-of-distribution transfer, and block-by-block emergence (`H2a`).
