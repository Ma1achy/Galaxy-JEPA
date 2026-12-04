# Phase 3–4 — Pretraining Hygiene & Clean From-Scratch Corrected I-JEPA Redo (PR #7)

**Branch / PR:** `exp/phase3-4-ijepa-redo` (PR #7, stacked on `exp/phase2-pooling-baselines`)  
**Status:** **COMPLETE** — Arm B1 (`b1_beta0`), Arm B2 (`b2_beta05`), and Arm B3 (`b3_sigreg`) all finished 4.0 epochs (`101,200` steps) cleanly with full 8-point trajectories and final `attentive_b11` probes.

---

## 1. Phase 3 — Opt-In Pretraining Hygiene Implemented

All Phase 3 upgrades are strictly opt-in (zero behaviour change when omitted, verified bit-exact by `tests/test_objective_loop.py` and `tests/test_pretrain_hygiene.py`, 33/33 passed, `mypy src` 0 issues):

1. **Corrected I-JEPA objective (from PR #4):** independent per-target-block predictor forward passes (eliminating inter-block cross-attention leakage), unbiased square context sampling, uniform without-replacement batch context subsampling, and equal-block MSE.
2. **Completed cosine LR + EMA schedule:** `steps = 101,200` (4.0 exact epochs over clean train set) so LR anneals cleanly from `1.25e-4 → 1.25e-7` and EMA from `0.996 → 1.000` (eliminating `A1`'s mid-schedule 65.5%-LR truncation).
3. **Gradient clipping (`grad_clip = 1.0`):** Opt-in in `src/galaxy_jepa/objectives/loop.py`.
4. **Extreme-energy outlier exclusion (`exclude_ids`):** Deterministic MPS-accelerated scan over all `1,057,317` cached `pretrain_v2` (`246d8de6ba9a`) stamps (`extreme_energy_outlier_ids` in `src/galaxy_jepa/data/augment.py`, cached in `runs/exp_v1/outlier_ids_pretrain_v2.json`), excluding the top `0.10%` bad-imaging-run stamps (`1,058` global / `871` train stamps, energy threshold `2,708,833.4` → `809,620` clean train stamps, `25,300` steps/epoch).
5. **Deterministic per-step $D_4$ augmentation (`apply_d4_batch` / `d4_batch_transform`):** Implemented and unit-tested for Phase 5; held **OFF** across Arms B1/B2/B3 to isolate the corrected I-JEPA objective and hygiene cleanly.
6. **MPS `bf16` autocast:** Cuts step time on Apple Silicon MPS from `~1.35 s/step` to `~1.05 s/step` (~28–30 h per 4-epoch arm).

**Driver:** [artifacts/exp_ijepa_redo.py](../../artifacts/exp_ijepa_redo.py) (pinned to `configs/pretrain_v2.yaml` / `246d8de6ba9a` with hard assertion, segmented every `0.5` epoch with isolated-subprocess probing on both `mean_b11` and `gmask15_b11`, plus `attentive_b11` at ep `4.0`).

---

## 2. Arm B1 (`b1_beta0` — `β = 0.0`, No $D_4$, `sigreg_lambda = 0.0`) — COMPLETE

- **Checkpoint:** `runs/exp_v1/b1_beta0/encoder.pt` (`step = 101,200`, `config_hash = 81532a4d5f4cb8e1...`)
- **Artefact:** [docs/exp_v1/b1_beta0_trajectory.json](b1_beta0_trajectory.json)
- **Health:** Zero collapse (`halted = False`), effective rank climbed monotonically from `23.81` (ep `0.5`) to `38.60` (ep `4.0`).

### Full 0.5-Epoch Trajectory

| Epoch | Step | LR | `loss_200` | `erank` | `mean_b11` med AUC (`t01`) | `mean_b11` phys partial $\rho$ | `gmask15_b11` med AUC (`t01`) | `gmask15_b11` phys partial $\rho$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5` | `12,650` | `1.21e-4` | `0.2490` | `23.81` | `0.7720` (`0.8892`) | `0.6426` | `0.7875` (`0.9002`) | `0.7423` |
| `1.0` | `25,300` | `1.08e-4` | `0.1685` | `30.14` | `0.7791` (`0.8948`) | `0.6606` | `0.8101` (`0.9056`) | `0.7622` |
| `1.5` | `37,950` | `8.79e-5` | `0.1475` | `32.90` | `0.7640` (`0.8894`) | `0.6452` | `0.8111` (`0.9057`) | `0.7645` |
| `2.0` | `50,600` | `6.38e-5` | `0.1604` | `36.11` | `0.7682` (`0.8908`) | `0.6781` | `0.8162` (`0.9066`) | `0.7708` |
| `2.5` | `63,250` | `3.95e-5` | `0.1678` | `38.09` | `0.7724` (`0.8948`) | `0.6908` | `0.8187` (`0.9084`) | `0.7795` |
| `3.0` | `75,900` | `1.88e-5` | `0.1770` | `38.59` | `0.7783` (`0.8969`) | `0.6930` | `0.8196` (`0.9101`) | `0.7776` |
| `3.5` | `88,550` | `5.00e-6` | `0.1686` | `38.62` | `0.7777` (`0.8978`) | `0.6932` | `0.8212` (`0.9107`) | `0.7798` |
| **`4.0`** | **`101,200`** | **`1.25e-7`** | **`0.1674`** | **`38.60`** | **`0.7777`** (`0.8980`) | **`0.6927`** | **`0.8210`** (`0.9109`) | **`0.7805`** |

### Final Ep-4.0 Comparison vs Phase 2 Baselines

| Model | `mean_b11` med AUC (`phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) | `attentive_b11` med AUC (`t01` / `phys ρ`) |
|---|---:|---:|---:|
| Old `A1` (2.0 ep) | `0.7089` (`0.5770`) | `0.7870` (`0.9032` / `0.7348`) | `0.8051` (`0.9041` / `0.8252`) |
| Old `moco_s0` (2.0 ep) | `0.7964` (`0.7668`) | `0.7930` (`0.9063` / `0.7806`) | `0.8005` (`0.9043` / `0.8378`) |
| Old `mae_s0` (2.0 ep) | `0.7047` (`0.6211`) | `0.7974` (`0.9066` / `0.7597`) | `0.8073` (`0.9047` / `0.8298`) |
| Tabular SDSS HGB (15 feat) | — | `0.8094` (`0.9293` / `0.8943`) | — |
| **New `b1_beta0` (4.0 ep, no $D_4$)** | **`0.7777`** (`0.6927`) | **`0.8210`** (`0.9109` / `0.7805`) | **`0.8231`** (`0.9084` / **`0.8548`**) |
| Supervised ViT-S/16 ceiling | — | — | `0.8807` (`0.9447` / `0.9091`) |

### Per-Target Breakdown at Ep 4.0 (`b1_beta0`)

| Target | `mean_b11` | `gmask15_b11` | `attentive_b11` |
|---|---:|---:|---:|
| `t01_smooth_or_features_a02_features_or_disk` (AUC) | `0.8980` | **`0.9109`** | `0.9084` |
| `t02_edgeon_a04_yes` (AUC) | `0.8553` | `0.9155` | **`0.9276`** |
| `t03_bar_a06_bar` (AUC) | `0.6872` | **`0.7171`** | `0.6823` |
| `t04_spiral_a08_spiral` (AUC) | `0.8260` | **`0.8357`** | `0.8342` |
| `t06_odd_a14_yes` (AUC) | `0.7442` | `0.8064` | **`0.8119`** |
| `t07_rounded_a16_completely_round` (AUC) | `0.8112` | **`0.8574`** | `0.8509` |
| `t08_odd_feature_a24_merger` (AUC) | `0.6696` | **`0.6978`** | `0.6542` |
| `t10_arms_winding_a28_tight` (AUC) | `0.6116` | **`0.6247`** | `0.6169` |
| `Simard B/T r` (partial $\rho$) | `0.6816` | `0.7835` | **`0.8144`** |
| `Simard disc inclination` (partial $\rho$) | `0.6683` | `0.7696` | **`0.8398`** |
| `concentration R90/R50` (partial $\rho$) | `0.7675` | `0.8428` | **`0.8698`** |
| `g-r, k-corrected z=0` (partial $\rho$) | `0.7568` | `0.8443` | **`0.8935`** |
| `statmorph gini` (partial $\rho$) | `0.7038` | `0.7775` | — |
| `statmorph asymmetry` (partial $\rho$) | `0.4607` | `0.4640` | — |

### Key Scientific Takeaways from Arm B1
1. **Huge leap over all historical SSL models:** At **0.5 epochs** alone, corrected I-JEPA (`gmask15 = 0.7875`, `mean = 0.7720`) already beat 2-epoch old `A1` (`0.7870` / `0.7089`). By **4.0 epochs**, `b1_beta0` beats every prior SSL model (`A1`, `MoCo`, `MAE`) by `+2.4` to `+3.4` AUC on zero-parameter `gmask15_b11` and `+1.6` to `+2.3` AUC on `attentive_b11`, while raising `attentive_b11` physical partial $\rho$ to **`0.8548`** (`g-r = 0.8935`, `R90/R50 = 0.8698`).
2. **`mean_b11` hides representational progress:** Between ep `1.0` and `1.5`, `mean_b11` dipped (`0.7791 → 0.7640`) while `gmask15_b11` climbed (`0.8101 → 0.8111`) and `erank` grew (`30.14 → 32.90`), directly confirming Phase 2's sky-dilution mechanism.
3. **Zero-parameter `gmask15_b11` beats `attentive_b11` on 6/8 binary targets** (especially rare positives like bars `+0.035` and mergers `+0.044`), whereas `attentive_b11` shines on continuous physical targets (`+0.074` median partial $\rho$).

---

## 3. Arm B2 (`b2_beta05` — `β = 0.5`, No $D_4$, `sigreg_lambda = 0.0`) — COMPLETE

- **Checkpoint:** `runs/exp_v1/b2_beta05/encoder.pt` (`step = 101,200`)
- **Artefact:** [docs/exp_v1/b2_beta05_trajectory.json](b2_beta05_trajectory.json)
- **Recipe:** Identical seed, data order, outlier exclusion, `grad_clip = 1.0`, and 4.0-epoch completed cosine+EMA schedule as B1; varies **only** target-only Petrosian bbox bias (`β = 0.5`).
- **Health:** Zero collapse (`halted = False`), effective rank `19.90 → 37.88`.

### Full 0.5-Epoch Trajectory vs Arm B1 (`β = 0.0`)

| Epoch | `loss_200` (B1 vs B2) | `erank` (B1 vs B2) | B1 `gmask15` (`phys ρ`) | B2 `gmask15` (`phys ρ`) | $\Delta$ (B2 − B1) | B1 vs B2 `mean_b11` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.5` | `0.249` vs `0.234` | `23.81` vs `19.90` | **`0.7875`** (`0.7423`) | `0.7829` (`0.7326`) | `-0.0046` | `0.7720` vs `0.7688` |
| `1.0` | `0.168` vs `0.165` | `30.14` vs `28.88` | `0.8101` (`0.7622`) | **`0.8141`** (`0.7712`) | `+0.0040` | `0.7791` vs **`0.7882`** |
| `1.5` | `0.147` vs `0.141` | `32.90` vs `31.37` | `0.8111` (`0.7645`) | **`0.8150`** (`0.7650`) | `+0.0039` | `0.7640` vs **`0.7695`** |
| `2.0` | `0.160` vs `0.153` | `36.11` vs `35.49` | **`0.8162`** (`0.7708`) | `0.8075` (`0.7610`) | **`-0.0087`** | **`0.7682`** vs `0.7477` |
| `2.5` | `0.168` vs `0.140` | `38.09` vs `37.00` | **`0.8187`** (`0.7795`) | `0.8052` (`0.7615`) | **`-0.0135`** | **`0.7724`** vs `0.7450` |
| `3.0` | `0.177` vs `0.134` | `38.59` vs `37.94` | **`0.8196`** (`0.7776`) | `0.8057` (`0.7650`) | **`-0.0139`** | **`0.7783`** vs `0.7409` |
| `3.5` | `0.169` vs `0.127` | `38.62` vs `37.90` | **`0.8212`** (`0.7798`) | `0.8065` (`0.7649`) | **`-0.0147`** | **`0.7777`** vs `0.7406` |
| **`4.0`** | `0.167` vs `0.125` | `38.60` vs `37.88` | **`0.8210`** (`0.7805`) | `0.8068` (`0.7650`) | **`-0.0142`** | **`0.7777`** vs `0.7405` |

### Final Ep-4.0 Head-to-Head (`b1_beta0` vs `b2_beta05`)

| Readout | B1 (`β = 0.0`) med AUC (`t01` / `phys ρ`) | B2 (`β = 0.5`) med AUC (`t01` / `phys ρ`) | $\Delta$ (B2 − B1) | Targets won by B1 |
|---|---:|---:|---:|---:|
| `mean_b11` | **`0.7777`** (`0.8980` / `0.6927`) | `0.7405` (`0.8907` / `0.6469`) | `-0.0372` (`-0.0458` phys) | **14 / 14** |
| `gmask15_b11` | **`0.8210`** (`0.9109` / `0.7805`) | `0.8068` (`0.9072` / `0.7650`) | `-0.0142` (`-0.0155` phys) | **14 / 14** |
| `attentive_b11` | **`0.8231`** (`0.9084` / **`0.8548`**) | `0.8094` (`0.9083` / `0.8376`) | `-0.0137` (`-0.0172` phys) | **10 / 12** |

### Key Scientific Takeaways from B1 vs B2
1. **Unanimous verdict: uniform target sampling (`β = 0.0`) decisively beats Petrosian bbox-biased targeting (`β = 0.5`).** B1 wins **14/14** targets on `mean_b11` (`+3.72` AUC), **14/14** on `gmask15_b11` (`+1.42` AUC), and **10/12** on `attentive_b11` (`+1.37` AUC, `+1.72` physical partial $\rho$).
2. **Double crossover explains *why*:** `β = 0.5` gets a fast early jump at ep `1.0–1.5` (`0.8150` vs `0.8111`) because targets concentrate on the central galaxy earlier, then peaks and regresses (`0.8150 → 0.8068`, `mean_b11` falling `0.7882 → 0.7405`) even as its latent-MSE loss drops much lower (`0.125` vs `0.167`). The largest deficits on `β = 0.5` are outer-envelope / global-geometry targets (`Simard disc inclination −0.077` attentive / `−0.049` gmask15, `t07_rounded −0.031`, `t06_odd −0.030`), showing that down-weighting outer/sky targets degrades outer-disc and companion-environment representations.
3. **Both arms beat historical `A1`:** Even `b2_beta05` outperforms old `A1` (`β = 0.5`, 2 ep) on every readout (`gmask15`: `0.8068` vs `0.7870`, `mean`: `0.7405` vs `0.7089`, `attentive`: `0.8094` vs `0.8051`), confirming the PR #4 I-JEPA bug fixes + hygiene benefit all configurations.
4. **Winning recipe carried forward:** `β = 0.0` is locked in for Arm B3 (SIGReg ablation) and Phase 5 (`Arm C1` with $D_4$).

---

## 4. Arm B3 (`b3_sigreg` — `β = 0.0`, `sigreg_lambda = 0.05`, No $D_4$) — COMPLETE

- **Checkpoint:** `runs/exp_v1/b3_sigreg/encoder.pt` (`step = 101,200`)
- **Artefact:** [docs/exp_v1/b3_sigreg_trajectory.json](b3_sigreg_trajectory.json)
- **Recipe:** Identical seed, data order, outlier exclusion, `grad_clip = 1.0`, `β = 0.0`, and 4.0-epoch completed cosine+EMA schedule as B1; varies **only** `sigreg_lambda = 0.05` (exact real-arithmetic Epps–Pulley CF test on `layers[-2].mean(dim=1)` with `autocast(enabled=False)`).
- **Health:** Zero collapse (`halted = False`), effective rank artificially pinned at `47–52` as the SIGReg penalty converged near its `~1.0` finite-batch $N(0, I)$ floor (`1.32 → 1.14`).

### Full 0.5-Epoch Trajectory vs Arm B1 (`λ = 0.0`)

| Epoch | B3 `pred` / `sigreg` | B3 `erank` | B1 (`λ=0`) `gmask15` (`phys ρ`) | **B3 (`λ=0.05`) `gmask15` (`phys ρ`)** | $\Delta$ (`gmask15`) | B1 vs B3 `mean_b11` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.5` | `0.5305` / `1.32` | `51.80` | **`0.7875`** (`0.7423`) | `0.7245` (`0.6919`) | `-0.0629` | `0.7720` vs `0.6510` |
| `1.0` | `0.5042` / `1.60` | `47.55` | **`0.8101`** (`0.7622`) | `0.7214` (`0.6657`) | `-0.0887` | `0.7791` vs `0.6661` |
| `1.5` | `0.4400` / `1.59` | `49.69` | **`0.8111`** (`0.7645`) | `0.7152` (`0.6603`) | `-0.0959` | `0.7640` vs `0.6523` |
| `2.0` | `0.4004` / `1.63` | `46.96` | **`0.8162`** (`0.7708`) | `0.7134` (`0.6664`) | `-0.1027` | `0.7682` vs `0.6610` |
| `2.5` | `0.3724` / `1.40` | `48.91` | **`0.8187`** (`0.7795`) | `0.7065` (`0.6651`) | `-0.1122` | `0.7724` vs `0.6587` |
| `3.0` | `0.3462` / `1.24` | `50.89` | **`0.8196`** (`0.7776`) | `0.7107` (`0.6559`) | `-0.1089` | `0.7783` vs `0.6550` |
| `3.5` | `0.3407` / `1.17` | `51.93` | **`0.8212`** (`0.7798`) | `0.7085` (`0.6643`) | `-0.1127` | `0.7777` vs `0.6657` |
| **`4.0`** | **`0.3380` / `1.14`** | **`51.65`** | **`0.8210`** (`0.7805`) | **`0.7093`** (`0.6591`) | **`-0.1117`** | **`0.7777`** vs `0.6602` |

### Three-Arm Phase 4 Summary & Horizon Decision (Ep 4.0)

| Arm | `β` | `λ_SIGReg` | `mean_b11` med AUC (`phys ρ`) | `gmask15_b11` med AUC (`t01` / `phys ρ`) | `attentive_b11` med AUC (`t01` / `phys ρ`) |
|---|---:|---:|---:|---:|---:|
| `untrained_s0` *(Phase 2 ref)* | — | — | `0.6270` (`0.3925`) | `0.6981` (`0.8662` / `0.6558`) | `0.7592` (`0.8371` / `0.7433`) |
| Old `A1` *(2.0 ep, buggy JEPA)* | `0.5` | `0.0` | `0.7089` (`0.5770`) | `0.7870` (`0.9032` / `0.7348`) | `0.8051` (`0.9041` / `0.8252`) |
| **B1 (`b1_beta0`)** | **`0.0`** | **`0.0`** | **`0.7777`** (**`0.6927`**) | **`0.8210`** (**`0.9109`** / **`0.7805`**) | **`0.8231`** (**`0.9084`** / **`0.8548`**) |
| **B2 (`b2_beta05`)** | `0.5` | `0.0` | `0.7405` (`0.6469`) | `0.8068` (`0.9072` / `0.7650`) | `0.8094` (`0.9083` / `0.8376`) |
| **B3 (`b3_sigreg`)** | `0.0` | `0.05` | `0.6602` (`0.4057`) | `0.7093` (`0.8656` / `0.6591`) | `0.6961` (`0.8670` / `0.6785`) |

### Key Scientific Takeaways from Arm B3 & Horizon Gate
1. **Bolting SIGReg onto EMA I-JEPA is severely destructive ("isotropic-but-empty"):** Even on sky-masked `gmask15_b11`, B3 degrades monotonically (`0.7245 → 0.7093`, `−11.17` AUC behind B1), and on **`attentive_b11`** (`0.6961` / `phys 0.6785`) it falls **below random initialisation** (`untrained_s0` `0.7592` / `0.7433`)! Forcing the `~84%`-sky mean-pooled context at `batch = 32` to `N(0, I)` satisfies the isotropic constraint (`sig = 1.14`, `erank = 51.65`) while starving masked prediction (`pred_loss = 0.338` vs `0.167`).
2. **Motivates True LeJEPA in Phase 5 (PR #8):** Because SIGReg was designed by Balestriero & LeCun (`arXiv:2511.08544`) to *replace* EMA + predictor using multi-view crops + projector, Phase 5 will test a clean **True LeJEPA (`lejepa.py`, no EMA, no predictor, multi-view + SIGReg)** head-to-head alongside **I-JEPA + $D_4$**, **MoCo + $D_4$**, and **MAE + $D_4$**.
3. **Epoch horizon decision (4.0 epochs retained):** On winning Arm B1, `gmask15_b11` settles cleanly from ep `3.0 → 3.5 → 4.0` (`0.8196 → 0.8212 → 0.8210`, `erank 38.59 → 38.62 → 38.60`) as cosine LR anneals to `1.25e-7`. Retaining **4.0 epochs** (`101,200` steps) as the canonical local schedule lets us run the full 4-family Phase 5 SSL comparison cleanly on Mac MPS without an unnecessary 56-hour 8-epoch no-$D_4$ diversion.
