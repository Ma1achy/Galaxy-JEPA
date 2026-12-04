# Phase 2 — Cross-Objective Readout Pooling Ablation & Floor/Ceiling Baselines (PR #6)

**Branch / PR:** `exp/phase2-pooling-baselines` (PR #6, stacked on `exp/phase1-errata`, commit `f350fae`, 5/5 CI green)  
**Driver:** [artifacts/exp_pooling_baselines.py](../../artifacts/exp_pooling_baselines.py) (helpers tested in [tests/test_exp_pooling_helpers.py](../../tests/test_exp_pooling_helpers.py), 3/3 passed)  
**Artefact:** [docs/exp_v1/phase2_pooling_baselines.json](phase2_pooling_baselines.json)  
**Canonical Split:** `probe_v2` union (`74,825` stamps = `39,997` train + `34,828` test, norm `246d8de6ba9a`), 8 GZ2 binary targets + 6 physical targets (Simard B/T, Simard inclination, concentration $R_{90}/R_{50}$, $g-r$, `statmorph` Gini, `statmorph` asymmetry).

---

## 1. Motivation & Token-Coverage Discovery

Previously, `moco_s0` beat historical `A1` (`I-JEPA`) and `mae_s0` by **~9 AUC points** under global average pooling of the penultimate block (`mean_b11`). We measured how many of the `16×16 = 256` ViT-S/16 tokens actually fall inside each galaxy's Petrosian aperture across the `74,825`-stamp panel:

- Within **$2.5\,R_{\text{petro}}$** (`gmask25`): mean **`42.0 / 256` tokens (`16.4%`)** — **`83.6%` of tokens averaged by `mean_b11` are sky background!**
- Within **$1.5\,R_{\text{petro}}$** (`gmask15`): mean **`16.4 / 256` tokens (`6.4%`)** — focused cleanly on the galaxy body.

Because MoCo's contrastive objective forces global invariance across crops (spreading galaxy signal into every token, including sky tokens), `mean_b11` strongly favours MoCo over spatially local patch-prediction objectives (I-JEPA and MAE).

---

## 2. Full Pooling Ablation (4 Existing Encoders × 9 Readouts)

### Median Binary AUC (8 GZ2 Targets) & Headline `t01_featured` AUC

| Readout | `a1` (old I-JEPA) | `mae_s0` | `moco_s0` | `untrained_s0` |
|---|---:|---:|---:|---:|
| `mean_b11` *(historical default)* | `0.7089` (`0.8749`) | `0.7047` (`0.8866`) | **`0.7964`** (`0.9054`) | `0.6270` (`0.7873`) |
| `mean_b6` | `0.7135` (`0.8799`) | `0.6738` (`0.8653`) | `0.7441` (`0.8950`) | `0.6205` (`0.7713`) |
| `gmask25_b11` *(zero params)* | `0.7644` (`0.9005`) | `0.7668` (`0.9024`) | `0.8045` (`0.9093`) | `0.6790` (`0.8618`) |
| **`gmask15_b11`** *(zero params)* | **`0.7870`** (`0.9032`) | **`0.7974`** (`0.9066`) | `0.7930` (`0.9063`) | `0.6981` (`0.8662`) |
| `gmask25_b6` | `0.7671` (`0.9007`) | `0.7352` (`0.8933`) | `0.7687` (`0.9018`) | `0.6731` (`0.8591`) |
| `last4_mean` | `0.7157` (`0.8793`) | `0.7513` (`0.9006`) | `0.8138` (`0.9132`) | `0.6507` (`0.8344`) |
| `last4_gmask25` | `0.7757` (`0.9031`) | `0.8034` (`0.9112`) | **`0.8222`** (`0.9161`) | `0.7288` (`0.8789`) |
| `b6_b11_gmask25` | `0.7782` (`0.9032`) | `0.7887` (`0.9086`) | `0.8143` (`0.9137`) | `0.7072` (`0.8737`) |
| **`attentive_b11`** *(1-layer attn)* | **`0.8051`** (`0.9041`) | **`0.8073`** (`0.9047`) | `0.8005` (`0.9043`) | `0.7592` (`0.8371`) |

### Median Physical Partial Spearman $\rho$ (6 Physical Targets, Nuisance-Controlled)

| Readout | `a1` (old I-JEPA) | `mae_s0` | `moco_s0` | `untrained_s0` |
|---|---:|---:|---:|---:|
| `mean_b11` | `0.5770` | `0.6211` | `0.7668` | `0.3925` |
| `gmask25_b11` | `0.6829` | `0.7100` | `0.7835` | `0.6116` |
| **`gmask15_b11`** | **`0.7348`** | **`0.7597`** | `0.7806` | `0.6558` |
| `last4_gmask25` | `0.7090` | `0.7642` | `0.8297` | `0.6716` |
| **`attentive_b11`** | **`0.8252`** | **`0.8298`** | **`0.8378`** | `0.7433` |

### Key Conclusions from the Pooling Ablation
1. **The ~9-point `mean_b11` gap was predominantly a readout artefact.** Simply dropping sky tokens via zero-parameter **`gmask15_b11`** lifts old `a1` by **`+0.0781`** AUC (`0.7089 → 0.7870`) and old `mae_s0` by **`+0.0927`** (`0.7047 → 0.7974`, already beating `moco_s0`'s `0.7930`!).
2. **Under `attentive_b11`, both `a1` (`0.8051`) and `mae_s0` (`0.8073`) beat `moco_s0` (`0.8005`).** `a1` beats `moco_s0` on 6 of 8 binary morphology targets and 3 of 4 non-`statmorph` physical targets (`moco_s0` only leads on roundness/inclination, where its $D_4$ + crop invariance helps).
3. **`gmask15_b11` is adopted as our fast zero-parameter standard readout** alongside `mean_b11` (for historical continuity) and final-epoch `attentive_b11` for all subsequent training phases.

---

## 3. Floor & Ceiling Baselines

To bracket what ViT-S/16 @ `256²` can achieve on this exact `probe_v2` split:

| Baseline | Features / Architecture | `t01_featured` AUC | Median Binary AUC | Mean Binary AUC | Median Phys $\rho$ | Median Phys Partial $\rho$ |
|---|---|---:|---:|---:|---:|---:|
| **Tabular Linear Floor** | 15 SDSS photometric features (Ridge/LogReg) | `0.8763` | `0.7712` | `0.7723` | `0.9042` | `0.8703` |
| **Tabular Nonlinear Floor** | 15 SDSS photometric features (`HistGradientBoosting`) | `0.9293` | `0.8094` | `0.8065` | `0.9268` | `0.8943` |
| **Supervised ViT-S/16 Ceiling** | From-scratch ViT-S/16 multi-task (`gmask25_b11`, 12 ep, best val ep 7 `val_loss=0.3272`, `12,340s`, saved at `runs/exp_v1/phase2_pooling/supervised_vit_s16.pt`) | **`0.9447`** | **`0.8807`** | **`0.8592`** | **`0.9325`** | **`0.9091`** |

**Takeaway:** Prior 2-epoch SSL encoders sat right around the 15-feature tabular HGB floor (`0.800–0.807` attentive vs `0.8094` HGB), leaving **`+7.5` to `+8.0` AUC points** of verified headroom on the exact same ViT-S/16 @ `256²` backbone before even shrinking patch size.
