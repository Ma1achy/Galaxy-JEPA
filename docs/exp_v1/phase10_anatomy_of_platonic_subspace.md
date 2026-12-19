# Phase 10 — Anatomy of the Platonic Subspace & Artefact-Direction Geometry

**Protocol:** Strictly CPU-only evaluation under a **locked non-overlapping 3-way split** of `probe_v2` SDSS DR7 galaxies:
- **Anchor split (`N = 2,500`)**: exclusively for fitting PCA bases, Generalised Procrustes Alignment (GPA), nuisance residualisers, and token-level `b6` bases.
- **Train / Discovery split (`N = 2,500`)**: exclusively for fitting frozen linear probes and discovering each neuron's primary concept.
- **Locked Confirmation split (`N = 5,000`)**: never touched during fitting, alignment, or concept selection; all final metrics reported here.

**Key Artefacts:**
- Data: [`docs/exp_v1/phase10_flagship5.json`](phase10_flagship5.json) · [`docs/exp_v1/phase7_artefact_clusters.json`](phase7_artefact_clusters.json)
- Figures: [`assets/exp_v1/fig16_phase10_anatomy.png`](../../assets/exp_v1/fig16_phase10_anatomy.png) · [`assets/exp_v1/fig12_artefact_clusters.png`](../../assets/exp_v1/fig12_artefact_clusters.png)
- Scripts: [`artifacts/exp_phase10_flagship5.py`](../../artifacts/exp_phase10_flagship5.py) · [`artifacts/exp_phase10_plot.py`](../../artifacts/exp_phase10_plot.py)

---

## Executive Verdict on Hypotheses H1–H4

| Hypothesis | Test | Verdict | Headline Evidence (Locked Confirm Split) |
|---|---|---|---|
| **H1 — Universality** | 9-Model GPA, Leave-One-Model-Out (LOMO), Cycle Consistency, Anchor Efficiency (`P10.1–P10.4`) | **Confirmed** | 9-model consensus = `0.8770` AUC; **LOMO holds out `Zoobot-S` (`0.8988`) or `LeJEPA` (`0.8470`) with <0.01 drop**; **just `N = 256` unlabelled anchors reaches `0.849` AUC** (saturating at `1,024`). |
| **H2 — Physical Grounding** | Nuisance-Conditioned Plato's Key (`P10.26`: stripping PSF, SNR, mag, redshift, size) | **Confirmed** | Even under maximal nuisance removal (`N3`: stripping PSF, SNR, `modelMag_r`, `specz`, AND `petroRad_r`), **`LeJEPA → Zoobot-S` transfers at `0.8504` (beating native `0.8159`), `CKA = 0.4253`, `CCA4 = 0.7668`**. |
| **H3 — Causal Necessity** | Live Mid-Layer (`b6` Token-Level) Subspace Ablation & Core/Residual Interchange (`P10.11–P10.12`) | **Confirmed** | Ablating `b6` `Core16` collapses frozen `b7..b10` output from **`0.9240 → 0.7081` (`−0.216`)**, vs. only `−0.011` (`0.9133`) for a random rank-16 subspace (**20× causal specificity**). Swapping `Core16` transfers Donor morphology (`r = 0.602` vs `0.232`); swapping `Res368` preserves Recipient (`r = 0.640` vs `0.215`). |
| **H4 — Distributed Semantics** | Goodfire Null-Model Hierarchy with Discovery→Confirm validation (`P10.15–P10.17`) | **Confirmed** | **True LeJEPA:** Native `87.4%` ≈ Haar `87.2%` ≈ Synthetic `LowRank16-Gaussian` Null `86.3%`, collapsing to **`0.8%` under PCA whitening**. **Zoobot-S:** Native `98.2%` ≈ Haar `98.0%` ≈ `LowRank16` Null `97.9%` → **`1.5%` whitened**. Low-rank variance anisotropy explains ~99% of apparent neuron-pole cleanliness. |

---

## 1. Spectral Information Tomography (`P10.8` & `P10.9`)

Dividing the PCA spectrum into 7 independent bands (`1–4`, `5–8`, `9–16`, `17–32`, `33–64`, `65–128`, `129–384`) reveals a crisp **information atlas** separating morphology, physical scale, rare anomalies, and observational/pipeline signals:

- **Dominant band (`1–4`, `58.9%` var in LeJEPA / `51.8%` in Zoobot-S):** Carries bulk common morphology (`0.835` / `0.882` AUC) and physical ellipticity (`expAB_r` $R^2 = 0.685$ / `0.818`).
- **Primary & Secondary bands (`5–16`, `37.6%` var in LeJEPA / `32.0%` in Zoobot-S):** Complete the 16D core. In `Zoobot-S`, **mergers peak sharply in band `5–8` (`0.816` AUC)**; in `c4_lejepa_d4`, mergers peak in **`9–16` (`0.673` AUC)** and continue into **`17–32` (`0.629`)** and **`33–64` (`0.633`)**.
- **Incremental Conditional Gain $\Delta\mathcal{P}(1..384 \mid 1..16)$ (`P10.9`):**
  - In **`Zoobot-S`**, the 16D core already exhausts common morphology (`Δ = +0.0033`), rare morphology (`Δ = −0.0105`), and mergers (`Δ = +0.0031`), whereas the residual (`17..384`) encodes **observational & pipeline variables**: `snr_r` (`+0.2365` $R^2$), `specz` (`+0.2090`), `psfWidth_r` (`+0.1846`), and **`petrorad_suspect` (`+0.1333` AUC)**.
  - In **`c4_lejepa_d4`**, the residual (`17..384`, only `3.5%` of total variance!) carries genuine incremental signal for **`psfWidth_r` (`+0.2378`)**, **`snr_r` (`+0.1046`)**, and **`merger` (`+0.0737` AUC)** — confirming that rare tidal/merger morphology in label-free SSL lives partly outside the 16D core.

---

## 2. Nuisance-Conditioned Plato's Key (`P10.26`, Testing H2)

To test whether cross-model alignment is driven by shared observational shortcuts (seeing, noise, brightness, redshift, or angular size), we residualised all embeddings against 4 progressively stricter nuisance sets fitted strictly on the Anchor split:

| Conditioning Level | Removed Variables | `LeJEPA → Zoobot-S` (16D Xfer / Native) | `CKA (16D)` | `CCA Top-4` | `LeJEPA → DINOv2` (16D Xfer) |
|---|---|---:|---:|---:|---:|
| **N0 (Raw)** | None | `0.9036` / `0.8790` | `0.4639` | `0.8341` | `0.7431` |
| **N1 (Obs Only)** | `psfWidth_r`, `snr_r` | `0.9025` / `0.8770` | **`0.4788`** | `0.8111` | **`0.7532`** |
| **N2 (+ Phot & z)** | `+ modelMag_r, specz` | `0.8556` / `0.8206` | `0.4266` | `0.7899` | `0.6889` |
| **N3 (Maximal)** | `+ petroRad_r` | **`0.8504`** / `0.8159` | **`0.4253`** | **`0.7668`** | `0.6832` |

**Result:** Removing pure observational nuisances (`N1`: seeing & SNR) actually *increases* cross-model CKA (`0.4639 → 0.4788`) and `LeJEPA → DINOv2` transfer (`0.7431 → 0.7532`). Even after aggressively stripping magnitude, redshift, and angular size (`N3`), `LeJEPA → Zoobot-S` still transfers at **`0.8504` AUC** (exceeding LeJEPA's own residualised native probe `0.8159`) with `CCA Top-4 = 0.7668`. The Platonic subspace is **genuinely grounded in intrinsic galaxy morphology**, not observational shortcuts.

---

## 3. Multi-Model Consensus Space Across All 9 Models (`P10.1–P10.4`, Testing H1)

- **Generalised Procrustes Alignment (`P10.1`):** Jointly aligning all 9 models (`5` SSL ViT-S/16 + `3` Zoobot + `DINOv2`) at `k = 16` yields a consensus representation achieving **`0.8770` AUC** (`Zoobot-S = 0.9083`, `LeJEPA = 0.8519`, `DINOv2 = 0.7710`).
- **Leave-One-Model-Out (`P10.2`):** Constructing the consensus space on 8 models and aligning the held-out 9th model on a disjoint anchor set preserves >99% of performance: holding out **`Zoobot-S`** still transfers at **`0.8988`**, holding out **`LeJEPA`** at **`0.8470`**, and holding out **`DINOv2`** at **`0.7647`**. The shared space is genuinely model-independent.
- **Cycle Consistency (`P10.3`):** Normalised Frobenius cycle error $\|Q_{AB}Q_{BC}Q_{CA} - I\|_F / \sqrt{16}$ is `0.792` (`Zoobot-S → Zoobot-N → LeJEPA`, confirm rel $L_2 = 0.515$) and `1.003` (`LeJEPA → Zoobot-S → DINOv2`) vs. `1.41–1.45` for random orthogonal matrices — showing genuine (though imperfect, non-exact) 3-way geometric closure.
- **Anchor Efficiency (`P10.4`):** Unsupervised alignment requires remarkably few unlabelled galaxies: **`N = 16` → `0.801`**, **`N = 64` → `0.824`**, **`N = 256` → `0.849`**, and **`N = 1,024` saturates at `0.856`** (identical to `N = 2,500`).

---

## 4. Goodfire Null-Model Hierarchy (`P10.15–P10.17`, Testing H4)

Selecting each neuron pole's primary concept strictly on the **Discovery split** and evaluating on the **Locked Confirmation split** (eliminating multiple-selection inflation) yields a decisive mechanistic explanation of why ~90–98% of neuron poles appear "clean":

| Representation / Null Model | `c4_lejepa_d4` (384D) `Confirm ≥ 0.65` | `zoobot_convnext_small` (768D) `Confirm ≥ 0.65` | What It Proves |
|---|---:|---:|---|
| **Native Neurons** | `87.4%` | `98.2%` | Baseline single-pole coherence |
| **Haar-Random Rotation** | `87.2%` | `98.0%` | Arbitrary orthogonal basis matches native! |
| **Synthetic LowRank-16 Gaussian Null** | **`86.3%`** | **`97.9%`** | **16D signal + isotropic noise reproduces ~99% of clean poles!** |
| **PCA-Whitened + Rotated** | **`0.8%`** | **`1.5%`** | **Removing variance anisotropy destroys pole cleanliness completely!** |
| **Label-Permuted Chance** | `8.2%` | `18.7%` | Finite-sample chance floor |

**Takeaway:** High single-pole coherence in the residual/embedding stream is **not** evidence of an axis-aligned privileged basis; it is an inevitable geometric consequence of projecting isotropic vectors onto a strongly anisotropic ~16D semantic manifold ($\mathbb{E}[\|U^\top w\|^2] = r/D$, amplified by the 96.5% variance concentration inside those 16 dimensions).

---

## 5. Live Mid-Layer (`b6`) Causal Subspace Necessity (`P10.11–P10.12`, Testing H3)

Fitting a dedicated **token-level PCA basis** $U_k^{(b6)}$ on `blocks[6]` patch tokens of `c4_lejepa_d4` and intervening live before running frozen `blocks[7..10]` forward to frozen morphology probes establishes **causal computational necessity**:

- **Subspace Ablation (`P10.11`, 6-target mean AUC):**
  - `Clean b6`: **`0.9240`**
  - `Ablate Random Rank-16 Subspace`: **`0.9133`** (`Δ = −0.0107`, negligible impact)
  - `Keep ONLY Core16`: **`0.8557`** (retains `92.6%` of clean performance using `4.2%` of dimensions; `Keep Core32 = 0.903`)
  - **`Ablate Core16`**: **`0.7081`** (**`Δ = −0.2159`** — a **20× larger causal drop** than ablating a random rank-16 subspace!)
- **Core / Residual Interchange (`P10.12`):**
  - **Swap `b6` Core16** (Donor Core + Recipient Residual): downstream predictions follow the **Donor (`r = 0.602`)** and abandon the Recipient (`r = 0.232`).
  - **Swap `b6` Residual368** (Recipient Core + Donor Residual): downstream predictions stay with the **Recipient (`r = 0.640`)** and ignore the Donor (`r = 0.215`).

---

## 6. Observational Artefact-Direction Geometry (Phase 7D Supplement)

Testing whether each of the 6 physically distinct SDSS artefacts (`bright_star`, `satellite_trail`, `cosmic_ray`, `optical_ghost`, `bleed_column`, `dead_column`) acts as a **single consistent 1D displacement direction** ($\Delta \mathbf{z} = f(x + \text{art}) - f(x)$) across 80 real galaxies:

| Artefact Type | True LeJEPA (`1vR AUC` / `Within-Cos` / `‖Δz‖/‖z‖`) | Zoobot-S (`AUC` / `Within-Cos`) | DINOv2 (`AUC` / `Within-Cos`) | Geometric Nature in LeJEPA |
|---|---|---|---|---|
| **Optical Ghost** | `0.984` / **`+0.73`** / `51.8%` | `1.000` / **`+0.71`** | `1.000` / **`+0.66`** | Clean 1D direction (strongest) |
| **Bright Star (+ Spikes)** | `0.916` / **`+0.63`** / `8.5%` | `0.992` / **`+0.61`** | `1.000` / **`+0.73`** | Clean 1D direction (`cos = +0.76` w/ ghost) |
| **CCD Bleed Column** | `0.951` / `+0.38` / `7.9%` | `0.993` / `+0.37` | `1.000` / **`+0.63`** | Moderate 1D direction (orthogonal to star/ghost, `cos = +0.15`) |
| **Satellite Trail** | `0.894` / `+0.16` / `12.7%` | `0.992` / `+0.46` | `1.000` / **`+0.64`** | Subspace / cone (angle & band dependent) |
| **Cosmic Ray** | `0.776` / `+0.12` / **`0.26%`** | `0.845` / `+0.07` | `0.952` / `+0.15` | Practically invariant (`0.26%` shift) |
| **Dead Column** | `0.777` / `+0.09` / `7.4%` | `0.903` / `+0.30` | `1.000` / **`+0.58`** | Weakly opposite to ghost/star (`cos = −0.49` / `−0.25`) |
