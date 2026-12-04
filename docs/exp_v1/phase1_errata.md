# Phase 1 — Local Errata Reruns (PR #5)

**Branch / PR:** `exp/phase1-errata` (PR #5, stacked on `audit-fixes`, commit `fe86961`, 5/5 CI green)  
**Scope:** Re-execute all four local errata identified during the PR #4 scientific audit on existing frozen checkpoints (`A1` and `M`) without modifying any historical artefact (`docs/axes/b_fit.json`, `docs/axes/b_map_null.json`, `artifacts/out/`, or pinned `artifacts/dd_part4.py`).

---

## 1. C3 Two-Seed Plug-In Calibration (`REG-011`)

- **Driver:** `artifacts/erratum_c3.py`
- **Artefact:** [docs/ladder_v2_erratum/c3_erratum.json](../ladder_v2_erratum/c3_erratum.json)
- **Defect:** The original `c3_seed_floor.py` calibrated its two-seed gap floor multiplier (`k_original = 1.1096`) assuming a *known* $\sigma$, whereas the actual test divides by the 1-degree-of-freedom two-seed sample standard deviation $s_M = |M_1 - M_2| / \sqrt{2}$. Under a 1-df plug-in $s_M$, `k_original` suffers an inflated **16.69%** false-call rate (`33.16%` unfloored).
- **Calibrated result (`200,000` Monte Carlo draws, seed `20261127`, $\alpha = 0.05$):**
  - Known-$\sigma$ reproduction: `k_known_sigma_repro = 1.1033` (false-call rate `4.93%`)
  - Exact 1-df plug-in multiplier: **`k_plugin_95 = 5.7967`** (false-call rate `5.00%`)

| Metric | `A` seeds | `M` seeds | $s_M$ | Original floor / state | Plug-in floor / state | Flip? |
|---|---|---|---:|---|---|---|
| `N` | `[0.261, 0.365]` | `[0.541, 0.480]` | `0.0431` | `0.0479` → `CLEANER` | `0.2500` → **`SAME`** | **Yes** |
| `PR` | `[16.53, 11.53]` | `[9.63, 13.19]` | `2.5173` | `2.7932` → `SAME` | `14.5921` → `SAME` | No |
| `offset_flagged` | `[0.0028, 0.0011]` | `[0.2757, 0.5036]` | `0.1612` | `0.1788` → `LOWER` | `0.9341` → **`SAME`** | **Yes** |
| `Mo` | `[0.0, 0.085]` | `[0.0, 0.0]` | `0.0` | `SAME` | `SAME` | No |

**Takeaway:** Two seeds per arm have almost no power under exact 1-df plug-in calibration; both `N` and `offset_flagged` revert from directional calls to `SAME`.

---

## 2. DD Part 4 SAE Token-Density Denominator (`REG-018`)

- **Driver:** `artifacts/erratum_dd_part4.py --check-store` (leaving pinned `artifacts/dd_part4.py` bit-identical)
- **Artefact:** [docs/ladder_v2_erratum/dd_part4_erratum.json](../ladder_v2_erratum/dd_part4_erratum.json)
- **Defect:** `dd_part4.py` iterated in `65,536`-token chunks until `n_seen >= max_tokens` (`256,000`), summing `262,144` tokens (`4 × 65,536`) while dividing by `max_tokens = 256,000` (a `+2.4%` upward density bias, which also shifts `LIVE` threshold membership and density-matched control pools).

| SAE Store | Live (legacy → capped) | `LIVE` crossings | Max rel diff (active) | Spearman $\rho$ (active) | Latent-328 pool Jaccard | Seeded control (legacy → capped) |
|---|---:|---:|---:|---:|---:|---|
| `M_b11_x8` | `961 → 961` | **`0`** | `1.000×` | `0.9997` | **`1.000`** (`22 → 22`) | `2526 → 2526` (unchanged) |
| `A1_b11_x8` | `1415 → 1411` | **`4`** (`[1057, 1256, 2257, 2734]`) | `3.143×` | `0.9995` | **`0.901`** (`131 → 137`) | **`2509 → 2502` (changed)** |

**Takeaway:** `M_b11_x8`'s control pool and seeded control latent (`2526`) are completely unaffected. For `A1_b11_x8`, 4 latents cross the `LIVE` boundary and the seeded density-matched control for latent 328 shifts (`2509 → 2502`). All new Phase-6 SAE/circuit analyses will use `capped_token_density` natively.

---

## 3. Axes B Full Paired-Row Bootstrap & Cholesky Map Null (`REG-015`, `REG-016`)

- **Drivers:** `artifacts/axes_b.py` (with `--fits-dir`) and `artifacts/axes_b_mapnull.py`
- **Artefacts:** [docs/axes/b_fit_erratum.json](../axes/b_fit_erratum.json), [docs/axes/b_map_null_erratum.json](../axes/b_map_null_erratum.json)
- **Defects addressed:**
  1. `axes_b.py` previously bootstrapped partial Spearman using pre-computed residuals rather than re-residualising `(preds, y, N)` inside every paired-row bootstrap draw (`REG-015`).
  2. `axes_b_mapnull.py` previously drew random directions isotropically (`N(0, I)`) rather than from the cleaned embedding covariance `N(0, Σ)` via its Cholesky factor `S z` (`REG-016`).
- **Results:**
  - **Axes B (`b_fit_erratum.json`):** All **18 physical axes remain `STRONG`** (`500 / 500` valid paired-row bootstrap replicates per axis; CI widths change by `1.00×–1.06×`).
  - **Cholesky Map Null (`b_map_null_erratum.json`, 30 GZ2 axes):** Drawing 18 random directions from the true covariance `N(0, Σ)` dramatically strengthens the null baseline:

| Null / Predictor (18 directions, 30 GZ2 axes) | Median $R^2$ | Max $R^2$ |
|---|---:|---:|
| Physical directions (`physical`) | **`0.6709`** | `0.9369` (`t02_edgeon`) |
| Shuffled-target directions | `0.0420` | — |
| Old isotropic random null (`b_map_null.json`) | `0.0425` | `0.0791` |
| **New Cholesky $S z$ covariance null (`b_map_null_erratum.json`)** | **`0.2572`** (+`0.2186` median $\Delta$) | **`0.4426`** |

**Takeaway:** The 18 physical directions still strongly dominate (`median R² = 0.6709` vs `0.2572`), but the covariance-matched random baseline explains ~6× more variance than the old isotropic null suggested — important context for interpreting subspace overlap claims.

---

## 4. Axes H Full 4-Encoder Rerun (`REG-014`)

- **Driver:** `artifacts/axes_h.py` (Armijo-backtracking damped Newton logistic solver verified against `LogisticRegression(tol=1e-10)` to `< 1e-4`, plus full `A1` + `untrained-s0..2`)
- **Artefacts:** [docs/axes/h1.json](../axes/h1.json), [docs/axes/h2a.json](../axes/h2a.json)
- **Results:**
  - `0` non-finite entries across all targets, readouts, blocks, and all 4 encoders (`max|Δ| = 0.00` vs banked block-11 embeddings).
  - **`H1` (`mean` vs `grid` vs `attn`):** Attentive pooling raises `A1`'s binary median AUC from `0.6888 → 0.7612` (though untrained seeds also gain strongly because `mean` pooling suffers severe sky-token dilution, motivating Phase 2).
  - **`H2a` (layer depth profile, blocks 0–11):** Morphological probe accuracy on `A1` peaks cleanly in the **middle blocks** (median peak at **block 6**, block 5 on EFIGI), whereas untrained encoders rise monotonically to block 11.
