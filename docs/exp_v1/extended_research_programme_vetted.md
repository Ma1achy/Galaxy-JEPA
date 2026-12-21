# Galaxy-JEPA Extended Research Programme (Vetted & Expanded v2)
## Minimal Neural Computation, Shared Representation Geometry, Mechanistic Interpretability, and Astronomical Inference

**Status:** Vetted against codebase (`src/galaxy_jepa/`), locked experimental JSONs (`docs/exp_v1/`), and local Apple Silicon (MPS) compute constraints. Ready for staged planning and execution.  
**Dependencies:** Zero dependency on Rosse, Almagest, or any procedural renderer. Uses existing `809,620` band-registered SDSS DR7 cutouts, `34,828` held-out evaluation galaxies, `19,264` Blanco 4-m DECaLS crossmatches, `9,817` Simard+11 decompositions, `3,525` SDSS DR16 / MPA-JHU spectra, public SDSS DR17 MaNGA / spectroscopic group tables, and existing + targeted narrow checkpoints.

---

## 0. Executive Vetting Audit: What Checked Out, What Was Caught, and What Was Added

### 0.1 Code & Raw-Data Verification of All 14 Manuscript Audit Items (Section 16)

Every item in Section 16 was audited directly against `site/public/data/*.json`, `paper/generate_paper_figures.py`, and `src/galaxy_jepa/`:

| # | Audit Item | Raw Code / JSON Finding | Required Fix in Phase A |
|---|---|---|---|
| **16.1** | Fig 3A vs `0.9552` Procrustes peak | **Confirmed metric mismatch.** `core.json` `phase9_sweep` stores the **30-task median ROC AUC** (`0.8475` at $k=384 \to$ **`0.9190`** peak at $k=14$, `0.9148` at $k=16$), whereas prose/captions quoted the single **`featured-vs-smooth` task** (`0.8219 \to 0.9552`). | Plot both curves explicitly (`30-task median` and `featured-vs-smooth` + bootstrap 95% CI band) and label each clearly. |
| **16.2** | Fig 5C `10x` line vs `5x` caption | **Confirmed mismatch.** `generate_paper_figures.py` plots `axhline(10.0)` while caption states `above 5x` (LeJEPA peak is `1.64x`, so `0.0%` holds at both `5x` and `10x`). | Show both `5x` (strict) and `10x` (Darcet+24 outlier threshold) or align prose and plot to `5x` & `10x` consistently. |
| **16.3** | Fig 7C `M=73` vs `M=75` Mahalanobis | **Confirmed walk-averaging mismatch.** Walk 0 (`bar`) reaches `M = 72.8` (`M=73` printed under thumbnails), while the 3-walk mean across Walks 0, 1, 2 (`72.8, 78.7, 77.2`) is `75.5` (`M ≈ 75` in prose). | Report exact Walk 0 value (`M = 72.8`) in Fig 7C caption and 3-walk range (`72.8–78.7`) in text. |
| **16.4** | `pos_embed = 0` "cost-free" phrasing | **Confirmed framing overstatement.** Deleting `pos_embed` requires **zero retraining**, but drops centred cutout AUC from `0.8801` to `0.7994` (`-0.0807`) because uniform 256-token pooling re-admits the `84%` sky ring and off-centre neighbours. | Describe as *zero-retraining*, report the `-0.081` centred cost explicitly, and test **2D-RoPE + content-flux pooling** to break the trade-off (Sec 3.12 / 8.4). |
| **16.5** | Supervised ViT "ceiling" | **Valid critique.** A single from-scratch supervised `ViT-S/16` (`0.881`) is a matched-backbone supervised *reference*, not an upper bound (pretrained ConvNeXt Zoobot reaches higher on GZ tasks). | Rename "supervised ceiling" $\to$ "matched-architecture supervised ViT-S/16 reference" and include Zoobot reference lines. |
| **16.6** | SAE vs native `r = 0.659–0.892` = "1-to-1 parity" | **Valid critique.** Spatial $16\times 16$ patch attribution correlation shows overlapping spatial sensitivity, not causal circuit isomorphism. | Replace "1-to-1 parity" with "spatial attribution agreement ($r = 0.66\text{--}0.89$)" and run matched causal patching (Sec 9.4–9.5). |
| **16.7** | Haufe $\Sigma w$ = "true generative direction" | **Valid mathematical critique.** Haufe's theorem guarantees the best *linear* forward encoding model $Z = y a^\top + E$, not geodesic flow on a curved submanifold. | Compare global $\Sigma w$, local kernel $\Sigma(z) w(z)$, tangent-projected $P_{T_z\mathcal{M}} w$, and real $k$-NN galaxy retrieval along each trajectory (Sec 14). |
| **16.8** | "Independent photon noise across views" | **Confirmed physical error (checked `lejepa.py:123`).** Two crops of one SDSS exposure share the *same* underlying detector shot noise on overlapping pixels. Independence holds only for: (i) injected per-view Gaussian sky noise (`sd * randn`), (ii) $D_4$ dihedral rotations mapping asymmetric sky/stars onto mismatched corners, and (iii) non-overlapping outer crop margins. | Correct prose in Chapter 1/2 and directly test synthetic noise (`noise_u_max=0`) vs $D_4$ (`view_d4=False`) vs crop-offset ablations (Sec 4.6). |
| **16.9** | Why full-rank Procrustes ($k=384$) degrades | **Confirmed mathematical error.** Unwhitened Procrustes $\mathrm{Tr}(Q^\top U_k^\top Z_A^\top Z_B V_k)$ weights modes by $\sigma_i^A \sigma_j^B$, NOT equally. Degradation at $k=384$ comes from finite-sample Marchenko–Pastur singular-vector mixing in the tail amplified by the **recipient linear classifier $w_B$ having large weights in low-variance nuisance-cancelling directions** ($\cos(w_B, \Sigma_B w_B) \ll 1$). | Prove via asymmetric $(k_A, k_B)$ Stiefel Procrustes + recipient-only PCR truncation ($V_k V_k^\top w_B$) vs whitened Procrustes (Sec 6.3). |
| **16.10** | Eq. (5) low-rank SNR derivation | **Confirmed factor-of-$r/D$ confusion.** Total variance ratio is $\frac{\mathrm{Tr}(\Sigma_{\text{core}})}{\mathrm{Tr}(\Sigma_{\text{tail}})} = \frac{0.965}{0.035} = \mathbf{27.6}$; per-dimension eigenvalue ratio is $\frac{\bar{\lambda}_{1..16}}{\bar{\lambda}_{17..384}} = 27.6 \times \frac{368}{16} \approx \mathbf{634}$. Multiplying per-axis $634$ by $r/(D-r) = 16/368$ gives expected random-neuron variance SNR $= \mathbf{27.6}$ ($96.5\%$ signal variance per random unit!), dropping to $16/368 = \mathbf{0.0435}$ after whitening ($\Sigma = I$). | Correct Eq. (5) cleanly and pair it with the intra-core Participation Ratio $\mathrm{PR}_{16}$ explaining why 16 signal axes don't jumble extreme poles (Sec 9.1). |
| **16.11** | Neuron cleanliness threshold & multiple testing | **Valid statistical critique.** Picking $\max_{c \in \{1..37\}} \mathrm{AUC}(n, c)$ on one split suffers winner's-curse inflation. | Enforce discovery-split concept assignment $\to$ locked confirmation-split evaluation + sweep $\tau \in [0.60, 0.85]$ + report selectivity margin $\mathrm{AUC}_{(1)} - \mathrm{AUC}_{(2)}$. |
| **16.12** | Cross-telescope & spectroscopic uncertainty | **Valid statistical critique.** `110` cross-telescope anchors and `3,525` spectra require paired bootstrap CIs and anchor-draw variance across 50 random draws. | Report 1,000-resample paired bootstrap 95% CIs and anchor-subsample curves ($N_{\text{anc}} \in \{16..500\}$). |
| **16.13** | Direct observables vs model-derived catalogue fits | **Valid astrophysical distinction.** Simard $(B/T)_r$ and MPA-JHU $\mathrm{sSFR}$ are model-fitted parameters (GIM2D / stellar-population synthesis), whereas $\sigma_v$, $D_n(4000)$, $\mathrm{EW}(\mathrm{H}\alpha)$, and BPT line ratios are direct spectroscopic measurements. | Separate Tables/Figures explicitly into *Direct Spectroscopic Observables* vs *Model-Derived Structural/SPS Catalogues*. |
| **16.14** | Core-16 vs task-specific higher-rank structure | **Confirmed in existing Table 3.** $\sigma_v$ jumps from $R^2 = 0.653$ (`Core-16`) to $0.745$ (`Full 384-D`), and Simard $(B/T)_r$ jumps from $0.711$ to $0.812`! `Core-16` is *not* sufficient for fine central bulge dynamics or tidal mergers. | Establish task-specific minimum sufficient rank $k_{95\%}(t)$ and $k_{99\%}(t)$ across every morphological, dynamical, and spectroscopic target (Sec 3.2 & 11). |

---

### 0.2 Eight Hidden Methodological Traps Caught in Sections 3–14 (and How We Fix Them)

1. **The `SIGReg` Space-Filling Folding Trap (Section 3.3):**
   In `src/galaxy_jepa/objectives/lejepa.py`, `Projector` maps `embed_dim -> 2048 -> 256`, and `SIGReg` pushes 1-D slices in $\mathbb{R}^{256}$ toward $\mathcal{N}(0, 1)$. If the encoder output is hard-bottlenecked to $k = 16$ while `proj_dim` stays `256`, a smooth MLP maps $\mathbb{R}^{16}$ to at most a 16-D submanifold of $\mathbb{R}^{256}$ — forcing violent space-filling folding to look isotropic in 256-D and destroying *linear* decodability inside the 16-D bottleneck!
   - **Fix:** Run a controlled $2\times 2$ (`proj_dim = k` vs `proj_dim = 256`) AND evaluate both linear and $k$-NN/MLP readouts on $z_{\text{bottleneck}} \in \mathbb{R}^k$.
2. **Sensory Patchify Choke vs. Attention Routing Choke vs. Semantic Stream Width (Section 3.5):**
   In `src/galaxy_jepa/models/vit.py`, `patch_embed` is a single linear `Conv2d(3, D, 16, 16)` mapping **$768$ raw pixels $\to D$** before any nonlinearity, `_sincos_2d` requires `D % 4 == 0`, and `_Attention` has $\mathrm{rank}(QK^\top) \le d_{\text{head}} = D / H$. If a naive `D = 16` ViT degrades, it could be because: (a) linear `768 -> 16` patch projection kills shifted high-frequency spiral ridges at layer 0, or (b) $d_{\text{head}} = 4$ cannot route spatial attention across 256 tokens — NOT because morphological state requires $>16$ channels!
   - **Fix:** Add three surgical micro-controls at matched parameters/FLOPs: (i) tiny 2-layer $3\times 3$ nonlinear conv stem (`5K` params) vs linear $16\times 16$ patchify, (ii) decoupled $Q,K$ routing dim ($d_{qk}=32, d_v=D_{\text{res}}=16$), and (iii) a non-transformer **`ConvNeXt-Pico`** ($D=16, 32, 64$) baseline.
3. **2-D Computational State = $N_{\text{tokens}} \times D_{\text{channels}}$ (Section 3.1 & 3.6):**
   Because $83.6\%$ of tokens are empty sky, channel width $D$ is only half of minimal computation.
   - **Fix:** Sweep **spatial token pruning / pooling schedules** ($256 \to 64 \to 16$ foreground tokens at $D = 16..32$) alongside channel funnels, testing whether total active state can shrink $384\times$ ($98,304 \to 256$ scalars).
4. **Label Leakage in the 9-Model Universal Consensus Student (Section 3.9):**
   Three of our nine encoders (Zoobot ConvNeXt-S, ConvNeXt-Nano, MaxViT-S) were trained on Galaxy Zoo human labels. Distilling a student from all 9 models leaks human supervision indirectly!
   - **Fix:** Separate **`Consensus-SSL-6`** (strictly zero astronomy labels across all teachers: LeJEPA, MoCo-v3, I-JEPA, MAE, No-SIGReg/DINOv2) from **`Consensus-All-9`** (cross-paradigm consensus).
5. **Identity-Skip Dominance in Block Jacobians (Section 10.1):**
   Because $F_\ell(z) = z + \Delta_\ell(z)$ and $\|\Delta_\ell\|/\|z\| \approx 0.021$ in MoCo-v3, $J_{F_\ell} = I + J_{\Delta_\ell}$ is $98\%$ identity!
   - **Fix:** Compute JVPs (`torch.func.jvp`) on the **pure residual update** $J_{\Delta_\ell}(z) = \partial (F_\ell(z) - z)/\partial z$ (and separately on $\Delta_{\text{attn},\ell}$ and $\Delta_{\text{MLP},\ell}$), with identity-subtracted commutation discrepancy.
6. **Skip-Stream Scale Mismatch in Zero-Shot Frankenstein Networks (Section 10.2):**
   Pre-norm ViT blocks (`x + attn(LN(x))`) normalise branch inputs via `LN`, *not* the residual skip stream `x`. Because LeJEPA and MoCo-v3 differ by $7\times$ in residual-to-stream norm ratio, pure orthogonal stitching $Q \in O(D)$ corrupts downstream skip ratios.
   - **Fix:** Use unlabelled **Scalar-Scaled Centred Orthogonal Procrustes** $z \mapsto s\, Q (z - \mu_A) + \mu_B$ ($Q \in O(D), s \in \mathbb{R}_+$) and compare against rank-$k$ scaled Procrustes ($k \in \{16, 32, 64, 384\}$) to test whether mid-network computation relies on transient $>16$-D scratchpad channels.
7. **Predictor-Count Asymmetry in Conditional Tomography (Section 11.2):**
   Comparing `Probe(Core-16)` (16 weights) against `Probe(Core-16 + Residual-368)` (384 weights) confounds genuine information with regularisation shrinkage.
   - **Fix:** Use **Dual-Penalty Nested-CV Ridge** ($\lambda_{\text{core}}\|w_{\text{core}}\|_2^2 + \lambda_{\text{res}}\|w_{\text{res}}\|_2^2$) plus **dimension-matched 16-D band increments** (`Core-16 + PCs[17..32]` vs `Core-16 + 16-D noise` + conditional permutation tests).
8. **Single-Mac Compute Budget Reality (Sections 3 & 4):**
   Full `ViT-S/16` takes `8.68 h/epoch` (`34.7 h` per 4-epoch run) on `809,620` cutouts on MPS, and `d1_lejepa_12ep` currently occupies MPS (~66h remaining). Running 60 full trainings naively would take $>1,500$ hours.
   - **Fix:** **3-Tier Staged Execution Protocol** (detailed in Section 7 below):
     - **Tier 0 (CPU / Frozen Embeddings, runs immediately in parallel with `d1_lejepa_12ep`):** All audits, classical & wavelet-scattering baselines, spectral tomography, continuous whitening + theory, group harmonics, MaNGA & environment crossmatches, zero-shot Frankenstein & JVP checks.
     - **Tier 1 (Fast 100k Stratified Screening Corpus, 2 epochs = 6,250 steps, `12–35 min/run` for narrow ViTs once MPS is free):** Matched-exposure screening across width/depth/bottleneck/funnel/distillation sweeps against a matched 100k `D=384` control.
     - **Tier 2 (Full 809,620-Galaxy Confirmatory Runs):** Top 4 Pareto configurations promoted to full 4-epoch pretraining with paired bootstrap non-inferiority gates.

---

## 1. Seven Major Scientific Expansions Added to the Programme

1. **2-D Wavelet Scattering + Analytic $d_{\text{gen}}$-Controlled Toy Manifold (Strengthening Sections 4 & 5):**
   - Add **2-D Morlet Wavelet Scattering Transforms** ($S_0, S_1, S_2$; Mallat 2012, Cheng et al. 2020) — zero learned weights, multi-scale translation-invariant modulus + scale-interaction coefficients — as the strongest possible non-neural baseline. Test *exactly which* tasks separate learned neural geometry from 2nd-order wavelet scattering (predicting failure on phase-coherent bars vs spirals and dust-lane parity).
   - Add a **30-line analytic Sérsic + tilted disc + bar + $m$-arm spiral + PSF + Poisson noise benchmark** (no Rosse dependency) where ground-truth generative dimensionality $d_{\text{gen}} \in \{3, 6, 10, 16\}$ is known exactly. Test the **Curved-Manifold Ambient-Hull Hypothesis**: a smooth $d_{\text{int}} \approx 6\text{--}8$ physical+viewing manifold requires $r_{\text{PCA}} \approx 14\text{--}16$ linear ambient coordinates because of manifold curvature and 2-D angular harmonic pairs $(\cos m\phi, \sin m\phi)$, unifying TwoNN/MLE (`5–9`) with Plato's Key (`14–16`).
2. **Breaking the Survey Coordinate Trade-Off via 2D-RoPE + Foreground Flux Pooling (Expanding Sections 3 & 8.4):**
   - Rather than accepting a trade-off between WCS-centred target specificity (`0.880` centred / `0.567` shifted) and translation-invariant background dilution (`0.800` centred / `0.800` shifted under `pos_embed=0`), test **2-D Rotary Position Embeddings (2D-RoPE)** + **attention-norm / starlight-saliency foreground token pooling** to achieve high target specificity *and* full translation equivariance simultaneously.
3. **Exact Harmonic & Chirality Quotient Atlas Across Depth (`b0 -> b11 -> projector`, Expanding Section 8):**
   - Project representations under continuous circular-masked $SO(2)$ rotations $\alpha \in [0, 2\pi)$ and mirror reflections $P$ into exact irreducible representations of $O(2)$:
     - **Spin-$0^+$ (true scalars):** mass/concentration, colour, bulge fraction, clumpiness.
     - **Spin-$0^-$ (chiral pseudoscalars, odd under mirror reflection!):** clockwise (Z-wise) vs anticlockwise (S-wise) spiral winding sign (validated against GZ2 spiral chirality votes & SpArcFiRe pitch sign).
     - **Spin-$1$ ($m=1$):** off-centre companion displacement & lopsidedness.
     - **Spin-$2$ ($m=2$):** disc ellipticity & stellar bar position angle $(\cos 2\phi, \sin 2\phi)$.
     - **Spin-$3, 4$ ($m=3, 4$):** 3-arm / boxy-peanut / 4-fold harmonics.
   - Test the **Projector Quotient Hypothesis**: LeJEPA's penultimate encoder (`b10`) preserves full $O(2)$ equivariance while the MLP projector (`384 -> 2048 -> 256`) computes $D_4$-invariant polynomials ($u_{\cos}^2 + u_{\sin}^2$) to satisfy view invariance.
4. **Zero-Parameter Two-Transition Whitening Theory & The $\alpha=1$ SAE Crucible (Expanding Section 9):**
   - From the empirical eigenvalue spectrum $\{\lambda_i\}_{i=1}^D$ alone (zero fitted parameters), predict two distinct transitions under partial whitening $z_\alpha = U(\Lambda + \epsilon I)^{-\alpha/2}U^\top(z - \mu)$:
     1. **Intra-core polysemantic mixing** governed by Core-16 Participation Ratio $\mathrm{PR}_{16}(\alpha) = (\sum_{i=1}^{16}\lambda_i^{1-\alpha})^2 / \sum_{i=1}^{16}\lambda_i^{2(1-\alpha)}$.
     2. **Tail-noise swamp cliff $\alpha^*$** solved analytically from $\sum_{i=1}^{16}\lambda_i^{1-\alpha^*} = \sum_{i=17}^{D}\lambda_i^{1-\alpha^*}$.
   - **The $\alpha = 1$ SAE Crucible:** Train identical TopK SAEs at $\alpha = 0$ (anisotropic pancake) and $\alpha = 1$ (isotropic whitened sphere where native & random neurons drop to `0.8%` clean). If SAEs recover clean physical features at $\alpha = 1$, higher-order non-Gaussian sparse structure exists beyond 2nd-order covariance; if SAEs also collapse at $\alpha = 1$, apparent SAE feature cleanliness in low-rank vision encoders was itself driven primarily by the covariance pancake.
5. **MaNGA DR17 Spatially Resolved IFU Crossmatch with Built-In Physical Impossibility Controls (Expanding Section 12.3):**
   - Crossmatch held-out SDSS galaxies against SDSS-IV DR17 **MaNGA `dapall` & MAPS IFU cubes**:
     - **Expected recoverable targets from $16\times 16$ patch tokens:** 2-D stellar velocity dispersion profile $\sigma_*(r)$, radial $D_n(4000)$ & $\mathrm{EW}(\mathrm{H}\alpha)$ star-formation rings, specific stellar angular momentum $\lambda_{R_e}$ (fast vs slow rotators), and $|V_*(x,y)|$ rotation speed envelope.
     - **Built-in physical impossibility controls (must fail near chance unless dust-asymmetry breaks parity):** Line-of-sight Doppler velocity *sign* $\mathrm{sgn}(V_*(x,y))$ (approaching vs receding disc half is invisible in broadband optical continuum!) and kinematically decoupled cores (KDCs) inside round ellipticals.
6. **Dressler Morphology–Density Conditional Independence Test (Expanding Section 12.2):**
   - Crossmatch SDSS DR16 spectroscopic 5th-nearest-neighbour projected density $\Sigma_5$ and group central/satellite status (Yang+07 / Tempel+14) to test $I(\text{Environment}; Z_{\text{res}} \mid Z_{\text{core16}}, M_*, z)$: does galaxy environment leave subtle outer halo/tidal signatures in `PCs 17–64` beyond `Core-16` morphology, stellar mass, and redshift?
7. **12-Epoch Scaling Trajectory (`d1_lejepa_12ep`) Rank Dynamics (Expanding Section 13):**
   - Once `d1_lejepa_12ep` completes all 12 epochs (`303,600` steps), measure whether $3\times$ longer training **sharpens and compresses** Core-16 or **promotes rare intermediate modes** (`PCs 17–32`: mergers, rings, bulge velocity dispersion cues) into higher-SNR shared dimensions.

---

## 2. Structured Experimental Matrix & Hypotheses (Workstreams A–F)

### Workstream A — Reliability Audit, Classical/Wavelet Baselines & Spectral Tomography (Tier 0, Zero GPU Training)
- **A1. Manuscript & Metric Reconciliation (`exp_ext_a1_manuscript_audit.py`):**
  Verify all 14 Section 16 items, attach 1,000-sample paired bootstrap 95% CIs across all 9 models, separate direct observables from GIM2D/SPS model fits, and fix Equations (4)–(5) and Figures 3A, 5C, 7C.
- **A2. Task-Specific Sufficient Rank & Frozen Compression Matrix (`exp_ext_a2_frozen_compression.py`):**
  Sweep $k \in \{1,2,4,8,12,16,24,32,48,64,96,128,256,D\}$ across PCA, Random Johnson–Lindenstrauss projection, Consensus GPA projection, Supervised PLS/CCA, and Small Nonlinear AE bottleneck across 30 GZ2 tasks, 7 EFIGI tasks, 4-m DECaLS, Simard+11, MPA-JHU spectra, and rare mergers/rings. Output $k_{90\%}(t), k_{95\%}(t), k_{99\%}(t)$ per task.
- **A3. Classical, Harmonic & Wavelet Scattering Baselines (`exp_ext_a3_classical_scattering.py`):**
  Compare Raw/Central Pixel PCA, Radial Profiles + Azimuthal Fourier Moments ($m=0..6$), Zernike/Shapelets, CAS + Gini + $M_{20}$ + colour gradients, **2-D Morlet Wavelet Scattering ($S_0, S_1, S_2$)**, Random ConvNet, and Untrained ViT-S/16 on identical splits — including Plato's Key alignment with neural Core-16 and random-rotation cleanliness tests.
- **A4. 8-Band Spectral Tomography & Dual-Penalty Conditional Information (`exp_ext_a4_spectral_tomography.py`):**
  Bands `PC 1–4`, `5–8`, `9–16`, `17–32`, `33–64`, `65–128`, `129–256`, `257–384` (isolated + cumulative + dual-penalty nested-CV Ridge $\Delta R^2$ / $\Delta\mathrm{AUC}$ over `Core-16`) across all morphology, dynamics, spectroscopy, artefacts, and shared-vs-private CCA decomposition.

### Workstream B — Predictive Theory of Neuron Cleanliness & SAE Crucible (Tier 0, CPU / Light MPS)
- **B1. Continuous Partial Whitening & Zero-Parameter Theory (`exp_ext_b1_continuous_whitening.py`):**
  Sweep $\alpha \in \{0.00, 0.05, \dots, 1.00\}$ on all 9 models using split-half discovery/confirmation concept selection, testing theoretical predictions $\Gamma_{\text{SNR}}(\alpha^*)=1$ and $\mathrm{PR}_{16}(\alpha)$.
- **B2. Synthetic Phase Diagram (`exp_ext_b2_cleanliness_phase_diagram.py`):**
  Sweep $(D, r, \mathrm{SNR}, \text{spectral power-law } \gamma, \text{factor correlation } \rho, \text{manifold curvature } \kappa, \text{Laplace/sparse vs Gaussian } s)$ and overlay all 9 real architectures onto the $(r_{\text{eff}}, \Gamma_{\text{SNR}})$ phase plane.
- **B3. Statistical vs. Semantic vs. Causal Cleanliness Triad & $\alpha=1$ SAE Crucible (`exp_ext_b3_sae_and_causal_triad.py`):**
  Compare Native neurons, Haar-random directions, PCA, Varimax, Haufe, Probe weights, and TopK SAEs trained at $\alpha \in \{0.0, 0.5, 1.0\}$ and on `Core-16` vs `Residual-368` under matched-norm Mid-Layer Block-6 causal selectivity.

### Workstream C — Why 16-D? Geometry, Symmetry Groups & Observational Controls (Tier 0 + Targeted Tier 1)
- **C1. Analytic $d_{\text{gen}}$-Controlled Galaxy Toy Model & Manifold Curvature (`exp_ext_c1_synthetic_manifold_controls.py`):**
  Validate TwoNN, Levina–Bickel MLE, local PCA, tangent principal angles, parallel transport holonomy, and Lie-bracket estimators on known analytic manifolds ($S^2, SO(3), T^2$) and synthetic Sérsic+disc+bar+spiral stamps with $d_{\text{gen}} \in \{3,6,10,16\}$.
- **C2. Observational Resolution, Wavelength, PSF/Noise & Population Selection Sweeps (`exp_ext_c2_observational_rank.py`):**
  Resolution ($16^2 \to 256^2$ PSF-convolved), band subsets ($g, r, i$, greyscale, 2-band, $gri$, plus SDSS $gri +$ DECaLS $z$ 4-band crossmatch), SNR/seeing degradation vs repeat SDSS–DECaLS pairs, and balanced/mass-matched/redshift-matched population covariance spectra.
- **C3. Asymmetric $(k_A, k_B)$ Alignment & Shared/Private Decomposition (`exp_ext_c3_alignment_mechanics.py`):**
  Compare Orthogonal Procrustes, Whitened Procrustes, Variance-Weighted Procrustes, Rectangular Stiefel $(k_A, k_B)$, Recipient-only PCR ($V_k V_k^\top w_B$), Multiset CCA, and Reduced-Rank Regression across anchor counts $N \in \{16..5000\}$.
- **C4. $O(2)$ Irreducible Rotational Harmonics & Spiral Chirality (`exp_ext_c4_symmetry_irreps.py`):**
  Fourier spin decomposition ($m = 0^+, 0^-, 1, 2, 3, 4$) across transformer depth and projector space under circular-aperture continuous rotations and reflections.

### Workstream D — Shared Intermediate Computation & Zero-Shot Frankenstein Networks (Tier 0, Inference-Only PyTorch)
- **D1. Residual-Update Jacobian Equivalence (`exp_ext_d1_jacobian_jvp.py`):**
  Compare $Q_{\ell+1} J_{\Delta,\ell}^A(z)$ vs $J_{\Delta,\ell}^B(Q_\ell z) Q_\ell$ via `torch.func.jvp` along Core-16, physical tangent vectors, residual directions, and random controls across LeJEPA, MoCo-v3, I-JEPA, MAE, and independent LeJEPA seeds.
- **D2. Zero-Shot Frankenstein Stitched Networks (`exp_ext_d2_frankenstein_stitching.py`):**
  Stitch early/mid/late blocks across LeJEPA $\leftrightarrow$ MoCo-v3 $\leftrightarrow$ I-JEPA $\leftrightarrow$ Seed-2 using unlabelled Scalar-Scaled Centred Procrustes (full-rank vs rank-$k$ bottlenecked stitching, zero end-to-end retraining, with supervised linear adapter reported separately as an upper-bound control).
- **D3. Checkpoint Developmental Ordering (`exp_ext_d3_developmental_sequence.py`):**
  Track all 14 geometric/cleanliness/causal/equivariance metrics across `c4_lejepa_d4` (`0.25..4.0` ep), `c2_moco_d4`, `c1_ijepa_d4`, `c3_mae_d4`, Seed-2, and live `d1_lejepa_12ep` (`1.0..12.0` ep).

### Workstream E — Minimal Neural Networks & Universal Consensus Distillation (Tier 1 Screening $\to$ Tier 2 Full Corpus)
- **E1. Hard Output & Intermediate Bottlenecks (`exp_ext_e1_hard_bottlenecks.py`):**
  - Output bottleneck $k \in \{4, 8, 12, 16, 24, 32, 64, 128, 384\}$ with `proj_dim = k` vs `proj_dim = 256` decoupling control.
  - Intermediate bottlenecks at `patch_embed`, `b1`, `b3`, `b6`, `b9` comparing Compress-Expand (`384 -> 16 -> 384`), Compress-Stay-Narrow (`384 -> 16`), Global-16-Token collapse, and Token-Preserving 16-Channel stream (zero skip bypass).
- **E2. Native Narrow ViTs, Progressive Funnels, Low-Rank Operators & Micro-Conv Controls (`exp_ext_e2_minimal_architectures.py`):**
  - Native narrow ViTs: $D \in \{16, 24, 32, 48, 64, 96, 128, 192, 384\}$ (`D % 4 == 0`; plus `D = 8, 12` via learned/1D-factorised 2D pos-embed), $L \in \{2, 4, 6, 8, 12\}$, MLP ratio $r \in \{1, 2, 4\}$, plus nonlinear $3\times 3$ conv-stem control, decoupled $(d_{qk}=32, d_v=16)$ routing control, spatial sky-token pruning ($256 \to 64 \to 16$), and `ConvNeXt-Pico` control.
  - Progressive width schedules: Funnel `[128,128,64,64,32,32,16,16]`, `[384,384,192,128,64,32,16,16]`, Expanding `[16,16,32,32,64,64]`, Hourglass `[64,32,16,16,32,64]`.
  - Low-rank factorised operators $W = AB$ ($k \in \{4, 8, 16, 32, 64\}$): post-training SVD vs fine-tuned vs from-scratch.
  - Coordinate trade-off breaker: **2D-RoPE + foreground starlight-flux token pooling**.
- **E3. Core-16 Distillation & Universal Consensus Students (`exp_ext_e3_consensus_distillation.py`):**
  Compare miniature students (`50K`–`500K` params, $40\times$–$400\times$ smaller than `ViT-S/16`'s `21.7M` params) trained via:
  (i) independent LeJEPA from scratch,
  (ii) single-teacher Core-16 distillation (LeJEPA, MoCo-v3, Zoobot, DINOv2),
  (iii) **`Consensus-SSL-6`** (strictly zero astronomy labels), and
  (iv) **`Consensus-All-9`** (9-architecture consensus), under relational + neighbourhood + embedding + SSL view-consistency objectives.
- **E4. Pareto Frontiers & Pre-Registered Non-Inferiority Gates:**
  Strict ($\Delta\text{median AUC} \le 0.005$), Moderate ($\le 0.010$), Loose ($\le 0.020$) via 1,000-sample paired bootstrap CIs, with mandatory rare-morphology (`merger`, `ring`, `dust lane`) and spectroscopic ($\sigma_v, D_n4000$) non-collapse reporting alongside Params, FLOPs, MPS latency (ms/img), and peak memory (MB).

### Workstream F — Astronomical Inference, MaNGA IFU & Anomaly Catalogue (Tier 0, Observational Science)
- **F1. Stronger Nonlinear Spectroscopic & Photometric Baselines (`exp_ext_f1_strong_spec_baselines.py`):**
  Compare Ridge, HistGradientBoosting (GBDT), and 3-layer MLP trained on an expanded **18-feature astronomical baseline** (5-band $ugriz$ magnitudes & colours, spectroscopic/photometric $z$, surface brightness $\mu_{50}$, $R_{50}, R_{90}, C = R_{90}/R_{50}$, Simard Sérsic $n_g, n_r$, $b/a$, radial colour gradient $\Delta(g-i)$, CAS/Gini/$M_{20}$) vs `Frozen Neural` vs `18-Feature + Frozen Neural` ($\Delta R^2$ with paired bootstrap CIs).
- **F2. SDSS-IV DR17 MaNGA Spatially Resolved IFU Crossmatch (`exp_ext_f2_manga_ifu.py`):**
  Crossmatch held-out galaxies with MaNGA `dapall` & MAPS cubes: compare pooled embeddings vs $16\times 16$ patch tokens (`Core-16` vs `Residual`) on $\lambda_{R_e}$, $(V/\sigma)_e$, $\Delta\mathrm{PA}_{\text{kin-phot}}$, radial $D_n(4000)$ & $\mathrm{EW}(\mathrm{H}\alpha)$ gradients, 2-D $\sigma_*(x,y)$ maps, and built-in physical negative controls ($\mathrm{sgn}(V_*)$ & KDCs).
- **F3. Galaxy Environment & Dressler Conditional Independence (`exp_ext_f3_environment.py`):**
  Crossmatch SDSS DR16 spectroscopic $\Sigma_5$ density and group central/satellite catalogues, controlling for $(M_*, z, \text{Core-16})$.
- **F4. Continuous Morphological Atlas, Haufe $k$-NN Validation & Calibrated Rare-Galaxy Discovery (`exp_ext_f4_atlas_and_anomalies.py`):**
  Validate latent walks against real held-out nearest neighbours (Sec 14), separate artefact subspaces (`star/spike/bleed/ghost`) from astrophysical anomalies (Mahalanobis, local tangent residual, cross-model disagreement, cross-telescope disagreement), and produce a precision-audited visual candidate catalogue with explicit false-positive accounting.

---

## 3. Reproducible Registry & Directory Layout

All new experiments will follow a strict separation between reproducible code, immutable raw outputs (with SHA-256 dataset/checkpoint hashes, seeds, and bootstrap CIs), and manuscript figure generators:

```text
experiments/
  registry.json                  # Machine-readable manifest (question, H1, H0, seed, split_hash, ckpt_sha256, status)
  common/                        # Shared bootstrap CI, split-lock verifier, dual-penalty Ridge, Procrustes/CCA, FLOP/latency profiler
  a_reliability_and_baselines/   # A1 audit, A2 frozen compression, A3 classical + wavelet scattering, A4 8-band tomography
  b_neuron_cleanliness/          # B1 continuous whitening + theory, B2 synthetic phase diagram, B3 causal triad + alpha=1 SAE
  c_geometry_and_symmetries/     # C1 synthetic d_gen manifold, C2 observational rank, C3 alignment mechanics, C4 O(2) irreps
  d_intermediate_computation/    # D1 JVP residual Jacobians, D2 zero-shot Frankenstein networks, D3 checkpoint emergence
  e_minimal_networks/            # E1 hard bottlenecks, E2 narrow/funnel/low-rank/ConvNeXt-Pico/2D-RoPE, E3 consensus students
  f_astronomical_inference/      # F1 18-feature GBDT/MLP spec baselines, F2 MaNGA IFU, F3 environment, F4 rare-galaxy atlas
```
