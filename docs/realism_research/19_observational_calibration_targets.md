# 19 — Observational Calibration Targets per Morphology (sizes, colours, structure, dust, morphology statistics, evaluation)

Compiled: 2026-12-11. Scope: the numbers a procedural galaxy renderer must hit once its output is forward-modelled into SDSS-like `(g, r, i)` stamps at 0.396″/px and compared with GZ2 `probe_v2` cohorts (`gz2_corpus.md` §3–§7). It focuses on the two current failures: renders whose **r50 is about 1.4″ too small** and whose **g−r is about 0.32 mag too blue** against matched SDSS cohorts. It extends `10_related_work_and_simulation_benchmarks.md`, which already covers Jin 2024 GANomaly, ERGO-ML, Smith 2022 SGD, TNG50-SKIRT and Procedura; those are not repeated here. BibTeX: `docs/research/BIBLIOGRAPHY.bib`.

**Verification legend.** **[V]** = the number was read by us from the arXiv full text (PDF → `pdftotext`) on 2026-12-11. **[A]** = abstract only. **[C]** = we computed it from verified published coefficients; the method is stated. **[L]** = computed from the local `probe_v2/metadata.csv` (RAW vote fractions, n = 230,349), using one in-memory read. **[U]** = not verified, so do not use it as a hard target. Every arXiv ID below was checked against its arxiv.org abstract page (title and first author). PDFs that are stored locally live at `docs/research/papers/<id>.pdf`; old-style IDs are written `astro-ph_NNNNNNN.pdf`.

---

## 0. What the repo already has, and what it lacks

- `probe_v2/metadata.csv` (`src/galaxy_jepa/data/metadata.py` L196–L250) contains: `specz`, `petroRad_r` (the **Petrosian radius**, not R50), `petroRadErr_r`, `modelMag_r`, `modelMagErr_r`, `psfWidth_r`, `expAB_r`, `deVAB_r`, and the RAW GZ2 vote fractions. There is **no g-band photometry, no `petroR50_r`/`petroR90_r`, no `fracDeV_r`, no `extinction_{g,r}`, no k-corrections, and no stellar mass or SFR.**
- Consequence: the 1.4″ and 0.32 mag deficits must either be (a) **measured on the FITS stamps themselves**, by running one photometry code on both real and rendered stamps (preferred, since it is like-for-like), or (b) matched against an extra CasJobs pull: `PhotoObjAll.{petroR50_r, petroR90_r, petroMag_g, petroMag_r, modelMag_g, fracDeV_r, extinction_g, extinction_r}`, plus the MPA-JHU or GSWLC masses and SFRs, plus the Simard 2011 / Mendel 2014 bulge–disc tables (VizieR). Option (b) is a recommendation and is **not** implemented here.
- **[L] corpus quantiles (5/16/50/84/95 %):** `specz` = 0.024 / 0.038 / 0.075 / 0.119 / 0.151. `petroRad_r` = 3.47 / 4.41 / 6.49 / 10.18 / 14.73″. `modelMag_r` = 14.78 / 15.61 / 16.48 / 16.89 / 17.03. `psfWidth_r` = 1.04 / 1.14 / 1.33 / 1.57 / 1.72″. `expAB_r` median 0.67.
  - Galaxies with RAW smooth fraction > 0.8 (41.9 % of the corpus) have median `petroRad_r` 5.38″ and median z 0.084.
  - Galaxies with RAW features fraction > 0.8 (11.4 %) have median `petroRad_r` 10.52″ and median z 0.059.
  - RAW fractions are redshift-biased (see §4), so these are **cohort descriptors, not physical type fractions**.
- Note: Willett 2013 §2 [V] says the GZ2 JPEGs were "scaled to (0.02×petroR90_r) arcsec per pixel". `gz2_corpus.md` quotes 0.024. This is irrelevant for the FITS stamps, but worth correcting there.

---

## 1. Sizes: size–luminosity and size–mass relations, Petrosian versus half-light radii

**Shen et al. 2003, "The size distribution of galaxies in the SDSS"**, MNRAS 343, 978 — arXiv:astro-ph/0301527, DOI 10.1046/j.1365-8711.2003.06740.x. PDF stored.
- **What we take [V]:** R50 is log-normal at fixed M, with median R̄ and dispersion σ_lnR (eq. 12). Cosmology is h = 0.7, Ωm = 0.3, and 32 % of galaxies are early types under the c = 2.86 cut.
  - **Early types:** log(R̄/kpc) = −0.4 a M + b (eq. 14).
  - **Late types:** log(R̄/kpc) = −0.4 α M + (β−α) log[1+10^(−0.4(M−M0))] + γ (eq. 15).
  - **Late-type scatter:** σ_lnR = σ2 + (σ1−σ2)/[1+10^(−0.8(M−M0))] (eq. 16).
- **Table 1, Fig. 4 [V]** (r-band **Petrosian** R50 against Petrosian M_r; early types are c > 2.86): a = 0.60, b = −4.63; α = 0.21, β = 0.53, γ = −1.31, M0 = −20.52, σ1 = 0.48, σ2 = 0.25.
- **Fig. 6 [V]** (Sérsic r-band R50,S, split at n = 2.5): a = 0.65, b = −5.06; α = 0.26, β = 0.51, γ = −1.71, M0 = −20.91, σ1 = 0.45, σ2 = 0.27.
- **Mass form (z-band Sérsic, Fig. 11) [V]:** early types R̄ ∝ M*^0.56. Late types follow R̄ ∝ M*^0.14 with σ_lnR = 0.47 below M0 ≈ 10^10.6 M☉, and R̄ ∝ M*^0.39 with σ_lnR = 0.34 above it.
- **How the loop uses it:**
  - This is the **primary angular-size target**, because it uses the same SDSS Petrosian R50 the cohort has.
  - Sample the preset R50 log-normally from eqs 14–16 at the cohort's M_r. Convert with the angular-diameter distance D_A(z), not D_L (D_L would shrink sizes by (1+z)²).
  - Judge metric: Δ median R50 and a KS test per (type, M_r) bin.

**[C] Worked angular sizes from Shen Fig. 4 coefficients** (flat ΛCDM, H0 = 70, Ωm = 0.3; numerical D_A; values are Petrosian R50 in kpc, then arcsec):

| z (kpc/″) | M_r = −20 late / early | −21 late / early | −22 late / early |
|---|---|---|---|
| 0.05 (0.977) | 2.74 kpc = 2.80″ / 1.48 = 1.51″ | 3.84 = 3.93″ / 2.57 = 2.63″ | 5.74 = 5.87″ / 4.47 = 4.57″ |
| 0.08 (1.510) | 1.81″ / 0.98″ | 2.54″ / 1.70″ | 3.80″ / 2.96″ |
| 0.12 (2.163) | 1.26″ / 0.68″ | 1.78″ / 1.19″ | 2.65″ / 2.06″ |

**Implication:** a 1.4″ deficit is **comparable to the whole R50** of a typical cohort galaxy. A loss that large points to a systematic error in distance, PSF or profile (§8), not to fine tuning of presets.

**Lange et al. 2015, "GAMA: mass–size relations of z < 0.1 galaxies subdivided by Sérsic index, colour and morphology"**, MNRAS — arXiv:1411.6355, DOI 10.1093/mnras/stu2467. PDF stored.
- **What we take [V]:**
  - Sizes are **semi-major-axis** half-light radii R_e from GALFIT 2D Sérsic fits, for 8399 galaxies at 0.01 < z < 0.1. The fit is R_e = a·M*^b (kpc, M☉; eq. 2).
  - r band, **morphology cut** (Tables 2–3): late types a = 37.24×10⁻³, b = 0.20 (giving 3.7 kpc at 10^10 M☉); early types a = 4.19×10⁻⁵, b = 0.46 (giving 1.7 kpc at 10^10 and 4.8 kpc at 10^11 M☉) [C].
  - Sérsic-cut r band: late types a = 27.72×10⁻³, b = 0.21; early types a = 8.37×10⁻⁵, b = 0.44.
  - Sizes shrink by 13 % from g to K_s at 10^10 M☉ [V abstract]. Their r/z size ratios for converting Shen are 1.075 (late) and 1.123 (early) [V].
- **How the loop uses it:**
  - Use this when presets are parameterised by stellar mass.
  - Remember that semi-major R_e > circularised R_e = R_e·√q, which matters for inclined discs.
  - The g < r < i size ordering is a **colour-gradient target**: real galaxies are redder in the centre.

**van der Wel et al. 2014, "3D-HST+CANDELS: the evolution of the galaxy size–mass distribution since z = 3"**, ApJ 788, 28 — arXiv:1404.2844, DOI 10.1088/0004-637X/788/1/28. PDF stored.
- **What we take [V]:** Table 1 at **z = 0.25** gives R_eff/kpc = A (M*/5×10^10)^α, using semi-major R_eff at rest-frame 5000 Å.
  - Early types: log A = 0.60, α = 0.75, σ_logR = 0.10.
  - Late types: log A = 0.86, α = 0.25, σ_logR = 0.16.
  - Table 2 gives z = 0.25 late-type medians (log kpc) of 0.49, 0.61, 0.66, 0.83 at log M* = 9.25, 9.75, 10.25, 10.75.
- **How the loop uses it:** an upper-z sanity check for the z > 0.12 tail of the cohort. Use the scatter values as the σ for preset draws.

**Bernardi et al. 2010, "Galaxy luminosities, stellar masses, sizes, velocity dispersions as a function of morphological type"**, MNRAS — arXiv:0910.1093, DOI 10.1111/j.1365-2966.2010.16425.x.
- **What we take [A]:** their size estimate is a seeing-corrected analogue of cmodel. Ellipticals carry about 20 % of ρ_Lr; including S0s and Sas raises this to 33 % and then 50 %.
- **How the loop uses it:** a check on the type mixture of luminosity density.

**Bernardi et al., "Systematic effects on the size–luminosity relation: dependence on model fitting and morphology"** — arXiv:1211.6122 (journal version not verified) [A].
- **What we take:**
  - Fitting a single Sérsic profile to two-component systems **overestimates** the half-light radius as n increases.
  - S0s are about 15 % smaller than Es at fixed L, and faint Sbs are more than 25 % smaller than faint Scds.
  - Neither relation is a pure power law; the special mass scales are about 3×10^10 and 2×10^11 M☉.
- **How the loop uses it:** gives size offsets per sub-type (S0 against E, Sb against Scd) for the preset families.

**Graham & Driver 2005, "A concise reference to (projected) Sérsic R^(1/n) quantities …"**, PASA 22, 118 — arXiv:astro-ph/0503176, DOI 10.1071/AS05001.
- **What we take [V]:** the SDSS-style Petrosian flux (inside 2R_P with 1/η(R_P) = 0.2) **under-estimates** total light by 17.1 % for n = 4 and by 44.7 % for n = 10. It is nearly complete for exponentials.
- **How the loop uses it:**
  - Petrosian R50 is smaller than the true Sérsic R_e for n ≳ 2, because the light outside 2R_P is lost.
  - **Never compare a preset's intrinsic R_e with SDSS `petroR50`.** Run Petrosian photometry on the forward-modelled render instead.

**Strauss et al. 2002, "Spectroscopic target selection in the SDSS: the Main Galaxy Sample"**, AJ 124, 1810 — arXiv:astro-ph/0206225, DOI 10.1086/342343 [title verified].
- **What we take:** the canonical definition of the SDSS Petrosian quantities (Masters 2010 cites it for exactly this).
- **How the loop uses it:** reference specification for a `petrosian_r50()` judge function.

---

## 2. Colours: bimodality, k-corrections, Galactic reddening, bulge and disc colours

**Strateva et al. 2001, "Color separation of galaxy types in the SDSS imaging data"**, AJ 122, 1861 — arXiv:astro-ph/0107201, DOI 10.1086/323301.
- **What we take [V]:**
  - In **observed-frame** colour, the optimal type separator is u*−r* = 2.22. It stays roughly constant out to z ~ 0.4 because evolutionary tracks run nearly parallel to it.
  - 97.6 % of spectroscopic early types have u*−r* ≥ 2.22.
  - The concentration separator is C = R90/R50 ≈ 2.6.
- **How the loop uses it:** a coarse sanity check on observed colour versus type that needs no k-correction.

**Baldry et al. 2004, "Quantifying the bimodal color–magnitude distribution of galaxies"**, ApJ 600, 681 — arXiv:astro-ph/0309710, DOI 10.1086/380092. PDF stored.
- **What we take [V]:** the sample is 0.004 < z < 0.08, using **rest-frame** model u−r with h70. Each colour mean or dispersion follows T(M_r) = p0 + p1(M_r+20) + q0 tanh[(M_r−q1)/q2] (Table 1):
  - red mean: p0 = 2.279, p1 = −0.037, q0 = −0.108, q1 = −19.81, q2 = 0.96;
  - red σ: 0.152, 0.008, 0.044, −19.91, 0.94;
  - blue mean: 1.790, −0.053, −0.363, −20.75, 1.12;
  - blue σ: 0.298, 0.014, −0.067, −19.90, 0.58.
  - The optimal divider is C′_ur = 2.06 − 0.244 tanh[(M_r+20.07)/1.09].
- **How the loop uses it:** a per-M_r Gaussian target for the integrated rest-frame u−r of red and blue presets. g−r must be matched with SDSS g−r directly, because our renders have no u band.

**Blanton & Moustakas 2009, "Physical properties and environments of nearby galaxies"**, ARA&A 47, 159 — arXiv:0908.3017, DOI 10.1146/annurev-astro-082708-101734 [title verified; no numbers taken].
- **What we take:** a review framing of the red sequence, blue cloud and green valley, and of the 0.1-shifted band convention (^0.1(g−r)).
- **How the loop uses it:** the conventions section. Shen 2003 also used ^0.1(g−r).

**Blanton & Roweis 2007, "K-corrections and filter transformations in the ultraviolet, optical, and near infrared" (kcorrect)**, AJ 133, 734 — arXiv:astro-ph/0606170, DOI 10.1086/510127. PDF stored.
- **What we take:** the reference k-correction code. Masters 2010 and Shen 2003 use kcorrect-family k-corrections.
- **How the loop uses it:** an offline check of renderer SEDs. Push the preset's rest-frame SED through kcorrect-style template fitting and confirm that the observed-frame g−r matches.

**Chilingarian, Melchior & Zolotukhin 2010, "Analytical approximations of K-corrections in optical and near-infrared bands"**, MNRAS 2010 — arXiv:1002.2360, DOI 10.1111/j.1365-2966.2010.16506.x. PDF stored.
- **What we take [V]:** K(z, colour) = Σ a_xy z^x (m1−m2)^y, valid for z < 0.5, using the **observed** colour. Tables A2 and A3 give the g and r bands as functions of observed g−r.
- **[C] Evaluated from Tables A2/A3** as K(g−r) = K_g − K_r:
  - observed g−r = 0.9 (red sequence): 0.083 / 0.161 / 0.235 at z = 0.05 / 0.10 / 0.15;
  - observed g−r = 0.7: 0.072 / 0.127 / 0.176;
  - observed g−r = 0.5 (blue): 0.054 / 0.089 / 0.123.
- **How the loop uses it:**
  - A renderer that emits **rest-frame band colours, or applies rest-frame SED weights to observer-frame filters without redshifting the SED, is too blue by about 0.09–0.16 mag at the cohort median z ≈ 0.08–0.10.** That is roughly half of the observed 0.32 mag deficit.
  - The forward model must redshift the SED by (1+z) before integrating through the SDSS g, r, i response curves.
  - Use these polynomials as a unit test: render the preset at z = 0, then at the cohort z, and check that Δ(g−r) equals K(g−r).

**Schlafly & Finkbeiner 2011, "Measuring reddening with SDSS stellar spectra and recalibrating SFD"**, ApJ 737, 103 — arXiv:1012.4804, DOI 10.1088/0004-637X/737/2/103.
- **What we take [V]:** for R_V = 3.1, A_b/E(B−V)_SFD = 4.239, 3.303, 2.285, 1.698 and 1.263 for u, g, r, i, z. So **E(g−r) = 1.018 E(B−V)_SFD**.
- **How the loop uses it:** the real FITS stamps are **not de-reddened**, so the forward model must apply per-object Milky Way extinction. Take it from `extinction_g` and `extinction_r` (not yet pulled) or from SFD at (ra, dec). The size is a few hundredths of a magnitude at high latitude [U for the typical value], but it is systematic and always reddens.

**Mendel et al. 2014, "A catalog of bulge, disk, and total stellar mass estimates for the SDSS"**, ApJS 210, 3 — arXiv:1310.8304, DOI 10.1088/0067-0049/210/1/3. PDF stored.
- **What we take [V], Table B2:** an empirical (B/T)_r → (B/T)_g and g−r relation, with σ(g−r) about 0.13–0.23. The g−r values are presumably observed-frame, since they were used to build apparent-magnitude simulations [U]:

  | (B/T)_r | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | g−r | 0.54 | 0.62 | 0.71 | 0.78 | 0.84 | 0.87 | 0.88 | 0.87 | 0.86 | 0.87 | 0.90 |
  | σ(g−r) | 0.23 | 0.19 | 0.18 | 0.16 | 0.15 | 0.15 | 0.13 | 0.14 | 0.14 | 0.15 | 0.18 |

  - (B/T)_g ≈ (B/T)_r within about 0.01–0.02 (σ about 0.07–0.12).
  - Table 7 gives the green-valley and red-sequence g−r at log M* = 10 as 0.60 and 0.70, with a colour–mass slope of 0.06 per dex.
  - Typical statistical uncertainty on bulge, disc and total mass is about 0.15 dex, with about 60 % extra systematic uncertainty [A].
- **How the loop uses it:** **this is the single most useful colour target.** Bin the cohort by a B/T proxy (GZ2 `t05` bulge prominence, or Simard B/T after cross-matching) and require that the render's integrated g−r follows this table. A render with B/T ≈ 0.2 should have g−r ≈ 0.71, not about 0.4.

**Simard et al. 2011, "A catalog of bulge+disk decompositions and updated photometry for 1.12 million galaxies in the SDSS"**, ApJS 196, 11 — arXiv:1107.1518, DOI 10.1088/0067-0049/196/1/11. PDF stored.
- **What we take [A]:** PSF-convolved, simultaneous g and r fits with three models: pure Sérsic, n_b = 4 bulge + disc, and free-n_b bulge + disc. The preferred model is chosen by F-test. The catalogue includes rest-frame bulge and disc colours, and photometric errors stay below 0.1 mag down to g ≈ 19 and r ≈ 18.5.
- **How the loop uses it:** cross-match by `dr7objid` to obtain per-galaxy **bulge g−r, disc g−r, B/T, R_e, R_d and n**. The bulge and disc colour distributions set the colours of the two preset components separately.

**Schawinski et al. 2014, "The green valley is a red herring: Galaxy Zoo reveals two evolutionary pathways …"**, MNRAS — arXiv:1402.4814, DOI 10.1093/mnras/stu327.
- **What we take [A]:** most blue star-forming galaxies have significant discs and quench slowly while keeping late-type morphology. Blue early types are a small, fast-crossing population.
- **How the loop uses it:** a prior that red discs and green-valley spirals exist, which matters for preset colour sampling within the "spiral" family.

---

## 3. Structure, axis ratios and inclination-dependent attenuation (the key to "too blue")

**Meert, Vikram & Bernardi 2015, "A catalogue of 2D photometric decompositions in the SDSS-DR7 spectroscopic main galaxy sample"**, MNRAS — arXiv:1406.4179, DOI 10.1093/mnras/stu2333. PDF stored.
- **What we take [A]:** about 7×10^5 PSF-corrected r-band fits (deV, Sérsic, deV+Exp, Sérsic+Exp) with physically motivated flags. More than 90 % of two-component fits are usable. **Bars bias bulge parameters**, and about 15 % of two-component bulges are resolution-affected.
- **How the loop uses it:** gives the per-galaxy Sérsic n and B/T targets. It also warns that bars inflate fitted "bulges", so bulge-to-bar presets should be judged on images, not on catalogue B/T alone.

**Padilla & Strauss 2008, "The shapes of galaxies in the SDSS"**, MNRAS 388, 1321 — arXiv:0802.0877, DOI 10.1111/j.1365-2966.2008.13480.x. PDF stored.
- **What we take [V]:**
  - Spiral discs have thickness/diameter **γ = 0.21 ± 0.02** and face-on ellipticity ln e = −2.33 ± 0.79.
  - Ellipticals are oblate, with minor/middle axis ratios of 0.41 ± 0.03 at M_r ≈ −18 and 0.76 ± 0.04 at M_r ≈ −22.5.
  - Edge-on r-band extinction is E0 ≈ 0.45 mag at median colours, 1 mag for g−r > 0.9, and 1.9 mag for compact luminous discs.
  - Ignoring dust makes the inferred discs rounder by up to 60 %.
- **How the loop uses it:** disc thickness ranges for presets. The observed b/a distribution per type is a judge statistic, compared against `expAB_r` and `deVAB_r` measured on the render.

**Rodríguez & Padilla 2013, "The intrinsic shape of galaxies in SDSS/Galaxy Zoo"**, MNRAS — arXiv:1306.3264, DOI 10.1093/mnras/stt1168. PDF stored.
- **What we take [V]:** with GZ-selected types, spirals have mean minor/major **0.267 ± 0.009**, mean disc ellipticity 0.215 ± 0.013, and edge-on r-band extinction E0 = 0.284 (+0.015/−0.026). Ellipticals have mean minor/major **0.584 ± 0.006**. Brighter ellipticals are more spherical, and redder spirals are dustier.
- **How the loop uses it:** the preferred source for GZ-consistent intrinsic shapes. Draw presets from these distributions with isotropic viewing angles, then compare the projected q histograms.

**Unterborn & Ryden 2008, "Inclination-dependent extinction effects in disk galaxies in the SDSS"**, ApJ — arXiv:0801.2400, DOI 10.1086/591898.
- **What we take [V]:** for exponential discs (fracDeV < 0.1) at z < 0.06, dimming is ΔM_r = 1.27 (log q)². Face-on discs (q > 0.9) get 0.096 mag redder in u−r per magnitude brighter; edge-on discs (q < 0.3) get 0.265 mag redder per magnitude. Intrinsic γ ≈ 0.22 and ε ≈ 0.08.
- **How the loop uses it:** the inclination-dimming law for disc presets. The luminosity-dependent edge-on reddening slope means bright discs need **more** dust.

**Maller, Berlind, Blanton & Hogg 2009, "The intrinsic properties of SDSS galaxies"**, ApJ 691, 394 — arXiv:0801.3286, DOI 10.1088/0004-637X/691/1/394.
- **What we take [A]:** inclination corrections reach up to 1.2 mag in g (median 0.3 mag). They depend strongly on Sérsic n and weakly on luminosity, except in u. The red-to-blue ratio goes from 1:1 (observed) to 1:2 (intrinsic) over −22.75 < M_K < −17.75.
- **How the loop uses it:** shows that **observed SDSS colour distributions already include dust**. A dust-free renderer drawn from "intrinsic" colours will be too blue at every inclination.

**Driver et al. 2007, "MGC: the B-band attenuation of bulge and disc light …"**, MNRAS 379, 1022 — arXiv:0704.2140, DOI 10.1111/j.1365-2966.2007.11862.x.
- **What we take [A]:** central face-on B-band opacity is τ_B^f = 3.8 ± 0.7. Attenuation runs from **0.2 to 1.1 mag for discs and 0.8 to 2.6 mag for bulges**, depending on inclination. Dust absorbs 37 % of disc photons and 71 % of bulge photons.
- **How the loop uses it:** **even face-on discs are attenuated**, and bulges seen through discs are heavily attenuated and reddened. This also makes the observed half-light radius larger than the stellar one (§8), so central dust is one physical cause of renders that are both too compact and too blue.

**Masters et al. 2010, "Galaxy Zoo: dust in spirals"**, MNRAS — arXiv:1001.1744, DOI 10.1111/j.1365-2966.2010.16335.x. PDF stored.
- **What we take [V]:** 24,276 well-resolved GZ spirals (0.01 < z < 0.09, r90 > 10″), with model colours corrected for Galactic extinction and mildly k-corrected. The fit is (λ−z) = C0 + γ log(a/b) (Table 2):

  | Sample | (g−z) C0 / γ / Δ0 | (r−z) C0 / γ / Δ0 | ⇒ face-on g−r; edge-on Δ(g−r) [C] |
  |---|---|---|---|
  | All big spirals | 0.969 / 0.39 / 0.27 | 0.418 / 0.25 / 0.18 | 0.55; +0.09 |
  | "Bulgy" (fDeV > 0.5) | 1.198 / 0.48 / 0.34 | 0.547 / 0.28 / 0.20 | 0.65; +0.14 |
  | "Disky" | 0.842 / 0.45 / 0.45 | 0.349 / 0.28 / 0.28 | 0.49; +0.17 |
  | "Pure disk" | 0.766 / 0.40 / 0.40 | 0.303 / 0.26 / 0.26 | 0.46; +0.14 |

  - Face-on to edge-on extinction is at least 0.7, 0.6, 0.5 and 0.4 mag in u, g, r and i.
  - The face-on colour of bulgy spirals is redder than the edge-on colour of disky spirals.
  - Reddening peaks for disky spirals at M_r ≈ −21.5.
- **How the loop uses it:** **the inclination–colour slope is a direct judge test.** Bin rendered and real spirals by log(a/b) and fit the slope. A dust-free renderer shows a slope of about 0.
- Caveat: the C0 values are rest-ish colours (small k-correction applied). Compare them with K-corrected render colours, or add §2's K(g−r).

---

## 4. Morphology statistics (GZ2 and derivatives)

**Willett et al. 2013, "Galaxy Zoo 2: detailed morphological classifications for 304,122 galaxies from the SDSS"**, MNRAS — arXiv:1308.3496, DOI 10.1093/mnras/stt1458. PDF stored.
- **What we take [V]:** the main sample is m_r ≤ 17.0 (extinction-corrected), petroR90_r > 3″ and 0.0005 < z < 0.25. Debiased type fractions are flat over 0.01 < z < 0.085 in the luminosity-limited sample (M_r < −20.89). More than about 90 % of classifications agree with professional ones.
- **How the loop uses it:** defines the cohort selection that renders must reproduce, including the r90 > 3″ floor.

**Hart et al. 2016, "Galaxy Zoo: comparing the demographics of spiral arm number and a new method for correcting redshift bias"**, MNRAS — arXiv:1607.01019, DOI 10.1093/mnras/stw1588. PDF stored.
- **What we take [V], Table 2** (luminosity-limited spirals; debiased N = 17,957):
  - Arm-number fractions are m = 1 / 2 / 3 / 4 / 5+ = 0.05 / 0.62 / 0.20 / 0.06 / 0.06. The raw values are 0.04 / 0.72 / 0.14 / 0.05 / 0.04.
  - Mean g−i is 0.83 / 0.86 / 0.75 / 0.74 / 0.75 (σ about 0.15–0.19).
  - **Many-armed spirals are about 0.1 mag bluer in g−i.**
- **How the loop uses it:** arm-number prior for spiral presets. Colour must correlate with arm number, so a flocculent preset should be bluer than a grand-design one.
- `gz2_corpus.md` mandates RAW fractions for JEPA. For **physical** priors use Hart's debiased fractions; for **cohort matching** use RAW.

**Hart et al. 2017, "Galaxy Zoo and SpArcFiRe: constraints on spiral arm formation mechanisms from spiral arm number and pitch angles"**, MNRAS — arXiv:1708.04628, DOI 10.1093/mnras/stx2137. PDF stored.
- **What we take [V]:** in a stellar-mass-complete sample of 6,222 spirals, the mean pitch angle is **18.0°** (16th–84th percentile 12.2°–26.1°). S4G gives 19.0° (13.5°–25.7°), and the distributions peak at about 15–20°. Strong bars loosen arms by 4–6°, many-arm spirals are about 2° looser, and higher B/T gives fewer, looser arms.
- **How the loop uses it:** pitch-angle ranges for presets, conditioned on bar and arm number. A future judge could run SpArcFiRe on renders.

**Masters et al. 2011, "Galaxy Zoo: bars in disc galaxies"**, MNRAS — arXiv:1003.0449, DOI 10.1111/j.1365-2966.2010.17834.x. PDF stored.
- **What we take [V]:** in a volume-limited sample of 13,665 discs (0.01 < z < 0.06, M_r < −19.38), **29.4 ± 0.5 % are barred**. The bar fraction rises with redder g−r, lower luminosity and bigger bulges; more than half of red, bulge-dominated discs are barred.
- **How the loop uses it:** a conditional bar prior p(bar | g−r, B/T). It also means barred presets should be redder on average.

**Darg et al. 2010a, "Galaxy Zoo: the fraction of merging galaxies in the SDSS and their morphologies"**, MNRAS — arXiv:0903.4937, DOI 10.1111/j.1365-2966.2009.15686.x.
- **What we take [V]:** 3003 merging pairs at 0.005 < z < 0.1. The volume-limited (M_r < −20.55) major-merger fraction is **1–3 × C %, with C ≈ 1.5**. The spiral-to-elliptical ratio in mergers is about 2× the global value.

**Darg et al. 2010b** — arXiv:0903.5057, DOI 10.1111/j.1365-2966.2009.15786.x.
- **What we take [A]:** mergers have a wider colour spread with a **blue tail**, and star-forming mergers have roughly doubled SFR.
- **How the loop uses both:** a merger-preset prior of a few per cent, and the merger colour distribution should be wider and bluer.

**Kaviraj et al. 2012, "Galaxy Zoo: dust and molecular gas in early-type galaxies with prominent dust lanes"**, MNRAS 423, 49 — arXiv:1107.5306, DOI 10.1111/j.1365-2966.2012.20957.x.
- **What we take [A]:** 352 dust-lane ETGs at 0.01 < z < 0.07. Two-thirds are disturbed, and they have bluer UV-optical colours and much higher AGN fractions.
- **How the loop uses it:** dust-lane ETG presets should be rare, disturbed and slightly bluer. An overall dust-lane fraction was **not** found in a verified source [U].

**[L] RAW `probe_v2` fractions:**
- Among galaxies reaching t02 (N_t02 ≥ 10; 45.6 % of the corpus), 14.2 % have edge-on "yes" > 0.8.
- Among galaxies reaching t03 (N ≥ 10; 33.7 %), 20.6 % have bar > 0.5.
- 2.0 % have odd > 0.5 and merger > 0.5.
- 0.06 % have odd > 0.5 and dust lane > 0.5.

These are RAW and redshift-biased. Use them only as cohort-matching sanity numbers for render populations scored by the same GZ-style classifier.

---

## 5. Stellar populations and the star-forming sequence

**Kauffmann et al. 2003, "Stellar masses and star formation histories for 10^5 galaxies from the SDSS"**, MNRAS 341, 33 — arXiv:astro-ph/0204055 [title verified].
- **What we take:** the MPA-JHU stellar masses (with D4000 and Hδ_A) that underpin most SDSS mass catalogues.
- **How the loop uses it:** source of M* for cohort matching after the extra pull.

**Brinchmann et al. 2004, "The physical properties of star-forming galaxies in the low-redshift universe"**, MNRAS 351, 1151 — arXiv:astro-ph/0311060.
- **What we take [A]:** aperture-corrected SFRs for z < 0.2. Most star formation is in galaxies of 10^10–10^11 M☉, typically high-surface-brightness discs. About 20 % of star formation is in starbursts.
- **How the loop uses it:** the SFR side of a preset's star-formation history, linking young-star (blue splat) luminosity fraction to M*.

**Salim et al. 2007, "UV star formation rates in the local universe"**, ApJS 173, 267 — arXiv:0704.3611, DOI 10.1086/519218.
- **What we take [V]:** for pure star-forming galaxies (BPT, no AGN), log(SFR/M*) = −0.35 (log M* − 10) − 9.83 (eq. 11). For a colour-selected (NUV−r < 4) sample, the slope is −0.17 above log M* = 9.4 (intercept −9.65) and −0.53 below it (intercept −9.87) (eq. 12). The intrinsic 1σ width is 0.5 dex, and the sequence ends at 3×10^11 M☉.
- **How the loop uses it:** preset sSFR ranges, used to set the young/old population mix that determines g−r.

**Salim et al. 2016, "GALEX–SDSS–WISE Legacy Catalog (GSWLC)"**, ApJS 227, 2 — arXiv:1610.00712, DOI 10.3847/0067-0049/227/1/2.
- **What we take [A]:** SED-fit M*, SFR and **dust attenuation** for about 700,000 SDSS galaxies at z < 0.3. Main-sequence sSFRs agree within 0.1 dex across methods.
- **How the loop uses it:** cross-match for per-galaxy A_V priors, so preset dust is drawn from the cohort's measured attenuation instead of being tuned by hand.

**Gallazzi et al. 2005, "The ages and metallicities of galaxies in the local universe"**, MNRAS 362, 41 — arXiv:astro-ph/0506539.
- **What we take [A]:** low-mass galaxies are young and metal-poor and massive ones old and metal-rich, with a rapid transition over 3×10^9 ≲ M* ≲ 3×10^10 M☉.
- **How the loop uses it:** bulge and disc SSP age/Z ranges per mass bin. Too-young or too-metal-poor bulges are a "too blue" cause.

---

## 6. Evaluating generated against real galaxy images

**Lotz, Primack & Madau 2004, "A new non-parametric approach to galaxy morphological classification" (Gini, M20)**, AJ 128, 163 — arXiv:astro-ph/0311352.
- **What we take [V]:** G and M20 are reliable to 10 % at mean S/N per pixel > 2 and at resolution better than 1000 pc (G) and 500 pc (M20). At z ≈ 0.08 the SDSS seeing (about 1.3″) corresponds to about 2 kpc [C].
- **How the loop uses it:** absolute G and M20 values are resolution-degraded, so only **like-for-like** comparison on identically forward-modelled stamps is meaningful.

**Conselice 2003, "The relationship between stellar light distributions of galaxies and their formation histories" (CAS)**, ApJS 2003 — arXiv:astro-ph/0303065, DOI 10.1086/375001.
- **What we take [V]:** only starbursts and ULIRGs exceed **A > 0.35** and S > 0.4 (⟨A⟩_SB = 0.53, ⟨A⟩_ULIRG = 0.32). A(R) = 0.35 S(R) + 0.02 for normal galaxies.
- **How the loop uses it:** an A–S locus test. Splat noise and clumps inflate S and A, while overly smooth renders sit too low.

**Rodriguez-Gomez et al. 2019, "The optical morphologies of galaxies in IllustrisTNG: a comparison to Pan-STARRS" (statmorph)**, MNRAS 483, 4140 — arXiv:1809.08239, DOI 10.1093/mnras/sty3345. PDF stored.
- **What we take [V]:**
  - The protocol: about 27,000 SKIRT mocks at z ≈ 0.05, and one code (statmorph) run on both mocks and real images.
  - Lotz 2008 lines: mergers have G > −0.14 M20 + 0.33; early types have G > 0.14 M20 + 0.80.
  - Bulge statistic: F(G, M20) = −0.693 M20 + 4.95 G − 3.96.
  - Use only `flag == 0`.
  - TNG fails the morphology–colour test (too many red discs and blue spheroids) and the morphology–size test (discs are not larger than spheroids).
- **How the loop uses it:** **adopt this protocol directly.** Run statmorph on real and rendered r-band stamps, and compare medians and scatter of G, M20, C, A, S, n and R_e against M* or M_r per type. Also test discs larger than spheroids at fixed M_r, and the colour–morphology relation.

**Snyder et al. 2015, "Galaxy morphology and star formation in the Illustris simulation at z = 0"**, MNRAS 454, 1886 — arXiv:1502.07747, DOI 10.1093/mnras/stv2078.
- **What we take [A]:** non-parametric statistics from four viewing directions. Illustris R_e is about **2× too large** at M* ~ 10^10 M☉, and some galaxies show ring-like bright-pixel artefacts.
- **How the loop uses it:** precedent for size being the first-order realism failure. Also, score each render from several viewing angles.

**Huertas-Company et al. 2019, "The Hubble sequence at z ~ 0 in IllustrisTNG with deep learning"**, MNRAS — arXiv:1903.07625, DOI 10.1093/mnras/stz2191.
- **What we take [A]:** a CNN trained on SDSS visual morphologies classifies about 12,000 SDSS-like SKIRT mocks with PSF and noise. About 95 % land confidently in E, S0/a, Sab or Scd. The per-type mass–size relations match.
- **How the loop uses it:** a "classifier-consistency" judge. Render class fractions under a GZ2-trained classifier, such as the Galaxy-JEPA probe, should match the cohort's.

**Zanisi et al. 2021, "… fine galaxy stellar morphology and star formation activity in cosmological simulations: a deep learning view"**, MNRAS — arXiv:2007.00039, DOI 10.1093/mnras/staa3864.
- **What we take [A]:** a PixelCNN likelihood-ratio statistic isolates small-scale structure from the sky. Small, spheroidal, quenched galaxies are the least realistic.
- **How the loop uses it:** a likelihood-based realism score that complements Jin 2024 GANomaly (doc 10).

**Bottrell et al. 2019, "Deep learning predictions of galaxy merger stage and the importance of observational realism"** — arXiv:1910.07031, DOI 10.1093/mnras/stz2934 [title verified].
- **What we take:** classifiers trained on idealised images fail on realistic ones.
- **How the loop uses it:** always judge after the full forward model.

**Bińkowski et al. 2018, "Demystifying MMD GANs" (KID)**, ICLR — arXiv:1801.01401. PDF stored.
- **What we take [V]:** KID is the squared MMD with a cubic polynomial kernel and has an **unbiased estimator**. FID "exhibits strong bias for n even up to 10 000" (Fig. 1, CIFAR-10).
- **How the loop uses it:** cohorts here hold hundreds to a few thousand galaxies, so **use KID rather than FID** on any embedding (Inception, Galaxy-JEPA or Zoobot features).

**Chong & Forsyth 2020, "Effectively unbiased FID and Inception Score and where to find them"**, CVPR — arXiv:1911.07023.
- **What we take [V]:** FID_N = FID_∞ + c/N + O(1/N²), and the bias term depends on the model. Their method computes 15 FIDs from resampled subsets and extrapolates linearly in 1/N.
- **How the loop uses it:** if FID is reported at all, report FID_∞ extrapolated from several N, never FID at a fixed small N.

**Kynkäänniemi et al. 2019, "Improved precision and recall metric for assessing generative models"**, NeurIPS — arXiv:1904.06991.
- **What we take [V]:** k-NN manifold precision and recall, with defaults k = 3 and |Φ| = 50,000; the metric is weakly sample-size dependent.
- **How the loop uses it:** precision catches unrealistic renders and recall catches missing modes.

**Naeem et al. 2020, "Reliable fidelity and diversity metrics for generative models" (density/coverage)**, ICML — arXiv:2002.09797. PDF stored.
- **What we take [V]:** P&R fail to detect identical distributions and are outlier-sensitive. Density and coverage fix this; their recommendation is **k = 5 with M = N = 10,000** (E[coverage] ≈ 0.969 for identical distributions).
- **How the loop uses it:** the preferred mode-coverage metric. At our N (hundreds), calibrate against a **real-against-real split** of the cohort to get the noise floor.

**Energy distance and sliced Wasserstein:** these are standard two-sample statistics, but no arXiv source was verified for this note [U]. Recommended for low-dimensional summary vectors such as (R50, g−r, n, q, G, M20, A), using a permutation test for the p-value.

---

## 7. Per-morphology target table

All values come from the sources above. Sizes are Petrosian R50 (Shen Fig. 4) unless marked. Colours are observed g−r unless marked.

| Class (GZ2 cohort in `gz2_corpus.md` §6) | R50 vs M_r | g−r | Sérsic n / C | B/T | Axis ratio (intrinsic → projected) | Bars / arms / other |
|---|---|---|---|---|---|---|
| Smooth round / E (`gz2_smooth_round`) | Shen early: log R = 0.24(−M) − 4.63; at M_r = −21, z = 0.08: 1.70″ [C]. Lange early-morph R_e = 4.19e-5 M*^0.46 kpc | Red sequence: Baldry µ_r(u−r) ≈ 2.28 − 0.037(M+20) + tanh; Mendel B/T ≈ 1 → 0.90 ± 0.18; add K(g−r) ≈ 0.16 at z = 0.1 for red [C] | n > 2.5 (Shen), C > 2.86 | ≳ 0.7 | Minor/major mean 0.584 (R&P13); brighter rounder (P&S08: 0.41 → 0.76 from M_r −18 to −22.5) | Rare dust lanes (Kaviraj 2012) |
| Smooth cigar / S0 (`gz2_smooth_cigar`) | S0 about 15 % smaller than E at fixed L (Bernardi 1211.6122) | Red; Mendel B/T 0.5–0.8 → 0.86–0.88 | n ~ 2–4 [U] | 0.4–0.8 [U] | Thin disc plus bulge; q_proj 0.3–0.6 by selection | Bars common in red bulgy discs (Masters 2011) |
| Bulgy spiral Sa–Sb (`fDeV > 0.5`) | Shen late with α = 0.21, β = 0.53; faint Sb more than 25 % smaller than Scd | Face-on 0.65; +0.14 edge-on (Masters 2010) [C] | 1.5–3 [U] | 0.2–0.5 → g−r 0.71–0.87 (Mendel) | γ ≈ 0.21–0.27 | Bar more than 50 % if red and bulge-dominated; pitch about 18° (12–26°) |
| Disky spiral Sc–Sd | Shen late at M_r = −21, z = 0.08: 2.54″ [C]; Lange late-morph R_e = 37.24e-3 M*^0.20 | Face-on 0.49 (pure disc 0.46); +0.17 edge-on | n ≈ 1, C ≲ 2.6 | 0–0.2 → 0.54–0.71 | Face-on ellipticity about 0.08–0.2 | Many-arm about 0.1 bluer in g−i (Hart 2016) |
| Edge-on disc (`gz2_edgeon_*`) | Use face-on R50 × dust inflation (10–40 % in B, Möllenhoff via Masters 2010) | Edge-on reddening Δ(g−r) ≈ 0.09–0.17; r-band E0 = 0.28 (R&P13) to 0.45 (P&S08) mag | — | — | q_proj ≲ 0.3; γ ≈ 0.21–0.27 | Dust lane mandatory |
| Barred spiral (`gz2_barred_2arm`) | As spiral | Redder than unbarred at fixed L (Masters 2011) | — | Higher | — | Overall 29.4 %; arms 4–6° looser (Hart 2017) |
| Arm number (all spirals) | — | g−i 0.83 / 0.86 / 0.75 / 0.74 / 0.75 for m = 1–5+ | — | — | — | Debiased m fractions 0.05 / 0.62 / 0.20 / 0.06 / 0.06 |
| Merger (`gz2_merger`) | — | Wider colour spread with blue tail (Darg 2010b) | A > 0.35 typical of SB/ULIRG (Conselice 2003) | — | — | Major-merger fraction 1–3 × 1.5 % (M_r < −20.55) |

---

## 8. Most likely physical and pipeline causes of "too compact, too blue", and what pins each down

Causes are ordered by our prior on the size of the effect.

| # | Cause | Expected sign and size | Pinning observation / test |
|---|---|---|---|
| 1 | **Wrong distance conversion**: D_L or comoving distance used instead of D_A, or the preset scale tied to the wrong z | Compact by (1+z)² ≈ 17 % at z = 0.08 for D_L, or (1+z) for comoving; colour unaffected | Shen §1 [C] table. Render a known R_e = 3.84 kpc at z = 0.08 and expect R50 ≈ 2.5″ after the PSF |
| 2 | **No observer-frame k-correction**: rest-frame SED colours, or an SED not redshifted before integrating through the g, r response | **Too blue by 0.05–0.16 mag at z = 0.05–0.10 for red galaxies, about 0.09 for blue** [C] | Chilingarian Tables A2/A3 unit test (§2): Δ(g−r) between z = 0 and the cohort z must equal K(g−r) |
| 3 | **Missing or too-weak internal dust**, especially face-on and central (bulge seen through disc) | Too blue by about 0.05–0.17 mag, more at high inclination; also **too compact**, since central attenuation pushes observed R50 outwards | Masters 2010 colour–log(a/b) slope (§3): render slope should be about 0.14 per dex in g−r, Δ0 ≈ 0.09–0.17. Driver 2007 face-on disc 0.2 mag (B) and bulges 0.8–2.6 mag. GSWLC A_V per galaxy |
| 4 | **Population mixture and SSP ages too young or too metal-poor**, especially bulges; B/T too low | Too blue by up to about 0.3 (g−r spans 0.54 at B/T = 0 to 0.87 at B/T = 0.5) | Mendel Table B2 g−r against B/T. Gallazzi age–mass transition. Salim sSFR sequence. Simard bulge and disc colours separately |
| 5 | **No Milky Way extinction** in the forward model | Too blue by E(g−r) = 1.018 E(B−V)_SFD, a few hundredths [U] | Schlafly & Finkbeiner 2011 coefficients and per-object `extinction_g/r` |
| 6 | **PSF omitted, or the r50 metric measured pre-PSF**, or the PSF FWHM too small (cohort median 1.33″) | Compact; the deficit is largest for small galaxies (Shen R50 ≈ 1–2″ at z ≥ 0.08 is comparable to the seeing) | Convolve with the per-stamp `psfWidth_r` and measure R50 with one Petrosian implementation on both sides |
| 7 | **Truncated or too-concentrated profiles**: splat density cut at a few scale lengths, n too high, or low-surface-brightness outskirts lost to the renderer's alpha threshold or to (1+z)⁴ dimming applied twice | Compact; 17 % of light beyond 2R_P even for n = 4 in real galaxies (Graham & Driver) | Compare concentration C = R90/R50 and the radial surface-brightness profile with the cohort. G–M20 and the bulge statistic F (statmorph) |
| 8 | **Measurement mismatch**: catalogue R_e (Sérsic, semi-major, Lange or vdW) compared with Petrosian circular R50; colours measured in different apertures | Either sign; up to tens of per cent in size. Centres are redder (sizes shrink 13 % from g to K_s), so aperture choice shifts colours | Use one code (statmorph or SDSS-style Petrosian plus a model-like aperture) on real and render stamps; never mix catalogue and render-side definitions |
| 9 | **Cohort-matching bias**: renders matched in M_r but drawn from the wrong type mix (too many blue discs) | Too blue in aggregate | Compare the per-class (GZ2 cohort) g−r distributions, not only the pooled one. Use Baldry red and blue fractions against M_r |
| 10 | **Filter and calibration error**: pivot-wavelength sampling instead of full response integration, wrong AB zero-point, or band order (FITS g, r, i against RGB i, r, g) | Arbitrary offset in g−r, the same for all types | Render a flat f_ν source: it must give g−r = 0 exactly. Render the Sun or Vega templates against published SDSS colours [U] |

| 11 | **Missing field content**: no foreground stars, neighbouring or background galaxies, and no realistic sky-noise texture (C4 survey judge finding) | Does **not** by itself make the target galaxy's intrinsic R50 or g−r wrong. It **can bias the measured deficit** if real-stamp photometry is unmasked, because neighbours and stars inside the Petrosian aperture inflate the real R50 and change the real colour. It **dominates image-level comparisons**: whole-stamp embeddings (KID, density/coverage, the JEPA or Zoobot features), classifier judges and blind judges see empty stamps as out-of-distribution, and statmorph segmentation and sky estimation differ | (a) Re-measure the deficit on real stamps with neighbours masked (statmorph or SExtractor-style segmentation and deblending, as in Rodriguez-Gomez 2019) and check how much of the 1.4″ and 0.32 mag survives. (b) For image-level metrics, either inject field content (real SDSS blank-sky patches or star and galaxy stamps drawn from the same field, matching surface densities from SDSS counts [U]) or compare on segmented, masked central cut-outs only. Bottrell 2019: realism must include the full observational context |

The 0.32 mag deficit is plausibly the **sum** of causes 2, 3 and 4 (each about 0.1) plus cause 5. That is a quantitative guess, not a measurement. The 1.4″ deficit is too large for preset scatter alone; check causes 1, 6 and 7 first, and confirm with cause 11(a) that the real-side measurement was masked.

---

## 9. Recommended approach (≤ 300 words)

1. **Fix the forward model before tuning presets.** Add unit tests for D_A scaling (cause 1), SED redshifting and full SDSS response integration against the Chilingarian K(g−r) polynomials (causes 2 and 10), per-object Milky Way reddening (cause 5) and per-stamp PSF (cause 6). Each test is deterministic and cheap. Add field content (real blank-sky patches plus stars and neighbours) before any whole-stamp metric (cause 11).
2. **One measurement code for both sides.** Run SDSS-style Petrosian R50/R90, model-like aperture colours and statmorph (G, M20, C, A, S, n, q) on the real `probe_v2` DEV stamps and the forward-modelled renders. Do not compare render quantities with catalogue columns defined differently. Optionally pull `petroR50_r`, `petroMag_g/r`, `fracDeV_r` and `extinction_*` to validate the in-house photometry against SDSS on real stamps.
3. **Physically grounded preset priors.**
   - Sizes: Shen eqs 14–16 (log-normal, per type) at the cohort M_r and z.
   - Structure: Simard/Mendel B/T and component colours; Rodríguez & Padilla intrinsic shapes with isotropic inclinations.
   - Dust: GSWLC A_V, with geometry tuned until the Masters 2010 colour–inclination slopes and the Unterborn & Ryden dimming law are reproduced.
   - Populations: Salim sSFR and Gallazzi age–metallicity.
   - Features: Hart arm-number and pitch, and Masters bar priors.
4. **Judge per cohort class**, never pooled. Primary scalar tests are Δ median and KS on R50, g−r, C, n and q, the Masters slope, and the Mendel g−r against B/T relation. Distributional tests are KID (unbiased) and density/coverage (k = 5) on embeddings, plus energy distance on the summary vector. Always report a **real-against-real split baseline** so the noise floor at the actual N (hundreds) is known; FID only as extrapolated FID_∞.
5. **Gate order.** Pass the forward-model unit tests, then size and colour scalars per class, then structure (C, n, q, G–M20), then the distributional metrics and blind judges (doc 10).
