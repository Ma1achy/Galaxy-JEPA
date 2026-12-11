# 15 — Multi-wavelength physical emitters: nebular lines, X-ray, radio, HI, gamma, far-IR

This note supplies the scaling relations and spectral shapes for the emitter families in
`docs/RENDERER_ARCHITECTURE.md` §(c): nebular lines, X-ray, radio, gamma, and the far-IR/PAH extension. Every
emitter is driven by quantities the procedural galaxy already carries: M*, Σ_SFR (SFR), gas columns
(HI/H2/hot), metallicity Z (12+log O/H) and stellar age. It builds on doc 09, which already covers FSPS + Cloudy
(Byler 2017) continuum, DL07 dust templates and the Kennicutt multi-tracer SFR check, and does not repeat them.
BibTeX is in `docs/research/BIBLIOGRAPHY.bib`. PDFs fetched for this note are in `docs/research/papers/<id>.pdf`
(old-style ids use `_`, e.g. `astro-ph_0309454.pdf`).

**Verification.** Each coefficient below was read from the paper's PDF text, or from the arXiv abstract where
stated. **[UNVERIFIED]** marks anything quoted from memory or from secondary sources. Names given as "as cited in X" (Oey 2007, Aniano 2011, Broeils & Rhee 1997, Kroupa 2001, Mezger & Henderson) were not read and have no bib entry.

**House conventions** (needed because the sources mix conventions):
- **IMF.** Kroupa (as used by Lehmer 2019 and KE12). Lehmer et al. 2019 give Salpeter→Kroupa factors: SFR ÷1.56 and M* ÷1.24 (verified, §5 of 1905.05197).
  Mineo 2012 and Bell 2003 use Salpeter. Ackermann 2012 uses Chabrier; treat Chabrier ≈ Kroupa [UNVERIFIED offset, <0.05 dex].
- **X-ray bands.** XRBs in 0.5–8 keV (Lehmer 2019/2021, Mineo 2012a). Hot ISM in 0.5–2 keV (Mineo 2012b). ICM is bolometric (Pratt 2009).
  Lehmer 2010/2016 are 2–10 keV. Do not mix bands without a spectral conversion: a power law with Γ≈2 for XRBs, APEC for gas.
- **Steps.** S2 = nebular lines; S3 = X-ray + radio continuum; S4 = HI 21 cm + gamma (+ FIR extension).
- **Fidelity tags.** Exactly `calibrated | scaling_relation | illustrative`, as in the Band Registry.

---

## 1. Nebular emission lines (S2)

**Kennicutt (1998)**, "Star Formation in Galaxies Along the Hubble Sequence", ARA&A 36, 189. arXiv:astro-ph/9807187.
- **Take:** SFR = 7.9e-42 L(Hα) = 1.08e-53 Q(H⁰) [Salpeter; erg s⁻¹, s⁻¹]. This implies **L(Hα) = 1.37e-12 erg × Q(H⁰)**, Case B, T_e = 10⁴ K.
  The ratio does not depend on the IMF, so it is the per-photon line yield we need.
- **Take:** SFR = (1.4 ± 0.4)e-41 L[OII] (Salpeter). Use it only as a sanity target, because [OII]/Hα depends on Z and U.
- **Step:** S2. Convert the Q(H⁰) of each young star cluster or HII splat to Hα; scale the other lines by ratio tables.

**Kennicutt & Evans (2012)**, "Star Formation in the Milky Way and Nearby Galaxies", ARA&A 50, 531. arXiv:1204.3552.
- **Take:** Table 1, Kroupa IMF, with SFR = L_x/C_x. log C values:
  - FUV 43.35, NUV 43.17 (νL_ν)
  - Hα 41.27
  - TIR 43.41 (3–1100 µm)
  - 24 µm 42.69, 70 µm 43.23
  - 1.4 GHz 28.20 (erg s⁻¹ Hz⁻¹)
  - 2–10 keV 39.77
- **Step:** S2/S3/S4 consistency tests, so that every band agrees on one SFR. These are the house constants.

**Storey & Hummer (1995)**, "Recombination line intensities for hydrogenic ions IV", MNRAS 272, 41. DOI 10.1093/mnras/272.1.41. Metadata verified with Crossref.
- **Take:** Case B tables. Hα/Hβ = 2.86 at T_e = 10⁴ K, n_e = 10² cm⁻³ (canonical; confirmed by secondary sources only).
  Paα/Hβ and Brγ/Hβ are **[UNVERIFIED]**. Generate them offline with PyNeb from these tables; do not hard-code them from memory.
- **Step:** S2. Paα/Brγ splats for JWST/NIR presets. The Balmer decrement is the dust test (attenuate with our k_dust(λ)).

**Byler et al. (2017)**, "Nebular Continuum and Line Emission in Stellar Population Synthesis Models", ApJ 840, 44. arXiv:1611.08305. *(Already integrated, doc 09.)*
- **New use:** the per-line table rather than the continuum delta. There are 128 lines (UV–IR) on a grid:
  - log U₀ ∈ {−4.0 … −1.0, step 0.5}
  - log Z/Z⊙ ∈ {−2.0 … +0.2} (11 values)
  - SSP age ∈ {0.5, 1, 2, 3, 4, 5, 6, 7, 10} Myr
  - fixed n_H = 100 cm⁻³, R_inner = 10¹⁹ cm
  - lines normalised per Q_H
- **Step:** S2. Bake a texture L_line/Q_H[line, age, Z, U]. Per HII splat, emissivity = Q_H × table. This is the **generator**.

**Gutkin, Charlot & Bruzual (2016)**, "Modelling the nebular emission from primeval to present-day star-forming galaxies", MNRAS 462, 1757. arXiv:1607.06086.
- **Take:** an alternative grid with explicit depletion: log U_S ∈ [−4, −1]; 14 metallicities 0.0001 ≤ Z ≤ 0.040 (Z⊙ = 0.01524);
  dust-to-metal ξ_d ∈ {0.1, 0.3, 0.5}; C/O adjustable, solar C/O = 0.44. UV lines are more sensitive to C/O, n_H, ξ_d and the IMF cut-off than optical lines are.
- **Step:** S2. Use it if we need UV lines (CIII], CIV) or a cross-check of Byler. It is not needed for optical presets.

**Kewley et al. (2001)**, "Theoretical Modeling of Starburst Galaxies", ApJ 556, 121. arXiv:astro-ph/0106324.
- **Take:** the maximum-starburst lines, log([OIII]5007/Hβ) =
  - 0.61/(log([NII]/Hα) − 0.47) + 1.19
  - 0.72/(log([SII]6717,31/Hα) − 0.32) + 1.30
  - 0.73/(log([OI]6300/Hα) + 0.59) + 1.33
- **Step:** S2 **validation**. Rendered HII-region ratios must fall below these curves. They are not used to generate lines.

**Kauffmann et al. (2003)**, "The Host Galaxies of AGN", MNRAS 346, 1055. arXiv:astro-ph/0304239.
- **Take:** the empirical star-forming boundary: log([OIII]/Hβ) = 0.61/(log([NII]/Hα) − 0.05) + 1.3.
- **Step:** S2 validation. The HII-region locus must sit below this line; the composite zone lies between Ka03 and Ke01.

**Kewley et al. (2006)**, "The Host Galaxies and Classification of Active Galactic Nuclei", MNRAS 372, 961. arXiv:astro-ph/0605681.
- **Take:** the Seyfert/LINER split, log([OIII]/Hβ) = 1.89 log([SII]/Hα) + 0.76, and log([OIII]/Hβ) = 1.18 log([OI]/Hα) + 1.30.
- **Step:** S2 validation for the AGN narrow-line region (NLR) and DIG presets. The AGN NLR is `illustrative`: place it on the Seyfert branch.

**Baldwin, Phillips & Terlevich (1981)**, "Classification parameters for the emission-line spectra of extragalactic objects", PASP 93, 5. DOI 10.1086/130766. Crossref-verified.
- **Take:** the BPT diagram axes that the curves above are drawn in. **Step:** S2 test harness.

**Pettini & Pagel (2004)**, "[OIII]/[NII] as an abundance indicator at high redshift", MNRAS 348, L59. arXiv:astro-ph/0401128.
- **Take:** 12+log(O/H) = 8.90 + 0.57 N2 (N2 = log[NII]6583/Hα), with 68%/95% scatter ±0.18/±0.41 dex.
  Also 12+log(O/H) = 8.73 − 0.32 O3N2 (valid for O3N2 < 1.9), 95% range ±0.25.
- **Step:** S2 closed-loop test. Measuring the rendered N2 should recover the input Z gradient within the scatter.

**Kewley & Dopita (2002)**, "Using Strong Lines to Estimate Abundances in Extragalactic HII Regions and Starburst Galaxies", ApJS 142, 35. arXiv:astro-ph/0206495.
- **Take:** the strong-line calibrations, including [NII]/[OII] (N2O2). Zhang et al. (2017) find N2O2 is the least DIG-biased metallicity diagnostic.
  The use of KD02's form specifically is **[UNVERIFIED]**. **Step:** S2 test only.

**Haffner et al. (2009)**, "The warm ionized medium in spiral galaxies", Rev. Mod. Phys. 81, 969. arXiv:0901.0941.
- **Take:** Milky Way WIM/DIG geometry:
  - scale height 1000–1800 pc, well above the HI layer
  - filling fraction ~0.1 at the mid-plane, rising to >0.3–0.4 at |z| = 1 kpc
  - [NII]/Hα and [SII]/Hα are T_e diagnostics and rise in the DIG
- **Step:** S2. The DIG is a thick-disc splat layer, h_z ≈ 1–1.8 kpc, carrying DIG line ratios. Separate it from the HII splats.

**Zhang et al. (2017)**, "SDSS-IV MaNGA: The Impact of Diffuse Ionized Gas on Emission-line Ratios…", MNRAS 466, 3217. arXiv:1612.02000.
- **Take:** at fixed Z, low-Σ_Hα (DIG-dominated) regions show enhanced [SII]/Hα, [NII]/Hα, [OII]/Hβ and [OI]/Hα.
  DIG moves HII regions towards the composite/LI(N)ER zone, and leaky-HII models alone cannot reproduce this.
  They quote a DIG fraction of Hα of 0.59 ± 0.19, **as cited in Zhang 2017 from Oey et al. (2007)**.
- **Step:** S2. Set f_DIG ≈ 0.6 of total Hα. Drive the DIG ratio offset by Σ_Hα. `scaling_relation`.

**Belfiore et al. (2022)**, "A tale of two DIGs…", A&A 659, A26. arXiv:2111.14876.
- **Take:** in PHANGS-MUSE (~50 pc resolution), leaking HII-region radiation reproduces the DIG Hα distribution and the decline of [SII]/Hα, [NII]/Hα and [OI]/Hα with Σ_Hα.
  Hot low-mass evolved stars (HOLMES) supply only ~2% of galaxy Hα, but they dominate DIG [OIII] and bulge LI(N)ER ratios.
- **Step:** S2. DIG Hα = a leakage kernel convolving the HII Q(H⁰) (reuse the radio diffusion-kernel machinery, §3).
  Add a bulge HOLMES term ∝ M*(old) carrying LIER ratios. The ratios come from the Byler post-AGB models (Byler 2017 abstract: "post-AGB stars … reproduce LIER ratios").

---

## 2. X-ray (S3)

**Grimm, Gilfanov & Sunyaev (2003)**, "High Mass X-ray Binaries as a Star Formation Rate Indicator in Distant Galaxies", MNRAS 339, 793. arXiv:astro-ph/0205371.
- **Take:** the original result that the HMXB XLF is a universal power law with normalisation ∝ SFR. Superseded numerically by Mineo 2012a and Lehmer 2019. **Step:** S3 background.

**Gilfanov (2004)**, "Low mass X-ray binaries as a stellar mass indicator for the host galaxy", MNRAS 349, 146. arXiv:astro-ph/0309454.
- **Take:** for log M* ~ 9–11.5, N_LMXB and L_LMXB ∝ M*.
  - L_X(>10³⁷) = (8.0 ± 0.5)e39 erg s⁻¹ per 10¹¹ M⊙ (≈8e28 erg s⁻¹ M⊙⁻¹; Chandra ≈0.5–8 keV).
  - N(>10³⁷) = 142.9 ± 8.4 per 10¹¹ M⊙.
  - XLF (L in 10³⁸ erg s⁻¹, "all" row of Table 3, read from `pdftotext -layout`): α1 = 1.0 ± 0.13, L_b1 = 0.19, α2 = 1.86 ± 0.12, L_b2 = 5.0 ± 0.7, α3 = 4.8 ± 1.1, L_cut = 500 (fixed);
    K1 = 440.4 ± 25.9 per 10¹¹ M⊙.
  - The LMXB spatial distribution follows the NIR light.
- **Step:** S3. Use it as the cross-check for the Lehmer 2019 LMXB XLF. Spawn LMXB points ∝ the bulge/old-disc M* density.

**Mineo, Gilfanov & Sunyaev (2012a)**, "X-ray emission from star-forming galaxies – I. High-mass X-ray binaries", MNRAS 419, 2095. arXiv:1105.4610.
- **Take:** L(0.5–8 keV) = 2.61e39 × SFR, σ = 0.43 dex (Salpeter 0.1–100 M⊙). This is ≈4.1e39 per Kroupa SFR.
- **Take:** XLF dN/dL38 = ξ SFR L38^−γ1, broken at L_b, with γ1 = 1.58 ± 0.02, L_b = 110 (×10³⁸), γ2 = 2.73, ξ = 1.49 ± 0.07, L_cut = 5e3 (×10³⁸).
  The single power law is γ = 1.60 ± 0.02. N(>10³⁸) = 3.22 SFR; N(>10³⁹) ≈ 0.49 SFR.
- **Step:** S3. HMXB points spawn ∝ SFR in young populations along the arms (the age window is **[UNVERIFIED]**; Lehmer 2019 SFRs assume constant SF over 100 Myr). `calibrated`.

**Lehmer et al. (2019)**, "X-ray Binary Luminosity Function Scaling Relations for Local Galaxies Based on Subgalactic Modeling", ApJS 243, 3. arXiv:1905.05197. **Primary sampler.**
- **Take:** Table 4, full sample (0.5–8 keV, Kroupa, L in 10³⁸ erg s⁻¹; K is the normalisation at L = 10³⁸).
  - **HMXB:** dN/dL = SFR K_H L^−γ for L < L_c, with K_H = 1.96 ± 0.14 (M⊙ yr⁻¹)⁻¹, γ = 1.65 ± 0.03, log L_c = 40.7 (+0.4/−0.2).
  - **LMXB:** M* K_L × a broken power law, with K_L = 33.8 (+7.3/−3.6) (10¹¹ M⊙)⁻¹, α1 = 1.28, L_b = 1.48 × 10³⁸, α2 = 2.33, same L_c.
  - Integrated: log α_LMXB = 29.25 erg s⁻¹ M⊙⁻¹ and log β_HMXB = 39.71 erg s⁻¹ (M⊙ yr⁻¹)⁻¹.
  - The LMXB XLF varies with sSFR (likely age). GC-rich ellipticals show an LMXB excess.
- **Step:** S3. Per galaxy component, draw a Poisson number of sources from these XLFs. The draw is stochastic and seeded.
  Point-source list → PSF stamp. `calibrated`.

**Lehmer et al. (2021)**, "The Metallicity Dependence of the High-Mass X-ray Binary Luminosity Function", ApJ 907, 17. arXiv:2011.09476.
- **Take:** dN/dL = SFR A exp(−L/L_c(Z)) × a broken power law, where
  - γ2(Z) = γ2,⊙ + (dγ2/dlogZ)[12+log(O/H) − 8.69]
  - log L_c(Z) = log L_c,⊙ + (dlogL_c/dlogZ)[…]
- **Table 2** (Kroupa, 0.5–8 keV):
  - A = 1.29 (+0.18/−0.19), γ1 = 1.74 ± 0.04, log L_b = 38.54
  - γ2,⊙ = 1.16, log L_c,⊙ = 39.98, dγ2/dlogZ = 1.34, dlogL_c/dlogZ = 0.60
  - L is in 10³⁸ erg s⁻¹, as in L19. This was checked numerically: integrating L·dN/dL at solar Z gives log L_X/SFR = 39.56, against Table 3's ≈39.57 interpolated at 8.69.
    The same check on the L19 HMXB and LMXB XLFs reproduces log β = 39.69 (paper 39.71) and log α = 29.25 (paper 29.25).
- **Mean ⟨log L_X/SFR⟩ (Table 3):** 40.21 at 12+log(O/H) = 7.0 → 40.06 (8.0) → 39.64 (8.6) → 39.34 (9.0) → 39.21 (9.2).
- **Median at low SFR:** at SFR = 0.01 the median log L_X/SFR is only 38.16 (+0.75/−0.56), almost flat in Z.
  **Low-SFR galaxies must be sampled, not given the mean.**
- **Step:** S3. Z-dependent HMXB bright end (ULXs in dwarfs). `calibrated`.

**Lehmer et al. (2010)**, "A Chandra perspective on galaxy-wide X-ray binary emission…", ApJ 724, 559. arXiv:1009.3943.
- **Take:** L(2–10 keV) = αM* + βSFR, with α = (9.05 ± 0.37)e28 erg s⁻¹ M⊙⁻¹ and β = (1.62 ± 0.22)e39 erg s⁻¹ (M⊙ yr⁻¹)⁻¹ (Kroupa).
  HMXBs dominate above sSFR ≈ 5.9e-11 yr⁻¹. The most extreme (U)LIRGs are X-ray under-luminous, attributed to N_H ≳ 10²³ cm⁻² columns.
- **Step:** S3 integrated check in 2–10 keV. The N_H point supports the one-opacity σ_pe(E,Z)N_H term.

**Lehmer et al. (2016)**, "The Evolution of Normal Galaxy X-ray Emission Through Cosmic History…", ApJ 825, 7. arXiv:1604.06461.
- **Take:** L(2–10) = α₀(1+z)^γ M* + β₀(1+z)^δ SFR. The ensemble fit gives log α₀ = 29.37 ± 0.15, log β₀ = 39.28 ± 0.05, γ = 2.03 ± 0.60, δ = 1.31 ± 0.13.
- **Step:** S3, high-z presets only (deep field). `scaling_relation`.

**Zhang et al. (2011)**, "Luminosity functions of LMXBs in different stellar environments", A&A 533, A33. arXiv:1103.4486.
- **Take:** GC and field LMXB XLFs differ across the whole L range. GC LMXBs have a smaller faint (log L < 37) fraction.
- **Step:** S3. If globular clusters are rendered as points, attach GC-LMXBs to them separately. Otherwise ignore. `scaling_relation`.

**Mineo, Gilfanov & Sunyaev (2012b)**, "X-ray emission from star-forming galaxies – II. Hot interstellar medium", MNRAS 426, 1870. arXiv:1205.3715.
- **Take:** the diffuse 0.5–2 keV emission is L = (8.3 ± 0.1)e38 SFR, but 30–40% of that is unresolved compact sources.
  **Use the mekal-only relation L(0.5–2) = (5.2 ± 0.2)e38 SFR, σ = 0.34 dex** (Salpeter), to avoid double-counting the XRB point list.
- **Spectrum:** optically thin thermal, ⟨kT⟩ = 0.24 keV, with a second component ⟨kT⟩ = 0.71 keV in ~1/3 of galaxies. There is no trend of T with M* or SFR.
  The intrinsic L_bol/SFR is ~1.5e40, model-dependent.
- **Step:** S3. A hot-ISM splat layer ∝ Σ_SFR (disc + superbubbles), spectrum = APEC(kT = 0.24 keV) + 0.71 keV. `scaling_relation`.

**Smith et al. (2001)**, "Collisional Plasma Models with APEC/APED…", ApJ 556, L91. arXiv:astro-ph/0106478.
- **Take:** the APEC collisional-ionisation-equilibrium (CIE) spectra. Tabulate offline the emissivity ε(E; kT, Z) per unit emission measure, for 0.1–10 keV × kT 0.1–10 keV × Z.
  Generating the tables with AtomDB/pyatomdb is our tooling choice, not from the paper.
- **Step:** S3. Every thermal X-ray emitter (hot ISM, halo, elliptical, ICM) uses this one LUT, with photoabsorption by σ_pe·N_H.

**Anderson, Bregman & Dai (2013)**, "Extended Hot Halos Around Isolated Galaxies Observed in the ROSAT All-Sky Survey", ApJ 762, 106. arXiv:1211.5140.
- **Take:** stacking 2165 isolated galaxies gives mean L_X(<50 kpc) = 1.0 ± 0.1 ± 0.2 × 10⁴⁰ erg s⁻¹. Early types are more than 2× brighter than late types.
  About half the emission is extended, and ~1/3 of the extended part is hot gas. The luminous sample has M_gas ≈ 4e9 M⊙ within 50 kpc.
- **Step:** S3. A faint circumgalactic hot halo (β-model splat) for L* spirals. The hot-gas share is ≈1/6 of the stacked total (≈2e39 erg s⁻¹). It is invisible to Chandra/XMM in practice. `illustrative`.

**Kim & Fabbiano (2015)**, "X-ray Scaling Relations of 'core' and 'coreless' E and S0 Galaxies", ApJ 812, 127. arXiv:1504.00899.
- **Take:** for 61 ATLAS3D ETGs, L_X,gas ∝ T^4.5±0.3 (per search summary; the abstract gives no slope). Genuine core ellipticals follow a very tight L_X,gas–T relation down to L_X ~ 10³⁸ erg s⁻¹.
  Coreless (rotating) ETGs show no L_X–T correlation. cDs have about 10× higher L_X at fixed L_K and T.
- **Step:** S3, elliptical hot-gas atmosphere. `scaling_relation`.

**Goulding et al. (2016)**, "The MASSIVE Survey IV: The X-ray halos of the most massive early-type galaxies…", ApJ 826, 167. arXiv:1604.01764.
- **Take:** all ETGs follow **L_X ∝ T_gas^4.5**, with intrinsic scatter ~0.5 dex. The scatter in L_X at fixed L_K or σ_e is driven by T_gas.
- **Take (PDF §4):** **log L_X,gas = (41.4 ± 0.1) + (4.7 ± 0.4) log(T_gas/keV)**, where L_X,gas is in erg s⁻¹, 0.3–5 keV, within R_e. Intrinsic scatter is 0.42–0.50 dex; the slope is 4.5 ± 0.2 for MASSIVE alone.
- **Step:** S3. Elliptical gas atmosphere. kT from σ_e follows their T_gas–σ_e relation (§4.3, Fig. 8; **coefficients not extracted [UNVERIFIED]**). `scaling_relation`.

**Pratt et al. (2009)**, "Galaxy cluster X-ray luminosity scaling relations from a representative local sample (REXCESS)", A&A 498, 361. arXiv:0809.3784.
- **Take:** h(z)⁻¹ L_bol(<R500) = C (T/5 keV)^α. BCES(Y|X) gives C = 6.07 ± 0.58 × 10⁴⁴ erg s⁻¹ and α = 2.70 ± 0.24; BCES-orthogonal gives C = 7.13, α = 3.35 ± 0.32.
  Natural-log scatter ≈0.66–0.73, dominated by cool cores. Read from the plain-text extraction of Table 2, first row; that the row is L1–T1 is **[UNVERIFIED]**.
- **Step:** S3/S4 cluster presets (2–9 keV). `scaling_relation`.

**Lovisari, Reiprich & Schellenberger (2015)**, "Scaling Properties of a Complete X-ray Selected Galaxy Group Sample", A&A 573, A118. arXiv:1409.3845.
- **Take:** the group-regime relations. The L–M relation steepens towards groups once Malmquist bias is corrected.
  Coefficients were **not extracted [UNVERIFIED]**. Use them for kT ≲ 2 keV groups in place of the REXCESS extrapolation.
- **Step:** S3 group presets. `scaling_relation`.

**Cavaliere & Fusco-Femiano (1976)**, A&A 49, 137 (β-model). **[Metadata and form from memory; UNVERIFIED]**
- **Take:** n_e(r) = n₀[1+(r/r_c)²]^(−3β/2) and projected S_X(R) ∝ [1+(R/r_c)²]^(−3β+1/2), with β ≈ 2/3 typical.
- **Step:** S3. A closed-form ICM/halo emissivity for a volume or splat shell: emissivity ∝ n_e² Λ(T,Z) from the APEC LUT.

**Piconcelli et al. (2005)**, "The XMM-Newton view of PG quasars I", A&A 432, 15. arXiv:astro-ph/0411051.
- **Take:** the 2–12 keV continuum is a power law, ⟨Γ⟩ = 1.89 ± 0.11 for radio-quiet and 1.63 for radio-loud quasars.
  A soft excess below 2 keV is common, with no universal shape. Warm absorbers are present in ~50%.
- **Step:** S3. AGN corona point source with Γ = 1.9 + cold absorption N_H (+ optional soft-excess blackbody, `illustrative`).

**Steffen et al. (2006)**, "The X-ray-to-Optical Properties of Optically-Selected Active Galaxies…", AJ 131, 2826. arXiv:astro-ph/0602407.
- **Take:** α_ox = 0.3838 log(l_2keV/l_2500Å), and α_ox = (−0.137 ± 0.008) log l_2500 + (2.638 ± 0.240). Units are erg s⁻¹ Hz⁻¹.
- **Step:** S3. Tie the AGN X-ray point flux to its UV/optical disc luminosity.

**Lusso & Risaliti (2016)**, "The tight relation between X-ray and ultraviolet luminosity of quasars", ApJ 819, 154. arXiv:1602.01090.
- **Take:** log L_2keV = γ log L_2500 + β, with γ = 0.642 (+0.015) and β = 6.965 (+0.461). This is the first of three fits in the paper; which sample it belongs to is **[UNVERIFIED]**; the others give γ = 0.638 and 0.672. Dispersion is 0.21–0.24 dex for clean samples.
- **Step:** S3. Preferred over Steffen for the AGN X-ray/UV coupling. Use σ = 0.24 dex for the per-AGN draw. `calibrated`.

**Ranalli, Comastri & Setti (2003)**, "The 2–10 keV luminosity as a Star Formation Rate indicator", A&A 399, 39. arXiv:astro-ph/0211304.
- **Take:** historical context only. Linear X-ray–radio–FIR relations for star-forming galaxies. Mineo 2012a reproduces their scale.
- **Step:** none (citation context).

---

## 3. Radio continuum, HI and jets (S3 continuum, S4 HI)

**Condon (1992)**, "Radio Emission from Normal Galaxies", ARA&A 30, 575. DOI 10.1146/annurev.aa.30.090192.003043. Crossref-verified.
- **Take:** the framework: synchrotron from SN-accelerated CREs plus free-free from HII regions. Murphy 2011 notes their Kroupa non-thermal coefficient is ~3.5× Condon's.
  Do **not** copy Condon's coefficients. Use Murphy/KE12. **Step:** S3 background.

**Murphy et al. (2011)**, "Calibrating Extinction-Free Star Formation Rate Diagnostics with 33 GHz Free-Free Emission in NGC 6946", ApJ 737, 67. arXiv:1105.4877.
- **Take (Kroupa):**
  - SFR = 7.29e-54 Q(H⁰)
  - Q(H⁰) = 6.3e25 (T_e/10⁴ K)^−0.45 (ν/GHz)^0.1 L_ν^T
  - SFR_T = 4.6e-28 (T_e/10⁴)^−0.45 (ν/GHz)^0.1 L_ν^T
  - SFR_NT = 6.64e-29 (ν/GHz)^α_NT L_ν^NT
  - combined: SFR_ν = 10⁻²⁷ [2.18 (T_e/10⁴)^0.45 (ν/GHz)^−0.1 + 15.1 (ν/GHz)^−α_NT]⁻¹ L_ν
- **Derived (ours):** combining with K98 gives **L_ν,ff ≈ 1.16e-14 (T_e/10⁴)^0.45 (ν/GHz)^−0.1 × L(Hα)** in erg s⁻¹ Hz⁻¹ per erg s⁻¹, where L(Hα) is intrinsic.
- **Step:** S3. Free-free comes directly from the same Q(H⁰) that drives Hα (one source of truth). Synchrotron ∝ SFR is smeared by the CRE kernel below. `calibrated`.
- **Free-free opacity:** τ_ff(ν, EM) is needed below ~1 GHz in dense HII. Use the standard Mezger & Henderson approximation **[UNVERIFIED here]**.

**Tabatabaei et al. (2017)**, "The Radio Spectral Energy Distribution and Star Formation Rate Calibration in Galaxies", ApJ 836, 185. arXiv:1611.01705.
- **Take:** KINGFISH 1–10 GHz gives mean α_nt = 0.97 ± 0.16 (total α = 0.79 ± 0.15) and thermal fraction f_th = (10 ± 9)% at 1.4 GHz. Thermal is ~23% of the 1–10 GHz luminosity.
  α_nt flattens with increasing Σ_SFR.
- **Step:** S3. Spectral shape S_ν ∝ ν^−α_nt with α_nt ≈ 1.0 → 0.8 as Σ_SFR rises, plus free-free ν^−0.1.

**Bell (2003)**, "Estimating Star Formation Rates from Infrared and Radio Luminosities: The Origin of the Radio–Infrared Correlation", ApJ 586, 794. arXiv:astro-ph/0212121.
- **Take:** q_TIR = 2.64 ± 0.02, scatter 0.26 dex; q_FIR(42.5–122.5 µm) = 2.36. SFR = 5.52e-22 L_1.4 [W Hz⁻¹] for L > L_c = 6.4e21 W Hz⁻¹;
  below L_c divide by [0.1 + 0.9(L/L_c)^0.3] (Salpeter). Faint galaxies are radio-suppressed (non-calorimetric CRE escape).
- **Step:** S3. The radio–FIR consistency test. Include dwarf radio suppression as a multiplier.

**Yun, Reddy & Condon (2001)**, "Radio Properties of Infrared Selected Galaxies in the IRAS 2 Jy Sample", ApJ 554, 803. arXiv:astro-ph/0102154.
- **Take:** mean q = 2.34 ± 0.01, scatter 0.26 dex (quoted in Bell 2003 §2). **Step:** S3 validation.

**Murphy et al. (2008)**, "Connecting Far-Infrared and Radio Morphologies of Disk Galaxies: Cosmic-Ray Electron Diffusion After Star Formation Episodes", ApJ 678, 828. arXiv:0801.4768.
- **Take:** the radio image ≈ the FIR image smoothed by a kernel. Best-fit scale lengths are ~0.5 kpc for star-forming structures and ~1.3 kpc for the diffuse disc.
  Active galaxies have younger CREs and so shorter lengths; this is an age effect.
- **Take:** Murphy uses **exponential** smoothing kernels, found to work as well as or better than Gaussians.
- **Step:** S3. Two-component synchrotron map: Σ_SFR(structures) ⊗ K_exp(0.5 kpc) + Σ_SFR(disc) ⊗ K_exp(1.3 kpc).

**Heesen et al. (2023)**, "Diffusion of cosmic-ray electrons in M 51 observed with LOFAR at 54 MHz", A&A 672, A21. arXiv:2212.06585.
- **Take:** l_CRE = √(4 D t_syn), with D = (2.14 ± 0.13)e28 cm² s⁻¹, energy-independent (D ∝ E^0.001±0.185).
  l_CRE is 1.34–5.23 kpc, increasing towards low frequency.
- **Step:** S3. Frequency-dependent kernel: l(ν) from t_syn(B, ν). Longer at LOFAR than VLA.

**Heesen et al. (2024)**, "Nearby galaxies in LoTSS III: Influence of cosmic-ray transport on the radio–SFR relation", A&A 682, A83. arXiv:2309.05732.
- **Take:** for 15 galaxies, mean l_CRE = 3.5 ± 1.4 kpc at 144 MHz and 2.4 ± 1.0 kpc at 1365 MHz.
  l_CRE is half the FWHM of a Gaussian kernel: **σ = l_CRE/1.177** (eq. 8). For inclined discs, σ_y = σ cos i (eq. 9).
  Once corrected, the radio–SFR relation is linear, with slope 1.01 ± 0.02.
- **Step:** S3. Default Gaussian kernels in the disc plane are σ = 2.0 kpc (L-band) and 3.0 kpc (LOFAR). They are separable, so blur in disc-plane texture space.
  Murphy's smaller lengths use a different (exponential) kernel definition and are not interchangeable. `scaling_relation`.

**Walter et al. (2008)**, "THINGS: The HI Nearby Galaxy Survey", AJ 136, 2563. arXiv:0810.2125.
- **Take:**
  - resolution ~6″, ≤5.2 km s⁻¹
  - N_HI = 1.823e18 Σ T_B Δv [cm⁻², K km s⁻¹]
  - M_HI = 2.36e5 D²[Mpc] Σ S Δv [Jy km s⁻¹]
- **Step:** S4. The HI 21 cm moment-0 is optically thin: brightness ∝ N_HI from the volume. Moment-1 uses disc kinematics.

**Bigiel et al. (2008)**, "The Star Formation Law in Nearby Galaxies on Sub-kpc Scales", AJ 136, 2846. arXiv:0810.2541.
- **Take:** Σ_SFR ∝ Σ_H2^1.0±0.2, with depletion time ~2 Gyr. **Σ_HI saturates at ~9 M⊙ pc⁻²** in spirals and dwarfs.
- **Step:** S4. Clamp the HI surface density at ~9 M⊙ pc⁻² and put the excess gas into H2 (CO/dust). This is the HI-hole-in-centre morphology.

**Leroy et al. (2008)**, "The Star Formation Efficiency in Nearby Galaxies…", AJ 136, 2782. arXiv:0810.2556.
- **Take:** H2 SFE is constant at 5.25 ± 2.5e-10 yr⁻¹ (t_dep = 1.9 Gyr). In HI-dominated regions the SFE falls exponentially with scale length 0.2–0.25 r25.
  H2/HI is a smooth function of radius, Σ* and pressure.
- **Step:** S4. The HI/H2 partition as a function of R. Consistent Σ_SFR for the outer disc (feeds the S3 radio and X-ray).

**Bigiel & Blitz (2012)**, "A Universal Neutral Gas Profile for Nearby Disk Galaxies", ApJ 756, 183. arXiv:1208.1505.
- **Take:** beyond 0.2 r25, Σ_HI+H2 is exponential with scale length 0.61 ± 0.06 r25 (normalised at the HI = H2 transition radius). Scatter is <40% within r25 and <2× out to 2 r25.
- **Step:** S4. The default neutral-gas radial profile, continued past the optical disc.

**Wang et al. (2016)**, "New Lessons from the HI Size–Mass Relation of Galaxies", MNRAS 460, 2143. arXiv:1605.01489.
- **Take:** log D_HI = (0.506 ± 0.003) log M_HI − (3.293 ± 0.009), with σ ≈ 0.06 dex. D_HI is measured at Σ_HI = 1 M⊙ pc⁻² [kpc, M⊙].
  The older Broeils & Rhee form is 0.51 log M_HI − 3.32. The outer HI profile is homogeneous when R is scaled by D_HI.
- **Step:** S4. Set the HI disc extent from M_HI. This typically gives D_HI > the optical diameter (the "~2× optical" heuristic is **not** in this paper; derive it per galaxy). `calibrated`.

**Fanaroff & Riley (1974)**, "The Morphology of Extragalactic Radio Sources of High and Low Luminosity", MNRAS 167, 31P. DOI 10.1093/mnras/167.1.31P. Crossref-verified.
- **Take:** FR I = edge-darkened jets; FR II = edge-brightened lobes with hotspots. The class correlates with radio power.
  The numerical break luminosity is **[UNVERIFIED; H0-dependent]**.
- **Step:** S3. Jet/lobe splat morphology presets. `illustrative`.

**Harwood et al. (2013)**, "Spectral ageing in the lobes of FR-II radio galaxies: New methods of analysis for broadband radio data" (BRATS), MNRAS 435, 3353. arXiv:1308.4137.
- **Take:** they compare the JP, KP and Tribble ageing models. Tribble fits well and is physically realistic. Injection indices are steeper than traditionally assumed.
- **Step:** S3. Lobe spectral index steepens from hotspot to core. Implement as a JP-like break frequency ν_b ∝ t⁻² decreasing along the lobe **[functional form UNVERIFIED here]**. `illustrative`.

---

## 4. Gamma rays (S4)

**Ackermann et al. (Fermi-LAT, 2012)**, "GeV Observations of Star-forming Galaxies with Fermi LAT", ApJ 755, 164. arXiv:1206.1346.
- **Take:** 69 galaxies at 0.1–100 GeV.
  - log(L_0.1–100 GeV/L_1.4 GHz) = 1.7 ± 0.1 ± 0.2 (dispersion)
  - log(L_γ/L_8–1000 µm) = −4.3 ± 0.1 ± 0.2
  - L_0.1–100 GeV ≈ (1.3 ± 0.3)e39 (SFR/M⊙ yr⁻¹)^1.16±0.07 erg s⁻¹ (Chabrier)
  - Γ = 2.2 assumed for upper limits
- **Step:** S4. Integrated L_γ from SFR, distributed ∝ Σ_gas × Σ_SFR (pion decay, CR × target). `scaling_relation`.

**Ajello et al. (2020)**, "The γ-ray Emission of Star-Forming Galaxies", ApJ 894, 88. arXiv:2003.05493.
- **Take:** 10 yr LAT data give 11 bona-fide detections plus 2 candidates.
  - The fit is log(L_γ/erg s⁻¹) = β + α log(L_IR/10¹⁰ L⊙), for L_γ in the paper's 0.1–800 GeV analysis band.
  - Bona-fide sample: α = 1.27 ± 0.03, β = 39.38 ± 0.03, though χ²/dof = 175/11.
  - **Adopt the combined resolved + unresolved fit:** α = 1.15 (+0.08/−0.03), β = 39.20 (+0.06/−0.05).
  - SED photon index ≈ 2.2–2.3 above 1 GeV.
- **Step:** S4. Spectral shape is a power law, Γ = 2.25 above 1 GeV, with a pion-bump roll-over below ~1 GeV (`illustrative`).

**Ajello et al. (Fermi-LAT, 2020)**, "The Fourth Catalog of AGN Detected by the Fermi LAT (4LAC)", ApJ 892, 105. arXiv:1905.10771.
- **Take:** 2863 high-latitude AGN, 98% blazars (24% FSRQ, 38% BL Lac, 38% BCU). FSRQs are softer and more variable than BL Lacs.
- **Step:** S4. The AGN gamma preset is a point source with Γ drawn from FSRQ/BL Lac classes. It appears only for jet-aligned AGN. `illustrative`.

**Atwood et al. (2009)**, "The Large Area Telescope on the Fermi Gamma-ray Space Telescope Mission", ApJ 697, 1071. arXiv:0902.1089.
- **Take:** the instrument reference.
- **Current PSF** (Pass 8 R3 SOURCE, acceptance-weighted 68% containment), from the official LAT performance page table `PSF_Ave68Energy_P8R3_SOURCE_V3Total.txt`:
  5.3° at 100 MeV, 0.85° at 1 GeV, 0.16° at 10 GeV, ~0.10° above 30 GeV.
- **Step:** S4. Gamma PSF stamp.

---

## 5. Far-IR / sub-mm dust and PAH (FIR extension of S2/S4)

**Draine & Li (2007)**, "Infrared Emission from Interstellar Dust IV: The Silicate–Graphite–PAH Model in the Post-Spitzer Era", ApJ 657, 810. arXiv:astro-ph/0608003. *(Already baked, doc 09.)*
- **Take:** the parameters q_PAH, U_min and γ (the fraction of dust at U > U_min). 7.7 µm emission comes mostly from PAHs with <1000 C atoms.
- **New use:** drive U_min per voxel from local starlight (Σ* + Σ_SFR), and γ from the HII/PDR splat fraction. Lower q_PAH at low Z (Smith 2007).

**Jones et al. (2017)**, "The global dust modelling framework THEMIS", A&A 602, A46. arXiv:1703.00775.
- **Take:** an alternative evolving-dust model (diffuse → dense ISM), available through the DustEM/DustPedia tools.
- **Step:** optional second template set, so that a template swap is a dust-model systematic. Not needed for the MVP.

**Smith et al. (2007)**, "The Mid-Infrared Spectrum of Star-Forming Galaxies: Global Properties of PAH Emission", ApJ 656, 770. arXiv:astro-ph/0610913.
- **Take:** PAH power peaks near 10% of L_TIR (up to ~20%), with 2–5× inter-band variation. PAH is suppressed at Z < Z⊙/4 and near low-luminosity AGN, which weakens the 5–8 µm bands.
- **Step:** the MIRI F770W/F1130W presets. q_PAH(Z) drops below Z⊙/4, and the AGN-proximity factor suppresses 7.7 µm relative to 11.3 µm. `scaling_relation`.

**Meurer, Heckman & Calzetti (1999)**, "Dust Absorption and the Ultraviolet Luminosity Density at z ≈ 3…", ApJ 521, 64. arXiv:astro-ph/9903054.
- **Take:** A_1600 = 4.43 + 1.99 β for local starbursts.
- **Step:** validation only. Our energy-balanced renderer should place rendered (β, IRX) near this starburst locus. Normal discs are expected to scatter below it.

**Calzetti et al. (2000)**, "The Dust Content and Opacity of Actively Star-Forming Galaxies", ApJ 533, 682. arXiv:astro-ph/9911459.
- **Take:** the starburst attenuation curve, as a reference effective curve to compare against our geometric k_dust(λ)Σ_dust result (doc 14). **Step:** validation.

---

## 6. Instruments: resolution, scale at 10 Mpc, and what is visible

At D = 10 Mpc, 1″ = 48.5 pc. The table is from official pages and papers; "visible" means resolved as more than a few beams across an L* disc (D25 ≈ 25 kpc ≈ 8.6′ at 10 Mpc).

| Instrument (band) | Resolution | Scale at 10 Mpc | Visible features | Source |
|---|---|---|---|---|
| Chandra ACIS (0.5–8 keV) | HPD < 0.5″ on-axis | < 25 pc | individual XRBs ≳ 10³⁷ erg s⁻¹, superbubbles, nucleus | CXC POG ch.1 |
| XMM-Newton pn/MOS | FWHM 4.2–6.6″, HEW 12–15″ | 0.3 / 0.7 kpc | hot ISM and halo diffuse emission; brightest XRBs blended | ESA XMM mirror page |
| eROSITA | HEW ≈ 15.5–17″ on-axis, ground-calibrated; survey-mode PSF not extracted (larger) | ≈ 0.8 kpc | groups/clusters, AGN; galaxies barely resolved | Predehl 2021 Table 4 |
| Fermi-LAT | 68%: 0.85° @1 GeV, 0.16° @10 GeV | 150 kpc / 28 kpc | **point source only**; only ~11 SFGs detected at all | LAT perf. table |
| VLA L-band (1.5 GHz) | 1.3″ (A) – 46″ (D) | 63 pc – 2.2 kpc | arms, CRE halo (C/D), jets | NRAO OSS |
| VLA Ka (33 GHz) | 0.059″ (A) – 2.1″ (D) | 3–100 pc | free-free HII regions | NRAO OSS |
| VLA HI (THINGS) | ~6″, ≤5.2 km s⁻¹ | 290 pc | HI holes, arms, outer disc | Walter 2008 |
| MeerKAT (1.28 GHz) | 7.6″ (DEEP2) | 370 pc | diffuse disc + halo synchrotron, HI | Mauch 2020 |
| LOFAR HBA (144 MHz, LoTSS) | 6″ | 290 pc | CRE halos, old lobes (steep spectrum) | Shimwell 2022 |
| ALMA (35–950 GHz) | 4.4 mas – 11.9″ | 0.2 pc – 580 pc | cold dust, CO/H2 (not modelled), free-free | ALMA basics page |
| Spitzer MIPS 24 µm | ~6.5″ [secondary sources] | 315 pc | HII/PDR hot dust | via Aniano 2011 [UNVERIFIED] |
| Herschel PACS 70/100/160 | ~5.6/6.8/11.4″ [scan-dependent] | 270–550 pc | warm/cold dust arms | PACS PSC suppl. [secondary] |
| Herschel SPIRE 250/350/500 | 18.1/24.9/36.6″ | 0.9–1.8 kpc | cold dust disc only | registry; secondary |
| GALEX FUV/NUV | 4.3/5.3″ | 210/260 pc | young-star arms, XUV discs | registry; Morrissey 2007 |
| JWST MIRI F770W–F2100W | 0.27–0.67″ | 13–33 pc | PAH filaments, embedded clusters | registry |

**Honesty rules for presets.**
- **Gamma.** A galaxy beyond the Local Group renders as one PSF blob. Set its flux from L_γ(SFR), and show "below Fermi sensitivity" unless SFR is starburst-level.
- **X-ray.** At Chandra resolution XRBs are resolved points. The faint diffuse layer (5.2e38 SFR in 0.5–2 keV vs ~2.6e39 SFR from XRBs, Salpeter) is secondary except at soft energies and for XMM/eROSITA; the count estimate is left to the observation stack.
- **Radio.** The synchrotron disc is always smoother than Hα by l_CRE. Showing sharp arms at LOFAR is wrong.
- **HI.** The disc extends past the optical disc (Wang 2016 / Bigiel & Blitz 2012 profile). The centre is depressed where H2 dominates.

---

## 7. Summary table

| Emitter | Driving quantity | Relation (Kroupa unless stated) | Spectral shape | Fidelity |
|---|---|---|---|---|
| Hα, Hβ, Paα, Brγ (HII) | Q(H⁰) of <10 Myr pops | L(Hα) = 1.37e-12 Q; Case B (PyNeb) | lines + Byler continuum | calibrated |
| [OIII], [NII], [SII], [OII] (HII) | Q, age, Z, U | Byler 2017 grid; BPT/PP04 tests | lines | calibrated |
| DIG lines | leaked Q ⊗ kernel; old M* (HOLMES) | f_DIG ≈ 0.6; ratio vs Σ_Hα | LIER-like ratios | scaling_relation |
| AGN NLR | AGN L_bol | Seyfert branch (Ke06) | lines | illustrative |
| PAH 3.3–17 µm | dust column × U, Z | DL07 q_PAH(Z); ~10% L_TIR | DL07 template | scaling_relation |
| FIR/sub-mm dust | absorbed L (energy balance) | L_TIR = L_abs; KE12 TIR | DL07 U_min/γ | calibrated |
| HMXB points | SFR (10–100 Myr), Z | L19 XLF; L21 Z-dependence | PL Γ≈2 + N_H absorption | calibrated |
| LMXB points | M* (old) | L19 / Gilfanov 2004 XLF | PL Γ≈1.6–2 [UNVERIFIED Γ] | calibrated |
| Hot ISM | Σ_SFR | 8.1e38 SFR_Kroupa (= 5.2e38 SFR_Salp; 0.5–2 keV), σ 0.34 | APEC 0.24 (+0.71) keV | scaling_relation |
| Hot CGM halo (spiral) | M* / L_K | total stacked (ROSAT) ~10⁴⁰ erg s⁻¹ in 50 kpc; hot gas ≈ 1/2 × 1/3 ≈ 1/6 of it | APEC ~0.2–0.3 keV [UNVERIFIED T] | illustrative |
| Elliptical hot gas | T_gas (σ_e → T unverified) | log L = 41.4 + 4.7 log T (0.3–5 keV, R_e), σ 0.42–0.5 dex | APEC, β-model | scaling_relation |
| ICM / group | T (or M500) | Pratt: 6.07e44 (T/5 keV)^2.70 | APEC, β-model | scaling_relation |
| AGN corona | L_2500 | Lusso: γ 0.642, β 6.965 | PL Γ = 1.9 + N_H | calibrated |
| Synchrotron disc | Σ_SFR ⊗ G(σ = l_CRE/1.177) | Murphy 2011 NT; l = 2.4 / 3.5 kpc | ν^−α_nt, α 0.8–1.0 | scaling_relation |
| Free-free | Q(H⁰) (same as Hα) | L_ν = 1.16e-14 T₄^0.45 ν^−0.1 L(Hα) | ν^−0.1, τ_ff below ~1 GHz | calibrated |
| HI 21 cm | N_HI volume | N_HI = 1.823e18 ∫T_B dv; Σ_HI ≤ 9 M⊙ pc⁻² | line (moment maps) | calibrated |
| Radio jets/lobes | AGN jet power | FR I/II morphology | PL + ageing break | illustrative |
| Gamma (SF) | SFR, Σ_gas | Ajello: 39.20 + 1.15 log(L_IR/10¹⁰) | PL Γ ≈ 2.25 > 1 GeV | scaling_relation |
| Gamma (blazar) | jet angle | 4LAC classes | PL / log-parabola | illustrative |

---

## 8. Recommended approach (≤300 words)

1. **One ionising budget.** Each young (<10 Myr) cluster or HII splat carries Q(H⁰) from FSPS. Hα, the other lines (Byler table), the free-free continuum (Murphy) and the DIG leakage all derive from that Q.
   This makes optical, Paα and 33 GHz morphologies agree by construction. BPT, PP04 and Balmer-decrement curves are tests, not knobs.
2. **Stochastic point sources.** Seed-deterministic Poisson draws from the Lehmer 2019 XLFs give HMXBs ∝ SFR (Z-tilted by Lehmer 2021) and LMXBs ∝ M*.
   Emit them into the point-source list with Γ ≈ 2 spectra, absorbed by σ_pe·N_H. Never paint the mean L_X onto low-SFR galaxies.
3. **Thermal X-ray LUT.** Build one offline APEC ε(E; kT, Z) table. The hot ISM (mekal-only Mineo relation, to avoid double-counting XRBs), the CGM, elliptical atmospheres (L ∝ T^4.5) and the ICM (REXCESS) are β-model or splat emitters that sample it.
4. **Radio as blurred SFR.** Synchrotron = Murphy non-thermal SFR→L_ν applied to Σ_SFR, convolved with a frequency-dependent Gaussian (Heesen: σ = l/1.177, l ≈ 2.4 kpc at 1.4 GHz, 3.5 kpc at 144 MHz). Spectral index flattens with Σ_SFR (Tabatabaei).
   Add Bell's dwarf suppression and validate against q_TIR = 2.64 ± 0.26.
5. **HI from the gas volume.** Optically thin 21 cm from N_HI, with Σ_HI clamped at ~9 M⊙ pc⁻² (Bigiel 2008), the neutral profile from Bigiel & Blitz, and the extent from Wang 2016 D_HI(M_HI).
6. **Gamma is honest-minimal.** L_γ(L_IR) from Ajello 2020, distributed ∝ Σ_gas·Σ_SFR, rendered through the Fermi PSF. It is almost always a single blob, labelled `scaling_relation`.
7. **Presets declare fidelity and resolution.** Each band preset carries the §6 resolution and the §7 tag. Jets, blazars, the AGN NLR and CGM halos stay `illustrative` until calibrated.
