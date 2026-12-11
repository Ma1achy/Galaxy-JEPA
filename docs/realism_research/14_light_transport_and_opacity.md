# 14 — Light transport and one opacity law, X-ray to radio

Research pass, 2026-12-11, against `docs/RENDERER_ARCHITECTURE.md` (§c "One opacity", §d light transport, tracks S1/S3, U3 and the J0 / `mcrt_reference.py` gates). It extends notes 05 (MCRT codes, edge-on geometry), 06 (froxels, Hillaire step integration, octave multi-scattering) and 09 (DL07 templates). Those notes are not repeated here.

Conventions:
- **TAKE** says what we lift: an equation, table, number or algorithm.
- **STEP** names the architecture step that uses it:
  - S1: single opacity source.
  - S3: X-ray and radio.
  - U3: clipmap volume.
  - LT: light cache / scattering pass (`volumetric-lighting.ts`, godrays).
  - VAL: the `mcrt_reference.py` / golden gates.
  - IR: dust re-emission.
- Every arXiv id, DOI and data URL below was checked on 2026-12-11 (arXiv / Semantic Scholar metadata, or an HTTP 200 on the URL). Anything not checked is marked **[unverified]**.
- PDFs saved under `docs/research/papers/` use the existing folder convention: `astro-ph/0304060` → `astro-ph_0304060.pdf`.
- Keys in `[brackets]` are the BibTeX keys in `docs/research/BIBLIOGRAPHY.bib`. Where a key already exists in `docs/research/BIBLIOGRAPHY.bib`, it is reused and not duplicated.

---

## 0. Findings that change current code or notes

1. **`attenuationKLambda` (`P/spectra.ts:360`) is not a published curve, and it is about 2× too steep in the far-UV.** I evaluated it against the Draine (2003) MW R_V=3.1 table (`kext_albedo_WD_MW_3.1_60_D03.all`, normalised at 0.55 µm):

   | λ (µm) | 0.10 | 0.153 | 0.2175 | 0.30 | 0.44 | 0.90 | 1.25 | 2.2 | 24 |
   |---|---|---|---|---|---|---|---|---|---|
   | D03 A_λ/A_V | 4.31 | 2.45 | 2.71 | 1.85 | 1.30 | 0.49 | 0.29 | 0.114 | 0.022 |
   | current code | 8.41 | 4.96 | 3.46 | 2.15 | 1.32 | 0.54 | 0.35 | 0.135 | 0.008 |

   The λ^-1.25 base explains the FUV excess. The code calls this "attenuation", but the `mcrt_reference.py` docstring describes it as Cardelli/Draine extinction. One of the two is wrong. S1 replaces it with a table (§1.1).

2. **The "Draine (2003) dual-lobe 0.86·HG(+g) + 0.14·HG(−0.25g)" in note 06 §1.2 has no source.** Draine (2003b) proposes a *single-lobe* two-parameter function φ_α (eq. 5, §2.1 below). Its parameters come from the tabulated ⟨cos θ⟩ and ⟨cos²θ⟩, which the D03 files already contain (column 6). Either cite the dual lobe as an artistic choice, or replace it with φ_α.

3. **The volume must use *extinction*, and attenuation must emerge from it.** Calzetti, Charlot & Fall and Salim & Narayanan describe *outputs* of geometry + scattering + clumping (§2.4). Feeding an attenuation curve into a 3D volume counts geometry twice. There is one exception: the sub-resolution birth-cloud term on emitters younger than 10 Myr (§2.4, CF00).

4. **Broad-band transmission is not exp(−k_band·τ_V).** This matters in X-ray bands, where σ(E) ∝ ~E^-8/3 across a 0.5–2 keV band, and in GALEX FUV. Store a per-band 1D LUT T_band(N_H), or (N_H, spectral-shape index), from offline folding (§1.4). Do not store a scalar k.

5. **The galaxy's light source is 10⁹ stars, not a few lamps.** Per-light shadow maps, deep shadow maps and Fourier opacity maps transfer only to the few bright point sources: an AGN, or the nearest stars in fly-through. Diffuse single scattering needs a **light cache of the mean intensity J_λ(x)** on a coarse grid, with the HG phase applied in SH space (§4.3).

---

## 1. One opacity law across the spectrum (S1, S3)

Target equation (architecture §c), with units:

```
τ(band, path) = ∫ [ C_ext,dust(λ)·n_H,dust(s) + σ_ISM(E)·n_H(s) ]·ds  +  τ_ff(ν)
   C_ext,dust : cm² per H nucleon (dust only; Draine tables)
   n_H        : H nuclei cm⁻³ (HI + 2·H2 + HII for X-ray; neutral+molecular for dust if D/G is tied to Z)
   σ_ISM(E)   : cm² per H, gas+molecules+grains photoabsorption (tbabs); used ONLY for E ≳ 0.1 keV
   τ_ff       : dimensionless, from emission measure EM = ∫ n_e² dl  [pc cm⁻⁶]
A_λ [mag] = 1.0857·τ_λ
```

The volume therefore stores, per voxel, `n_H` (neutral + molecular), `n_e²`, a dust-to-gas scale (∝ Z as a modelling choice, not a cited law) and T_e. The renderer's band LUT supplies `C_ext`, ω, g, ⟨cos²⟩ and σ_ISM.

### 1.1 Dust: UV → FIR, and the X-ray tail of the same model

- **Draine B. T. 2003a**, "Interstellar Dust Grains", *ARA&A* 41, 241. arXiv:astro-ph/0304489, DOI 10.1146/annurev.astro.41.011802.094840 `[draine2003ara]`. PDF saved.
  - TAKE: this is the review behind the renormalised WD01 grain model (A_Ic/N_H reduced ×0.93), which produces the tables below. It also gives the R_V dependence of the dust per H used for the R_V=4.0/5.5 variants.
  - STEP: S1.

- **Weingartner J. C. & Draine B. T. 2001**, "Dust Grain Size Distributions and Extinction in the Milky Way, LMC, and SMC", *ApJ* 548, 296. arXiv:astro-ph/0008146 `[weingartner2001]`. PDF saved.
  - TAKE: the size distributions behind the Draine tables. There are MW R_V=3.1/4.0/5.5, LMC-avg, LMC2 and SMC-bar variants, which give one table each for metal-poor dwarfs and satellites.
  - STEP: S1, and per-`GalaxySpec` dust "flavour".

- **Draine B. T. 2003b**, "Scattering by Interstellar Dust Grains. I. Optical and Ultraviolet", *ApJ* 598, 1017. arXiv:astro-ph/0304060 `[draine2003scatter]`. PDF saved.
  - TAKE: ω(λ), g = ⟨cos θ⟩ and ⟨cos²θ⟩ per wavelength, and the φ_α phase function (§2.1).
  - Numbers read from the MW3.1 table:
    - V (0.55 µm): C_ext/H = 4.78×10⁻²² cm² H⁻¹, ω = 0.677, g = 0.537.
    - 0.1514 µm: ω = 0.41, g = 0.66.
    - 2175 Å: ω = 0.50, g = 0.55.
    - K (2.2 µm): ω = 0.44, g = 0.13.
    - For λ > 8 µm, ω < 0.01, so scattering is negligible beyond the mid-IR.
  - STEP: S1, LT.

- **Draine B. T. 2003c**, "Scattering by Interstellar Dust Grains. II. X-Rays", *ApJ* 598, 1026. arXiv:astro-ph/0308251, DOI 10.1086/379123 `[draine2003xray]`.
  - TAKE: the same tables extend to 1×10⁻⁴ µm (about 12 keV). At 1 keV, C_ext/H = 1.6×10⁻²² cm² with ω ≈ 0.57 and g ≈ 0.9999.
  - X-ray dust "extinction" is mostly **small-angle scattering into an arcminute halo**. For imaging, treat it as a halo convolution in `optics`, not as removal.
  - **Do not add the D03 X-ray C_ext on top of tbabs**, which already includes grain absorption.
  - STEP: S3, O-track (halo).

- **Fitzpatrick E. L. 1999**, "Correcting for the Effects of Interstellar Extinction", *PASP* 111, 63. arXiv:astro-ph/9809387 `[fitzpatrick1999]`. PDF saved.
  - TAKE: the R_V-dependent spline average curve, valid in the UV to near-IR. This is the de facto observational MW curve, and the cross-check for D03 at R_V=3.1.
  - It is available as `F99` in `dust_extinction`.
  - STEP: S1 cross-check.

- **Gordon K. D., Clayton G. C., Misselt K. A., Landolt A. U. & Wolff M. J. 2003**, "A Quantitative Comparison of the SMC, LMC, and Milky Way UV to NIR Extinction Curves", *ApJ* 594, 279. arXiv:astro-ph/0305257 `[gordon2003]`. PDF saved.
  - TAKE: the SMC-bar (bump-less) and LMC average curves (`G03_SMCBar`, `G03_LMCAvg`, `G03_LMC2`). They are the low-Z option, and Witt & Gordon (2000) show SMC dust is what reproduces Calzetti in clumpy shells.
  - STEP: S1 low-metallicity variant.

- **Gordon K. D. et al. 2023**, "One Relation for All Wavelengths: The Far-Ultraviolet to Mid-Infrared Milky Way Spectroscopic R(V) Dependent Dust Extinction Relationship", *ApJ* 950, 86. arXiv:2304.01991, DOI 10.3847/1538-4357/accb59 `[gordon2023]`. PDF saved.
  - TAKE: a single R(V)-dependent relation (R(V) = 2.3–5.6) over 912 Å–32 µm, including the 10/20 µm silicate features. This is the best *observed* extinction curve for S1 across UV→MIR.
  - It is `G23` in `dust_extinction`. Bake it offline into the band LUT.
  - It gives no albedo or g, so pair it with D03 ω and g.
  - STEP: S1.

- **Jones A. P., Köhler M., Ysard N., Bocchio M. & Verstraete L. 2017**, "The global dust modelling framework THEMIS", *A&A* 602, A46. arXiv:1703.00775 `[jones2017themis]`. PDF saved.
  - TAKE: the alternative self-consistent extinction + emission model, used by SKIRT/DustPedia.
  - Its extinction table ships as `THEMIS_2.0_EXT_2.RES.txt` inside `dust_extinction/data`. The full model is at the IAS THEMIS site.
  - Use it for a sensitivity row in VAL (D03 vs THEMIS), not as the default.
  - STEP: S1/VAL.

- **Hensley B. S. & Draine B. T. 2023**, "The Astrodust+PAH Model", *ApJ* 948, 55. arXiv:2208.12365, DOI 10.3847/1538-4357/acc4c2 `[hensley2023]`.
  - TAKE: the modern successor to WD01/DL07, covering extinction, emission and polarisation. It is in `dust_extinction` as `HD23`, with data `astrodust+PAH_MW_RV3.1.fits`.
  - Use it for a future upgrade. Its emission templates are not yet a drop-in replacement for DL07 in this repo.
  - STEP: S1 (later).

- **Gordon K. D. 2024**, "dust_extinction: Interstellar Dust Extinction Models", *JOSS* 9, 7023. DOI 10.21105/joss.07023 `[gordon2024joss]`.
  - TAKE: the one Python package that exposes every curve above (`F99`, `G23`, `G03_*`, `D03`/`WD01`/`HD23`/`J13` grain models). Use it in the offline baker so the S1 table is reproducible.
  - STEP: S1 tooling.

- **Cardelli J. A., Clayton G. C. & Mathis J. S. 1989**, *ApJ* 345, 245. DOI 10.1086/167900 `[cardelli1989]`.
  - TAKE: only as the legacy reference that `mcrt_reference.py` names. G23 supersedes it.
  - STEP: none (deprecate).

- **Gas-to-dust anchors.** These numbers link `C_ext` per H to a stored column:
  - **Bohlin, Savage & Drake 1978**, *ApJ* 224, 132, DOI 10.1086/156357 `[bohlin1978]`: N_H/E(B−V) = 5.8×10²¹ cm⁻² mag⁻¹ (classic value, not re-read here).
  - **Güver & Özel 2009**, *MNRAS* 400, 2050, arXiv:0903.2057 `[guver2009]`: N_H = (2.21±0.09)×10²¹ A_V cm⁻², from X-ray absorption against SNRs. This is the X-ray ↔ optical bridge for S3.
  - The D03 table itself implies N_H/A_V = 1/(1.0857×4.78×10⁻²²) = **1.93×10²¹ cm⁻² mag⁻¹**, with M_gas/M_dust = 165. The κ_V per gas mass is 4.78×10⁻²²/(1.4 m_H) ≈ **204 cm² g⁻¹**.
  - Using one per-H normalisation for both dust and X-ray keeps the bands mutually consistent by construction.
  - STEP: S1, S3.

### 1.2 X-ray photoelectric absorption (S3)

- **Morrison R. & McCammon D. 1983**, "Interstellar photoelectric absorption cross sections, 0.03–10 keV", *ApJ* 270, 119. DOI 10.1086/161102 `[morrison1983]`.
  - TAKE: the piecewise form σ(E) = (c₀ + c₁E + c₂E²)·E⁻³ × 10⁻²⁴ cm² H⁻¹ (E in keV), with tabulated coefficients over 14 energy intervals. This is XSPEC `wabs`.
  - It assumes solar abundances. It is a fine fallback in WGSL: about 15 vec3 constants.
  - STEP: S3.

- **Wilms J., Allen A. & McCray R. 2000**, "On the Absorption of X-rays in the Interstellar Medium", *ApJ* 542, 914. arXiv:astro-ph/0008425, DOI 10.1086/317016 `[wilms2000]`. PDF saved.
  - TAKE: σ_ISM = σ_gas + σ_H2 + σ_grains, with ISM (depleted) abundances. This is XSPEC `tbabs`.
  - The authors say MM83 is adequate at moderate resolution but biases N_H fits, because metals dominate above 1 keV.
  - σ_ISM falls roughly as E^-8/3 between edges, with magnitude of order 2×10⁻²² cm² H⁻¹ near 1 keV **[approximate, read off their Fig. 2; bake exact values]**.
  - Code: `tbnew_2.3.2.tar.gz` at the Wilms tbabs page.
  - STEP: S3 (preferred).

- **Verner D. A., Ferland G. J., Korista K. T. & Yakovlev D. G. 1996**, "Atomic data for astrophysics. II. New analytic fits for photoionization cross sections of atoms and ions", *ApJ* 465, 487. arXiv:astro-ph/9601009 `[verner1996]`. PDF saved.
  - TAKE: the per-ion analytic fits that tbabs uses, and that we need if hot-gas absorption is ever done ion by ion. The Fortran `phfit2` is at the Verner page.
  - It also sets the Lyman-limit behaviour, so ionising photons (λ < 912 Å) never escape the voxel they are born in. Do not render an EUV band.
  - STEP: S3 (offline only).

- **Bałucińska-Church M. & McCammon D. 1992**, *ApJ* 400, 699. DOI 10.1086/172032 `[balucinska1992]`.
  - TAKE: the variable-abundance version (`phabs`). It is listed because Wilms et al. (2000) compare against it.
  - STEP: S3 (reference).

Implementation: bake per X-ray band b a 1D LUT of
T_b(log N_H) = ∫ S_b(E) A_eff(E) F(E) e^{−σ_ISM(E) N_H} dE / ∫ S_b A_eff F dE,
for a fiducial source spectrum F (a power law Γ = 1.7 for XRBs/AGN, a thermal kT grid for hot gas). The shader then does `T *= lut(log N_H)`. This answers finding 4.

### 1.3 Radio: free-free optical depth and thermal emission (S3)

- **Mezger P. G. & Henderson A. P. 1967**, "Galactic H II Regions. I. Observations of Their Continuum Radiation at the Frequency 5 GHz", *ApJ* 147, 471. DOI 10.1086/149030 `[mezger1967]`.
- **Condon J. J. 1992**, "Radio Emission from Normal Galaxies", *ARA&A* 30, 575. DOI 10.1146/annurev.aa.30.090192.003043 `[condon1992]`.
- **Condon J. J. & Ransom S. M.**, *Essential Radio Astronomy*, ch. 4 (NRAO online text) `[condon2016era]`. Verified eqs. 4.58–4.61.
  - TAKE, the free-free optical depth:
    `τ_ff ≈ 3.28×10⁻⁷ (T_e/10⁴ K)^-1.35 (ν/GHz)^-2.1 (EM / pc cm⁻⁶)` (Mezger–Henderson approximation)
  - and the brightness temperature: `T_b = T_e (1 − e^{−τ_ff})`.
  - The Gaunt-factor form is τ ≈ 3.014×10⁻² T_e^-3/2 ν_GHz^-2 EM ⟨g_ff⟩.
  - Consequences:
    - H II regions with EM ≳ 10⁶–10⁷ pc cm⁻⁶ turn over (τ = 1) near 1–5 GHz.
    - The diffuse ISM is transparent above about 100 MHz.
    - Only HII voxels or splats need the τ_ff term.
  - STEP: S3.

- **Murphy E. J. et al. 2011**, "Calibrating Extinction-free Star Formation Rate Diagnostics with 33 GHz Free-free Emission in NGC 6946", *ApJ* 737, 67. arXiv:1105.4877 `[murphy2011]`. PDF saved.
  - TAKE, eq. 10: Q(H⁰)/s⁻¹ = 6.3×10²⁵ (T_e/10⁴ K)^-0.45 (ν/GHz)^0.1 (L_ν^T / erg s⁻¹ Hz⁻¹).
  - Inverted, this gives the optically-thin free-free luminosity of each HII splat **from the same Q(H⁰) that drives its Hα** (note 09). Radio thermal emission and Hα then cannot disagree.
  - Eq. 11 is the SFR form, with coefficient 4.6×10⁻²⁸.
  - STEP: S3, HII emitter family.

### 1.4 Band integration (all bands)

- The effective k of a band depends on the SED under the dust and on τ itself (bandwidth effect).
- For optical bands narrower than about 15%, a single k_band evaluated on the local SED slope is within a few per cent.
- For FUV/NUV and every X-ray band, use the T_b(N) LUT above.
- **This is a design statement, not a cited result. VAL must check it** against a monochromatic reference sweep in `mcrt_reference.py`.

---

## 2. Scattering

### 2.1 Phase functions

- **Henyey L. G. & Greenstein J. L. 1941**, "Diffuse radiation in the Galaxy", *ApJ* 93, 70. DOI 10.1086/144246 `[henyey1941]`.
  - TAKE: P_HG(μ) = (1/4π)(1−g²)/(1+g²−2gμ)^{3/2}.
  - Its Legendre coefficients are exactly g^ℓ. So in an SH basis, convolving radiance with HG is a per-band scale by g^ℓ: L1 needs only (1, g).
  - STEP: LT.

- **Draine 2003b eq. 5** (as above):
  - TAKE: φ_α(θ) = (1/4π) · (1−g²)/(1+α(1+2g²)/3) · (1+α cos²θ)/(1+g²−2g cos θ)^{3/2}.
    - α = 0 gives HG.
    - α = 1, g = 0 gives Rayleigh.
    - α = 1 gives Cornette–Shanks.
  - Fit α and g from ⟨cos⟩ and ⟨cos²⟩ (both tabulated). If that gives α > 1, set α = 1 and refit g.
  - HG is "good" only for about 0.4–1 µm. φ_α fits for λ > 0.27 µm, and is exact in the Rayleigh limit (FIR, X-ray-like small grains).
  - Cost is one extra mul-add over HG.
  - STEP: LT (replace the unsourced dual lobe, finding 2).

- **Cornette W. M. & Shanks J. G. 1992**, "Physically reasonable analytic expression for the single-scattering phase function", *Appl. Opt.* 31, 3152. DOI 10.1364/AO.31.003152 `[cornette1992]`.
  - TAKE: the α = 1 special case, the cheapest Rayleigh-correct option.
  - STEP: LT.

- **Jendersie J. & d'Eon E. 2023**, "An Approximate Mie Scattering Function for Fog and Cloud Rendering", SIGGRAPH 2023 Talks. DOI 10.1145/3587421.3595409 `[jendersie2023]`.
  - TAKE: the *form* only, a weighted blend of HG and Draine's φ_α fitted to Mie. Their parameters are for water droplets, not interstellar grains.
  - If a two-lobe dust function is wanted, refit the blend to D03 ⟨cos⟩ and ⟨cos²⟩.
  - STEP: LT (optional).

### 2.2 Single vs multiple scattering approximations usable on GPU

- **Hillaire S. 2020**, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique", *CGF* 39(4) (EGSR). DOI 10.1111/cgf.14050 `[hillaire2020]`.
  - TAKE: infinite-order multiple scattering as a geometric series Ψ_ms = L₂/(1 − f_ms), with f_ms the isotropic transfer fraction. Both are precomputed per voxel in a small LUT, under the assumption that higher orders are isotropic and see the same illumination as their neighbours.
  - In a galaxy, starlight is quasi-isotropic and ω ≈ 0.4–0.7. This is a better-founded multi-scatter term than the 3-octave hack: f_ms ≈ ω·(1 − e^{−τ_cell}) is bounded and energy-safe.
  - STEP: LT.

- **Zhao S., Ramamoorthi R. & Bala K. 2014**, "High-order similarity relations in radiative transfer", *ACM TOG* 33(4). DOI 10.1145/2601097.2601104 `[zhao2014]`.
  - TAKE: the first-order similarity relation σ_s* = σ_s(1−g), g* = 0, and higher-order corrections that also preserve ⟨cos²⟩.
  - Use it for coarse clipmap levels and for orders ≥ 2. Forward-peaked dust (g ≈ 0.55–0.66 in the UV) then becomes isotropic with a reduced scattering coefficient, which keeps the light cache scalar.
  - STEP: LT, U3 coarse levels.

- **Wrenninge M., Kulla C. & Lundqvist V. 2013**, "Oz: the great and volumetric", SIGGRAPH Talks. DOI 10.1145/2504459.2504518 `[wrenninge2013]`.
  - TAKE: the octave multi-scatter approximation already in note 06. It is kept as the art-directable fallback, and Hillaire 2020 is preferred for physical defensibility.
  - STEP: LT.

### 2.3 How much scattered light matters for galaxy appearance

- **Witt A. N. & Gordon K. D. 2000**, "Multiple Scattering in Clumpy Media. II. Galactic Environments", *ApJ* 528, 799. arXiv:astro-ph/9907342 `[witt2000]`. PDF saved.
  - TAKE: tabulated attenuation for shell/dusty/cloudy geometries × homogeneous/clumpy × MW/SMC dust over 1000–30000 Å.
  - Embedded, clumpy dust gives saturating, **grey** attenuation.
  - Their two-phase parameters are filling factor ff = 0.15 and density ratio k₂/k₁ = 0.01. Use exactly these for our sub-voxel clump model (§2.4).
  - Calzetti is reproduced only with SMC dust and a clumpy shell.
  - STEP: U3 sub-voxel, VAL.

- **Witt A. N., Thronson H. A. & Capuano J. M. 1992**, "Dust and the transfer of stellar radiation within galaxies", *ApJ* 393, 611. ADS 1992ApJ...393..611W `[witt1992]`. DOI not verified.
  - TAKE: the spherical-geometry precursor (the "WTC" models). It shows scattering adds back a substantial fraction of the blue/UV light lost to absorption when stars and dust are mixed.
  - STEP: VAL (context).

- **Kylafis N. D. & Bahcall J. N. 1987**, *ApJ* 317, 637. ADS 1987ApJ...317..637K `[kylafis1987]`. Title and DOI **[unverified]**; the citation is confirmed via Xilouris et al. (1999) and Alton et al.
  - TAKE: the semi-analytic edge-on disc model, with an approximate treatment of scattering, that underlies the Xilouris h_z,dust / h_z,* fits already used in note 05. It predicts more than 10 mag of optical midplane attenuation edge-on.
  - STEP: VAL (edge-on lane depth).

- **Tuffs R. J., Popescu C. C., Völk H. J., Kylafis N. D. & Dopita M. A. 2004**, "Modelling the SED of galaxies. III. Attenuation of stellar light in spiral galaxies", *A&A* 419, 821. arXiv:astro-ph/0401630 `[tuffs2004]`. PDF saved.
  - TAKE: polynomial fits of attenuation Δm vs (1 − cos i), separately for bulge, old disc, young thin disc and clumpy component, over 912 Å–2.2 µm.
  - These are radiative-transfer solutions *including scattering*. They are the most directly reusable galaxy-scale VAL target: render our disc at 10 inclinations and compare Δm(i) per band.
  - STEP: VAL.

- **Hodges-Kluck E. & Bregman J. N. 2014**, "Detection of Ultraviolet Halos around Highly Inclined Galaxies", *ApJ* 789, 131. arXiv:1401.4170 `[hodgeskluck2014]`.
  - TAKE: diffuse UV extends 5–20 kpc from the midplane of edge-on late types, attributed to dust-scattered disc light. This is the observable that a no-scattering renderer cannot produce.
  - Caveat from follow-up work: PSF wings can mimic part of it. Our O2 stamping must be in place before judging halos.
  - STEP: LT, VAL (edge-on UV).

- **Shinn J.-H. & Seon K.-I. 2015**, "Ultraviolet Radiative Transfer Modeling of Nearby Galaxies with Extraplanar Dusts", *ApJ* 815, 133 **[page unverified]**. arXiv:1511.03789 `[shinn2015]`.
  - TAKE: MCRT fits of UV halos need extraplanar dust with scale height of a few kpc. Some "halo" detections are contaminated.
  - Pair with Seon et al. 2014 (NGC 891 extraplanar dust, `[seon2014extraplanar]`, already in BIBLIOGRAPHY.bib).
  - STEP: G-track dust component (thick dust layer), LT.

- The renderer consequence, taking TRUST (§3) and these papers together:
  - Scattered light is a **second-order flux term but a first-order morphology term**. It fills in dust lanes at low τ, adds blue/UV halos, and makes the near/far side asymmetry depend on g.
  - It is negligible beyond about 5 µm (ω < 0.05).
  - Ship single scattering + the Hillaire multi-scatter term for λ < 3 µm, and nothing beyond.

### 2.4 Attenuation vs extinction in clumpy media

- **Charlot S. & Fall S. M. 2000**, "A Simple Model for the Absorption of Starlight by Dust in Galaxies", *ApJ* 539, 718. arXiv:astro-ph/0003128 `[charlot2000]`. PDF saved.
  - TAKE, two components:
    - Birth clouds: τ̂_V^BC = 1.0 on stars younger than t_BC = 10⁷ yr.
    - Ambient ISM: τ̂_V^ISM = 0.5.
    - Both scale as τ̂_λ = τ̂_V (λ/5500 Å)^-n with n = 0.7 (their eq. 28–30).
  - Their eq. 25, T = exp[−n̄(1 − e^{−τ_c})], is the Poisson-clump transmission. n̄ is the mean number of clouds per sightline and τ_c the optical depth per cloud.
  - Renderer use:
    - Apply the BC term **only** as a per-emitter transmission on young-population splats and HII regions, because birth clouds are unresolved by the clipmap.
    - Use eq. 25 as the **sub-voxel clumping correction**: τ_eff = n̄(1 − e^{−τ_c}) ≤ τ̄, which gives greyer attenuation for free.
    - Do not also apply the τ̂^ISM power law. The volume does that part.
  - STEP: S1 emitter term, U3 sub-voxel.

- **Calzetti D. et al. 2000**, "The Dust Content and Opacity of Actively Star-forming Galaxies", *ApJ* 533, 682. arXiv:astro-ph/9911459 `[calzetti2000]`. PDF saved.
  - TAKE, the starburst attenuation curve:
    - k′(λ) = 2.659(−2.156 + 1.509/λ − 0.198/λ² + 0.011/λ³) + R′_V for 0.12–0.63 µm.
    - k′(λ) = 2.659(−1.857 + 1.040/λ) + R′_V for 0.63–2.2 µm.
    - R′_V = 4.05, and E_s(B−V) = 0.44 E(B−V)_gas.
  - **VAL output target only.** Integrated SEDs of our clumpy, starbursting scenes should approach this slope. It is never a volume input.
  - STEP: VAL.

- **Salim S. & Narayanan D. 2020**, "The Dust Attenuation Law in Galaxies", *ARA&A* 58, 529 **[volume and page from memory]**. arXiv:2001.03181 `[salim2020]`. PDF saved.
  - TAKE:
    - Slope definitions: UV slope A₁₅₀₀/A₃₀₀₀, optical slope A_B/A_V, bump strength B.
    - The empirical trend: low-A_V galaxies have steeper slopes, and high-column galaxies have greyer slopes.
    - The bump varies and is weaker than MW on average.
  - Use these as the **statistical VAL**: over a population of rendered galaxies, the slope vs A_V relation must have the observed sign.
  - STEP: VAL.

- **Gordon K. D., Misselt K. A., Witt A. N. & Clayton G. C. 2001**, "The DIRTY Model. I.", *ApJ* 551, 269. arXiv:astro-ph/0011575 `[gordon2001dirty]`.
  - TAKE: the MCRT method behind Witt & Gordon (forced first scattering, peel-off, two-phase clumps). Already cited in note 05.
  - STEP: VAL method.

- **Conroy C. 2013**, "Modeling the Panchromatic SEDs of Galaxies", *ARA&A* 51, 393. arXiv:1301.7095 `[conroy2013]`.
  - TAKE: §5 is the summary of the attenuation vs extinction distinction and of the two-component dust model in SPS fitting. It is the reference to point reviewers at.
  - STEP: documentation.

---

## 3. Validation: codes and reproducible benchmarks (VAL)

- **Camps P. & Baes M. 2020**, SKIRT 9, *Astron. Comput.* 31, 100381. arXiv:2003.00721 `[camps2020skirt]` (existing key). PDF saved.
  - TAKE: SKIRT runs all the literature benchmarks below and ships them as test cases. Gordon et al. (2017) was run with SKIRT 8.
  - GPLv3, so it is run as an external oracle only (note 05 licensing rule).
  - STEP: VAL oracle.

- **Camps P. & Baes M. 2015**, "SKIRT: An advanced dust radiative transfer code with a user-friendly architecture", *Astron. Comput.* 9, 20. arXiv:1410.1629 `[camps2015skirt]`.
  - TAKE: the peel-off and forced-scattering design, citable for `mcrt_reference.py`.
  - STEP: VAL.

- **Gordon K. D. et al. 2017**, "TRUST I. A 3D externally illuminated slab benchmark for dust radiative transfer", *A&A* 603, A114. arXiv:1704.06584, DOI 10.1051/0004-6361/201629976 `[gordon2017trust]`. PDF saved.
  - TAKE, the geometry:
    - A 10×10×10 pc box with a uniform slab at z ∈ [−5, −2] pc spanning the full xy.
    - A 10⁴ K blackbody of 10⁵ L☉ at (0, 0, 4) pc.
    - Observer at 10 kpc.
    - τ_z(1 µm) = 0.01, 0.1, 1, 10.
    - BARE-GR-S dust from Zubko et al. 2004, which is `zubko2004_bare-gr-s_alam_av.dat` / `ZDA04` in `dust_extinction`.
  - Outputs:
    - Global SEDs (Jy) and images at θ = 0°, 30°, …, 180°.
    - Decomposition into direct stellar, scattered stellar, direct dust emission and scattered dust emission.
  - Codes agree to a few per cent on SEDs and 10% on images, except scattered light at τ_z = 10 and θ = 180°.
  - Data: Zenodo DOI 10.5281/zenodo.163632, and http://ipag.osug.fr/RT13/RTTRUST/ **[site not re-checked]**.
  - **The best first benchmark for our scattering pass.** Run it at τ_z ≤ 1 with single scattering + multi-scatter term. It isolates the phase function (θ sweep) from geometry.
  - STEP: VAL.

- **Pascucci I. et al. 2004**, "The 2D continuum radiative transfer problem. Benchmark results for disk configurations", *A&A* 417, 793. arXiv:astro-ph/0402357 `[pascucci2004]`. PDF saved.
  - TAKE, the setup:
    - A 5800 K star with a disc out to 1000 AU.
    - τ_V (550 nm, midplane) = 0.1, 1, 10, 100.
    - Isotropic scattering; 0.12 µm astronomical silicate.
    - Outputs are temperature profiles and SEDs at i = 12.5°, 42.5°, 77.5°.
  - Useful for IR re-emission and energy balance, less so for optical morphology.
  - STEP: VAL (IR).

- **Pinte C. et al. 2009**, "Benchmark problems for continuum radiative transfer. High optical depths, anisotropic scattering, and polarisation", *A&A* 498, 967. arXiv:0903.1231 `[pinte2009]`.
  - TAKE: a disc benchmark up to very high τ with anisotropic scattering. It is the stress test for the multi-scatter approximation at τ ≫ 1 (dust lanes, nuclear rings).
  - STEP: VAL.

- **Camps P. et al. 2015**, "Benchmarking the calculation of stochastic heating and emissivity of dust grains in the context of radiative transfer simulations", *A&A* 580, A87. arXiv:1506.05304 `[camps2015stoch]`.
  - TAKE: a reference for the U → emissivity step. Our DL07 lookup by U must match the stochastic-heating codes within their spread.
  - STEP: VAL (IR).

- **Steinacker J., Baes M. & Gordon K. D. 2013**, "Three-Dimensional Dust Radiative Transfer", *ARA&A* 51, 63. arXiv:1303.4998 `[steinacker2013]`. PDF saved.
  - TAKE: the review of MCRT estimators (peel-off, path-length J estimator, forced scattering) and of what 3D adds over 2D. Read it before extending `mcrt_reference.py` to compute J_λ(x) for the light-cache check (§4.3).
  - STEP: VAL.

- **Robitaille T. P. 2011**, "HYPERION: an open-source parallelized three-dimensional dust continuum radiative transfer code", *A&A* 536, A79. arXiv:1112.1071 `[robitaille2011]`.
  - TAKE: BSD-licensed, so its algorithms may be read more freely than SKIRT's. It is an independent second oracle.
  - STEP: VAL.

- **Narayanan D. et al. 2021**, "powderday: Dust Radiative Transfer for Galaxy Simulations", *ApJS* 252, 12. arXiv:2006.10757 `[narayanan2021]`.
  - TAKE: FSPS + Hyperion/SKIRT on simulated galaxies, with a CF00-style sub-resolution birth-cloud option. It is a pipeline pattern that mirrors ours, and the source of "what an SED-consistent galaxy RT looks like".
  - STEP: VAL.

- **Bjorkman J. E. & Wood K. 2001**, "Radiative Equilibrium and Temperature Correction in Monte Carlo Radiation Transfer", *ApJ* 554, 615. arXiv:astro-ph/0103249 `[bjorkman2001]`.
  - TAKE: the immediate-reemission energy-conserving scheme (used in RADMC-3D and Hyperion). It is relevant only if `mcrt_reference.py` gains IR self-consistency.
  - STEP: VAL (IR).

- **RADMC-3D**: Dullemond et al. 2012, ASCL ascl:1202.015 `[dullemond2012radmc]`. The ASCL page returns 200; title not parsed.
  - TAKE: covered in note 05. Use it as a third oracle for the Pascucci and Pinte discs.
  - STEP: VAL.

Proposed ladder for `mcrt_reference.py` and goldens:
1. A pure-absorption slab against e^{−τ} analytically. This checks the clipmap quadrature.
2. TRUST slab, τ_z ≤ 1, λ = 0.15 and 0.53 µm, θ sweep. This checks φ, ω and the multi-scatter term.
3. Tuffs 2004 Δm(i) curves on a standard disc.
4. Pinte disc at high τ. This is the known-failure envelope.
5. An energy-balance closure check (§5).

---

## 4. Real-time participating media at scale (U3, LT)

### 4.1 Froxels and camera-space volumes

- **Wronski B. 2014**, "Volumetric Fog: Unified compute shader based solution to atmospheric scattering", SIGGRAPH Advances in Real-Time Rendering. https://www.advances.realtimerendering.com/s2014/wronski/bwronski_volumetric_fog_siggraph2014.pdf `[wronski2014]`.
  - TAKE: a frustum-aligned 3D grid (froxels) with exponential depth slicing, filled by compute (inject density and lighting, then a front-to-back scan for in-scatter and transmittance), and temporally reprojected.
  - Transfer: only inside the nearest scale shell (fly-through, pc scale). The AU–Mpc range breaks a single froxel grid, but works per shell with log-depth slices, matching architecture §(a) scale shells.
  - STEP: U2/U3, LT near shell.

- **Hillaire S. 2015**, "Physically Based and Unified Volumetric Rendering in Frostbite", SIGGRAPH Advances. https://www.ea.com/news/physically-based-unified-volumetric-rendering-in-frostbite `[hillaire2015]`. Note 06 covers its energy-conserving step.
  - TAKE, beyond note 06:
    - Volumetric shadow maps (an extinction volume per local light).
    - Temporal integration with jittered froxel samples.
    - Validation against a path tracer (Mitsuba). Copy that habit: every LT change re-runs the TRUST slab.
  - STEP: LT.

- **Bruneton E. & Neyret F. 2008**, "Precomputed Atmospheric Scattering", *CGF* 27(4), 1079. DOI 10.1111/j.1467-8659.2008.01245.x `[bruneton2008]`.
  - TAKE: parameterise transmittance and in-scatter LUTs by geometry, so runtime is constant-time. For a far galaxy (LOD0, a few pixels to a few hundred) this is the right model: a 2D LUT of (inclination, impact radius) → band transmittance and scatter for the analytic disc is cheaper than ray-marching.
  - STEP: far-galaxy LOD (G/U5).

### 4.2 Transmittance estimation and majorants

- **Novák J., Georgiev I., Hanika J. & Jarosz W. 2018**, "Monte Carlo Methods for Volumetric Light Transport Simulation", *CGF* 37(2), 551 (EG STAR). DOI 10.1111/cgf.13383 `[novak2018]`.
  - TAKE: the taxonomy of estimators: ray-marching (biased), delta / ratio / residual-ratio tracking (unbiased), null-collision and majorant construction, and the pitfalls of each.
  - The rule for us: deterministic quadrature for transmittance on the GPU, and an unbiased tracker in `mcrt_reference.py`, so bias is measurable.
  - STEP: U3, VAL.

- **Novák J., Selle A. & Jarosz W. 2014**, "Residual ratio tracking for estimating attenuation in participating media", *ACM TOG* 33(6). DOI 10.1145/2661229.2661292 `[novak2014]`.
  - TAKE: split τ into an analytic control (our smooth disc density, known in closed form along a ray) and a residual (fractal dust from the clipmap). Track only the residual.
  - This is exactly the structure of our density: analytic components plus noise. It cuts variance and steps in the reference and in any stochastic GPU path.
  - STEP: U3, VAL.

- **Kutz P., Habel R., Li Y. K. & Novák J. 2017**, "Spectral and decomposition tracking for rendering heterogeneous volumes", *ACM TOG* 36(4). DOI 10.1145/3072959.3073665 `[kutz2017]`.
  - TAKE: one free-flight walk serves all wavelengths, with per-channel weights. That fits our 3-bands-per-pass rule, so a band triple shares one path.
  - Decomposition tracking also matches the analytic + residual split.
  - STEP: VAL (and LT if a stochastic path is added).

- **Fong J., Wrenninge M., Kulla C. & Habel R. 2017**, "Production Volume Rendering", SIGGRAPH 2017 Course. DOI 10.1145/3084873.3084907 `[fong2017]`.
  - TAKE: the practical recipe for majorant grids (min/max mips per brick), emission handling in trackers, and spectral MIS. The brick min/max mip is the empty-space skipping and majorant source our clipmap needs anyway.
  - STEP: U3.

### 4.3 Lighting the medium: shadow maps vs light caches

- **Lokovic T. & Veach E. 2000**, "Deep shadow maps", SIGGRAPH 2000. DOI 10.1145/344779.344958 `[lokovic2000]`.
- **Jansen J. & Bavoil L. 2010**, "Fourier opacity mapping", I3D. DOI 10.1145/1730804.1730831 `[jansen2010]`.
  - TAKE: a per-light transmittance-vs-depth function, stored compactly (piecewise-linear or Fourier). This transfers **only to explicit bright lights**: an AGN, a nearby star in a star-system node, or a quasar companion. Give each such light one Fourier opacity map through the clipmap.
  - STEP: LT point-light path.

- **Majercik Z., Guertin J.-P., Nowrouzezahrai D. & McGuire M. 2019**, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields", *JCGT* 8(2). https://jcgt.org/published/0008/02/01/ `[majercik2019]`. The URL returns 200; metadata not machine-verified.
  - TAKE: the probe-grid light cache pattern: rays from probes, octahedral or SH storage, temporal hysteresis, visibility-aware interpolation.
  - The galactic analogue is a probe grid of the band mean intensity J_b(x) and its L1 SH dipole. Each probe gathers from the coarse emissivity mip (stars + HII) through the coarse τ mip.
  - Scattered radiance toward the camera is then S(x, ω) = σ_s ω_b [J₀ + 3g·J₁·ω]. HG convolution in SH multiplies band ℓ by g^ℓ.
  - Update a fraction of probes each frame (amortised), and invalidate on scene-hash change.
  - STEP: LT (this is the "light cache" in architecture §d).

- **Condor J. et al. 2025**, "Don't Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media", *ACM TOG*. arXiv:2405.15425 `[condor2025gaussians]` (existing key). PDF saved.
  - TAKE: closed-form transmittance through 3D Gaussian density primitives, with scattering and emission, by ray tracing rather than splatting.
  - Our emitter splats and dust then share one density representation. The per-splat chord quadrature in `tile-radiative-raster.wgsl` can be checked against the exact Gaussian integral.
  - STEP: U3/VAL (splat–volume consistency).

- **Mai A. et al. 2025**, "EVER: Exact Volumetric Ellipsoid Rendering for Real-Time View Synthesis", ICCV 2025. arXiv:2410.01804 `[mai2025ever]`.
- **Moënne-Loccoz N. et al. 2024**, "3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes", *ACM TOG*. arXiv:2407.07090 `[moenneloccoz2024]`.
  - TAKE: both drop the sorted-alpha-splat approximation in favour of exact per-ray integration over primitives. EVER uses constant-density ellipsoids; 3DGRT uses BVH ray tracing of Gaussians.
  - They define what "physically consistent splat compositing" means. Use them for the shell-boundary and "no double-counted dust" question (architecture §a "Open") and as the long-term path if WebGPU ray queries arrive.
  - STEP: U2/U3.

### 4.4 What transfers to galaxy scales, and what does not

| Graphics method | Transfers? | Why |
|---|---|---|
| Energy-conserving step (1−e^{−Δτ})/σ_t | Yes | Scale-free (already adopted, note 06) |
| Froxels | Near shell only | Depth range; use per-shell log-depth |
| Per-light shadow / deep / Fourier maps | AGN and nearby stars only | 10⁹ diffuse emitters |
| Probe light cache (DDGI-like) of J_b with L1 SH | Yes, core | Galactic radiation field is smooth on 100 pc scales |
| Hillaire 2020 multi-scatter LUT | Yes | Isotropic-higher-order assumption fits ISRF-lit dust |
| Similarity relation for coarse levels | Yes | Keeps the cache scalar |
| Bruneton-style precomputed LUTs | Far galaxies | Analytic geometry, few parameters |
| Temporal reprojection | Yes, with care | Galaxy rotation is slow, but fly-through parallax is large; reproject per shell |
| Residual-ratio / decomposition tracking | Reference and VAL | Analytic disc plus fractal residual |

---

## 5. Dust re-emission in the IR (IR)

- **Draine B. T. & Li A. 2007**, "Infrared Emission from Interstellar Dust. IV. The Silicate-Graphite-PAH Model in the Post-Spitzer Era", *ApJ* 657, 810. arXiv:astro-ph/0608003, DOI 10.1086/511055 `[draine2007]`. PDF saved.
  - TAKE:
    - Emission per H for parameters (q_PAH, U_min, γ). U scales the MMP83 solar-neighbourhood radiation field.
    - Starlight distribution: a δ-function at U_min plus a power law dM/dU ∝ U^-α between U_min and U_max, with **fixed α = 2 and U_max = 10⁶** as recommended.
    - Big grains peak near λ ≈ 100 U^{-1/6} µm.
  - Spectra: `irem4/DL07spec.tgz`.
  - STEP: IR (templates already in note 09; this pins the parameterisation).

- **Draine B. T. et al. 2007**, "Dust Masses, PAH Abundances, and Starlight Intensities in the SINGS Galaxy Sample", *ApJ* 663, 866. arXiv:astro-ph/0703213 `[draine2007sings]`.
  - TAKE: observed ranges of q_PAH, U_min and γ in real galaxies. γ is typically about 1% or less (no exact value re-read here). Use them as the prior ranges for procedural galaxies.
  - STEP: IR, G-track priors.

- **da Cunha E., Charlot S. & Elbaz D. 2008**, "A simple model to interpret the ultraviolet, optical and infrared emission from galaxies", *MNRAS* 388, 1595. arXiv:0806.1020 `[dacunha2008]`.
  - TAKE: energy balance with CF00 split. Luminosity absorbed in birth clouds is re-emitted by warm dust and PAHs, and luminosity absorbed in the ISM by cold dust. This maps onto our `dust_pdr` and `dust_diff` template pair (note 09).
  - STEP: IR.

What the renderer needs (design, derived from the above):
1. In the light-cache pass, accumulate per probe P_abs = Σ_b κ_abs,b(1−ω_b)·4π J_b·Δλ_b. Bands must tile the 0.09–5 µm range bolometrically, so add hidden "heating bands" if the displayed bands do not.
2. Set U = P_abs / P_abs,MMP83, with P_abs,MMP83 per H from the DL07 tables.
3. IR emissivity: j_IR(x, λ) = n_H,dust(x) · j_DL07(λ; U(x), q_PAH, γ). U_min = U is used for diffuse voxels. Young-star emitters carry the CF00 birth-cloud luminosity into the `dust_pdr` template (power-law part).
4. The global check is Σ_voxels L_IR = Σ_emitters L_abs to within the light-cache discretisation error. This replaces the analytic escape-fraction closure in note 05 §2.2.
5. IR self-absorption matters only for the 10 µm silicate feature and nuclear regions edge-on. Ignore it for λ > 30 µm.

---

## 6. Recommended approach for this renderer (≤300 words)

1. **S1: one tabulated dust model.** Bake D03 MW R_V=3.1 (`C_ext/H`, ω, g, ⟨cos²⟩) from 10⁻⁴ to 10⁴ µm, with G23 as an optional extinction override for R_V variation and SMC/LMC tables for low-Z galaxies. Build the per-band LUT through `dust_extinction` and filter curves. Delete `attenuationKLambda`.
2. **The volume stores n_H and n_e² columns, not A_V.**
   - Dust τ = C_ext/H × N_H × (D/G scale).
   - X-ray τ uses tbabs σ_ISM through a per-band T(N_H) LUT, and never the D03 X-ray C_ext.
   - Radio τ_ff comes from EM via Mezger–Henderson, and only for HII.
   - One N_H normalisation (D03: 1.93×10²¹ A_V) ties all bands together.
3. **Clumping:**
   - Resolved clumps are in the clipmap.
   - Sub-voxel clumps use the Poisson form τ_eff = n̄(1−e^{−τ_c}), with Witt–Gordon ff = 0.15 and contrast 0.01 as defaults.
   - Birth clouds use a CF00 per-emitter term (τ̂_V^BC = 1, t < 10 Myr) only.
   - Calzetti, CF00-ISM and Salim slopes are VAL outputs.
4. **Scattering:**
   - Use Draine φ_α with tabulated (g, ⟨cos²⟩) for direct light from explicit point lights.
   - For diffuse starlight, use a probe light cache of J_b with L1 SH, applying HG via g^ℓ.
   - Higher orders come from Hillaire's 1/(1−f_ms).
   - Coarse levels use the similarity relation.
   - Switch scattering off for λ > 5 µm.
5. **IR:** U per probe from absorbed power, DL07 (α = 2, U_max = 10⁶) emissivity, and a global L_IR = L_abs check.
6. **VAL ladder:** analytic slab, then TRUST slab (θ sweep), then Tuffs 2004 Δm(i), then Pinte high-τ, then energy balance. The `mcrt_reference.py` side uses residual-ratio or decomposition tracking with the analytic disc as control, and the D03 table, so the oracle and the shader share one opacity source.

---

## 7. Data tables to fetch (all HTTP 200 on 2026-12-11)

| Table | URL | Use |
|---|---|---|
| D03 MW R_V=3.1 (λ, ω, ⟨cos⟩, C_ext/H, K_abs, ⟨cos²⟩), 10⁻⁴–10⁴ µm | https://www.astro.princeton.edu/~draine/dust/extcurvs/kext_albedo_WD_MW_3.1_60_D03.all | S1 default |
| D03 R_V=4.0 / 5.5; WD01 LMCavg, LMC2, SMCbar | https://www.astro.princeton.edu/~draine/dust/dustmix.html (links `extcurvs/kext_albedo_WD_*`) | S1 variants |
| DL07 emission spectra | https://www.astro.princeton.edu/~draine/dust/irem4/DL07spec.tgz (+ `irem4/README.txt`) | IR |
| `dust_extinction` data (G23, F99 and G03 code; THEMIS_2.0 ext; ZDA04 BARE-GR-S for TRUST; Astrodust FITS) | https://github.com/karllark/dust_extinction/tree/master/dust_extinction/data | S1 baker, VAL |
| THEMIS model | https://www.ias.u-psud.fr/themis/ | S1 sensitivity |
| tbabs / tbnew code and cross sections | https://pulsar.sternwarte.uni-erlangen.de/wilms/research/tbabs/ (`tbnew_2.3.2.tar.gz`) | S3 |
| XSPEC tbabs doc | https://heasarc.gsfc.nasa.gov/xanadu/xspec/manual/XSmodelTbabs.html | S3 |
| Verner photoionisation fits (`phfit2`) | https://www.pa.uky.edu/~verner/photo.html | S3 offline |
| TRUST slab outputs | https://doi.org/10.5281/zenodo.163632 **[not re-fetched]** | VAL |
| Free-free formulas | https://www.cv.nrao.edu/~sransom/web/Ch4.html | S3 |

Licences: the Draine tables are public research data; `dust_extinction` is BSD-3; tbnew is distributed by its authors for XSPEC use **[licence text not checked]**.
