# 16. Telescope, detector and survey forward modelling: PSFs, artefacts and palettes per instrument

Scope: instrument emulation for the observation stack in `docs/RENDERER_ARCHITECTURE.md` §(e)
(`scene → optics → detector → calibrated → display`). This note extends
`11_fourier_optics_psf_and_camera_exposure.md`, which already covers the Fraunhofer pupil FFT, the
WebbPSF/STPSF and TinyTim pupils (HST, JWST, Roman, Euclid), Racine-type aureoles, line-of-sight extinction
before the pupil, and auto-exposure. It does not repeat those. Existing bib keys (`dejong2008psf`,
`stpsfdocumentation`, `stsciacspsf`, `stsciacsencircledenergy`) are reused, not redefined.

**Step tags.** O1 = telescope presets (data), O2 = PSF and convolution, O3 = detector and noise,
O4 = artefacts, O5 = calibration and palette. **Stage tags** follow the placement rule in §(e):
`[optics]` = passes through the optics; `[detector]` = deposits charge; `[calibrated]` = comes from the pipeline.

**Verification convention.** Every number below was read from the cited PDF (arXiv text) or the
official documentation page, unless marked **(UNVERIFIED)** or **(search summary)**. "Search summary" means
the number came from a search-engine summary of the official page, not from the page itself. Those
figures need checking against the primary source before they are baked into presets.

---

## 1. Per-instrument parameter table (O1)

Values are nominal. "FWHM" is the delivered PSF FWHM in the band given. Arcsecond marks were checked
against the source text, because pdftotext renders ″ as "00".

| Instrument | Aperture / obscuration | Vanes / spikes | Pixel scale | Bands (default RGB) | Read noise | Full well / saturation | Typical FWHM | Sources |
|---|---|---|---|---|---|---|---|---|
| JWST NIRCam | 6.5 m segmented, 18 hexagons (doc 11) | 6 strong spikes at 60° from segment and aperture edges, plus 2 fainter horizontal spikes from the vertical SM strut. Spikes are fixed to the telescope V3 PA, not to NIRCam | SW 0.031″, LW 0.063″; 2048² arrays (2040² active), 18 µm | F070W–F444W (chromatic order) | CDS 15.77 e⁻ (SW), 13.25 e⁻ (LW). Effective noise over a 1000 s ramp: 6.4 e⁻ (SW), 7.5 e⁻ (LW) in flight | 105,750 e⁻ (SW), 83,300 e⁻ (LW); gain about 2.05 and 1.82 e⁻/ADU | Empirical: F090W 0.033″, F150W 0.050″, F200W 0.066″, F277W 0.092″, F444W 0.145″ | Rigby 2023 §4.3; JDox NIRCam detector overview, detector performance Table 1, PSF Table 1; Rieke 2023 §4 |
| JWST MIRI imager | as NIRCam | As NIRCam, plus a detector cruciform at λ ≤ 10 µm aligned with rows and columns | 0.11″; 1024² Si:As, 25 µm | F560W–F2550W | about 14 e⁻ (CDS) | about 200,000 e⁻; gain about 4–4.8 e⁻/DN | F560W 0.269″, F770W 0.301″, F1000W 0.356″, F1500W 0.506″, F2100W 0.685″ | JDox MIRI detector overview; JDox MIRI PSF Table 1; Dicken 2024 §4.3 |
| HST ACS/WFC | 2.4 m, ε = 0.33 (doc 11, from STPSF) | 4 spikes from the 4-vane spider (doc 11) | about 0.05″ nominal (0.0486–0.0503″ at chip centres; varies about 10% across the field) | F435W/F606W/F814W (UNVERIFIED as a "default") | 3.75–5.65 e⁻ at gain 2 (search summary of ACS IHB Table 2.1) | Average saturation about 77,400 e⁻ (72k–82k) (search summary). The CTI model uses w = 84,700 e⁻ | (UNVERIFIED; use the STScI ACS PSF library) | ACS IHB §3.5, §10.4 (search summary); Massey 2010 |
| HST WFC3 UVIS / IR | as ACS | 4 spikes | UVIS 0.040″; IR 0.13″ | UVIS F275W–F814W; IR F105W–F160W | UVIS 3.1–3.2 e⁻; IR 20.2–21.4 e⁻ (CDS pair) | UVIS 63,000–72,000 e⁻; IR 77,900 e⁻ (mean saturation) | UVIS about 0.067″ at 600 nm (pre-pixelation); IR about 0.124–0.133″ at 0.8–1.2 µm | WFC3 IHB Table 5.1, §6.6, §7.6 (all search summary) |
| SDSS imaging | 2.5 m f/2.25; 1.08 m secondary. Secondary plus baffles obscure 27% of the beam (area, not a linear ε) | Secondary held by tensioned vanes on a square frame (count UNVERIFIED; drift-scan images show 4 spikes) | 0.396″ | u g r i z; colour image = g, r, i → B, G, R | about 5–7 e⁻ (the camera paper assumes RN = 7 e⁻ for its estimates) | about 300,000 e⁻ (u-band devices differ) | Median g/r/z ≈ 1.22/1.12/1.10″ (= 0.85 × psfWidth) | Gunn 2006 §3; Gunn 1998 §3; Dey 2019 Table 1 note |
| DECaLS / DECam | Blanton 4 m (obscuration UNVERIFIED) | (UNVERIFIED) | 0.262–0.263″; 62 2k×4k imaging CCDs, 250 µm thick | g r z | 6–9 e⁻ | (UNVERIFIED) | Median DECaLS g/r/z ≈ 1.3/1.2/1.1″ | Dey 2019 §2; Flaugher 2015 abstract |
| Subaru HSC | 8.2 m, prime focus (obscuration UNVERIFIED) | (UNVERIFIED) | about 0.17″ (4200 px ≈ 12′ per patch ⇒ ≈0.171″; 0.168″ is the usual figure, UNVERIFIED) | g r i z y | (UNVERIFIED) | (UNVERIFIED) | i-band ≈ 0.6″ in the Wide layer (PDR1); median ≈ 0.7″ (PDR3). Corrector optics alone deliver ≈ 0.2″ | Aihara 2018 (PDR1 abstract); Aihara 2022 §2, §3; Miyazaki 2018 (search summary) |
| Rubin LSST | Annulus of 8.4 m outer and 5.0 m inner diameter; about 6.4 m effective | (UNVERIFIED) | 0.2″; 189 4k×4k CCDs, 10 µm | u g r i z y | Electronics (ASPIC) < 3 e⁻ — this is not the sensor read noise | (UNVERIFIED); trail peak about 40,000 e⁻ is "near saturation" | Site median free-air seeing 0.65″ (r); PSF ≈ 0.7″ | Ivezić 2019 §2.6; Tyson 2020 §3 |
| Euclid VIS | 1.2 m (ε UNVERIFIED; doc 11 gives 0.32) | 3 spider arms ⇒ 6 spikes from the telescope. A further 6 come from the internal collimator (12 seen in ground tests) | 0.1″; 609 Mpix; CCD273-84, 12 µm | I_E ≈ r+i+z | 2.17–4.06 e⁻ measured (spec ≤ 4.5); gain 3.5 e⁻/ADU | > 175,000 e⁻ (spec) | Resolution 0.18″ | Cropper (Euclid II) 2025, abstract and §6; Jahnke (Euclid III) 2025 §3 |
| Euclid NISP | as VIS | as VIS | 0.30″; 16 H2RG | Y_E J_E H_E (→ B G R in the release composites) | per-SCA Table 3 (not transcribed) | (not transcribed) | FWHM 0.35/0.34/0.35″ (Y/J/H); r_EE50 0.22–0.27″ | Jahnke 2025 Table 5, Fig. 16 |

---

## 2. PSF references (O2) `[optics]`

**Rigby et al. 2023, "The Science Performance of JWST as Characterized in Commissioning"**, PASP 135, 048001; arXiv:2207.05632.
- Take: 6 strong spikes at 60° intervals plus 2 fainter horizontal spikes from the vertical SM support. About 66% of the light falls inside the first Airy ring.
- Take: spikes are visible to many arcminutes, falling off as **∼R⁻¹·⁵**. Spikes from sources outside the field of view also appear.
- Take: the spike position angles differ between the core (2–5 λ/D, set by the outer hexagon) and the wings (> 5 λ/D, set by the individual segments). The two sets are rotated **30°** apart.
- Use: O2 pupil validation. Check that the FFT PSF shows the 30° PA flip and the R⁻¹·⁵ spike envelope; add an off-field spike injector.

**JDox, "NIRCam Point Spread Functions"** (https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-point-spread-functions).
- Take: the simulated and empirical FWHM table (§1 above), and the 50% / 80% EE radii. For example, F200W r₅₀ = 0.040″ and r₈₀ = 0.144″; F444W r₅₀ = 0.085″ and r₈₀ = 0.276″.
- Take: Nyquist sampling is reached above 2 µm (SW) and 4 µm (LW). Shorter bands are undersampled, so they need integer oversampling before the pixel area sum.
- Use: O2 regression targets. EE curves are the unit test for every band preset.

**STPSF / WebbPSF** (`stpsfdocumentation`), and Perrin et al. 2012, SPIE 8442, 84423D, DOI 10.1117/12.925230 (no arXiv).
- Take: the pupil and OPD files for NIRCam and MIRI, already used in doc 11.
- Add: MIRI WebbPSF models carry only an approximate exponential cruciform, which overestimates the inner flux (Dicken 2024 §4.2).
- Use: O2 offline oracle for the pupil FFT.

**de Jong 2008** (`dejong2008psf`), MNRAS 388, 1521; arXiv:0807.0229.
- Take: SDSS g/r/i PSFs measured to about 1′, extended with an **r⁻²·⁶** power law (as summarised by Infante-Sainz 2020).
- Use: O2 SDSS wings; this is the earlier baseline.

**Infante-Sainz, Trujillo & Román 2020, "The SDSS extended PSFs"**, MNRAS 491, 5317; arXiv:1911.01430.
- Take: PSFs reach **8′** in radius, from stacks of about 1000 stars, and cover a 20 mag dynamic range. Outer profiles follow **∝ r⁻²·⁴⁹** (the paper writes α = −2.49 for r^−α).
- Take: profiles are asymmetric, with more flux along the drift-scan direction.
- Take: internal reflections sit at about **25″** in g and r and at the centre in i. The i-band shows a halo "bump" between 7 and 70″. u and z show two large lobes.
- Take: spikes were masked out because their orientations are random between exposures.
- Use: O2 SDSS wing kernel and an O4 reflection ring. This is the defining reference for GZ2-like halos.

**SDSS psField data model** (https://data.sdss.org/datamodel/files/PHOTO_REDUX/RERUN/RUN/objcs/CAMCOL/psField.html), and the DR17 imaging page.
- Take the core and wing PSF, with r in pixels:
  `PSF(r) ∝ exp(−r²/2σ₁²) + b·exp(−r²/2σ₂²) + p₀·(1 + r²/(β σ_p²))^(−β/2)`.
  Parameters: `psf_sigma1`, `psf_sigma2`, `psf_b`, `psf_p0`, `psf_beta`, `psf_sigmap`.
  The data-model page omits `exp` on the second term; that is a typo, corrected here.
- Take: the true FWHM is about 0.85 × `psfWidth`.
- Use: O2 SDSS preset. Analytic, separable-friendly, with per-field parameters.

**Trujillo et al. 2001, "The effects of seeing on Sérsic profiles. II. The Moffat PSF"**, MNRAS 328, 977; arXiv:astro-ph/0109067.
- Take: the Moffat parametrisation `I(r) ∝ [1 + (r/α)²]^(−β)`, with FWHM = 2α√(2^{1/β} − 1). The standard formula is restated here; the paper's β range was not transcribed.
- Use: O2 ground-seeing core for DECaLS, HSC and LSST.

**Jahnke et al. (Euclid III) 2025, NISP**, A&A 697, A3; arXiv:2405.13493.
- Take: per-band FWHM and EE radii (§1). Pointing jitter is about 35 mas.
- Take: IPC and the brighter-fatter effect broaden the measured PSF, and BFE broadens it more for brighter stars.
- Take: Euclid has 3 spider arms. Spikes and ring size scale with λ, which is visible in the Y/J/H composite.
- Use: O2 jitter kernel (a Gaussian with σ ≈ 35 mas) and O3 IPC and BFE ordering.

**Cropper et al. (Euclid II) 2025, VIS**, A&A 697, A2; arXiv:2405.13492.
- Take: 0.1″ pixels and 0.18″ resolution.
- Take: a ground image shows **12 spikes**: 6 from the telescope and 6 from the calibration collimator. Only the 6 from the telescope belong in a sky preset.
- Use: O1 and O2 Euclid preset.

**Liaudat et al. 2023, "Rethinking data-driven PSF modelling with a differentiable optical model"**, Inverse Problems; arXiv:2203.04908; DOI 10.1088/1361-6420/acb664.
- Take: a Euclid-like PSF built as a differentiable pupil plus a learned WFE field, giving field dependence.
- Use: O2 later work, for spatially varying PSFs.

### GPU convolution methods (O2)
- **Point sources.** Stamp the band PSF per star; reach scales with flux. GalSim's `folding_threshold` default is **5×10⁻³**, the fraction of flux allowed to fall off the stamp (Rowe 2015 §6.4). Use a per-star stamp radius r with EE(r) ≥ 1 − 5×10⁻³·(F_sky-limited/F_star).
- **Extended light.** Use a small dense core kernel (≤ 31² taps) plus a wing pyramid. The wings carry a power law (r⁻²·⁵ for SDSS, R⁻¹·⁵ along JWST spikes), so a mip chain with per-level weights fits by least squares to the radial profile of the FFT PSF. This is a design inference, not from a paper.
- **Full FFT.** VkFFT (Tolmachev 2023, IEEE Access 11, 12039; DOI 10.1109/ACCESS.2023.3242240; MIT) is the reference GPU FFT for Vulkan, CUDA and OpenCL. In WebGPU a radix-2/4 Stockham FFT in WGSL follows the same plan. This is the batch oracle (§(e) stage 2).
- **Glare via the pupil FFT in real time.** Ritschel et al. 2009, "Temporal Glare", CGF 28(2), 183; DOI 10.1111/j.1467-8659.2009.01357.x. Builds a pupil image → FFT → PSF on the GPU every frame and convolves it in the frequency domain. This is the precedent for per-preset pupil-FFT PSF regeneration.
- **Ghosts as projected pupil images.** Hullin et al. 2011, "Physically-based real-time lens flare rendering", ACM TOG 30(4); DOI 10.1145/2010324.1965003. Traces ghost paths per reflection pair and draws each as a textured aperture quad. This maps directly onto §(e)'s "defocused pupil images mirrored through the optical axis".

---

## 3. Diffraction spikes (O2) `[optics]`

- **JWST.** 6 + 2 spikes. The six come from the hexagonal outline and the segment edges; the horizontal pair comes from the vertical strut. The envelope falls as ∼R⁻¹·⁵. The core and wing spike sets are rotated 30° (Rigby 2023). Spikes are fixed to V3 PA, so a preset rotates them with the roll angle (JDox NIRCam PSF).
- **JWST NIRISS.** An extra spike sits −10° to +20° from vertical and rotates across the field. It is strongest at F090W, at about 70% of the vertical spike, and comes from diamond-turning WFE (Rigby 2023 §6). Optional, for a NIRISS preset only.
- **MIRI.** Extra vertical and horizontal structure at ≤ 10 µm is the detector cruciform, not pupil diffraction. Model it in `[detector]`; see §5.
- **Euclid.** 3 arms ⇒ 6 spikes (Jahnke 2025 §3).
- **SDSS and other drift-scan or ground data.** Spike orientation varies between exposures, so stacks smear them (Infante-Sainz 2020). Single SDSS frames show spikes; GZ2 cutouts come from single-epoch frames (Willett 2013).
- **Chromatic stretch (TinyTim, doc 11).** Polychromatic integration over the band throughput T_b(λ). This is already adopted.

---

## 4. Optical artefacts (O4) `[optics]` unless stated

**JWST NIRCam wisps** (Rigby 2023 §5.2.1).
- Fixed in detector position on SW detectors A3, A4, B3 and B4, and always present on B4. They cover about 1.5% of B4 pixels at about **10% of the zodiacal background**.
- Source: reflections from the upper SM strut. Not seen in LW.
- Model: a fixed per-detector template scaled by the sky level. This is the one stray-light feature that scales with sky, not with stars.

**JWST NIRCam claws** (Rigby 2023 §5.2.2–5.2.4).
- Triggered by a bright star (Vega mag 0–1) in the "rogue path" susceptibility zone **about 10° off boresight** (13° for NIRISS). The pattern moves in detector coordinates as the telescope dithers.
- About 10% of the zodiacal level; affects about 5% of pixels on A1 or B4.
- Model: a preset carries a zone polygon. If the scene's off-field bright-star list intersects it, add a diffuse template whose offset tracks the star.

**NIRISS lightsaber** (Rigby 2023).
- Up to 1.5% per pixel of background from zodiacal light, and up to 10% from an H ≈ 0 star in the region +2° < V2 < +5°, +12.4° < V3 < +12.8°.

**NIRISS ghosts** (Rigby 2023).
- About **1%** of the source, placed point-symmetric about a per-filter "ghost axis point" (GAP). This is the canonical mirrored-ghost formula: x_ghost = 2·x_GAP − x_src.

**NIRCam grism ghosts** (Rieke 2023 §4).
- "Tadpole" and "shell" ghosts, more than 100× stronger in Module B. Spectroscopy only; out of scope.

**NIRCam "Dragon's Breath" glints** (Rieke 2023 §4.5.3).
- A bright source scatters and diffracts off focal-plane mask edges.

**Euclid VIS dichroic ghost** (Cropper 2025 §2, §6.3).
- Comes from a rear-surface reflection in the dichroic. It is displaced from the direct image but stays on the focal plane.
- Rejection is **5×10⁻⁶**, so ghosts reach the 1 e⁻ level in a 566 s exposure for m_AB ≤ 19. That is about 100 stars per CCD.
- Electronic crosstalk ghosts sit in adjoining channels at ≤ 5×10⁻⁴. These are `[detector]`.

**Euclid NISP ghosts** (Jahnke 2025 §5.3).
- *Dichroic ghost:* doughnut-shaped, showing the central obstruction, with a ghost ratio of **3×10⁻⁸**. Diameter is about 5″; size grows with star brightness and is strongest in H_E.
- *Filter ghosts:* much brighter, about 7–12″, roughly circular with a central cusp caustic.
- *Position:* both are offset from the star by a **third-order 2-D polynomial** in the star's position, one per filter.
- *Treatment:* masked, not subtracted. This is the model to copy: preset → per-filter polynomial ghost map plus a pupil-donut texture.

**HSC bright-star artefacts** (Aihara 2022 §4.2.2).
- *Halo:* part of the PSF.
- *Ghost:* multiple reflection paths, each defocused by a different amount ⇒ different sizes. Roughly flat surface brightness with sharp edges. Extends to about **300″** for i = 5 mag stars.
- *Blooming:* `[detector]`; length capped by the 4k detector.
- *Channel-stop:* at about 1 µm the CCD becomes optically thin, so a diffraction pattern appears perpendicular to the bleed. Seen only in y and NB1010.
- *Dip:* negative sky from background over-subtraction. `[calibrated]`.

**SDSS internal reflections** (Infante-Sainz 2020).
- The reflection ring is at about 25″ in g and r and central in i; two lobes in u and z.
- The source is a CCD → filter → CCD reflection, so it is concentric with the star, not mirrored.

**HST WFC3 UVIS ghosts** (WFC3 IHB §6.10; WFC3 DHB §5.5; partly search summary).
- *Filter ghosts:* small donuts near or overlapping the PSF.
- *Window "figure-8" ghosts:* reflections between the CCD and its two package windows. A source in quadrant D projects along the diagonal into quadrant A. Strength is about 0.4% of the stellar peak in F225W (search summary of an ERS paper), weaker in the red.
- *Dragon's breath:* off-field stray light.

**Satellite trails** `[optics]` (light from a defocused source).
- **Tyson et al. 2020**, AJ 160, 226; arXiv:2006.12417.
  - Eq. 1: `θ_eff² = θ_atm² + (D_sat² + D_mirror²)/d²`. At 550 km a satellite is out of focus for an 8.4 m mirror, so the trail cross-section is a **donut, double-peaked** profile.
  - FWHM is about **2.6″** at 40° zenith angle, against a 0.7″ stellar PSF.
  - A g ≈ 4.5 mag Starlink gives about 40,000 e⁻ peak per 0.2″ pixel, plus nonlinear crosstalk echoes across the CCD.
  - For 48,000 satellites, about 1% of twilight pixels must be masked.
  - Use: O4 trail kernel = the pupil annulus convolved with seeing, swept along a great circle; crosstalk echo copies go in `[detector]`.
- **Hainaut & Williams 2020**, A&A 636, A121; arXiv:2003.01992.
  - Below 1% of exposures with narrow to normal fields are ruined.
  - About 3% of wide-field and long medium-field exposures are affected in the first and last hours of the night.
  - 30–40% of ultra-wide exposures on very large telescopes are affected at twilight.
  - Use: O4 rate table by field of view and time of night.
- **Mróz et al. 2022 (ZTF)**, ApJL 924, L30; arXiv:2201.05343.
  - 5301 Starlink streaks. The twilight-image fraction rose from < 0.5% (late 2019) to **18%** (Aug 2021).
  - Visors dim satellites by a factor of 4.6 ± 0.1.
  - Use: O4 rate versus epoch.
- **Kruk et al. 2023, "The impact of satellite trails on HST observations"**, Nature Astronomy 7, 262; DOI 10.1038/s41550-023-01903-3; no arXiv found.
  - **2.7%** of 11-minute exposures (2002–2021) are crossed, rising to about **5.9%** in 2021 (search summary of the abstract).
  - Use: O4 rate for HST presets. For an SDSS-era preset (1998–2009) the rate is effectively zero for megaconstellations, so leave trails off or rare.

---

## 5. Detector physics (O3) `[detector]`

**Ordering (synthesis of Rowe 2015, Peterson 2015, Jahnke 2025, Rauscher 2015).** Per exposure, after the optics and the pixel-area sum:
1. Photon → e⁻ via QE.
2. Add sky and dark current.
3. Add cosmic-ray, snowball and X-ray charge.
4. Apply brighter-fatter (charge redistribution during integration).
5. Clip at full well, then bleed (CCD) or saturate (H2RG).
6. Draw Poisson noise.
7. Apply IPC (H2RG; a 3×3 kernel applied at readout, after the shot noise, so the noise is smoothed too — Jahnke §4.1.4).
8. Apply CTI trails (CCD; in readout direction order).
9. Apply nonlinearity.
10. Add read noise and the correlated 1/f components.
11. Apply gain → ADU and quantise.
12. Carry persistence and latents to the next exposure.

**CCD full well and bleed.**
- **PhoSim** (Peterson et al. 2015, ApJS 218, 14; arXiv:1504.06570 §2.4).
  - Bleed algorithm: when a pixel exceeds the full well w, move excess electrons along the column, in either direction, to the nearest unfilled pixel. They may not cross the device's central implant. Once the whole column is full, discard them.
  - Hot pixels and hot columns are set to w. Dark current is added with Gaussian scatter. CTE is applied as a per-pixel shift in readout order, because CTE > 99.999% is not multinomial-approximable.
- **Lupton et al. 2004.** The SDSS pipeline interpolates over saturation trails, so SDSS colour JPEGs show **no bleed trails**; saturated cores get the mean colour of their neighbours. This matters for GZ2 realism: bleed belongs in the `detector` stage, but the SDSS `calibrated` stage removes it.
- **HSC (Aihara 2022).** Blooming length is capped by the 4k detector height.

**CTI** (radiation-damaged CCD; HST ACS, Euclid VIS).
- **Massey et al. 2010**, MNRAS 401, 371; arXiv:0909.0507.
  - Trail profile for ACS/WFC: `T_i = A₁e^{−i/τ₁} + A₂e^{−i/τ₂}`, with A₁ = 327 e⁻, τ₁ = 10.4 px, A₂ = 108 e⁻, τ₂ = 0.88 px, for the measured warm pixels.
  - Exposed traps: `n_q = ρ_q [((n_e−d)/w)^α − ((b−d)/w)^α] y^β`, with α = 0.576, β ≡ 1, d = 96.5 e⁻, ρ_q = 0.544 px⁻¹ and w = 84,700 e⁻. Here b is the background and y the distance in rows from the readout register.
  - Use: O3 CTI shader. One pass per column in readout order, with two trap species. Trails point away from the readout register and grow linearly with y. Faint sources on low sky suffer most.
- **Anderson & Bedin 2010**, PASP (vol. and pages unverified); arXiv:1007.3987.
  - Empirical pixel-based CTE correction for ACS. Cross-check for the trail shapes.
- **Euclid VIS** (Cropper 2025 §6.3).
  - Shielding is insufficient, so X-rays hit up to 10% of the focal plane and particle damage is higher than specified. CTE therefore degrades with mission time; it should be a preset parameter that depends on epoch.

**Brighter-fatter.** Antilogus et al. 2014, JINST 9, C03048; arXiv:1402.0725.
- Accumulated charge deflects incoming charge, so bright PSFs are wider and flats show pixel correlations.
- Also seen in NISP (H2RG) and MIRI (Morrison 2023).
- Use: O3, optional. In practice a flux-dependent widening of the stamp.

**H2RG and HgCdTe** (NIRCam, NISP).
- **IPC.** NIRCam 0.53% (SW) and 0.59% (LW) to each neighbour, plus post-pixel coupling of 0.08% and 0.19% (JDox NIRCam detector performance Table 1). Wavelength-independent, so a 3×3 kernel after shot noise (Jahnke 2025 §4.1.4).
- **Correlated read noise.** Rauscher 2015 (NGHXRG), PASP (vol. and pages unverified); arXiv:1509.06264.
  - Five components: white read noise, residual bias "pedestal" drifts, pink 1/f noise (correlated across outputs plus uncorrelated), alternating column noise, and picture-frame noise.
  - The pink noise shows as **horizontal banding**. ACN is a line at the Nyquist frequency.
  - Default amplitudes (e⁻): read 5.2; correlated pink 3; uncorrelated pink 1; ACN 0.5; pedestal 4; kTC 29; reference-pixel noise ratio 0.8.
  - Pink noise is generated by filtering white noise in Fourier space, non-periodically.
  - JDox: the SIDECAR ASICs "generate significant 1/f noise".
  - Use: O3 banding generator. Per-output 1/f in the fast-scan direction is what makes raw JWST frames look like JWST.
- **Persistence.**
  - NIRCam A3, B3 and B4 persist for thousands of seconds. Programmes are typically about 1800 s apart. Saturating cosmic rays and snowballs also leave persistence (Rieke 2023 §4.5.2).
  - NIRCam Table 1 gives < 0.01% for a matched exposure time.
  - NISP uses 2 time constants (short and long traps) plus a per-pixel amplitude, and masks for "several hours" (Jahnke §4.1.5; Smith et al. 2008 not retrieved).
  - Use: O3 per-pixel trap buffer, carried between exposures in a dither sequence.
- **Snowballs** (Rieke 2023 §4.5.1; Rigby 2023 §6.6).
  - About **170 per hour per 2k×2k array** in NIRCam, with similar rates in NIRSpec and NIRISS. Up to about 100 pixels each, many of them saturated.
  - Residuals after the pipeline are circular, with light and dark rings a few tens of pixels across. Dithering four or more times mitigates them.
  - Ordinary cosmic rays mostly hit 1–2 pixels.
- **MIRI showers** (Morrison 2023, PASP 135; arXiv:2308.16327; Dicken 2024).
  - Large elliptical events, with transients lasting tens of seconds and negative-rate ramps afterwards.
- **MIRI cruciform** (Gáspár et al. 2021, PASP 133, 014504; arXiv:2011.11908; Dicken 2024 §4.3).
  - Light reaching the front-side pixel contacts is diffracted into total internal reflection in the Si:As wafer. This gives long arms along rows and columns at ≤ 10 µm, gone by about 12 µm.
  - For β Dor it spans the whole imager. It dominates F560W beyond r > 6 px.
  - It is detector-internal, so it belongs in the `detector` stage as a flux-proportional, row- and column-aligned kernel. It does **not** rotate with V3, unlike the telescope spikes.
- **MIRI cosmetics** (Dicken 2024 §2).
  - Dead column 385. A 16-px "scar" at (428, 987) scatters light perpendicular to itself. A "glow-stick" appears at long λ near the coronagraphs.

**Cosmic-ray rates and morphology.**
- **HST CCDs** (Miles et al. 2021; arXiv:2006.00909).
  - The flux distribution peaks at **about 1 particle s⁻¹ cm⁻²** on all HST imagers. The mean deposited charge is about **2621 e⁻ per CR** (STIS). In the SAA the flux can reach about 1100 cm⁻² s⁻¹.
  - Morphologies range from compact to long and elongated (angle of incidence and depth).
  - Derived: one ACS/WFC chip is 4096 × 2048 × 15 µm ≈ 18.9 cm², so about 19 CR s⁻¹ chip⁻¹. This is our arithmetic.
- **Ground CCDs** (PhoSim §2.4): **0.04 CR cm⁻² s⁻¹**. PhoSim stamps real CR postage stamps (130 events) scaled to the silicon thickness.
- **Euclid VIS** (Cropper 2025): mostly solar protons at the expected rate. Some appear as extended streaks depending on angle of incidence.
- **JWST NIRCam:** ordinary CR rates match the pre-launch estimates (Rieke 2023); a number was not transcribed (UNVERIFIED).

**Undersampling, drizzle and correlated noise.**
- **Fruchter & Hook 2002**, PASP 114, 144; arXiv:astro-ph/9808087.
  - Drop size is `pixfrac` = p and output scale is s.
  - Noise correlation ratio R = σ_c/σ_p. For a filled uniform dither with r = p/s: `R = r/(1 − 1/(3r))` for r ≥ 1, and `R = 1/(1 − r/3)` for r ≤ 1. Equations 9 and 10 were reconstructed because the text extraction scrambled them; the check below confirms them.
  - Check: p = 0.6, s = 0.5 ⇒ r = 1.2 ⇒ R = 1.662, as stated in the paper.
  - Use: O5 `calibrated` stage. Draw independent noise on input frames, then drizzle, or approximate the result with a small correlation kernel whose block-sum variance ratio equals R².
- **GalSim** (Rowe 2015).
  - Real-space pixel response is a unit top-hat convolved with the PSF before sampling. This matches the §(e) "exact s×s area sum".
  - Noise whitening lowers inter-pixel covariances to about 10⁻²–10⁻³.

---

## 6. Survey and pipeline artefacts (O4/O5) `[calibrated]`

**Blanton et al. 2011, "Improved background subtraction for SDSS images"**, AJ 142, 31; arXiv:1105.1960.
- The original photo pipeline subtracted a **100″ × 100″ median-smoothed** sky. Large galaxies were over-subtracted, by about **1.5 mag** for r₅₀ ≈ 100″.
- DR8 fits a smooth function per drift-scan run with sources masked, giving no size bias up to r₅₀ ≈ 100″.
- DR17 corrected frames smooth over about 20′ (2 field widths), less aggressively than photo; atlas images still use the photo sky.
- Use: O5 SDSS preset. A switchable `sky_mode = {photo_100arcsec, dr8_smooth}`. The `photo` mode produces the negative moat ("dip") around big galaxies that GZ2-era cutouts show.

**Aihara et al. 2022, HSC-SSP PDR3**, PASJ (vol. and pages unverified); arXiv:2108.13045.
- Sky subtraction runs in three steps:
  1. 8k×8k superpixel (about 23′) per visit.
  2. Scaled sky frame built from about 50 or more visits.
  3. 256×256 superpixels (about 43″), with masks of footprints > 2.5σ grown by 2.4 × PSF, iterated 3 times.
- Bright-star mask: Gaia stars with mag < 18 in each band, with components for halo, ghost, blooming, channel-stop and dip.
- CompareWarp artefact rejection masks transients seen in a small fraction of visits.
- Use: O5 multi-scale sky subtraction; O4 bright-star mask plane.

**Dey et al. 2019, DESI Legacy Imaging Surveys**, AJ 157, 168; arXiv:1804.08657.
- DECaLS grz, 0.262″ pixels. Median DIQ is 1.3, 1.2 and 1.1″.
- Seeing cuts are < 1.3″ for DECaLS and MzLS and < 1.7″ for BASS.
- Use: O1 Legacy preset.

**Masks.**
- The SDSS photo pipeline flags saturation and interpolation (Lupton 2004, which treats values above 10000 counts as "saturated").
- Euclid NISP masks ghosts and persistence (Jahnke 2025).
- Every preset outputs a mask plane in `calibrated`.

---

## 7. Display and colour (O5) `display`

**Lupton et al. 2004, "Preparing Red-Green-Blue images from CCD data"**, PASP 116, 133; arXiv:astro-ph/0312483.
- Take: with I = (r + g + b)/3, set R = r·f(I)/I (likewise G and B), so colour is preserved. If max(R, G, B) > 1, divide all three by the maximum.
- Take: f(x) = asinh(αQ(x − m))/Q; Q → 0 gives the linear limit.
- Their SDSS g-r-i figure uses Q = 8 and α = 0.02; the HDF figure uses Q = 9 and α = 0.02. Both are tied to the input units.
- Saturated pixels get the mean colour of the pixels around the saturated region.
- Use: O5 core tonemap. It is hue-preserving, unlike per-channel asinh.

**Willett et al. 2013, Galaxy Zoo 2**, MNRAS 435 (pages unverified); arXiv:1308.3496.
- GZ2 images are **gri composites, 424 × 424 px, at 0.02 × petroR90_r arcsec per pixel**. They were made with a modified SkyServer Lupton code: f(x) = asinh(αQx)/Q with **Q = 3.5, α = 0.06**, and band scalings **[1.000, 1.176, 1.818] for g, r, i**.
- Stripe 82 coadds had their background colour desaturated outside a soft object mask.
- Use: O5 "GZ2" palette. The exact recipe, assuming SDSS ImgCutout flux units (nanomaggies; UNVERIFIED unit assumption).

**legacypipe `sdss_rgb`** (github.com/legacysurvey/legacypipe, `py/legacypipe/survey.py`; read 2026-12-11).
- Per-band (plane, scale): g → (B, 6.0), r → (G, 3.4), z → (R, 2.2). Also i → (R, 3.0) and the HSC and Euclid entries.
- img = max(0, img·scale + m), with **m = 0.03**. I = mean over bands; f = asinh(Q·I)/√Q with **Q = 20**; rgb = img·f/I, then clip to [0, 1].
- Inputs are **nanomaggies**, which match the §(e) nMgy unit directly.
- A Y/J/H Euclid mapping is also present: Y → B 3.0, J → G 2.6, H → R 2.2.
- Use: O5 Legacy Surveys palette. A unit-exact viewer match.

**JWST and HST public composites.**
- Filters are ordered by wavelength: the shortest is coloured blue and the longest red ("chromatic ordering"). Narrow-band exceptions exist, e.g. F470N coloured yellow in Carina (ESA/Webb image-processing page; secondary sources; STScI primary text not retrieved).
- Pontoppidan et al. 2022, ApJL 936, L14; arXiv:2207.13067, documents the ERO data behind the outreach composites.
- Use: O5 N→3 mapping. Each band gets a hue spaced evenly by log λ, then the Lupton intensity-preserving stretch.

**Euclid release composites** (Jahnke 2025 Fig. 16).
- NISP H_E, J_E, Y_E → R, G, B.
- Cuillandre et al. 2025 (Euclid ERO), A&A 697, A6; arXiv:2405.13496, describes the ERO pipeline for compact and diffuse photometry (stretch details not transcribed).

---

## 8. Image simulators: what they model, in what order (all steps)

- **GalSim** (Rowe et al. 2015, Astron. Comput. 10 (pages unverified); arXiv:1407.7676).
  - Order: profile → transforms → convolution with the PSF (optical Airy plus Zernike aberrations, Kolmogorov or Moffat) and the pixel → render by DFT, real-space or photon shooting → noise (Poisson, CCDNoise = Poisson + Gaussian read noise, correlated noise, whitening).
  - Key knobs: `folding_threshold` = 5×10⁻³ and `maxk_threshold`.
  - The 2015 paper lists as **missing**: saturation and bleed, IPC and crosstalk, ghosts and persistence. Later releases added a silicon sensor (BFE) used by imSim (DC2 paper); exact current method names are UNVERIFIED (docs URL 404).
- **imSim** (LSST DESC; no method paper found; described in LSST DESC 2021, ApJS 253, 31; arXiv:2010.05926 §6.1).
  - GalSim rendering plus a physical silicon sensor model plus multi-layer atmospheric phase screens. The screens use a von Kármán spectrum, wind of 0–20 m s⁻¹, an outer scale drawn around a 25 m mean, and the ground layer moved to 200 m.
  - Phase-screen power above k_crit is applied as a "second kick" convolution (Peterson 2015). AOS-derived optics aberrations are included.
  - Sky comes from the ESO model plus twilight. Cosmic rays and bleed trails are added. Very bright stars are rendered by FFT, not photon shooting.
  - Order: atmosphere → optics → sensor → readout.
- **PhoSim** (Peterson 2015).
  - A photon Monte Carlo running atmosphere → optics surfaces (ray-traced, with refraction, coatings and fringing) → silicon (conversion depth, charge diffusion) → saturation and bleed → CRs → electronics (hot pixels and columns, dead pixels, dark, CTE shifts, read noise, gain, crosstalk). Runs at 400,000 photons s⁻¹.
  - The `detector` sub-ordering in §5 copies it.
- **Mirage** (STScI; https://mirage-data-simulator.readthedocs.io).
  - Builds a noiseless "seed" count-rate image for NIRCam, NIRISS and FGS. It is combined with **real linearised dark ramps**, so detector noise, 1/f and cosmetics come from data, and output is in ramp format for the JWST pipeline.
  - The exact effect list (IPC, CR, persistence) was not verified.
  - Take: using real darks as a noise bank is an option for O3.
- **ELViS (Euclid VIS simulator) and the SGS simulation framework.**
  - ELViS models optical response, CRs, ghosts, CTI and bleeding (search summary of Euclid papers; method paper "Serrano et al. 2024" not located).
  - The SGS framework is in Euclid preparation XLVIII; arXiv:2401.01452 (title not verified).
- **SkyMaker** (Bertin 2009, Mem. SAIt Suppl. 80, 422; no arXiv).
  - Renders Sérsic bulge + exponential disc on a high-resolution grid from Stuff catalogues, then applies the PSF, sampling and noise. Bertin's SkyMaker is the reference GalSim cites for saturation and bleed.
- **NGHXRG** (Rauscher 2015). The detector-noise-only generator described in §5.

---

## 9. Mapping to `TelescopePreset` fields (O1)

`pupil` (segments, ε, vane count, width and PA; frame = telescope, so it rotates with roll) · `psf_extra`
(jitter σ; SDSS psField triplet; Moffat β; wing power-law index) · `detector` (type ∈ {CCD, H2RG, SiAs}; pixel
scale; full well; gain; read noise; dark; IPC α; CTI {A, τ, ρ, α, d}; BFE on or off; 1/f amplitudes;
persistence {τ₁, τ₂, amp}; CR rate and stamp bank; snowball rate) · `artefacts` (ghost polynomial per
filter plus ratio; wisp template; claw zone; trail rate per epoch) · `pipeline` (sky mode and scales;
drizzle p, s; mask rules; whether saturation is interpolated) · `palette` (band → hue, scales, m, Q, α).

---

## 10. Recommended approach (≤ 300 words)

1. **Presets are data, with sources.** Encode §1 per instrument. Every unverified cell stays null and falls back to the "ideal" preset; there is no silent invention.
2. **Optics.**
   - Keep doc 11's polychromatic pupil FFT as the exact PSF.
   - Point sources: per-star stamps sized by a GalSim-style folding threshold.
   - Extended light: dense core plus a mip-pyramid wing fitted to the FFT PSF's radial profile. For SDSS, use the analytic psField triplet plus an r⁻²·⁵ halo to 8′.
   - Ghosts: a preset table of {per-filter polynomial offset or GAP mirror, ratio, pupil-donut texture}.
   - Satellite trails: Tyson's defocused annulus.
3. **Detector.** Follow the PhoSim/GalSim-derived order in §5 exactly.
   - CCD presets: bleed by column redistribution, a 2-species Massey CTI pass, and CR stamps at about 1 cm⁻² s⁻¹ (space) or 0.04 (ground).
   - H2RG presets: snowballs (about 170 h⁻¹ per array), a 3×3 IPC after shot noise, NGHXRG pink and ACN banding per output, and a persistence buffer.
   - MIRI: a detector-frame cruciform.
4. **Calibrated.** Use a survey-specific sky subtraction: SDSS photo 100″ median (gives GZ2-era dips) or DR8 smooth; HSC 3-scale. Add drizzle with R from Fruchter & Hook, and a mask plane. SDSS-like presets interpolate over saturation, so there are no bleed trails in the JPEG.
5. **Display.** Use Lupton's hue-preserving asinh throughout, with exact survey recipes:
   - GZ2: gri, Q = 3.5, α = 0.06, scales 1/1.176/1.818.
   - Legacy: grz, m = 0.03, Q = 20, scales 6.0/3.4/2.2 in nMgy.
   - JWST, HST, Euclid: chromatic ordering.
6. **Validate** per preset against the EE tables (NIRCam, NISP), the R⁻¹·⁵ spike envelope with its 30° PA flip, the SDSS r⁻²·⁴⁹ profile, the drizzle R = 1.662 check, and a GZ2 cutout colour histogram.
