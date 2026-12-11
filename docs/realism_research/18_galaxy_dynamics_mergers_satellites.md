# 18 — Galaxy dynamics for procedural generation: mergers, satellites, streams, remnants

Date: 2026-12-11. Scope: implementable references for the N-galaxy scene in
`RENDERER_ARCHITECTURE.md` §(b) (`dynamics: none | orbits | interacting`, a per-galaxy forward map
u → {x_world, J, shock, compression, unbound} measured against the **unperturbed reference state**).
This extends docs 08, 12 and 13 and does not repeat them. Already covered there: TT72
prograde/retrograde, BH96/Mihos–Hernquist gas inflow, the Chandrasekhar formula as written, Renaud
2014/15 compressive tides, Bournaud & Duc TDGs, GalMer, the Quinn shell caustic, Buta & Combes ring
radii, the bar corotation ratio and the JSPAM t = 0 winding diagnosis.

**Steps.** **G1** GalaxySpec (canonical structure); **G2** Identity/Rigid maps; **G3** N-halo
integrator + flow map (potentials, dynamical friction (DF), test particles); **G4** star streaming
(canonical sampling, streams, satellites); **G5** shock modulation + remnant blend.

**Verification status.** Numbers were read in the source PDF text (PDFs in `docs/research/papers/`,
old-style ids saved as `astro-ph_NNNNNNN.pdf`) or in arXiv/Crossref metadata, except where marked:
- **[unverified]**: a number or citation I did not confirm in the source.
- **[ours]**: a derivation or proposal of ours, not the paper's claim.

Pre-arXiv classics are cited by DOI (Crossref-verified) and have no PDF.

---

## 1. Restricted N-body / test-particle methods

**Toomre & Toomre 1972**, ApJ 178, 623, doi:10.1086/151823 (no PDF). Disc orientation (i, ω)
relative to the orbit plane (the convention Identikit/Privon keep, §2). Original fits (Privon Tables
3–4): Mice e = 0.6, (15°, 270°)/(60°, 270°), 120 Myr; Antennae e = 0.5, both (60°, 330°), 150 Myr.
**G3**: convention; fits are historical only.

**Wallin, Holincheck & Harvey 2016, JSPAM**, Astron. Comput. 16, 26, doi:10.1016/j.ascom.2016.03.005,
arXiv:1511.05041. **G3.**
- *Potentials:* softened point mass a = −GM r̂/(r² + ε²), ε ≈ 0.3 R_disc (original SPAM); or "NBI",
  a spherical lookup of a "unit galaxy" with halo : disc : bulge = 5.8 : 1 : 0.3333, h_disc = 1,
  halo r_c = 10, γ = 1, Gaussian bulge h = 0.2, rescaled by mass and disc radius. Force, σ(r), ρ(r)
  tabulated in radial bins; NBI costs ≈ 1.4× point mass at 1k particles.
- *DF on cores only* (eq. 10): dv/dt = −4πG²Mρ lnΛ/v³ [erf X − (2X/√π)e^{−X²}] v, constant lnΛ,
  σ² = p/ρ with p = G∫ρm/r² dr. ρ is missing in the JSPAM print (Holincheck eq. 4 has it). Both
  papers write X = v/σ; Binney & Tremaine (and doc 12) use X = v/(√2σ) with 1-D σ — adopt BT.
- *Set-up:* cores integrated **backwards** from the present/pericentre state; discs then placed,
  rotated and given circular velocities of the chosen potential — our "encounter → initial
  conditions" path. Fixed-step RK4; 10 time units ≈ 870 Myr, dt = 0.02 ≈ 1.7 Myr; 1k particles
  ≈ 300 ms.

**Holincheck et al. 2016, Galaxy Zoo: Mergers**, MNRAS, doi:10.1093/mnras/stw649, arXiv:1604.00435.
**G1/G3 presets.** 62 systems fitted with JSPAM. Best-fit states for all 62 are in
`github.com/jfwallin/JSPAM/archive/data.txt` (one line per target, keyed `SDSS_<objid>`/`HST_<name>`;
fields r_x, r_y, r_z, v_x, v_y, v_z, m1, m2, r1, r2, φ1, φ2, θ1, θ2; **plane-of-sky frame**; φ = disc
position angle, θ = inclination). Units from the repo's `java/Constants.java`: **mass 10¹¹ M☉, length
15 kpc, G = 1** ⇒ velocity ≈ 169 km/s, time ≈ 87 Myr [conversion ours; matches "10 units ≈ 870 Myr"].
**MR = m1/m2** (checked: Arp 240 34.417/29.496 = 1.167 = Table 4). Interaction filter
β = (M1+M2)/(r_min² V_rmin). DF used lnΛ = 0.001 *in sim units* (absorbs unit factors — do not port).
Over 80% have closest approach within the sum of disc radii; most dynamical ages < 300 Myr. Caveats:
several ecc > 1; starred rows (negative fitness kurtosis) poorly converged; Antennae r_min = 1.57 kpc
conflicts with the literature (their Table 7 check 1.7).

**Barnes & Hibbard 2009, Identikit 1**, AJ, doi:10.1088/0004-6256/137/2/3071, arXiv:0811.3039. **G3.**
A self-consistent N-body run of the two spherical *mass* distributions (halo dynamics drives decay)
carries **spherical swarms of test particles on circular orbits, "in effect populating each galaxy
model with all possible disks"**; the disc is chosen after the run [selection rule our reading].
Outer disc oversampled by weighting density × r² (eq. 4) with an r_min floor. Model: Hernquist bulge
5%, exp × sech² disc 15%, NFW halo 80%. One cached encounter serves every orientation and spin.

**Privon et al. 2013**, ApJ 771, 120, doi:10.1088/0004-637X/771/2/120, arXiv:1305.5865. Identikit fits
(μ = 1, e = 1) of NGC 5257/8, Mice, Antennae, NGC 2623 with length/velocity scales, t_now since first
pericentre and **Δt_merge under their mass model**; Tables 3–4 compile all earlier Mice/Antennae
models. **G3** presets and DF calibration target (§8).

**Barnes 2016, Transformations III**, MNRAS 455, 1957, doi:10.1093/mnras/stv2381, arXiv:1510.03653.
Tidal response correlates with (v_e/v_c)² in the disc; the same ratio sets tail re-accretion, so
twin-tailed remnants (NGC 7252) need (v_e/v_c)² ≲ 5.5. Massive extended haloes can **reverse the
orbital motion** after first passage. **G1** (halo extent shapes encounters), **G5** (tail lifetime).
Context: Barnes & Hernquist 1992 (ARA&A 30, 705, doi:10.1146/annurev.aa.30.090192.003421) and 1996
(ApJ 471, 115, doi:10.1086/177957); see doc 12.

**Petsch & Theis 2008a**, Astron. Nachr., doi:10.1002/asna.200811079, arXiv:0810.0625; **2008b**,
arXiv:0811.2145 (proceedings). **G3 — the recipe for cores that actually merge.**
- dv/dt = −F(v,σ) C_f (ρM/v²)(v̂ cos β + ê⊥ sin β) lnΛ; C_f an O(1) scale, β tilts the drag for
  density gradients. Best **lnΛ = ln[1 + M_halo(<r_M)/M]** ("model D"; distance-only alternative
  ln(r_M/1.4 b0)).
- Reliable decay and tidal features up to **q = 1/3**; equal-mass decay imperfect. 2008b fix for
  majors: **NFW instead of isothermal haloes** plus an instantaneous mass cut of both galaxies at
  pericentre (self-described "rude" heuristic). Merging time is very σ-sensitive: σ lowered 1.22×
  shortened merging by up to 5×.

**Limits of test-particle methods → what we do.** (1) No self-gravity in the response: no bars,
swing-amplified arms or TDG collapse (doc 12 §4) → keep them canonical in G1, carried by the map.
(2) Static haloes: no orbit reversal (Barnes 2016), no mass loss (Petsch & Theis) → parameterised DF
and mass-loss schedule. (3) Chandrasekhar DF fails for equal masses (JSPAM §2.3; Petsch & Theis) →
calibrate (§8). (4) No violent relaxation → authored remnant blend (§5). (5) Fits are model-dependent:
Holincheck Tables 6–7 show r_min, t_min differing 0.1–12× between codes → presets are appearance
targets, not truth.

### Potentials (G3)

All have closed-form forces, cheap per core and per tracer.

| Potential | Φ | Use |
|---|---|---|
| Hernquist 1990, ApJ 356, 359, doi:10.1086/168845 | −GM/(r+a) | bulge; halo where M must converge |
| NFW 1997, ApJ 490, 493, doi:10.1086/304888, arXiv:astro-ph/9611107 | −4πGρ_s r_s³ ln(1+r/r_s)/r | halo (truncate for finite M); preferred for DF (Petsch & Theis 2008b) |
| Plummer 1911, MNRAS 71, 460, doi:10.1093/mnras/71.5.460 | −GM/√(r²+b²) | satellite body (Law & Majewski: b = (M/10⁹M☉)^{1/3} kpc); Cartwheel-like set-up (Renaud 2018) |
| Miyamoto & Nagai 1975, PASJ 27, 533, doi:10.1093/pasj/27.4.533 | −GM/√(R²+(a+√(z²+b²))²) | disc; vertical restoring force for inclined tracers (doc 12) |
| Logarithmic (Law & Majewski 2010) | v_h² ln(…+r_h²) | Milky-Way-like host for satellites |

### Dynamical friction and merger timescales (G3)

**Boylan-Kolchin, Ma & Quataert 2008**, MNRAS 383, 93, doi:10.1111/j.1365-2966.2007.12530.x,
arXiv:0707.2960. **τ_merge/τ_dyn = A (M_h/M_s)^b / ln(1+M_h/M_s) · exp(c η) · (r_c(E)/r_vir)^d**,
**A = 0.216, b = 1.3, c = 1.9, d = 1.0**; η = j/j_c(E); τ_dyn = 0.1/H = 1.4 Gyr at z = 0; valid
0.025 ≤ M_s/M_h ≤ 0.3, s.d. < 7%, max deviation 12.5%. The SAM/Chandrasekhar form (their eq. 2,
τ = 1.17 Θ_orb M_h τ_dyn/(lnΛ M_s)) is **too short** by ~1.7× at M_s/M_h ≈ 0.1 and ~3.3× at 0.01; a
bulge changes τ by ≤ 10%. Worked example [ours]: M_s/M_h = 0.1, η = 0.5, r_c = r_vir ⇒ τ ≈ 4.7 τ_dyn
≈ 6.5 Gyr. **G3**: calibrates satellite DF; decides whether `orbits` satellites ever sink.
Also: Jiang et al. 2008 (ApJ, doi:10.1086/526412, arXiv:0707.2628; alternative fit, coefficients not
read); Lacey & Cole 1993 (MNRAS 262, 627, doi:10.1093/mnras/262.3.627; origin of the SAM form per BK08,
not re-read); Chandrasekhar 1943 (ApJ 97, 255, doi:10.1086/144517).

---

## 2. Preset table: real systems with fitted orbits

Frames differ between rows:
- **Orbit-frame** rows (Identikit) give (i, ω) of each disc relative to the orbital plane.
- **Sky-frame** rows (GZ:M) need the `data.txt` state vector, in JSPAM units.

All values below are as printed in the source.

| System | Source | Frame | e | r_peri (kpc) | MR | Disc (i, ω) or notes | t since peri | Merge in |
|---|---|---|---|---|---|---|---|---|
| Antennae, NGC 4038/9 (Arp 244) | Privon 2013 T2 | orbit | 1 | 4.93 (p = 0.25, L = 19.7) | 1 | (65°, 345°), (70°, 95°) | 260 Myr | 70 Myr |
| Antennae | Karl et al. 2010 (arXiv:1003.0685) | orbit | ≈1 | 10.4 (= r_d,4038 + r_d,4039) | [MR unverified] | i = 60°/60°, ω = 30°/60°; start at r_vir = 168 kpc | first passage ≈ 600 Myr ago, second encounter 40 Myr ago | ≈ 50 Myr |
| Mice, NGC 4676 (Arp 242) | Privon 2013 | orbit | 1 | 14.8 | 1 | (15°, 325°), (25°, 200°) | 175 Myr | 775 Myr |
| Mice | Barnes 2004 | orbit | 1 (parabolic) | 8.9 (= 3 R_disc) | 1 | (25°, −30°), (40°, 60°); 1 t.u. = 194 Myr, 1 L.u. = 35.7 kpc | ≈ 170 Myr | — |
| NGC 5257/8 (Arp 240) | Privon 2013 | orbit | 1 | 21.25 | 1 | (85°, 65°), (15°, 340°) | 230 Myr | 1.2 Gyr |
| NGC 2623 | Privon 2013 | orbit | 1 | ≈0.8 | 1 | (30°, 330°), (25°, 110°) | 220 Myr | already coalesced (Δt = −80 Myr) |
| M51 + NGC 5195 | Dobbs et al. 2010 (arXiv:0912.1201), orbit from Theis & Spinneker 2003 | — | "highly elliptical", two disc-plane crossings | — | 3 (companion = M51/3, point mass) | M51 disc 5.9e10, halo 1.45e11, bulge 5.25e9 M☉; NGC 5195 7.07e10 M☉; SPH start ≈ 300 Myr before present at ≈ 24 kpc separation | — | merging begins ≈ 370 Myr into the run |
| Cartwheel-like ring | Renaud et al. 2018 (arXiv:1709.02826) | main disc spin = z | unbound | near head-on | 2 (320e9 vs 160e9 M☉) | companion Plummer, a = 3 kpc; start at (−0.71, 13.2, 52.6) kpc with v = (13.6, −94.8, −379.4) km/s; impact after 104 Myr; ring expands at ≈ 120 km/s; ring "completely dissolves ≈ 200 Myr after the collision" | — | never |
| Arp 142 | GZ:M T4 | sky | 0.44 | 8.95 ± 1.14 | 0.71 | `SDSS_587726033843585146` | 78 ± 6 Myr | — |
| Arp 318 | GZ:M | sky | 1.58 | 15.0 ± 2.6 | 0.36 | `SDSS_587727177926508595` | 170 ± 8 Myr | — |
| Arp 82 | GZ:M | sky | 0.16 | 6.4 ± 1.6 | 1.99 | `SDSS_587735043609329845` | 132 ± 21 Myr | — |
| Arp 101 | GZ:M | sky | 0.64 | 4.9 ± 1.4 | 0.86 | `SDSS_587739845393580192` | 215 ± 21 Myr | — |
| Arp 181 | GZ:M | sky | 0.34 | 2.17 ± 0.14 | 0.56 | `SDSS_587746029596311590` | 21 ± 5 Myr | — |
| Arp 297 | GZ:M | sky | 0.59 | 18.6 ± 1.3 | 2.32 | `SDSS_588017604696408086` | 563 ± 54 Myr | — |
| Arp 104 | GZ:M | sky | 0.64 | 1.1 ± 0.8 | 1.85 | `SDSS_587728676861051075` | 68 ± 26 Myr | — |

Notes on the table:
- The Cartwheel and M51 rows are **simulation set-ups**, not orbit fits.
- The GZ:M rows chosen are unstarred with small σ.
- GZ:M's own Arp 240/242/244 fits disagree with Privon (r_min 81 vs 21 kpc for Arp 240). Prefer
  Privon for those three.
- Karl 2010 found that the Antennae overlap starburst only matches during ≈ 20 Myr after the second
  encounter. This is a timing constraint for **G5**.

---

## 3. Satellites, tidal radii, streams, shells

**Jacobi/tidal radius** (King 1962, AJ 67, 471, doi:10.1086/108756; general form from Küpper et al.
2010, MNRAS 401, 105, doi:10.1111/j.1365-2966.2009.15690.x, arXiv:0909.2619, eq. 10):
- **x_L³ = G m/(4Ω² − κ²)**, with κ² = ∂²Φ/∂R² + 3Ω².
- For a point-mass host (κ = Ω) this reduces to (m/3M)^{1/3} D.
- Fardal et al. 2015 (eq. 1–2) give the equivalent r_t = (m/(f M(<r)))^{1/3} r with
  f = 3 − dln M/dln r. f = 3 for Kepler and f = 2 for a logarithmic halo.

Used in **G3/G4**:
- r_J sets the "unbound" scalar per tracer.
- The bound DF mass of a satellite is the mass inside its pericentric r_J [ours].
- The King profile's r_t is the satellite's canonical truncation.

**Küpper et al. 2010**, eq. 7–8. On a circular orbit, epicyclic overdensities in a tail sit at
**y_C = ±(4πΩ/κ)(1 − 4Ω²/κ²) x_L**, which is ±12π x_L for a point mass. Eccentric orbits compress
and stretch them periodically. Used in **G4**: tail clumping needs no self-gravity, and its spacing
follows from x_L.

**Peñarrubia, Navarro & McConnachie 2008**, ApJ, doi:10.1086/523686, arXiv:0708.3087.
- NFW-embedded King dSphs stay King-like even after losing over 99% of their stars.
- Structural parameters follow **g(x) = 2^α x^β/(1+x)^α**, with x = M_c/M_c(t = 0), the bound mass
  inside the initial core radius (Table 2):

| Parameter | α | β |
|---|---|---|
| Σ0 | 2.70 | 2.00 |
| R_c | 1.50 | 0.65 |
| c_K | 1.75 | 0.00 |
| σ0 | 0.00 | 0.50 |
| L | 7.00 | 3.30 |
| Υ | −4.80 | −1.60 |

- At 99% stellar loss, R_c shrinks only about 2×.

Used in **G4/G5**: a closed-form "stripping dial" for satellite brightness and size driven by the
integrator's bound-mass estimate.

**Law & Majewski 2010, Sagittarius**, ApJ, doi:10.1088/0004-637X/714/1/229, arXiv:1003.1132. This is
a complete Milky Way host:
- **Disc**: Miyamoto–Nagai, M = 1.0e11 M☉, a = 6.5 kpc, b = 0.26 kpc.
- **Spheroid**: Hernquist, 3.4e10 M☉, c = 0.7 kpc.
- **Halo**: triaxial logarithmic, r_halo = 12 kpc, v_halo = 121.9 km/s.
  - The best fit is φ = 97°, q1 = 1.38, q_z = 1.36 (q2 = 1).
  - The potential axis ratios are (c/a)_Φ = 0.72 and (b/a)_Φ = 0.99 over 20–60 kpc.
- **Sgr**: Plummer with r0 = (M/10⁹ M☉)^{1/3} kpc.
  - Initial mass 6.4e8 M☉ (r0 = 0.85 kpc); present bound mass 2.5 (+1.3/−1.0) × 10⁸ M☉.
  - It has orbited for ≈ 8 Gyr.
- The satellite's force is applied to **all** particles, bound or not.

Used in **G1/G3**: the Local-Group host preset.

**Fardal, Huang & Weinberg 2015, particle spray**, MNRAS, doi:10.1093/mnras/stv1198, arXiv:1410.1861.
- Integrate only the satellite core. Release tracers at **r = r_sat ± k_r r_tidal** with a tangential
  velocity offset k_vφ.
- Mean values: **k̄_r = 2.0, k̄_vφ = 0.3**. Dispersions:
  - σ(k_z) = σ(k_vz) = 0.5;
  - σ(k_r) = σ(k_vt) = min(0.15 f_t² R_acc^{2/3}, 0.4).
- Release is peaked at pericentres.

Used in **G4**: the cheapest way to produce stream stars for low-mass satellites under `orbits`
without a test-particle disc per dwarf.

**Bovy 2014**, ApJ 795, 95, doi:10.1088/0004-637X/795/1/95, arXiv:1401.2985.
- Streams are modelled in action–angle space and evolved forward in time.
- The track is linearised around a few points to give mean track, dispersion and mock samples.
- Implemented in **galpy** (Bovy 2015, ApJS, doi:10.1088/0067-0049/216/2/29, arXiv:1412.3451).

Used in **G4**: an analytic stream density for far LOD.

**Hendel & Johnston 2015**, MNRAS, doi:10.1093/mnras/stv2035, arXiv:1509.06369.
- Morphology metric **μ = Ψ_L/Ψ_1E**, with Ψ_1E = min(α, Ψ_E):
  - Ψ_L is the precession angle;
  - Ψ_E is the energy-driven spread;
  - α is the rosette petal width;
  - the debris energy and angular-momentum spreads scale with the satellite's tidal radius (∝ m^{1/3});
    see their eqs 2–4 for the exact scale definitions [not transcribed: garbled in extraction].
- **μ > 1 gives shells and μ < 1 gives streams.** Dynamically young debris is always stream-like.
- Low circularity and higher satellite mass shell sooner.

Used in **G4/G5**: an authored shell-vs-stream switch per satellite, driven by the orbit.

**Quinn 1984**, ApJ 279, 596, doi:10.1086/161924. Phase-wrapped shells from radial accretion
(caustic profile already in doc 12). Used in **G5**.

**SAGA III (Mao et al. 2024)**, ApJ 976, 117, doi:10.3847/1538-4357/ad64c4, arXiv:2404.14498.
- 378 satellites around 101 Milky-Way-mass hosts: 0–13 per host (mean 3.7 [ours]), with
  M★ = 10⁶–10¹⁰ M☉ and M_r,o < −12.3, within 10–300 kpc projected.
- One third of hosts have an LMC-mass satellite, and those hosts have more satellites. The most
  massive satellite is the best predictor of abundance.
- The cumulative radial distribution is **≈ linear in projected distance** ("consistent with a
  1/r_3D distribution"). The MW is more concentrated, but within 1σ of host-to-host scatter.
- There is no clear corotating plane.
- Earlier releases: SAGA I (Geha 2017, arXiv:1705.06743) and SAGA II (Mao 2021, arXiv:2008.12783).

Used in **G1**: a satellite-population sampler for Local-Group-like scenes. Sampling ρ ∝ r⁻² in 3-D
gives N(<R_proj) ∝ R_proj [ours].

---

## 4. Gas response and bounded star-formation enhancement (G5)

**Barnes 2004, shock-induced SF**, MNRAS 350, 798, doi:10.1111/j.1365-2966.2004.07725.x,
arXiv:astro-ph/0402248.
- Rule: **ρ̇★ = C★ ρ_g^n max(u̇, 0)^m**.
  - The shock limit is n = 1, m > 0.
  - **m = 1 is approximately resolution-independent**, because u̇ ∝ h⁻¹ and residence time ∝ h.
- In supersonic shocks, heating exceeds P dV work by about 10².
- The shock rule produces **bursts at pericentre** and matches the Mice better than a density
  (Schmidt) rule.
- Mass model: Hernquist bulge 1/16, exp × sech² disc 3/16, halo 1 (ρ ∝ (r+a)⁻⁴).

Our proxy [ours]: the flow map has no u̇. Use the Lagrangian compression rate
c = −d ln det J/dt (only where positive) as u̇, and accumulate S = ∫ c dt with a decay time of
≈ 5–20 Myr for HII. Set ρ̇★ ∝ ρ_canonical · max(c, 0).

**Observed bounds on enhancement.** These cap the modulator.

| Quantity | Value | Source |
|---|---|---|
| Pairs with enhanced SFR | r_p < 30–40 h₇₀⁻¹ kpc; up to +70%; strongest for near-equal mass; detectable to mass ratio 1:10 | Ellison 2008, AJ 135, 1877, doi:10.1088/0004-6256/135/5/1877, arXiv:0803.0161 |
| Range of the enhancement | out to ≈ 150 kpc; strongest < 20 kpc | Patton 2013, MNRASL, doi:10.1093/mnrasl/slt058, arXiv:1305.1595 |
| Close pairs | fibre (central) SFR ≈ ×2; outer +25% | Ellison 2013, MNRAS, doi:10.1093/mnras/stt1562, arXiv:1308.3707 |
| Post-mergers | fibre ×3.5; outer +70%; starburst fraction 20%; AGN excess ×3.75 | Ellison 2013 |
| Distribution | 60–70% of closest pairs and post-mergers ≥ ×2; 40% of post-mergers ≥ ×5; ≥ ×10 in ≈ 5% (widest pairs) to ≈ 15% (closest) | Ellison 2013 |
| Simulated pair phase (first to second pericentre) | SFR +30%; cold-dense gas +18%; hot gas +400% (2.5:1 mass ratio, FIRE-2) | Moreno 2019, MNRAS, doi:10.1093/mnras/stz417, arXiv:1902.02305 |
| Antennae overlap burst | present only ≈ 20 Myr after the second encounter | Karl 2010 |

Rendering rule [ours]:
- Galaxy-mean SF modulation is clamped to ×1–×3.5.
- The local (nuclear or overlap) multiplier is clamped to ×10.
- Enhancement is spent centrally first.

**Sticky particles vs SPH.** Not covered: I found no verified quantitative comparison. Barnes 2004 is
SPH. Doc 12's sticky-collision proposal remains unverified.

---

## 5. Remnants (G5 authored blend)

**Naab & Burkert 2003**, ApJ 597, 893, doi:10.1086/378581, arXiv:astro-ph/0110179. These are
collisionless (dry) disc mergers.
- **1:1**: about 80% are slow rotators with significant minor-axis rotation; isophotes are half boxy,
  half discy.
- **3:1 and 4:1**: all fast rotators; about 90% discy.
- **2:1**: intermediate.

Feeds the remnant target class by mass ratio.

**Hopkins et al. 2008, extra light**, ApJ 679, 156, doi:10.1086/587544, arXiv:0802.0508. This is the wet case.
- Pre-existing stars violently relax to a near-Sérsic profile: **n_s ≈ 4.0** in their fiducial
  example, but outer-component fits to observed and simulated remnants span roughly **n_s ≈ 2–4.6**
  (e.g. 2.1, 2.4 ± 0.7, 3.1 ± 2.0, 4.6 in their figures); L★ ellipticals have n ≈ 2–4.
  remnant; L★ ellipticals span n ≈ 2–4.
- The gas-rich merger adds a compact starburst "extra light" component of **≈ 3–30% of M★**, fitted
  as an inner n = 1 profile. It departs from the outer profile at ≈ 0.5–1 kpc.

The remnant is therefore outer Sérsic n ≈ 2–4 (drawn per remnant) from the progenitors' old stars, plus an inner young
exponential sized by the integrated shock-SF budget.

**Naab, Johansson & Ostriker 2009**, ApJ 699, L178, doi:10.1088/0004-637X/699/2/L178, arXiv:0903.1636.
In dry minor mergers the radius grows roughly as M², against linearly for majors (virial argument).
This is the remnant size rule for repeated satellite accretion.

**Lotz et al. 2008**, MNRAS 391, 1137, doi:10.1111/j.1365-2966.2008.14004.x, arXiv:0805.1246.
- Mergers look most disturbed (G–M20, asymmetry) **at first pass and at final coalescence**, and can
  look normal in between.
- Enhanced SF peaks after the strong disturbance and lasts longer.
- Most gas-rich remnants appear **disc-like and dusty** in g-band, because a low-mass star-forming
  disc reforms.

Used in **G5**: the blend should restore a thin star-forming disc and dust in wet remnants.

**Timescales for the blend weight w(t).**
- Coalescence: Privon t_now + Δt_merge (first pericentre → coalescence) and Karl's 50 Myr.
- Shell versus stream phase: Hendel μ.
- Tail re-accretion: Barnes 2016.

I did not find a single verified "relaxation time" number. Use a few dynamical times at the
remnant's r_e [unverified heuristic].

---

## 6. Isolated-galaxy structure fields (G1/G2)

**Reference rotation Ω(R).**
- **Persic, Salucci & Stel 1996**, MNRAS 281, 27, doi:10.1093/mnras/281.1.27, arXiv:astro-ph/9506004,
  eq. 14:
  V_URC(x) = V(R_opt) { (0.72 + 0.44 log L/L★) · 1.97 x^1.22/(x² + 0.78²)^1.43
  + 1.6 e^{−0.4 L/L★} · x²/(x² + 1.5² (L/L★)^0.4) }^{1/2}
  - x = R/R_opt and **R_opt = 3.2 R_D**.
  - Typical accuracy is 4%, for 0.04 R_opt < R ≤ 2 R_opt.
- Use it **only to set G1 parameters**: disc/halo mass split and halo core. Ω(R) for the reference
  state must come from the **same potential the tracers are integrated in**,
  Ω² = R⁻¹ ∂Φ/∂R at z = 0 (§8).
- Polyex rotation curves (Giovanelli & Haynes 2002) are **not covered**.

**Why the reference state is needed.** Yu & Ho (below) quote the material-arm law
**tan φ = 1/(2At)**, with A the Oort constant. Any pattern frozen onto particles winds without limit.
This is the t = 0 needle failure from doc 13.

**Pitch angle.**
- **Hart et al. 2017**, MNRAS, doi:10.1093/mnras/stx2137, arXiv:1708.04628 (GZ2 + SpArcFiRe; sample size and
  B/T and disc-mass trends below are from the abstract as relayed by search [unverified]).
  - Mean pitch is **18.0°**, with 16th–84th percentiles **12.2°–26.1°**. Very few are below 10° or
    above 40°.
  - Two-arm spirals have means of 17.0°, 17.7° and 20.0° (unbarred, weak bar, strong bar).
  - Many-arm spirals are 1.7–2.1° looser than two-arm ones.
  - Higher B/T gives fewer, looser arms; more massive discs give more, tighter arms.
- **Yu & Ho 2019**, ApJ 871, 194, doi:10.3847/1538-4357/aaf895, arXiv:1812.06010 (79 CALIFA galaxies).
  - φ falls from 26.0 ± 5.9° at log M★ = 9.6 to 13.8 ± 5.3° at 11.1.
  - For σ_c ≳ 100 km/s, φ falls tightly with σ_c, reaching 9.2 ± 2.2° at σ_c = 193 km/s.
  - The correlation with shear Γ = 1 − dlnV/dlnR is weak (ρ = −0.49).
  - Swing amplification (Michikoshi & Kokubo 2014, ApJ 787, 174, doi:10.1088/0004-637x/787/2/174)
    gives **tan φ = (2/7)√(4−2Γ)/Γ** for Q > 1.5. That over-predicts φ by ≳ 8°.
  - With Q ≈ 1.2 the relation becomes **tan φ = (2/11)√(4−2Γ)/Γ**, which fits.

Use in **G1**: draw φ from σ_c and M★, consistently with Γ from the same rotation curve.

**Toomre Q**: 1964, ApJ 139, 1217, doi:10.1086/147861.

**Bars.**
- **Erwin 2018**, MNRAS, doi:10.1093/mnras/stx3117, arXiv:1711.04867 (S⁴G).
  - **f_bar peaks at ≈ 0.70 at M★ ≈ 10^9.7 M☉** and falls at both lower and higher mass.
  - It is flat in colour and in HI fraction.
- **Erwin 2019**, MNRAS, doi:10.1093/mnras/stz2363, arXiv:1908.08423.
  - a ∝ M★^0.1 below 10^10.1 and ∝ M★^0.6 above.
  - **log a_vis = 0.04 + 0.76 log h** (kpc).
  - No residual dependence on gas fraction.
- Resonance rings and the corotation ratio are in doc 08.
- Bar-strength distribution is **not covered**.

**Vertical structure.**
- **Bershady et al. 2010 (DiskMass II)**, ApJ 716, 234, doi:10.1088/0004-637X/716/1/234,
  arXiv:1004.5043, eq. 1: **log(h_R/h_z) = 0.367 log(h_R/kpc) + 0.708 ± 0.095**.
- **Kregel et al. 2002**, MNRAS 334, 646, doi:10.1046/j.1365-8711.2002.05556.x,
  arXiv:astro-ph/0204154.
  - Scale height rises with V_max.
  - 60% of discs are truncated, with R_tr/h ≳ 4 for small discs.
- **sech²(z/z0)** disc: van der Kruit & Searle 1981, A&A 95, 105 [ADS 1981A&A....95..105V; not
  Crossref-checked]. It is also the disc profile used by Barnes 2004 and Identikit.
- Warps and flaring are **not covered**.

---

## 7. Real-time and interactive implementations worth learning from

- **JSPAM** (github.com/jfwallin/JSPAM): radial force/σ LUT, fixed-step RK4, two massive bodies;
  ≈ 300 ms per 1k particles over 870 Myr (2015 hardware). Maps directly to a compute shader (each
  tracer reads N core positions + one 1-D LUT per core). No GPU port found [unverified].
- **Identikit**: "all possible discs" swarm, r²-biased outer sampling, interactive matcher.
- **Galaxy Crash** (C. Mihos, Java applet, defunct; `github.com/davidhendel/galcrash` is a
  re-implementation, not inspected): UX reference only (mass-ratio slider, live separation plot).
- **Particle spray** (Fardal 2015; galpy `streamspraydf` [claim from a citing paper, unverified]).

**Not covered / unverified:** Polyex rotation curves; warps and flaring; bar-strength distribution;
Local Group luminosity function; Moreno 2015 SFR-vs-separation maps; quantitative sticky-particle vs
SPH comparison; a GPU JSPAM; a sourced remnant relaxation time. TDGs, nuclear inflow starbursts and
compressive tides: see doc 12.

---

## 8. Recommended approach (G3–G5)

1. **One potential per galaxy, used everywhere.** Halo (truncated NFW/Hernquist) + Hernquist bulge
   (+ optional Miyamoto–Nagai disc), tabulated as a JSPAM-style radial LUT for cross-galaxy forces.
   The reference state takes **Ω(R) from that same Φ**; the URC only calibrates G1 parameters.
2. **Integrate the displacement, not the position.** Step each tracer twice with the *same*
   integrator: with companions and with companion masses zeroed (an isolated twin). Map = perturbed
   − twin, re-attached to the analytic reference (R0, φ0 + Ω(R0)t, z0). Integrator phase error then
   cancels, so zero companion mass gives zero displacement and J = I to round-off. J by finite
   differences on the 26×72 lattice.
3. **Test particles.** With spherical self-potentials, use the Identikit swarm: one cached encounter
   serves every disc orientation and satellite spin. If the Miyamoto–Nagai disc is kept (vertical
   restoring force), the swarm trick breaks; integrate one disc per orientation. Bias sampling by r².
4. **Dynamical friction: calibrate, do not trust.** Chandrasekhar drag with X = v/(√2σ), σ(r) from
   Jeans tables, **lnΛ = ln(1 + M_host(<r)/M_sat,bound)** (Petsch & Theis), M_sat,bound = mass
   inside the Jacobi radius, updated at each pericentre. Fit one C_f per mass-ratio bin: minor
   (0.025–0.3) to **BK08 τ_merge**; major to first-pericentre→coalescence time **within one mass
   model** (Privon: Antennae 330 Myr, Mice 950 Myr, NGC 5257/8 ≈ 1.43 Gyr; Karl's Antennae ≈ 690 Myr
   is a different model, fit separately). Below ~0.1 r_d, snap cores and hand over to G5.
5. **G5.** Compression c = −d ln det J/dt drives the Barnes m = 1 rule, clamped to Ellison bounds.
   Remnant blend: outer Sérsic n ≈ 2–4 plus 3–30% extra light (wet), boxy/discy by mass ratio (dry);
   wet remnants regrow a thin star-forming disc.
