# Realism Approximations Register

Every physical or numerical simplification in the procedural splat galaxy engine must be documented here. Physics critics check new and existing code against this register during every iteration; **undocumented approximations count as defects** (see `docs/realism_goal.md`).

## Entry Format

Each entry records:
- **ID & Title:** Short stable identifier and name of the approximation.
- **Module / Files:** Exact generator, forward-model, or WGSL shader files implementing it.
- **What Is Approximated & How:** Mathematical or algorithmic simplification relative to full physical theory / 3D radiative transfer / N-body hydrodynamics.
- **Why:** Engineering rationale (real-time 1080p 60 FPS frame budget, memory bandwidth, missing sub-grid physics, or tractable closed-form parameterisation).
- **Valid Regime & Where It Breaks:** Physical parameter ranges, wavelengths, optical depths, inclinations, and scale checkpoints (`S1–S6`) where the approximation holds, and regimes where deviations become significant.
- **Measured Error:** Quantitative discrepancy against offline reference calculations (our SKIRT-9-style 3D Peel-Off Monte Carlo Radiative Transfer validator `tools/realism_loop/mcrt_reference.py`, analytic Sérsic profiles, or empirical scaling relations).
- **Status:** `active` | `superseded` | `under-review`.

---

## Registered Approximations

### `APPROX-01`: Front-to-Back Tile-Sorted 3DGRT Slab/Chord Radiative Transfer vs Full 3D Monte Carlo Radiative Transfer
- **Module / Files:** `web/src/shaders/photometric/tile-cull-count.wgsl`, `web/src/shaders/photometric/tile-sort.wgsl`, `web/src/shaders/photometric/tile-radiative-raster.wgsl`, `web/src/shaders/photometric/splat-types.wgsl`.
- **What Is Approximated & How:** Exact line-of-sight radiative transfer $\frac{dI_\lambda}{ds} = j_\lambda(s) - \kappa_\lambda(s) I_\lambda(s)$ through overlapping 3D Gaussians is approximated by sorting splats per `16×16` screen tile by centre ray depth $t_{\text{sort}}$ and stepping front-to-back with closed-form intra-splat self-attenuation $\phi(\Delta\tau_\lambda) = \frac{1 - e^{-\Delta\tau_\lambda}}{\Delta\tau_\lambda}$ (1-chord analytic integral for smooth stellar splats; C1-blended 1→3 point Gauss–Hermite chord quadrature for resolved dust, H II, and AGN clouds when $\log_2 D_{\text{px}} > 3.8$).
- **Why:** Exact continuous sorting of overlapping 3D Gaussians along every pixel ray requires $O(N \log N)$ per-pixel event queues; per-tile depth sorting + analytic chord quadrature runs in bounded shared SRAM (`16 KiB`).
- **Valid Regime & Where It Breaks:** Accurate for optically thin to moderately optically thick ($\tau_V \lesssim 4$) mixed star–dust discs across `S1–S5`. Breaks down when two large, strongly overlapping emissive and absorbing ellipsoids swap depth order away from their centres at steep grazing angles (addressed via 4-ary child splitting + 3-point chord quadrature), or when per-tile primitive count exceeds `MAX_PRIMS_PER_TILE = 2,048` (handled via size-prioritised unbiased stochastic quantile thinning).
- **Measured Error:** Compared against offline 3D Peel-Off MCRT (`48,000` photon packets, $80\times 80\times 48$ extinction grid) across `18°`, `60°`, and `88°` spirals in `galex.nuv`, `sdss.{g,r,i}`, `jwst.nircam.f200w`, and `jwst.miri.f770w` (`datasets/splat_realism_bench/dev_quantitative_baseline.json`):
  - Median normalised 12-bin radial surface-brightness profile correlation: **$r_{\text{SB}} = 0.9771$** (up to $0.983\text{--}0.996$ in edge-on `g/r/i/F200W` and `F770W` MIR PAH).
  - Edge-on (`88°`) optical/NIR integrated attenuation error $|\Delta A_\lambda|$: **`0.0017 mag` (`sdss.g`), `0.0372 mag` (`sdss.r`), `0.0106 mag` (`F200W`)**; mean $|\Delta A_\lambda|$ across `18°/60°/88°` optical/NIR = **`0.2500 mag`**.
- **Status:** `active`

---

### `APPROX-02`: Wrenninge 3-Octave Multi-Scattering + Dual-Cascade `96×96×64` Shadow Volume vs Full Multi-Scatter MCRT
- **Module / Files:** `web/src/photometric/volumetric-lighting.ts`, `web/src/shaders/photometric/splat-ext-volume.wgsl`, `web/src/shaders/photometric/resolve-ext-volume.wgsl`, `web/src/shaders/photometric/volumetric-godrays.wgsl`, `web/src/shaders/photometric/splat-types.wgsl` (`eval_volumetric_inscatter_rgb`, `phase_draine_hg`).
- **What Is Approximated & How:** Diffuse stellar + OB/AGN scattering in interstellar dust is approximated by: (1) extracting up to `24` dominant 3D luminous hubs (bulge/AGN + brightest OB/H II complexes), (2) voxellising dust opacity into a Dual-Cascade `96×96×64` `rgba16float` 3D volume (Cascade 0 whole-galaxy, Cascade 1 camera-centred local parsec volume), (3) 4-tap cone-traced shadow optical depth $\tau_{\text{sh}}$, and (4) Wrenninge et al. (2013) 3-octave geometric attenuation/anisotropy decay ($a_n = 0.52^n, c_n = 0.55^n$) with Draine (2003) dual-lobe Henyey–Greenstein phase function and Nubis-style forward powder rim.
- **Why:** Full multi-bounce MCRT requires $10^5\text{--}10^7$ rays per band; a 24-light Dual-Cascade shadow grid + 3-octave analytical multi-scatter sum evaluates in real time.
- **Valid Regime & Where It Breaks:** Valid for optical/NIR reflection nebulae, edge-on bulge forward-scattered glow, and interior crepuscular shafts ($\Delta\tau_\lambda \ll 1$). **Known baseline defect (`under-review` for Phase 4 fix):** `eval_volumetric_inscatter_rgb` (`splat-types.wgsl:398`) and `volumetric-godrays.wgsl` multiply step in-scattering linearly by $(\Delta\tau_V k_{\text{ext},\lambda})$ rather than Hillaire's (2015) exact energy-conserving step integral $(1 - e^{-\Delta\tau_V k_{\text{ext},\lambda}})$, over-predicting scattered UV flux when $k_{\text{ext},\lambda} \in [3.1, 4.9]$ near the $2175\,\text{\AA}$ bump, AND `tile-radiative-raster.wgsl` currently evaluates shadow marches per pixel rather than per splat (`gpuRasterMs = 21–1,287 ms` at 1080p).
- **Measured Error:** At baseline (`Iter 9`), face-on (`18°`) `galex.nuv` shows $\Delta A_{\text{NUV}} = -2.0541\,\text{mag}$ (mean $|\Delta A_{\text{NUV}}| = 0.8696\,\text{mag}$ across `18°/60°/88°`). Scheduled for immediate fix in Phase 4 via $(1 - e^{-\Delta\tau_\lambda})$ + per-splat shadow precomputation.
- **Status:** `under-review`

---

### `APPROX-03`: Global Escape-Fraction Bolometric Dust Energy Balance vs Spatially Resolved 3D Equilibrium/Stochastic Grain Heating
- **Module / Files:** `web/src/photometric/procedural.ts`, `web/src/photometric/subsystems/fractal-dust.ts`, `web/src/photometric/spectra.ts`, `web/src/photometric/default_sed_v2.json`.
- **What Is Approximated & How:** Total UV–NIR stellar luminosity absorbed by dust is estimated analytically from population-weighted local dust optical depth and clump escape probabilities, and assigned strictly to Draine & Li (2007) diffuse + PDR infrared emission splats ($L_{\text{IR,emit}} \equiv L_{\text{bol,abs}}$), parametrised locally by PAH mass fraction $q_{\text{PAH}} \in [0.47\%, 4.58\%]$, minimum radiation field $U_{\min} \in [0.1, 25]$, and PDR fraction $\gamma_{\text{PDR}}$ elevated near young H II complexes.
- **Why:** Self-consistent 3D non-LTE PAH/small-grain temperature probability distribution solving (as in SKIRT/DIRTY) requires iterative 3D radiation-field convergence across wavelength grids.
- **Valid Regime & Where It Breaks:** Valid for integrated and kpc-resolved MIR/FIR galaxy SEDs (`3.3–1000 µm`) across star-forming spirals, starbursts, and quiescent discs. Does not capture local radiation-transfer shadowing variations in $U_{\min}$ inside optically thick ($\tau_V \gg 10$) ULIRG cores.
- **Measured Error:** Book-keeping balance $|L_{\text{IR}} - L_{\text{abs,est}}| / L_{\text{abs,est}} = 0.0000\%$; discrepancy against true 3D MCRT $4\pi$ ray-integrated absorbed bolometric luminosity (`check_energy_balance_and_mcrt_multiband`): **`0.0747 dex` (`18.8%`)** (`25,634.6` vs `30,443.1` $\times 10^6\,L_\odot$, well inside `0.25 dex` tolerance), with `jwst.miri.f770w` radial profile correlation **$r_{\text{SB}} = 0.9907\text{--}0.9957$**.
- **Status:** `active`

---

### `APPROX-04`: Pre-Integrated 27-Band FSPS v3.2 + Draine & Li (2007) Bilinear LUT (`default_sed_v2.json`) vs Per-Frame Full-Spectrum Integration
- **Module / Files:** `web/src/photometric/default_sed_v2.json`, `web/src/photometric/spectra.ts`, `web/src/shaders/photometric/tile-cull-count.wgsl`.
- **What Is Approximated & How:** Simple Stellar Population (SSP) continuum + Cloudy nebular line+continuum excesses from **FSPS v3.2** (Conroy, Gunn & White 2009; Byler et al. 2017; `5` metallicities $\log_{10}(Z/Z_\odot) \in [-1.5, +0.3]$ × `22` ages $\log_{10}(t/\text{yr}) \in [6.0, 10.13]$) and **Draine & Li (2007)** dust templates (`5` $q_{\text{PAH}}$ × `10` $U_{\min}$, diffuse + PDR) are pre-integrated offline through exact SVO Filter Profile Service transmission curves across `6` redshift nodes $z \in [0, 0.5]$ and interpolated trilinearly/bilinearly into a `331 × vec4<f32>` (`5,296 B`) GPU `BandLutBuffer`. Cardelli, Clayton & Mathis (1989) + O'Donnell (1994) $R_V = 3.1$ extinction $k_{\text{ext}}(\lambda, z)$ is evaluated per band effective wavelength.
- **Why:** Uploading and integrating `L = 1,000+` spectral bins per splat per frame would increase memory bandwidth by $>40\times$; pre-integrating through exact SVO curves preserves narrowband nebular line equivalent widths (e.g. `HST WFC3 F657N` H$\alpha$+[N II]) exactly while costing 4 vec4 reads per splat.
- **Valid Regime & Where It Breaks:** Exact at grid nodes for $z \in [0, 0.5]$ and broad/narrowband filters in `configs/bands/registry.yaml`. Band-averaged $k_{\text{ext}}(\lambda_{\text{eff}})$ neglects second-order intra-band colour-term shifts ("Forbes/Blanco filter-width effect") for $\tau_V \gtrsim 5$ in ultra-wide optical filters (`~0.03–0.06 mag`). High-redshift Lyman-forest IGM absorption at $z > 2$ is handled separately in `sky-and-lensing.wgsl` (`madau_igm_transmission`) rather than in the $z \le 0.5$ foreground galaxy LUT.
- **Measured Error:** Bilinear $(t, Z)$ LUT interpolation reproduces direct SVO filter integration to `< 0.015 mag` across optical/NIR bands; young FUV vs narrowband H$\alpha$ excess obeys Kennicutt (1998) scaling with **$R^2 = 0.99969$** (`check_halpha_ionising_consistency`).
- **Status:** `active`

---

### `APPROX-05`: 15-Shell Multi-Gaussian Expansion (MGE) + Boxy/Disky $a_4$ Generalized Ellipsoids vs Exact Deprojected 3D Sérsic Density
- **Module / Files:** `web/src/photometric/subsystems/diffuse-stellar.ts`, `web/src/photometric/subsystems/galaxy-field.ts`, `web/src/shaders/photometric/tile-radiative-raster.wgsl`.
- **What Is Approximated & How:** Spheroid (bulge and elliptical galaxy) 3D luminosity densities whose 2D projection follows a Sérsic profile $I(R) = I_e \exp\{-b_n[(R/R_e)^{1/n} - 1]\}$ ($n \in [0.8, 8.0]$) are represented by sampling splats from a 15-shell Cappellari (2002)-style Multi-Gaussian Expansion (MGE) with radially varying intrinsic flattening, isophote twist, prolate/triaxial option, X-shaped boxy/peanut bar-buckling harmonic (`bpPseudobulge`), and $L^c$ generalized-Gaussian exponent (`boxyA4`).
- **Why:** The exact 3D deprojection of a 2D Sérsic profile (Prugniel & Simien 1997; Lima Neto et al. 1999) involves Fox $H$-functions with no closed-form ray integral, whereas a 15-shell MGE projects analytically as a sum of 3D Gaussians native to 3DGRT.
- **Valid Regime & Where It Breaks:** Accurate across $0.005\,R_e \le R \le 6.0\,R_e$ for $1 \le n \le 8$. Truncates smoothly outside $6\,R_e$ (supplemented by `halo` outer envelope) and softens sub-$0.005\,R_e$ cusps at nuclear parsec scales (`coreBreak` models core-Sérsic depleted cores explicitly).
- **Measured Error:** Unit-tested (`splat.test.ts`: `"fits analytic Sersic n in [1, 8] to < 1.6% max relative error via 15-shell MGE across 0.005..6 Re"`): **`< 1.6%` (`< 0.017 mag/arcsec²`)** max relative surface-brightness error across 3 decades in radius.
- **Status:** `active`

---

### `APPROX-06`: Quasi-Stationary Logarithmic Density-Wave Spiral + $C^1$-Joined Hooked Bar + Upstream Shock Phase Offsets vs Self-Gravitating MHD
- **Module / Files:** `web/src/photometric/subsystems/galaxy-field.ts`, `web/src/photometric/subsystems/diffuse-stellar.ts`, `web/src/photometric/subsystems/fractal-dust.ts`, `web/src/photometric/subsystems/hii-nebulae.ts`, `web/src/photometric/subsystems/star-clusters.ts`.
- **What Is Approximated & How:** Spiral arms, bars, resonance rings (ILR, inner 4:1/CR ring, OLR $R_1/R_2$ rings), spurs/feathers, outer warps, and $m=1$ lopsidedness are evaluated from an analytic quasi-stationary density-wave potential normalized by azimuthal mean (`armMean`) so radial exponential disc profiles are preserved. Roberts (1969)galactic shock dynamics are represented via signed azimuthal downstream phase offsets relative to the spiral potential minimum: concave upstream dust shock ridge ($\Delta\phi < 0$), compressed H II star-forming ridge ($\Delta\phi \approx 0$), and aging post-shock OB/open clusters drifting downstream ($\Delta\phi > 0$) according to $(\Omega(R) - \Omega_p) t_{\text{age}}$.
- **Why:** Solving 3D self-gravitating magnetohydrodynamics on demand in browser JS/WebGPU is intractable; kinematic density-wave + corotation resonance analytics generate deterministic, editable morphology in `< 25 ms`.
- **Valid Regime & Where It Breaks:** Valid for grand-design, multi-arm, flocculent, and barred spirals ($B/T \in [0, 0.7]$, pitch $6^\circ\text{--}42^\circ$). **Phase 4 visual refinement target:** baseline arm envelopes are currently smoother/more periodic than real turbulent Jeans-fragmented arms (requires stronger multi-scale fractal clumping/breaks + thicker diffuse ionised gas `DIG` component).
- **Measured Error:** Verified by `check_arm_offsets` (`dust = -0.04316 rad < HII = 0.00000 rad < post_shock = +0.13222 rad`, matching Egusa et al. 2009 / Pour-Imani et al. 2016) and `splat.test.ts` exact $C^1$ bar-tip join test (`0.0 rad` tangent discontinuity).
- **Status:** `active`

---

### `APPROX-07`: Restricted Two-Halo Softened N-Body + Dissipative Gas Relaxation (`merger-sim.ts`) & Quinn (1984) Phase-Wrapped Shells vs Full Hydrodynamical Cosmological Mergers
- **Module / Files:** `web/src/photometric/sim/merger-sim.ts`, `web/src/photometric/subsystems/diffuse-stellar.ts`.
- **What Is Approximated & How:** Interacting and merging galaxy pairs are integrated via a deterministic Kick–Drift–Kick (KDK) leapfrog restricted 3-body simulation (`MERGER_DT = 0.012`, up to `1,200` steps cached across snapshots) of massless stellar and dissipative gas test particles orbiting two softened bulge+disc+dark-halo potentials undergoing Chandrasekhar-type dynamical friction (`ORBIT_FRICTION`), supplemented by analytic Quinn (1984) radial phase-wrapped caustic shells (`tidalShells`) for late-stage minor-merger remnants. Gas tracers include a dissipative velocity-relaxation term (`MERGER_GAS_RELAX`) and shock-overlap starburst boosting (`overlapStrength`).
- **Why:** Full tree-SPH / moving-mesh hydrodynamics (e.g. AREPO/TNG50) requires thousands of CPU-hours; restricted KDK leapfrog with dynamical friction reproduces Toomre & Toomre (1972) tidal bridges, counter-tails, and mass-ratio asymmetries interactively on CPU in `< 20 ms`.
- **Valid Regime & Where It Breaks:** Accurate for first-pericentre through pre-coalescence tidal bridges and tails ($0.08 \le q \le 1.0$). **Known baseline limitation (`under-review` for Phase 4 improvement):** finite test-particle count without sufficient local tidal-strain covariance elongation can appear slightly beaded along stretched outer tails, and violent relaxation during final core coalescence does not self-consistently puff the remnant into a de Vaucouleurs $n=4$ profile without the analytic remnant blend.
- **Measured Error:** Baseline `DEV` Zoobot merger vote median `0.255` vs real GZ2 merger `DEV` median `0.423` (`zoobot_fid = 87.49`); scheduled for tidal-strain covariance stretching in Phase 4.
- **Status:** `under-review`

---

### `APPROX-08`: Thin-Lens Keeton (2001) Non-Singular Isothermal Ellipsoid (NIE) + External Shear + Multi-Subhalo Perturbations vs Full Multi-Plane Ray-Tracing
- **Module / Files:** `web/src/photometric/lensing.ts`, `web/src/shaders/photometric/sky-and-lensing.wgsl`.
- **What Is Approximated & How:** Gravitational lensing deflection $\boldsymbol{\alpha}(\boldsymbol{\theta})$ is evaluated analytically in the screen/image plane using Keeton's (2001) closed-form Non-Singular Isothermal Ellipsoid (NIE) deflection formula + external tidal shear $(\gamma_1, \gamma_2)$ + bimodal companion / 7-subhalo cluster NIE deflections (`cluster_subhalo_params`), scaled by flat-$\Lambda\text{CDM}$ ($\Omega_m = 0.3, \Omega_\Lambda = 0.7$, 16-point Simpson comoving distance) efficiency $\eta(z_l, z_s) = D_{ls}/D_s$, 4-tap RGSS sub-pixel supersampling across caustics, and Tolman $(1+z)^{-4}$ + $K$-corrected source surface brightness. Compound double-plane lensing (`lens_mode == 3`) adds a second NIE deflection plane at intermediate redshift.
- **Why:** Analytic NIE ray-shooting backwards from pixel to source plane is exact for surface-brightness conservation under Liouville's theorem (no forward root-finding needed) and evaluates in `< 0.3 ms` per frame.
- **Valid Regime & Where It Breaks:** Exact for thin-plane isothermal-profile galaxy lenses (SLACS/BELLS regime, $\theta_E \sim 0.8''\text{--}2.5''$) and qualitative cluster arcs. Does not model power-law slope deviations ($\gamma' \ne 2.0$) or thick line-of-sight cosmic-web shear sheets.
- **Measured Error:** `lensingDistanceRatioEta` matches exact flat-$\Lambda\text{CDM}$ elliptic integral to `< 10^{-5}`; Liouville surface-brightness conservation verified in `splat.test.ts` (4× RGSS eliminates single-pixel caustic brightness spikes, though `DEV` SLACS background source contrast/scale will be tuned in Phase 4 where `cnn_acc = 0.8125`).
- **Status:** `active`

---

### `APPROX-09`: 4-Ary Moment-Conserving Tetrahedral Splat Hierarchy (`L0 → L2/L3`) + 15-Level Camera-Centred Starfield Octree vs Full-Galaxy Individual Star Catalogues
- **Module / Files:** `web/src/photometric/lod-cache.ts`, `web/src/shaders/photometric/splat-lod.wgsl`, `web/src/photometric/subsystems/camera-starfield.ts`.
- **What Is Approximated & How:** A real spiral galaxy contains $\sim 10^{11}$ stars and $\sim 10^7$ parsec-scale ISM clouds. The engine represents macro-scale density (`S1–S2`) with `~38k–96k` `L0` 3D Gaussians, subdividing splats whose projected radius exceeds `rSplitPx` into 4 tetrahedral child splats (`UNIT_TET = (±1, ±1, ±1)`) conserving 0th (flux/opacity), 1st (barycentre), and 2nd (covariance $\Sigma_{\text{parent}} = \Sigma_{\text{child}} + \Delta\mu\Delta\mu^T$) spatial moments with smooth `smoothstep(rSplitPx, rFadePx)` parent–child cross-fading, paired with a deterministic PCG-seeded 15-level camera-centred octree spawning resolved bright stars (`ARCHETYPE_POINT_STAR`, rendered via a fast 2D Moffat PSF bypass in `S3–S5`).
- **Why:** Rendering $10^{11}$ primitives is impossible; 2nd-moment-conserving 4-ary refinement + camera-local octree spawning delivers deterministic multi-scale detail down to parsec interior views (`S5`) in a bounded `1–2 MiB` pool.
- **Valid Regime & Where It Breaks:** Seamless when `rSplitPx..rFadePx` transition band is wide and child perturbations remain zero-mean. **Known baseline issues (`under-review` for Phase 4):** (1) JS CPU traversal of `64k` splats currently takes `47–67 ms` (`APPROX-09a`, needs GPU/brick-cached LOD evaluation), (2) `S6` fly-through shows a `maxPopSpikeRatio = 3.085` spike (`> 2.75` budget), and (3) discrete point-star sparkles at $D_L = 100\,\text{Mpc}$ / coarse GALEX $5''$ PSF need angular-resolution/PSF-gated contrast damping so unresolved stars blend into diffuse complexes at extragalactic distances.
- **Measured Error:** `L0 → L2` total band flux conservation = **`99.394%` (`0.61%` drift)** (`check_lod_and_module_conservation`); 4× Mode A spatial downsampling flux & colour drift = **`0.000000` (`0.000 mag`)**. Note: toggling `enableHiiNebulae: false` currently exhibits a `3.23%` stellar $r$-band budget normalisation drift (`wMaxSum` over `nMaxPool` vs `nActive`), logged for Phase 4 fix.
- **Status:** `under-review`

---

### `APPROX-10`: Procedural 3D Multi-Shell Deep-Field Voxel Sky & Galactic Field Star Layer vs Empirical All-Sky Catalogues
- **Module / Files:** `web/src/shaders/photometric/sky-and-lensing.wgsl`, `web/src/photometric/lensing.ts`.
- **What Is Approximated & How:** Background cosmological deep-field galaxies ($0.2 \lesssim z \lesssim 4.5$) and foreground Milky Way field stars are generated procedurally on concentric 3D spherical world shells (`intersect_world_shell_3d`) hashed deterministically with `pcg3d_sky`, applying Madau (1995) Lyman-series IGM dropout, Tolman $(1+z)^{-4}$ dimming, $K$-corrected 3-band rest-frame archetypes, Galactic cirrus (`eval_galactic_cirrus_3d`), and telescope aperture diffraction spikes (`eval_diffraction_psf_ex`).
- **Why:** Provides continuous $4\pi$-steradian parallax-consistent 3D background skies at arbitrary zoom and viewing direction without shipping multi-gigabyte sky textures.
- **Valid Regime & Where It Breaks:** **Known baseline visual/physics tells (`under-review` for Phase 4):** (1) background deep-field galaxies currently have `size_cells = 0.098` (`~3×` too large) and over-resolved `cos(2\theta)` spiral structure instead of tiny, faint, mostly unresolved ellipses/streaks; (2) `star_teff_rgb_band` at $\lambda < 0.32\,\mu\text{m}$ attenuates cool K/M foreground stars by only `0.04` ($4\%$) instead of true Wien suppression ($10^{-4}\text{--}10^{-6}$), leaving warm yellow/red stars visible in UV; and (3) full-1080p multi-shell evaluation costs `6.0–11.6 ms` (`gpuComposeMs`).
- **Measured Error:** Contributes to baseline `psd_slope_low` discrepancy (`w1_over_iqr > 1.50`) across 6 `DEV` survey categories; top priority in Phase 4 tuning.
- **Status:** `under-review`

---

### `APPROX-11`: Spatially Invariant Parametric Moffat + Spider-Vane 2D Survey PSFs & 1D Separable Gaussian Coadd Noise Kernel in Mode B Forward Model
- **Module / Files:** `tools/realism_loop/forward_model.py`, `configs/bands/registry.yaml`, `web/src/shaders/photometric/sky-and-lensing.wgsl` (live UI preview).
- **What Is Approximated & How:** Mode B (`apply_mode_b_forward_model`) models each survey band's PSF at the cutout centre using an oversampled radially symmetric Moffat core ($\beta \in [2.2, 3.0]$, FWHM from `configs/bands/registry.yaml`) superposed with analytic instrument spider-vane diffraction spikes (`4vane_0deg`, `4vane_45deg`, `4vane_45deg_airy`, `6vane_euclid`, `jwst_6plus2`, `uv_halo`) normalized to $\sum K = 1$, followed by WCS flux-conserving resampling, AB zero-point conversion, Poisson source shot noise, a 1D-bisected separable Gaussian-filtered correlated sky noise field matching empirical coadd/drizzle lag-1 autocorrelation $r_1$, and vertical column charge-bleed saturation (`apply_ccd_saturation_and_bleed`). Note: the live WebGPU UI `"View as Survey"` post-process (`mode_b_id > 0` in `sky-and-lensing.wgsl`) is an interactive screen-space approximation, whereas all quantitative metrics and blind-judge tests use the full FFT-convolved Python `apply_mode_b_forward_model`.
- **Why:** Real field-varying empirical PSFs (PSFEx/STPSF per CCD chip coordinate) and exact Lanczos-3 drizzle covariance matrices vary per exposure epoch; cutout-scale galaxies ($\lesssim 1.5'$) experience negligible intra-cutout PSF variation.
- **Valid Regime & Where It Breaks:** Valid for single-galaxy survey cutouts ($\le 256\text{--}512\,\text{px}$, $\lesssim 2'$). Does not model chip-gap masks, ghost reflections off focal-plane correctors unless `artefactMode == 'ghost'` is enabled, or survey pipeline sky-oversubtraction troughs around $>5'$ nearby galaxies.
- **Measured Error:** Verified in `tests/test_realism_forward_model.py` (`6/6` passed): PSF kernel sum `1.000000`, WCS flux conservation `< 0.5%`, and discrete-bisected coadd noise lag-1 autocorrelation matches empirical `DEV` cutouts (`r_1 = 0.017` SDSS, `0.387` GALEX, `0.553` DECaLS, `0.580` HSC) within `±0.03`.
- **Status:** `active`

---

### `APPROX-12`: Intra-Cloud 3D Periodic `128^3` Log-Normal/Ridged Turbulence Texture (`t_turb3d`) & Strömgren Shell Shaping vs Compressible Supersonic MHD Turbulence
- **Module / Files:** `web/src/shaders/photometric/bake-turbulence-3d.wgsl`, `web/src/shaders/photometric/splat-types.wgsl` (`eval_dust_filament_3d_tex`, `eval_hii_shell_3d_tex`).
- **What Is Approximated & How:** Sub-splat parsec-scale molecular cloud filaments, PDR pillars/trunks, and wind-blown Strömgren H II shells (`inner [O III] 5007 Å cavity -> outer Hα/[N II] ionisation front`) are sculpted inside resolved 3D Gaussians ($\log_2 D_{\text{px}} > 3.8$) by sampling a startup-baked seamless periodic `128^3` `rgba8unorm` 3D multi-octave fractional-Brownian / ridged turbulence texture (`2.0 MiB`) offset by a deterministic per-splat PCG 3D phase vector, normalized so the expected mean chord multiplier remains near unity.
- **Why:** Storing unique 3D voxel grids per cloud would require gigabytes of VRAM; a single periodic `128^3` hardware-trilinear 3D texture randomized by per-splat PCG phase + anisotropic ellipsoid whitening (`u_loc`) produces non-repeating volumetric filaments and pillars across thousands of clouds.
- **Valid Regime & Where It Breaks:** Effective at `S3–S5` (`16 px` to screen-filling cloud diameters). At extreme interior zoom beyond `L2/L3` child scales (`> 500×`), finite `128^3` frequency content softens unless octave frequency scales smoothly with `log2_diam_px` (labelled unverifiable beyond HST/JWST spatial scales per `docs/realism_goal.md` line 272).
- **Measured Error:** Preserves parent-to-resolved 4× Mode A downsampling flux and colour to **`0.000000`** (`mode_a_native_conservation`), producing `13.6%` median small-scale clump excess flux at $D_L = 35\,\text{Mpc}$.
- **Status:** `active`
