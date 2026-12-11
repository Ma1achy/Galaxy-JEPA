# 12 — Interacting Galaxies & Mergers: Self-Consistent Potentials, Differential Gas/Star Dynamics, and Compressive Starbursts

## Scope & Sources Reviewed
1. **Toomre & Toomre (1972)**, *"Galactic Bridges and Tails"*, ApJ, 178, 623 — Classic restricted three-body analysis of prograde vs retrograde disc encounters, mass-ratio bridge/counter-tail scaling, and kinematic caustic formation in NGC 4038/4039 (Antennae), NGC 4676 (The Mice), M51/NGC 5195, and Arp 295.
2. **Barnes & Hernquist (1992, 1996)**, *"Transformations of Galaxies. II. Gasdynamics in Merging Disk Galaxies"*, ApJ, 471, 115; **Mihos & Hernquist (1996)**, *"Gasdynamics and Starbursts in Major Mergers"*, ApJ, 464, 641 — Self-consistent multi-component potentials (Hernquist bulge + exponential disc + dark-matter halo), Chandrasekhar dynamical friction, gravitational bar torques driving gaseous angular-momentum loss and nuclear inflows, and bulge stability against first-pericentre starbursts.
3. **Renaud, Bournaud, Kraljic & Duc (2014, 2015)**, *"Star formation triggered by turbulence and compressive tides in merging galaxies"* (MNRAS, 442, L33; MNRAS, 454, 3299) & **Whitmore et al. (2010, HST WFC3 Antennae)** — Parsec-scale hydrodynamics of NGC 4038/4039 demonstrating why intense super-star-cluster (SSC) formation occurs inside the **compressive tidal overlap region** (where all eigenvalues of the tidal tensor are negative or $\nabla \cdot \vec{v}_{\text{gas}} < 0$), rather than uniformly across a geometric midpoint arc.
4. **Bournaud & Duc (2006)**, *"From tidal dwarf galaxies to satellite galaxies"*, A&A, 456, 481 — Formation of self-gravitating gas-rich **Tidal Dwarf Galaxies (TDGs)** and "beads-on-a-string" young H II / OB complexes at tidal-tail kinematic pile-ups and turn-around caustics, preferentially in prograde gas-rich major/intermediate encounters.
5. **Chilingarian, Di Matteo, Combes, Melchior & Semelin (2010)**, *"The GalMer database: galaxy mergers in the virtual observatory"*, A&A, 518, A61 (CC-BY / VO public archive specification) — TreeSPH merger grid across orbital inclinations, pericentres, and mass ratios ($1:1$, $1:2$, $1:10$), documenting star-formation rate (SFR) history curves, gas/star spatial decoupling, and remnant Sérsic profiles.
6. **Quinn (1984)** / **Hernquist & Quinn (1988)** (phase-wrapped radial merger shells in NGC 474 / Arp 227) & **Lynds & Toomre (1976)** / **Appleton & Struck-Marcell (1996)** (axisymmetric and off-centre bullseye collisional density-wave rings + spoke filaments in the Cartwheel galaxy, ESO 350-40).
7. **Bottrell et al. (2024)** / **Rodriguez-Gomez et al. (2019)**, *IllustrisTNG (TNG50/TNG100) SKIRT synthetic HSC/HST merger mocks* — Quantitative morphological trajectories ($A$, $G\text{–}M_{20}$, tidal surface-brightness limits, dust attenuation $A_V$ enhancement in overlap/nuclear starbursts).

---

## Key Physical Mechanisms & Equations Adopted

### 1. Multi-Component Self-Consistent Galaxy + Dark-Matter Halo Potential & Dynamical Friction
A point-mass-plus-isothermal-core two-body integrator (`kickCores` with constant `CORE_SOFT2 = 0.02` and ad-hoc exponential drag `exp(-r / 1.5)`) fails in two critical ways:
- At large separations ($r \sim 2\text{--}5\,R_{\text{vir,core}}$), the overlapping NFW/Hernquist dark-matter halos already exert strong mutual gravitational acceleration and Chandrasekhar dynamical friction, whereas a point-mass core under-accelerates infall and produces weak orbital decay after first pericentre.
- Inside $r < 1.5\,r_d$, an unstripped point-mass kick causes unphysical slingshot overshoots instead of realistic 2nd-pericentre capture and rapid coalescence.

We adopt a **3-component analytical + N-body self-consistent force model** per galaxy $g \in \{0, 1\}$ (with baryonic mass $M_{b,g}$, disc scale length $r_{d,g} = 0.37\sqrt{M_{b,g}}$, Hernquist bulge scale $a_{b,g} = 0.22\,r_{d,g}$, and Hernquist dark-matter halo of mass $M_{h,g} = f_{\text{DM}}\,M_{b,g}$, scale radius $a_{h,g} = 3.2\,r_{d,g}$):
$$\Phi_g(\mathbf{x}) = -\frac{G M_{\text{bulge},g}}{r + a_{b,g}} - \frac{G M_{\text{disc},g}}{\sqrt{R^2 + \left(a_{d,g} + \sqrt{z'^2 + b_{d,g}^2}\right)^2}} - \frac{G M_{h,g}(t)}{r + a_{h,g}}$$
Note the **Miyamoto–Nagai (1975) flattened 3D disc potential**! In the existing `merger-sim.ts`, tracers were integrated in a *purely spherical* potential (`m0Core / q0^1.5 + h0 / (r02 + hrc2)`), which lacks the vertical restoring torque $-\partial \Phi_{\text{MN}} / \partial z'$ of a flattened disc — causing inclined discs to puff up spherically instead of maintaining razor-thin warped tidal ribbons!

Core orbital decay follows **Chandrasekhar (1943) dynamical friction** proportional to the local overlapping dark-matter + stellar background density $\rho_{\text{bg}}(r_{12})$ of the partner halo:
$$\mathbf{a}_{\text{DF},1} = -4\pi G^2 M_{\text{eff},1} \ln\Lambda \, \rho_{\text{bg},0}(r_{12}) \, \frac{f(X)}{v_{\text{rel}}^3}\,\mathbf{v}_{\text{rel}}, \qquad X = \frac{v_{\text{rel}}}{\sqrt{2}\,\sigma_0(r_{12})}$$
where $f(X) = \operatorname{erf}(X) - \frac{2X}{\sqrt{\pi}}e^{-X^2}$ and $\ln\Lambda \approx \ln(1 + r_{12}/a_{\text{soft}})$, with momentum strictly conserved ($M_0 \mathbf{a}_{\text{DF},0} + M_1 \mathbf{a}_{\text{DF},1} = \mathbf{0}$).

### 2. Prograde vs Retrograde Spin–Orbit Resonance (Toomre & Toomre 1972)
The tidal response depends strongly on the alignment $\cos\iota_g = \hat{\mathbf{n}}_g \cdot \hat{\mathbf{L}}_{\text{orb}}$ between each disc's spin axis $\hat{\mathbf{n}}_g$ and the orbital angular momentum $\hat{\mathbf{L}}_{\text{orb}} = (\mathbf{r}_{12} \times \mathbf{v}_{12}) / |\mathbf{r}_{12} \times \mathbf{v}_{12}|$:
- **Prograde ($\cos\iota_g > 0.3$):** Outer disc stars stay in angular resonance with the perturber during pericentre passage ($\Omega_{\text{disc}}(R) \approx \Omega_{\text{orb}}$), launching **long, narrow, high-contrast curved tidal tails** (up to $4\text{--}8\,h_R$) and strong $m=2$ inner tidal bridges.
- **Retrograde ($\cos\iota_g < -0.3$):** Non-resonant rapid phase sweep suppresses long tails, producing compact disturbed outer spirals/warps instead.
- **Bug identified in existing `merger-sim.ts`:** Line 305 randomised the disc azimuth `az = randF32(...) * 2*pi` independently of the orbital plane! That meant a preset intending a prograde Mice (`spin1 = 15°, spin2 = 30°`) or Antennae encounter could accidentally tilt its spin vector orthogonally to the tilted orbital plane (`tiltDeg`), destroying deterministic encounter-geometry control! Fixing the disc spin frame relative to the orbital angular momentum vector $\hat{\mathbf{L}}_{\text{orb}}$ (with explicit node angle $\Omega_g$) guarantees reproducible prograde/retrograde/polar encounters.

### 3. Separate Collisionless Stellar vs Collisional Dissipative Gas Dynamics & Shock Compression
In real wet mergers (Antennae NGC 4038/39, Mice NGC 4676, Arp 240, TNG50-SKIRT):
- **Stars are collisionless:** Stellar streams interpenetrate without shocking, forming smooth old/intermediate ivory-gold tidal tails, kinematic caustics, counter-tails, and (in late stages / radial minor mergers) sharp outer phase-wrapped **umbrella shells** ($R_{\text{shell},k}$ with sharp $r^{-1/2}$ caustic rim enhancement, Quinn 1984).
- **Gas & dust are collisional and dissipative:**
  1. When gas streams from Galaxy 0 and Galaxy 1 intersect, or when tidal bar torques drive radial gas crossings inside each disc, supersonic ram-pressure / sticky-particle collisions dissipate relative kinetic energy along the collision normal ($\Delta \mathbf{v}_{\text{coll}} = -\eta_{\text{diss}}(\Delta \mathbf{v} \cdot \hat{\mathbf{d}})\hat{\mathbf{d}}$) and exert hydrodynamical drag between overlapping gas clouds.
  2. Consequently, **gas decouples spatially from the collisionless stars**: in the overlap region (NGC 4038/39 dark dust/starburst belt) and tidal bridge, gas stalls and piles up into dense filamentary dust curtains and shock-compressed molecular complexes, while inside the host discs gravitational torques drain gas angular momentum into **circum-nuclear starburst rings** ($r \lesssim 0.15\,h_R$).
  3. **Local shock-compression & compressive-tide tracer scalar (`shockComp` / `sfrBoost`):** Every gas tracer records its cumulative and instantaneous velocity convergence / collision shock dissipation rate $\mathcal{S}_i(t)$ plus local tidal compression (Renaud et al. 2014). Instead of painting a hardcoded geometric parabola at `overlapCentre` (existing `hii-nebulae.ts:116–129` and `fractal-dust.ts:128–148`, which looked like a synthetic floating banana arc!), **dust optical depth, warm PDR emission ($U_{\min}, \gamma_{\text{PDR}}$), H II champagne blisters, and young sapphire-blue SSCs are spawned directly along the physical shocked gas tracers and self-gravitating tail pile-up nodes (TDGs)** weighted by $\mathcal{S}_i(t)$ and local gas column density!

### 4. Self-Gravitating Tidal Tail Clumps & Tidal Dwarf Galaxies (TDGs)
In `merger-sim.ts`, tracers previously experienced *only* the two galaxy core potentials — zero self-gravity along tidal arms/tails! Adding a fast **spatial-hash / coarse-cell baryonic + gas self-gravity & sticky-gas clump condensation term** causes stretched gas-rich prograde tidal tails to fragment via Jeans/Toomre instability into realistic **"beads-on-a-string" H II / SSC knots** and a prominent gas-rich **Tidal Dwarf Galaxy (TDG)** condensation near the outer tail turn-around / tip (as seen in the Southern Tail of NGC 4038/39 and the Tadpole galaxy UGC 10214).

### 5. Preset & Archetype Coverage Across Stage & Mass Ratio
- Fix `PRESETS.antennae_merger` in `procedural.ts` so `mergerActive: true` is enabled on the core preset (eliminating the legacy static-companion fallback mismatch with `presets.ts`).
- Ensure the merger suite spans classic morphologies with physically verified orbital geometries:
  - **The Mice (`NGC 4676`)**: Early post-1st-pericentre nearly edge-on prograde pair with two straight/gently curved collimated tails and dusty bridge.
  - **The Antennae (`NGC 4038/4039`)**: Second-approach major wet merger ($q \approx 0.96$) with two sweeping insect-antenna outer tails, double golden-ochre dusty nuclei, thick dark overlap dust belt, and brilliant off-nuclear ruby H II + sapphire SSC firestorm.
  - **The Tadpole (`UGC 10214` / minor grazing encounter)** & **Whirlpool (`M51 / NGC 5195` $1:3$ bridge + counter-tail)**.
  - **Collisional Bullseye Ring (`Cartwheel ESO 350-40`)**: Off-centre intruder + crisp azimuthally clumpy sapphire outer starburst ring, dusty radial "wagon-wheel" spoke filaments connecting inner yellow S0 ring to outer rim.
  - **Late Coalescence & Shell Remnant (`NGC 7252` Atoms-for-Peace / `NGC 474` Quinn shells)**: Single relaxing spheroid-like core with inner gas starburst/dust lane and sweeping outer loops + sharp-edged interleaved phase-wrapped stellar shells.

---

## Performance & Architecture Contract
- Simulation runs once per unique `(seed, merger params)` tuple and caches compact `Float32Array` snapshots (`posSnaps`, `tanSnaps`, `shockSnaps`, `densSnaps`) in `SIM_CACHE` (`< 3.5 MB` per cached merger, `< 12 ms` one-time CPU build, `< 0.35 ms` `evaluateDynamicalMerger` interpolation at any `mTime ∈ [0, 24]`).
- When `mergerActive` is `false`, isolated galaxies execute **zero** merger code (`0.000%` isolated non-regression).
- Flux conservation across optional toggles (`enableHiiNebulae`, `enableStarClusters`, `enableFractalDust`, `enableCameraStars`) remains strictly within `≤ 1.5%` (`0.000%` target).
