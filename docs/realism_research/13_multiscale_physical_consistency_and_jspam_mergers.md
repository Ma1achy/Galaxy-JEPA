# Multiscale Physical Consistency (MPC) & JSPAM / Progenitor-Consistent Merger Dynamics

Date: 2026-12-10
Scope: Adversarial code audit, mathematical fuzzing, and vetted upgrades for (1) **Multiscale Physical Consistency (MPC)** across `FourArySplatHierarchy` + `CameraStarfieldRefiner`, and (2) **Merger Simulation Diagnostics, JSPAM Validation & $t=0$ Progenitor Equivalence** (`merger-sim.ts` and all 5 photometric subsystems).

---

## 1. Part I — Multiscale Physical Consistency (MPC): Audit, Fuzzed Traps & Solutions

### 1.1 Ground-Truth Audit of Existing Codebase

1. **System 1 (`FourArySplatHierarchy`: `lod-cache.ts` + `splat-lod.wgsl`)**:
   - **Dead Macro-Scene Split Gate (`lod-cache.ts:915-916`)**: Checked `arch === 0 && comp === SplatComponent.CLUMP`, whereas `star-clusters.ts` emits `CLUMP` with `arch = 3` and `hii-nebulae.ts` emits `CLUMP` with `arch = 2`. Consequently `activeL1..L3 = 0` whenever `nBase >= 1000`.
   - **0th & 1st Moments**: Centroid $\sum_{j=0}^3 s_j \boldsymbol{\mu}_j = \boldsymbol{\mu}_p$ is satisfied via `mean_shift`, and intrinsic 27-band luminosity $\sum L_{j,\lambda} = L_{p,\lambda}$ holds when `residuals == 0` and $L_p s_j \ge 10^{-6}$, **except**:
     - `inv_softplus` clamped at `1e-6` (`splat-lod.wgsl:51`, vs `1e-9` in `writer.ts`), creating flux on faint splats;
     - `SplatResidual` on `parent_global_index` was ignored by `splat-lod.wgsl` while `tile-cull-count.wgsl:239` indexed `residuals[n_base + slot]` on transient cache slots;
     - `micro_detail` multiplied by $1.08^l$ crossed the `detail > 1.2` super-ellipsoid branch (`tile-radiative-raster.wgsl:490`).
   - **2nd Moment ($\boldsymbol{\Sigma}_p = \sum s_j [\boldsymbol{\Sigma}_j + \Delta\boldsymbol{\mu}_j\Delta\boldsymbol{\mu}_j^\top]$)**:
     - Violated whenever Dirichlet weights $s_j$ are unequal (`c_var > 0`), because subtracting `mean_shift` leaves $\sum s_j (\mathbf{u}_j - \bar{\mathbf{u}})(\mathbf{u}_j - \bar{\mathbf{u}})^\top = \mathbf{I}_3 - \bar{\mathbf{u}}\bar{\mathbf{u}}^\top + \text{off-diag}(\bar{\mathbf{u}}) \neq \mathbf{I}_3$, shrinking diagonal variance by up to $12\%$ and injecting off-diagonal shear.
     - Violated on `ARCHETYPE_FRACTAL_DUST` by uncompensated local-Z `yaw_jit` mixing major-axis variance $s_x^2 \sin^2\theta$ into minor axis $s_y^2$ ($+18\%$ transverse fattening per split).
     - Violated below `min_s3 = 0.008` scale clamp (`renderer.ts:1275`).

2. **System 2 (`CameraStarfieldRefiner`: `camera-starfield.ts` + Cluster/SBF Handoffs)**:
   - **L0 `baseStars`**: Exactly budgeted in $r$-band (`resolvedFrac` carved from `macroStellarLum`).
   - **`L1..L15` Clipmap Octree**:
     - Purely additive on top of L0 diffuse splats, with `levelLumScale` decaying as $\sim 3.04^{-l}$ while cell volume shrinks as $8^{-l}$ (so 3D stellar number & luminosity density diverged at deep parsec levels $l \ge 9$, spawning ~100 stars inside a $0.17\text{ pc}$ cell where real Galactic density $0.14\text{ pc}^{-3}$ has $\lambda \ll 1$!).
     - `anchorTargetStars` ignored `anc.lum1e6Lsun` (under-replacing faded L0 Globular Clusters by $>99\%$), double-counted `anc.kind === 2` H II anchors (whose L0 `HII_NEBULA` has no `unres_fade`), assigned fake young FSPS SSP ages (`7.55..8.33`) to old GC BHB/BSS stars ($>50\times$ FUV excess), and dropped young OB `f_neb`.
     - `this.cellCache` (`Map`) probed the first 8 *insertion-ordered* entries rather than LRU order, repeatedly evicting hot early cells.

### 1.2 Fuzzed Mathematical Traps & Proposed Upgrades

1. **Trap 1 (Nonlinear FSPS `BandLutBuffer` Manifold vs Age Perturbation)**:
   - Because $\boldsymbol{\Phi}(\text{age}, Z) \in \mathbb{R}_+^{27}$ has $\partial^2 \Phi_{\text{FUV}} / \partial (\log\text{age})^2 \gg 0$, arbitrary zero-mean age perturbations on children violate $\sum L_{i,\lambda} = L_{p,\lambda}$ via Jensen's inequality.
   - **Implementation and follow-up**: The four-child spatial split preserves the parent spectral coordinates and microstructure parameter and uses a small-argument series in shader softplus and its inverse. Forwarding the parent residual into its children is proposed and still needs implementation.
2. **Trap 2 (Closed-Form Weighted Haar-Tetrahedral Basis in Whitened Parent Space — 12 FLOPs, Exact 1st & 2nd Moments for Any $\mathbf{w} \in \Delta^3$)**:
   - In whitened parent coordinates ($\boldsymbol{\Sigma}_p = \mathbf{F}_p \mathbf{F}_p^\top$, $\mathbf{F}_p = \mathbf{R}_p \operatorname{diag}(\mathbf{s}_p)$), define for any positive weights $(w_0, w_1, w_2, w_3)$ with $\sum w_j = 1$, $w_{01} = w_0 + w_1$, $w_{23} = w_2 + w_3$:
     $$\mathbf{v}^{(1)} = \left(+\sqrt{\tfrac{w_{23}}{w_{01}}}, +\sqrt{\tfrac{w_{23}}{w_{01}}}, -\sqrt{\tfrac{w_{01}}{w_{23}}}, -\sqrt{\tfrac{w_{01}}{w_{23}}}\right),$$
     $$\mathbf{v}^{(2)} = \left(+\sqrt{\tfrac{w_1}{w_0 w_{01}}}, -\sqrt{\tfrac{w_0}{w_1 w_{01}}}, +\sqrt{\tfrac{w_3}{w_2 w_{23}}}, -\sqrt{\tfrac{w_2}{w_3 w_{23}}}\right), \quad \mathbf{v}^{(3)} = \left(+\sqrt{\tfrac{w_1}{w_0 w_{01}}}, -\sqrt{\tfrac{w_0}{w_1 w_{01}}}, -\sqrt{\tfrac{w_3}{w_2 w_{23}}}, +\sqrt{\tfrac{w_2}{w_3 w_{23}}}\right).$$
   - The basis satisfies $\sum_j w_j v_j^{(a)} = 0$ and $\sum_j w_j v_j^{(a)}v_j^{(b)} = \delta_{ab}$. Set $\mathbf{u}_j = (v_j^{(1)}, (v_j^{(2)}+v_j^{(3)})/\sqrt{2}, (v_j^{(2)}-v_j^{(3)})/\sqrt{2})$ to recover the previous tetrahedral orientation at equal weights. Scaling the offsets by $\operatorname{diag}(\sqrt{\boldsymbol{\eta}})$ in whitened parent coordinates leaves $\mathbf{s}_j = \sqrt{\mathbf{1} - \boldsymbol{\eta}} \odot \mathbf{s}_p$ as the within-child contribution. The WebGPU synthesizer, TypeScript cache mirror and Python hierarchy use this construction and keep the parent axes for anisotropic dust. This preserves intrinsic luminosity and spatial moments through the split. Angle-dependent effective transmission still needs a separate closure.
3. **Trap 3 (Subgrid Clumpy Dust Radiative Transfer Closure — Witt & Gordon 2000 / Mega-Grain Gamma-LogNormal Approximation)**:
   - As `log2_diam_px` grows and explicit 3D turbulence octaves (`w_mid, w_hi, w_ultra, w_parsec`) turn on, unresolved subgrid variance $\nu_{\text{sub}}(\text{diam\_px})$ decays smoothly to $0$:
     $$\tau_{\text{eff}}(\lambda) = \frac{\ln\!\big(1 + \nu_{\text{sub}}(\text{diam\_px})\,k_\lambda\,\tau_V\big)}{\nu_{\text{sub}}(\text{diam\_px})},$$
     stabilizing linear multi-band transmittance $\langle e^{-\tau_\lambda}\rangle$ across zoom transitions while reproducing physical clumpy attenuation-curve greying at coarse resolution, and evaluating intra-cloud `powder`/`core_shield` on unfaded physical $\tau_V$.
4. **Trap 4 (Physical Volume-Consistent Octree & Cluster Anchor Flux Coupling at $>60\text{ FPS}$)**:
   - Couple `anchorTargetStars` directly to `anc.lum1e6Lsun` (`kind === 0` GC and `kind === 1` OB only; exclude `kind === 2` H II!), matching `unres_fade` on `ARCHETYPE_STAR_CLUSTER`, preserving OB `f_neb`, and keeping old GC BHB stars out of young-IMF FUV explosions.
   - Bound deep-parsec ($l \ge 8$) octree star counts by physical 3D stellar volume density $\lambda_{\text{phys}} \propto \rho_\star c_l^3$ so $0.17\text{ pc}$ interstellar cells never exceed physical parsec star density or blow up GPU overdraw, fade SBF grain smoothly as discrete 3D bulge stars resolve, and fix true $O(1)$ `Map` LRU eviction.

---

## 2. Part II — Merger Simulation Diagnostics, JSPAM Validation & $t = 0$ Concentric Winding Root-Cause Analysis

### 2.1 Root Causes of the $t = 0$ Tightly Wound Concentric Bands & Merger Instabilities

1. **Root Cause 1 (Active at $t_{\text{sim}} = 0.000$): `GAS_NR = 10` Discrete 1D Concentric Gas Rings (`merger-sim.ts:17, 1057-1091`)**:
   - All 4,600 dust splats, 100% of H II nebulae, 100% of young OB clusters, and 38% of base resolved stars in mergers were interpolated strictly along 1D chords of **10 unjittered concentric circles** (`R = [0.22, 0.73, 1.33, 1.97, 2.66, 3.38, 4.14, ...] r_d`) with transverse width `sy ~ 0.018 * sc` ($12\times$ narrower than inter-ring spacing $\Delta R \approx 0.24 * sc$), stamping **6–7 literal concentric bullseye circles** across the visible disc at $t = 0$!
2. **Root Cause 2 (Active at $t_{\text{sim}} = 0.000$): Over-Wound `110x` Logarithmic Sheet Spiral & Ignored `params.pitchDeg` (`merger-sim.ts:630, 949-971`)**:
   - Stellar sheets evaluated $\ln(R / 0.28 r_d) / p$ all the way down to $r_{\min} = 0.06 r_d$ ($r_{\max}/r_{\min} = 110.1$, $\Delta\ln R = 4.70$, ignoring `params.pitchDeg`), creating $2.0\text{–}2.8$ turns/arm ($4\text{–}8$ radial crossings) at $t = 0$ vs $1.13$ turns in isolated spirals.
3. **Root Cause 3 (Active for $t_{\text{sim}} > 0$, Including Pre-Pericentre `mStage <= 0` Where $t_0 \approx 3.4$ Has Already Elapsed!): Material Differential Winding + Fixed-Index Quad Chord Collapse (`merger-sim.ts:381-495, 756, 1002`)**:
   - `armWeight` was frozen onto material particles at $t = 0$ and wound up by differential rotation $[\Omega(R_{\text{in}}) - \Omega(R_{\text{out}})]\,t / (2\pi)$ into **$6\text{–}19+$ concentric bands before 1st pericentre**!
   - Fixed radial quad edges `(ir, ip) -> (ir+1, ip)` sheared by $\Delta\theta > \pi$ while still passing `lenR < tearLimit (1.95)`, drawing straight chords **through the galaxy nucleus** ($r(u=0.5) \to 0.05$) and creating alternating evacuated gaps and $1.75\times$ caustic rings.
4. **Root Cause 4 (Scrubbing & Covariance Defects)**:
   - Cartesian linear snapshot interpolation collapsed inner circular orbits ($\Delta\theta_{\text{snap}} \sim 90^\circ\text{–}300^\circ$) by $\cos(\Delta\theta/2)$ halfway between snapshots.
   - Coordinate-edge lengths `(lU, lV)` instead of closed-form **2D Jacobian metric SVD** ($G = J^\top J$) inflated strongly sheared ribbons into fat circular blobs and flipped orientations at $l_u = l_v$.
   - `wLum = pt.torn ? 0.0 : pt.causticBoost` deleted stripped outer-tail mass and double-counted volume-normalized 3D Gaussian density, while `procedural.ts:781` dimmed old bulges/tails by $25\text{–}30\%$ during starburst surges.

### 2.2 Vetted Architectural Solution (Combining JSPAM Orbital Fidelity + Progenitor Equivalence + Bounded K-S Gas Physics)

1. **Stateless Fixed-Horizon Trajectory + Cubic Hermite `(pos, vel)` Snapshot Interpolation**:
   - Remove `mStage` from `cacheKey`; store core-relative velocity `(dvx, dvy, dvz)` in `tanSnaps` (zero extra memory, exact $v(t=0)$ from `cInit`), and evaluate **cubic Hermite interpolation** across sub-snapshot `alpha`, cutting circular-orbit radial error from $\sim 50\%$ to $< 0.2\%$ with $C^1$ scrubbing continuity.
   - Support `mergerMassRatio === 0` (`q = 0`) cleanly as an exact isolated single-galaxy dynamical equilibrium mode, sync `pairRadialAccelMag` with `satHaloShare(t)`, use position-weighted indirect tidal reconciliation (satisfying the Equivalence Principle for co-spatial stars!), and add inner-core/pericentre substepping.
2. **Azimuthal-Bracket Quad Remeshing + Closed-Form 2D Metric SVD + Zero Tail-Mass Deletion**:
   - Remap quad partner `ip1` on ring `ir + 1` in bound disc regions so $|\Delta\phi| \le \pi / n_\Phi$, interpolate in cylindrical disc coordinates $(R, \phi, z')$ blended by smooth $w_{\text{tidal}} = \operatorname{smoothstep}(1.20, 1.70, \text{stretch})$ into 3D Cartesian ribbons, compute `(sx, sy, tangent)` via exact closed-form 2D SVD of $J^\top J$, and preserve $100\%$ of Lagrangian quad mass (`wLum` never zeroed on `torn` outer tails!).
3. **Lin–Shu Pattern Speed $\Omega_{p,g}$ & Shared `GalaxyStructureContext` in Bound Discs ($t = 0$ Progenitor Equivalence) + 2D Continuous Gas-Sheet Shocks**:
   - Build per-progenitor `galCtxs[g]` (`buildGalaxyStructureContext` respecting `pitchDeg`, `arms`, `bar`, `armStrength`, `flocc`), rotating at rigid corotation pattern speed $\Omega_{p,g}$ where $w_{\text{tidal}} \to 0$ and handing off smoothly to material tidal ribbons where $w_{\text{tidal}} \to 1$.
   - Replace 1D `GAS_NR = 10` circles with **radially jittered / 2D-interpolated gas sheets** + `0.24 h_R` spatial hash + causal radial-inflow & depletable Kennicutt–Schmidt starburst surge $\Delta L_{\text{burst}}(t)$ (keeping old-stellar $L_{r,\text{old}}$ invariant!), while bound-disc dust & Soneira-Peebles H II/OB complexes evaluate `galCtxs[g]` directly at $(1 - f_{\text{shock}})$ (`100%` at $t = 0$!).
