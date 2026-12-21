# The Observable Dimensionality of Galaxies — Vetted & Improved Mathematical and Experimental Plan (Workstream H)

**Objective:** Derive independent physical, informational, and symmetry-constrained predictions for the dimensionality and harmonic structure of galaxy representations *without* calibrating to neural embeddings, test those predictions against real SDSS/DECaLS observations and nine independently trained encoders, and engineer a **Symmetry-Structured Equivariant Miniature Encoder (`Sym-LeJEPA`)** directly from the independently measured FITS multiplicities.

---

## 1. Executive Vetting: Seven Critical Refinements & New Theorems

### 1.1 Separating Coherent Galaxy Modes from Foreground-Star / HII Shot Clumps in FITS Harmonics (Fixing Section 10)
- **The Trap:** In real SDSS cutouts ($r \le 2.5\,R_{\mathrm{petro}}$), a single bright Milky Way foreground star or compact off-centre HII knot at $(r_0, \phi_0)$ has signal-to-detector-noise $\gg 50$ across *every* angular harmonic $m = 0, 1, \dots, 20$. Solving $S_{m,\mathrm{signal}} v = \lambda N_{m,\mathrm{detector}} v$ naively against raw pixel photon/sky noise yields $d_{\mathrm{harmonic}} > 200$, counting random star positions rather than galaxy morphology. Furthermore, integrating at fixed pixel radii mixes *apparent angular scale* into every radial profile mode.
- **Our Improvement:**
  1. **Scale-Normalised Petrosian Coordinates:** Extract $c_{m,b}(\xi)$ on dimensionless radial annuli $\xi = r / R_{\mathrm{petro}} \in [0.05, 2.2]$ (recording $\log R_{\mathrm{petro}}$ as a single $m=0$ scale scalar), testing convergence across $N_r \in \{16, 24, 32\}$ and $m \in [0, 12]$.
  2. **Three-Level Generalized Eigenvalue Hierarchy:**
     - *Level 1 (Raw Pixel-Detectable Modes):* $S_{m,\mathrm{signal}} v = \lambda N_{m,\mathrm{sky+Poisson}} v$, where heteroscedastic $N_m$ is propagated per galaxy from its outer sky annulus ($r > 2.2\,R_{\mathrm{petro}}$) + Poisson photon variance.
     - *Level 2 (Radially Coherent Galaxy Modes):* Replace raw pixel noise with radial-phase-scrambled clump covariance $N_m^{\mathrm{clump}}$ (filtering out delta-like point stars coherent over $< 1.2\,\mathrm{FWHM}$ while preserving bars, discs, and logarithmic spirals coherent across radial scales).
     - *Level 3 (Morphology-Relevant Canonical Harmonics):* Canonical modes of $\mathbf{c}_m$ with non-zero out-of-sample predictive power on physical/morphological observables.

### 1.2 Closing the Nonlinear Invariance Loophole: The Quotient / Bispectrum Dimension Theorem (Improving Sections 4 & 11)
- **The Puzzle Revealed by Workstream G (`ext_workstream_g.json`):** When we tested 16-angle rotations on real FITS cutouts, contrastive **MoCo-v3** recovered **`10 V₀ ⊕ 1 V₁ ⊕ 2 V₂` ($10 + 2 + 4 = 16$)**, whereas view-invariant **LeJEPA** concentrated `14.2` of its `16` dimensions into $m = 0$ scalars and `1.5` dimensions into $m = 4$! Why?
  1. LeJEPA's $D_4$ ($90^\circ$-rotation) multi-view MSE explicitly penalises $e^{im\pi/2} \ne 1$ ($m \equiv 1, 2, 3 \pmod 4$) while leaving $m \equiv 0 \pmod 4$ ($m = 0$ and $m = 4$) unpenalised.
  2. **The Quotient Manifold Theorem for Multiple Multipoles:** Suppose a galaxy carries $K = \sum_{m>0} n_m$ active planar multipoles (e.g. outer disc $V_2$, inner bar $V_2$, two-arm spiral $V_2$, companion dipole $V_1$ = $8$ real coordinates). Quotienting out a **single global image rotation $\alpha \in SO(2)$** ($\dim SO(2) = 1$) reduces the manifold dimension by **at most $1$** ($\dim(\mathcal{M}/SO(2)) = \dim\mathcal{M} - 1 = 7$), *not* by $K$! All **relative inter-component phases** — bar-to-disc misalignment $\phi_{\mathrm{bar}} - \phi_{\mathrm{disc}}$ (distinguishing intrinsic bar elongation from disc foreshortening), spiral-to-bar launch phase $\phi_{\mathrm{sp}} - \phi_{\mathrm{bar}}$, and companion-to-disc polar angle $\phi_{\mathrm{comp}} - \phi_{\mathrm{disc}}$ — become **$SO(2)$-invariant bispectrum scalars ($V_0$)** ($\cos 2(\phi_b - \phi_d), \sin 2(\phi_b - \phi_d)$). Thus *both* an $SO(2)$-equivariant network (MoCo-v3) and an $SO(2)$-invariant network (LeJEPA) require essentially the same latent dimension ($d$ vs $d - 1$)!

### 1.3 Marchenko–Pastur Noise Floor & Functional De-Duplication in Catalogue Rank (Fixing Section 5.1)
- **The Trap:** Normalising $p$ noisy measurements by their error bars ($\tilde{Y} = Y C_Y^{-1/2}$) gives every pure-noise column unit variance ($1.0$), and including algebraic transforms of one observable (e.g. both $q = b/a$ and $\cos i = \sqrt{(q^2 - q_0^2)/(1 - q_0^2)}$, or both $C$ and Gini) inflates linear SVD rank via Taylor curvature ($[q, q^2, q^3]$).
- **Our Improvement:** Enforce functional de-duplication (at most one observable per physical measurement definition, representing periodic angles via $(\cos m\phi, \sin m\phi)$ weighted by amplitude SNR), apply heteroscedastic per-galaxy uncertainty weighting, and subtract the exact **Marchenko–Pastur noise edge** $\sigma_{\mathrm{MP}+}^2 = (1 + \sqrt{p/N})^2$ before computing Eckart–Young tolerance curves $d_{\min}(\varepsilon)$ and Heteroscedastic Factor Analysis rank.

### 1.4 Exact Zero-Bias Fisher Retention via Projection Geometry (Fixing Section 12.1)
- **The Trap:** Estimating $\mathcal{F}_z \approx \hat{J}_z^\top \hat{C}_z^{-1} \hat{J}_z$ from finite Monte-Carlo noise draws in $D = 384$ suffers severe Wishart inverse inflation ($\mathbb{E}[\hat{C}_z^{-1}] = \frac{M-1}{M-D-2} C_z^{-1}$), which can artificially produce $\hat{\eta}(v) > 1$ (violating the Data-Processing Inequality $\mathcal{F}_z \preceq \mathcal{F}_x$).
- **Our Exact Formula:** Because both the forward model $F(\boldsymbol\theta)$ and neural encoder $E(x)$ are differentiable in PyTorch, local Gaussian noise propagation $\delta z = J_E(F(\boldsymbol\theta))\,\epsilon$ ($\epsilon \sim \mathcal{N}(0, C_x)$) yields:
  $$\mathcal{F}_z(\boldsymbol\theta) = \tilde{J}_F^\top \underbrace{\tilde{J}_E^\top (\tilde{J}_E \tilde{J}_E^\top + \delta I)^{-1} \tilde{J}_E}_{P_{\mathrm{row}(\tilde{J}_E)}} \tilde{J}_F \;\preceq\; \tilde{J}_F^\top \tilde{J}_F = \mathcal{F}_x(\boldsymbol\theta), \qquad \tilde{J}_F = C_x^{-1/2} J_F,\;\;\tilde{J}_E = J_E C_x^{1/2}.$$
  Since $0 \preceq P_{\mathrm{row}(\tilde{J}_E)} \preceq I$, information retention $\eta(v) = \frac{v^\top \mathcal{F}_z v}{v^\top \mathcal{F}_x v} \in [0, 1]$ is **guaranteed by construction** with zero Wishart bias, validated alongside finite-$\sigma$ Monte-Carlo perturbations in low-$d$ (`Core-16` / bottleneck) spaces.

### 1.5 Oblate Disc Thickness ($q_0 = 0.20$) & Line-of-Sight Azimuthal Attenuation $d_{\mathrm{eff}}(i)$ (Improving Sections 7.2 & 9)
- Include oblate intrinsic disc thickness $q^2 = q_0^2 + (1 - q_0^2)\cos^2 i$ ($q_0 = 0.20$) and chord projection damping of non-axisymmetric disc perturbations + midplane optical depth $\tau_b / \cos i$, computing $d_{\mathrm{eff}}(i)$ continuously across $i \in [0^\circ, 86^\circ]$ to compare directly against empirical neural local intrinsic dimension $d_{\mathrm{int}}(i)$.

### 1.6 Pullback Multi-View Equivariant Objective for `Sym-LeJEPA` (Improving Section 13)
- Pure rotation equivariance $\|E(R_\alpha x) - \rho(\alpha)E(x)\|^2$ without view invariance lets $V_0$ scalars memorize sky noise, while naive view invariance kills $V_m$ ($m \ge 1$) phases.
- **Our Objective (`Sym-LeJEPA`):** For two augmented views $T_{\alpha_1, \xi_1}(x)$ and $T_{\alpha_2, \xi_2}(x)$ (each with known rotation $\alpha_v$, reflection parity $p_v \in \{\pm 1\}$, photometric jitter, and sky noise $\xi_v$), align both views by pulling back along the structured group representation $\rho(g_v)^{-1}$ on $Z = V_{0^+}^{\oplus n_{0^+}} \oplus V_{0^-}^{\oplus n_{0^-}} \oplus \bigoplus_{m \ge 1} V_m^{\oplus n_m}$:
  $$\mathcal{L}_{\mathrm{Sym-LeJEPA}} = (1 - \lambda)\left\|\rho(g_1)^{-1} E(T_{g_1,\xi_1}(x)) - \rho(g_2)^{-1} E(T_{g_2,\xi_2}(x))\right\|_2^2 + \lambda\,\mathrm{SIGReg}(E(T_{g_1,\xi_1}(x))).$$
  Because isotropic 2-D Gaussians on $\mathbb{C} \cong \mathbb{R}^2$ commute with $O(2)$ rotations, `SIGReg` prevents collapse while preserving exact spin-$m$ equivariance!

### 1.7 Frozen Degradation vs. From-Scratch Retraining Across Four Observational Universes (Section 14 / Exp 10)
- Freeze the analytical Fisher & FITS-harmonic predictions $d_{\mathrm{obs}}(u)$ *first* across four observational universes (`Shallow 1-Band 2.8" PSF`, `SDSS 1-Band Greyscale`, `SDSS 3-Band gri`, and `Deep High-SNR Multi-Band`), then compare **both** frozen-encoder rank and **independently retrained from-scratch encoder rank** $d_{\mathrm{neural}}(u)$ against $d_{\mathrm{obs}}(u)$.

---

## 2. Concrete Execution Plan (`Workstream H`, Integrated into the Unified Write-Up)

| Script / Stage | Experiments Covered | Compute Cost |
|---|---|---|
| `H1` (`FITS Polar Harmonics`) | Exp 2: Petrosian-scaled $c_{m,b}(\xi)$ ($m=0..12$, $N_r \in \{16,24,32\}$), sky+Poisson $N_m$ vs clump-scrambled $N_m^{\mathrm{clump}}$, generalized eigenvalues $S_{m,\mathrm{sig}} v = \lambda N_m v$, $d_{\mathrm{harmonic}} = n_0 + 2\sum n_m$ | ~35s CPU |
| `H2` (`Noise-Aware Catalogue Rank`) | Exp 3: De-duplicated physical matrix $\tilde{Y} = Y C_Y^{-1/2}$, Marchenko–Pastur debiased Eckart–Young $d_{\min}(\varepsilon)$, Factor Analysis / PPCA rank + bootstrap CIs | ~15s CPU |
| `H3` (`Inclination Fisher & 36-Angle Neural Orbits`) | Exp 1, 4, 5, 6: Oblate $q_0=0.20$ $d_{\mathrm{eff}}(i)$ vs neural $d_{\mathrm{int}}(i)$; 36-angle ($10^\circ$) latent Fourier subspace ranks $n_m^{\mathrm{neural}}$ vs $n_m^{\mathrm{physical}}$, orthogonality & group homomorphism checks | ~75s CPU |
| `H4` (`Data-Processing Fisher Retention`) | Exp 7: Exact projection retention $\eta(v_k) = (v_k^\top \mathcal{F}_z v_k)/(v_k^\top \mathcal{F}_x v_k) \in [0,1]$ across Full-384, Core-16, Residual-368, MoCo-v3, MAE & Classical Harmonics | ~40s CPU |
| `H5` (`Sym-LeJEPA & 4-Universe Retraining`) | Exp 8, 9, 10: Train physically structured `Sym-LeJEPA` ($Z = \bigoplus V_m^{\oplus n_m}$ using H1's frozen multiplicities!) vs Unstructured Hard-Bottleneck LeJEPA; train 4 independent from-scratch encoders across the 4 observational universes to test $d_{\mathrm{neural}} \propto d_{\mathrm{obs}}$ | ~180s CPU |
