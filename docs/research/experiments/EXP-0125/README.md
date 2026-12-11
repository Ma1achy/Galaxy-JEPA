# EXP-0125 · Intrinsic normalization of a nonnegative H II structure

Iteration 16 DEV synthetic diagnostic. The source commit is in source-head.txt and the relevant pinned source objects are hashed in source-sha256.txt. This CPU-only experiment addresses the shape error exposed by EXP-0120, EXP-0121 and EXP-0123. It does not include astronomical images, protected data, GPU measurements, a production patch or a promotion decision.

## What the packed amplitude means

The procedure allocates H II a share of the macro optical luminosity, set by the generation parameters. Each selected root receives a nonnegative fraction proportional to its procedural weight. The writer encodes that optical amplitude through inverse softplus. On read, the culler recovers the amplitude and multiplies it by the age/metallicity interpolated continuum plus the weighted nebular template. The F657N channel includes both kinds of radiation. No per-root hydrogen recombination luminosity, gas capture probability or absorbed ionizing rate is supplied by that packing.

The geometry target is the assigned spectral vector before spatial modulation, attenuation or detector sampling. The culler derives its unattenuated band equivalent as $F_b=A_L(C_b+f_{\mathrm{neb}}N_b)$. The packed r-band amplitude $A_L$ is in units of $10^6$ solar r-band luminosities. The band terms $C_b$ and $N_b$ include the template response and distance/redshift factors. Physical Hα luminosity also requires source-owned ionizing rates, gas absorption, dust absorption, escape and an applicable recombination model. EXP-0073 and EXP-0075 document the reference photon ledger and SSP ionizing rate per r-band luminosity. The shape-normalization test uses the assigned spectral amplitude.

## Dimensional and geometric derivation

Write $\mathbf{x}=\mathbf{x}_c+A\mathbf{u}$, where $A$ maps dimensionless local coordinates into scene lengths. For unit view direction $\mathbf{d}$, the local nearest-point plane has a normal parallel to $A^{-1}\mathbf{d}$. Projection of its area into the detector plane has Jacobian $|\det A|\,\lVert A^{-1}\mathbf{d}\rVert$. The raster chord factor is $1/\lVert A^{-1}\mathbf{d}\rVert$ in scene lengths. Multiplying them gives the volume Jacobian $|\det A|$.

The raster culler stores $F_b c_{\mathrm{taper}}/(2\pi s_{\mathrm{base}}^2|\det A|)$ using pixel scale $s_{\mathrm{base}}$ and anti-aliased transform $A$. An unclipped flat Gaussian has integral $2\pi$ over the local nearest-point plane. With the ideal taper factor set to unity, the continuous detector sum is $F_b(s_{\mathrm{eff}}/s_{\mathrm{base}})^2$, with frame pixel scale $s_{\mathrm{eff}}$. The script checks this cancellation numerically for a non-diagonal transform.

With the renderer's taper and adaptive support $q_{\max}$, the flat-profile factor becomes

$$
\frac{c_{\mathrm{taper}}}{2}\int_0^{q_{\max}} e^{-q/2}T(q)\,dq.
$$

Here $T(q)$ is the shader's descending smoothstep taper. The factor spans 0.947–1.034 of ideal over the tested settings. Pixelization, culling, thin-shell approximations, antialiasing and foreground or near-plane truncation introduce additional departures. [WGSL smoothstep](https://www.w3.org/TR/WGSL/#smoothstep-builtin)

For assigned nonnegative spectral value $L_b$, define the local emitter as

$$
j_b(\mathbf{x})=\frac{L_b G(\mathbf{u})h_b(\mathbf{u})}{|\det A|\int G(\mathbf{v})h_b(\mathbf{v})\,d^3\mathbf{v}}.
$$

The witness uses $G(\mathbf{u})=\exp(-\lVert\mathbf{u}\rVert^2/2)\mathbf{1}_{\lVert\mathbf{u}\rVert^2\le 11.2}$ and takes $h_b$ as the floored H II gain times the local spectral-zone tint. The squared radius 11.2 is a fixed numerical support convention inspired by mode-2 support. Integrating along rays and across the projected plane recovers $L_b$ in every direction before attenuation. The two factors apply to fixed effective-wavelength proxies. For a continuous spectrum, wavelength-dependent normalization belongs upstream of the observing filter.

## Implementation and controls

- export-roots.mjs runs the verified pinned generator. It extracts three real macro H II phases, using the slot 3027 EXP-0121 witness in spiral 628 and the brightest packed H II roots in spiral 7 and barred 941. All selected packed detail words are 15688, which decode to 1.3203125. Packed scale is recorded for provenance. The geometry check uses its own explicit transform and the dimensionless quadrature is independent of packed scale.
- textured_cpu.py translates the pinned 128³ periodic curl-warped turbulence baker, stores quantized RGBA8 voxels, and evaluates the ordinary textured H II expression using wrapped trilinear interpolation. The CPU bake has raw voxel digest 2d5ae8db6cda60bc856799cf87921531c73612ea3f3380674dd845a26f3f80e1. CPU floating operations and software interpolation have not been compared with native f32 Metal output. The branch for detail above 1.6 and the untextured parity branch are outside this calibration.
- At explicitly held synthetic log₂ profile-scale labels 4, 6 and 9, calibrate only the spatial shape against the unit intrinsic ledger in each measured band. These labels trigger the same switches as shader log₂ projected diameter, but are independent test configurations. They are neither camera zoom labels nor physical parsecs. The existing projected midpoint comparison uses the source mode-1 and mode-2 taper, adopted $q_{\max}$ endpoints and outer fall-back scale rule. It omits viewport/admission and transport effects to isolate geometry.
- Independently integrate all local depths across four projected ray frames for each high-detail (scale 9) case. The original Cartesian product rule had 34 radial, 108 azimuthal and 46 line samples. Its first discrepancy from the initial volume rule was 4.54%, exceeding the 1.8% gate. Following refinement of the independent volume rule, the original ray rule still missed by up to 4.22%. Both the initial rule's outputs and the subsequent Sobol results are in report.json. The denser uniform-volume, ray-parameterized Sobol quadrature used $2^{19}$ points and fixed scramble seeds 43–46 without relaxing the ray gate.
- The final ray quadrature includes a deliberately manufactured foreground screen with baseline opacity plus a fixed multiple of the same PDR opacity term. It tests ordering of attenuation without changing its inputs, not the fidelity of the full native absorber. The reference evaluates transfer after intrinsic normalization and never uses transferred flux to set the normalization.

## Results and decision

| CPU witness | Result |
| --- | --- |
| Volume-rule refinement in floored shape means | Maximum relative change 1.437% |
| Fixed F657N shape factors over selected roots and scales | 1.769–2.289 |
| Fixed F814W shape factors over selected roots and scales | 1.772–2.500 |
| Intrinsic output of normalized, independent Sobol ray quadrature | 0.9947–1.0097 of assigned source integral |
| Post-screen output with the same fixed factors | 0.686–0.774 of assigned source integral |
| Normalized 3D profile evaluated by current projected-midpoint approximation | 0.747–1.476 of assigned source integral |

The positive field normalization is possible in the stated local volume. It does not close the existing midpoint renderer under view change. A per-view rescaling fitted to displayed intensities would compensate transport, support or projection errors, erasing useful physical diagnostics. Place a normalization alongside a stable physical emission field or conserved refinement, and test a true or controlled approximate line integral against this kind of reference. Validate the native texture and instrument response before extending the reference to production. The locked-scale experiment says nothing about how to make the currently camera-dependent $h_b$ match a physical hierarchy, or how much each spatial scale should contribute to younger-star and nebular budgets.

## Replay

Use a clean checkout at the pinned commit with the lockfile dependencies installed for export-roots.mjs. The numerical environment was macOS 27.0.1 arm64, Node 22.14.0, Python 3.11.8, NumPy 2.4.6 and SciPy 1.16.3. The figure was generated with Matplotlib 3.11.0. Set ROSSE_PINNED_WEB to the absolute web directory in that checkout, and run from this directory.

```sh
shasum -c manifest.sha256
node export-roots.mjs "$ROSSE_PINNED_WEB" > replay-roots.json
cmp root-inputs.json replay-roots.json
OPENBLAS_NUM_THREADS=1 python quadrature.py --texel-cache turbulence-replay.npy > replay-report.json
cmp report.json replay-report.json
MPLBACKEND=Agg python figure.py
```

The voxel cache is derived and excluded from the archived package. The report records its raw digest and coarse/fine relative errors for portability. Cross-platform comparisons should use numeric tolerances for the quadrature and treat differences in the baked CPU byte digest as an emulation provenance difference.

[Reference figure](intrinsic-ray-closure.png)
