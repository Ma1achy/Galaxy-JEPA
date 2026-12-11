# EXP-0150 · Compact intrinsic budget for a positive H II profile

Iteration 16 DEV CPU design checkpoint. Builds on the ordinary textured H II branch from the EXP-0125 CPU emulation and the exact sign interventions from EXP-0120 and EXP-0121. Uses pinned synthetic sources, the local texture bake and the signed EXP-0148 summary. No GPU use, production edit or HOLDOUT access.

## Why the repair needs a budget

At ordinary packed microdetail 1.3203125 the raw H II mix extrapolates. EXP-0120 established the negative direct term in the textured branch and preserved optical depth, transmission and overdraw in the traced sector; EXP-0121 established the related non-textured parity defect. EXP-0148 found that direct H II contributes 25.98–27.64% of the signed full F657N image and 2.01–2.12% of F814W. Negative direct H II has absolute mass equal to 0.270–0.392% and 0.0206–0.0304% of the full-frame flux in the two bands, respectively. Negative-pixel footprints overlap by 97.0–98.1%. The signed-pair contact sheet shows matching dark sign patches on the same filament structures. These measured negative-pixel sums are not source luminosity budgets: positive and negative ray contributions can already cancel by the time a pixel is recorded.

A frame or display clamp cannot restore emitted energy. A local negative-only floor preserves valid source samples before normalization, but increases their algebraic total. EXP-0120's original floor increased native whole-scene F657N at 5×/48× by 4.90%/11.67%; limiting the blend detail to one also changes previously valid samples and increased those native scenes more. Preserve both as measured experiments. Prior low-node ray sampling and coarse direct-volume representations have separately missed their screens. This experiment neither reruns nor promotes them.

## Compact source-local factorization

Let $g(\mathbf{u})$ be the existing signed shell and wisp factor and $g_+(\mathbf{u})=\max(g(\mathbf{u}),0)$. The original local ionization calculation supplies weights $w_-$ and $w_+$ with the same stratification amplitude, 0.85. With inner and outer spectral tints $a_b$ and $c_b$ in band $b$, the local tint is

$$
t_b(\mathbf{u}) = 1 + (a_b - 1)w_-(\mathbf{u}) + (c_b - 1)w_+(\mathbf{u}).
$$

Use the same normalized truncated Gaussian measure $G$ and fixed support $\lVert\mathbf{u}\rVert^2 \le 11.2$ as EXP-0125. Integrate the three quantities $g_+$, $g_+ w_-$ and $g_+ w_+$ under $G$ to obtain $m^+$. Integrate their signed counterparts to obtain $m^{\mathrm{s}}$ for the legacy comparison. Define $Z_b(m)=m_0+(a_b-1)m_-+(c_b-1)m_+$.

| Target | Multiplier relative to the existing spectral source amplitude | Interpretation |
|---|---|---|
| Assigned packed source amplitude | $g_+ t_b/Z_b(m^+)$ | Unit intrinsic shape closure against the stored model spectrum |
| Legacy signed intrinsic-volume integral | $g_+ t_b Z_b(m^{\mathrm{s}})/Z_b(m^+)$ | Positivity with the historical brightness target for a positive integrated stock value |

The latter does not claim that the signed legacy value constitutes physical recombination luminosity. The native pack's band target includes continuum and blended nebular emission. A physically calibrated Hα line still needs independent absorbed-ionizing-photon and recombination accounting. The normalization touches only intrinsic direct emission. The shell's separate optical-depth factor, foreground transmission, in-scattering, self-attenuation factors and admission inputs remain conceptually unchanged. Valid raw positive gains stay exactly equal to stock before the explicitly recorded budget scale. After scaling, they generally change by that band factor.

The compact fixed-profile record is three float32 coefficients (12 bytes); the optional legacy comparison adds a signed copy (24 bytes total). The target expansion uses a small band affine combination and no extra texture taps or ray samples. It still requires stable source ownership and exact profile semantics. The camera-dependent shader profile and floor-specific signed transport are not repaired by the moment factorization itself.

## Numerical witness

Eight real packed phases include the three EXP-0125 roots and five repeatably selected phases from the same verified seed-628 packed macro buffer. Four phases are reserved from the shared phase-table fit. The six profile anchors are 3.75, 4.75, 5.75, 6.75, 8.0 and 9.25, with five explicitly held midpoint profile values. These labels select dimensionless structure. They are not parsed native camera zoom or units. Six effective wavelength values include F657N and F814W as the primary screen pair. Compare direct band integration with the moment expansion, while keeping exactly the same shape, opacity and underlying texture.

For the local volume measure, use independent scrambled quasi-Monte Carlo calibration and validation. The first full run samples the sphere uniformly with Gaussian weighting. It catches a worst 3.256% independent nominal discrepancy, and is retained as sphere-uniform.json. Sampling from the exact truncated Gaussian radial CDF materially reduces this numerical error. The main calibration uses $2^{17}$ points and independent validation $2^{18}$. The two slightly failing fixed-profile rows are retained and targeted using independent $2^{19}$ and $2^{20}$ scrambles. The same-sample affine tint expansion agrees with direct six-wavelength integration within $2.4 \times 10^{-14}$. Float32 coefficient quantization is included in the reported policy tests.

| Compact approach | Worst independent F657N/F814W volume error | Status |
|---|---:|---|
| Per-root, exact fixed profile, three positive moments | 1.084% before targeted refinement | 86/88 initially within 1%; misses 1.084% and 1.029% reduce to 0.426% and 0.454% in the independent targeted refinement |
| Shared phase-averaged table, held roots | 5.099% | Fails 1% |
| Six per-root profile-knot interpolation of positive moments, off-anchor | 3.330% | Fails 1% |
| Single gain aligned at F814W | 12.761% | Fails 1% |
| Legacy signed compatibility, fixed profile and six moments | 0.144% | All 88 within 1%; held off-anchor profiles with their own exact moments give 0.120% |
| Six profile-knot interpolation of legacy and positive moments, held profiles | 1.472% | Fails 1% |

Calibration CPU replay took 43.58 seconds wall (38.18 user and 5.10 system CPU seconds); held midpoint comparison 4.41 seconds wall; targeted refinement 4.86 seconds wall. The calibration report replay was byte-identical. These are offline CPU witness costs, not GPU throughput or an expected runtime table build.

## Support and midpoint limits

On 20 held root/profile cases, at fixed chosen 1/2 display-mode taper forms and four local viewing directions, retaining the current midpoint approximation remains the limiting factor. These are continuous local projected integrations with modeled support endpoints; they omit the native viewport, admission and attenuation.

| Held midpoint measurement | F657N range | F814W range |
|---|---:|---:|
| Legacy-styled repair divided by corresponding signed stock midpoint output | 0.902–1.212 | 0.896–1.226 |
| Nominal repair divided by its own assigned source amplitude | 0.668–1.679 | 0.665–1.673 |
| Nominal repair divided by signed stock midpoint output | 1.808–3.112 | 1.823–3.533 |

The two targets are materially different in emergent images. A volume-normalized field can conserve emitted spectral shape and still violate the current camera approximation's photometry. A six-knot persistence proposal is not justified by this evidence. This result supports a root-specific fixed-profile compatibility diagnostic in native transport, without authorizing a whole-scene gain change or image clamp. A later physical retargeting requires a controlled, independent improvement to transport projection and calibration.

## Bounded native follow-up

1. Reuse the EXP-0120 exact recorded seed-628 scene, 5× and 48× literal camera anchors, and its preselected rays. Verify source packing, raw readback and full-frame disabled and restored hashes. Select exactly one trace-verified ordinary H II slot such as 3106 or 3128 where the old test measured signed direct terms. Read the actual stable phase and packed profile-size class at each anchor. If the half-detail, packed slot or actual phase differs from the archived records, stop. Confirm the selected source produces both a negative and an already-valid positive direct sample.
2. Record the precise effective texture profile seen by each selected intervention. The ordinary volumetric branch can replace a root's profile by the 5.4 fallback for faint footprint pixels; the main value is the packed (1/16)-quantized projected log diameter. Supply a named finite table with a separate calibration for each exact profile used. Do not interpolate by camera zoom or calibrate from viewport totals. Version the record by root identity, shader/texture hash, exact support and profile. Use refine.py to compute and validate the fixed coefficients. Archive the independently validated error per profile.
3. In the isolated direct H II accumulation path, keep X as unmodified full output and split direct selected emission from every other contributor with exact signed closure. Test the negative-only floor first as a comparison. A separate arm multiplies the positive shape by the compatible per-band source factor. Do not multiply the projected flux used by culling, the scattering source term, optical depth, transmission, or detector result. Use triplicated F657N or F814W separately when native visibility can otherwise use a different companion band's transmission.
4. Require strict signed (L_1) additivity ≤2×10⁻⁶ of full flux, exact retained source/slot lists, exact disabled/restored X, and zero bit changes in sampled optical depth, transmission and overdraw. Positive stock direct samples must be unchanged in the floor arm and differ only by their explicit scale in the compatibility arm; treated negative direct samples must become exactly zero before transfer. Compare full signed delta, isolated flux aperture profiles and matched crops. Record emergent photometric and color deltas separately from the intrinsic held ≤1% criterion. If those differences exceed the existing scientific tolerances or show major aperture/view dependence, retain the result as diagnostic. The nominal source-amplitude arm needs justified independent physical and projection closure before any wider experiment.

## Replay

Use Python 3.11.8 with NumPy 2.4.6 and SciPy 1.16.3. Copy the shared emulation, inputs and pinned source hashes from [EXP-0125](../EXP-0125/). Copy [EXP-0148 summary.json](../EXP-0148/summary.json) as `exp0148-summary.json`. Verify the inputs with `shasum -a 256 -c reference-files.sha256`. The derived turbulence cache remains in the ignored `positive_hii_moment_budget` archive. The scoped helper can provide concrete f32 coefficients when slot, stable phase and exact effective sizes are available.

```sh
shasum -a 256 -c manifest.sha256
OPENBLAS_NUM_THREADS=1 python moments.py > uniform-replay.json
OPENBLAS_NUM_THREADS=1 python moments.py --importance-gaussian > report-replay.json
cmp report.json report-replay.json
OPENBLAS_NUM_THREADS=1 python midpoint.py report.json turbulence.npy > midpoint-replay.json
OPENBLAS_NUM_THREADS=1 python refine.py > refined-replay.json
python refine.py --slot 3106 --phase-seed "$VERIFIED_PHASE_SEED" --profile 5.4 --profile "$EXACT_EFFECTIVE_PROFILE"
```
