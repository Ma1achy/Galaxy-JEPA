# EXP-0291 · Nested arcs in the Antennae analogue

**Decision: Diagnostic evidence of annular source sampling in one synthetic phase.** The lower component of EXP-0284 seed 4038, timeline 0, has repeated dark arcs at the inherited gas tracer radii in three actual native bands. The same masked light profile is bitwise unchanged by the archived held-selection intervention. Gas-derived dust placement is a plausible mechanism with direct packed-source support. These data do not apportion final intensity to attenuation, emission, material sampling or transport.

## Custody and method

- Reviewed the actual EXP-0284 `recovery-preview.png` and all five linear image stages, with SHA-256 verified against its result manifest. The data are from an inherited isolated synthetic source snapshot and literal fixed orthographic camera, not a matched real Antennae observation.
- An exact CPU replay regenerated the 13,563-macro catalogue and zero-packed residual buffer. SHA-256  `5e2df79901d52ddf48ee97bcdc94de6544fa1860f72764a3269c9fae57159d04` for full macro and `c30c5a72fff0922b2fcf9ca990654a99f92a7a75af95567bc81aafec64b0f8ec` for residual. The replay spectral LUT `64539b7e0b3ca1e963a6aec35223bf615e6a7f900d1706b2664c874cf69433c3` differs from native `112d72f150bb0342d45c591ee40bf79b720ad957f4aae7671a73a6f1a02533af`. Preserve that negative control. Macro geometry is byte-pinned. Spectral weights are source-based approximations and require a future native LUT and transfer/component readback for exact photometry.
- Pixel-centred lower host centre is (220.601, 404.559), with projected disc axis ratio 0.96586 from the inherited basis. Used 404 out of 720 angular samples with a valid interpolation footprint at every radius from 16 to 224 equivalent major-axis pixels. Five 45° sectors contain 53, 90, 90, 90 and 81 eligible samples. The other side of the galaxy is outside the image. Use the same mask and locally compare each ring centre (−1 to +1 px) to its ±5–9 px shoulders.
- Held tile selection changes 528, 525 and 523 detector pixels respectively in F814W, F657N and F555W. All five stages match exactly outside the union of tiles 41, 71 and 713. The selected repeat matches the selected frame everywhere. The masked stock and selected radial samples agree exactly. The result identifies the limited effect of this particular pressure intervention.
- Analytic identical-mask controls recover pure radial structure with zero accepted m=2 phase samples and recover a known winding with coherence above 0.999. The band fits use intercept, m=1 and m=2. A partially visible galaxy with asymmetric brightness can still yield a nonzero m=2 fit. The phase statistic is descriptive.

## Results

Each of the first six internal tracer radii is a trough in all five eligible sectors and all three exact bands. Each of the seven adjacent inter-ring midpoints is brighter than its own local shoulders in the median profile. The two outer tracer radii have mixed sector support. Detrended radial correlation among the three bands is 0.9730–0.9855.

| Gas radius (px) | F814W log contrast | F657N log contrast | F555W log contrast |
|---:|---:|---:|---:|
| 26.76 | −0.389 | −0.438 | −0.509 |
| 48.39 | −0.306 | −0.382 | −0.494 |
| 71.99 | −0.311 | −0.329 | −0.369 |
| 97.13 | −0.212 | −0.276 | −0.332 |
| 123.57 | −0.227 | −0.288 | −0.348 |
| 151.14 | −0.192 | −0.205 | −0.281 |

- The inherited gas radii are discrete by construction. The measured radial spread within each ring remains below 0.000043 projected-equivalent pixels. The exact geometry places 87.79% of the 819 selected dust macro centres within 3 px of one of those radii, or 88.18% by packed peak tau. The matching fractions are 88% of 25 H II centres, 85% of 40 cluster centres and 25.20% of 2,302 diffuse disc centres. These association counts use a lower-field crop and radial cut, and do not estimate observed flux fractions.
- The dust column proxy peaks at all eight tested radii, with detrended radial correlations of −0.600, −0.616 and −0.665 against the observed synthetic bands. The source-only disc proxy has positive correlations of 0.553, 0.460 and 0.437 and shows a weak, alternating sector-trough pattern. H II and cluster proxy log profiles hit their approximate sampling floor and are not robust phase or flux controls. The F657N native image mixes stellar, nebular and transfer contributions.
- Fixed inherited m=2 winding coherence is 0.489, 0.458 and 0.525. Held alternating-radius free slopes show higher coherence for F814W and F555W and weak coherence for F657N. Diffuse disc source proxy exhibits stronger log-winding coherence (0.743–0.750) than the dust proxy (0.155–0.161). The analytic controls and radial contrasts support coexisting arcs at locked radii and angular winding. The limited field and non-unique angular harmonics prevent a recovered physical pitch or full-ring diagnosis.

## Source hypothesis and next isolation

The exact `merger-sim.ts` initializes a 10×40 radius/azimuth gas lattice and applies azimuth-only arm nudges. At this frozen phase, its downstream gas segments use azimuthal neighbors at the same array radius. H II, fractal dust and the young star-cluster path place emitters or absorbers from those short segment chords and small jitters. The standard resonance, collisional and polar ring controls are all zero. Diffuse stellar merger sampling uses a bilinear two-dimensional Lagrangian sheet, with a later ordinary stellar ring path bypassed. These different source pathways offer a direct explanation for the strongly annular macro dust location and the weaker association of diffuse old light. The proxy omits LOD, source occlusion, nonlinear transfer, point-pool participation, substructure, and optics.

EXP-0076 found no repeatable annular ridge in the pinned non-merger candidate population and recovered known rings and spiral phases in manufactured controls. EXP-0079 found strongly coherent intrinsic arms in that other fixed comparison. EXP-0080 changed integrated flux by roughly 22–23% via raster extinction while shifting its blocked winding coherence by at most 0.003. They motivate distinguishing radial placement from phase, but do not diagnose the current interacting fixture. The pixel-space thresholds here do not transfer to their resolved M51 comparison.

The next causal discrimination can use a controlled scratch-only fixture with locked parent particles, narrow scope and exact native selection: compare gas-derived dust placement on the same-annulus chords against continuous within-cell radial sampling, preserving azimuth distribution, counts, mass/tau accounting, spectra and seed streams. First isolate the source consumer singly. Preserve separate native intrinsic/transfer outputs and multiple timelines, and compare masked radial contrasts, phase, off-arm statistics and terminal projections. Continuous placement is a candidate explanation to test, with real resolved support required to score an improvement.

## Replay

Run from this package with the existing NumPy, SciPy and Matplotlib runtime. The frame paths are the EXP-0284 raw quarantine-equivalent synthetic archive and remain outside the package.

```sh
python project_macro.py
python analyse.py /path/to/exp0284/capture-recovery
python figure.py /path/to/exp0284/capture-recovery
```

The packed macro, residual, LUT and capture metadata are included. To regenerate them, put the EXP-0284 exact inherited `web/src` alongside `capture.ts`, bundle it as Node CommonJS with the existing web toolchain's esbuild, and run the resulting bundle. Before replay set `EXP0284_EVIDENCE` to the archived `evidence/archived-render-state.json`. See `PROVENANCE.sha256` for original assets and inherited producers. No GPU launches, new data acquisitions, tracked edits, held data, acceptance scores or promotion.

Repository artifact custody. The exact package with archived binary inputs and its original manifest is in the ignored Iteration 16 `EXP-0291/` directory. Verify `EXP-0291-reproduction.tar.gz` SHA-256 `a2168700cb82fb59ed444822a4cbbda8c730ddb498a69172697ed7e616a26dc8`. The included [diagnostic figure](arc-diagnostic.png) and [analysis](analysis.json) summarize the native and projected evidence.
The tracked projection script has one trailing blank removed. The original manifest validates the unpacked package.
