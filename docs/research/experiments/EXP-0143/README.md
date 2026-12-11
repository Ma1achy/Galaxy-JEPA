# EXP-0143 · Adjacent-radial attribution of continuum phase

Iteration 16 DEV archive diagnostic. Uses the exact released EXP-0076 M51 I and R measurements, EXP-0079 synthetic source packet archive and EXP-0080 F814W native immutable planar rasters. No GPU was launched, no source or dataset files were changed and no HOLDOUT was accessed. The contemporary generator has later changes. These measurements apply to the archived grid, whose packed root hashes and archived controls are checked.

## Question and method

The longitudinal contact sheet shows unusually continuous near-annular ridges in 69366, a long narrow arm in 50569, and short bright blue filament or knot chains in 71839. The edge-on lanes in 40216 show compelling depth and remain a visual regression target. Their original capture configurations are incomplete. No thumbnail is used as a photometric observation or a deterministic geometry repro.

EXP-0076 found excess global synthetic continuum coherence on three seeds, while EXP-0079 found unusually smooth intrinsic response ridges. EXP-0080 found little global coherence change when raster extinction was neutralized. EXP-0083’s age/association perturbation had small mask-sensitive effects, EXP-0087 did not establish a deficit of secondary continuum ridges, and EXP-0124 concerns H II parent placement rather than broadband continuum. The present test asks which effects vary across adjacent radial strata despite these reported aggregate results.

Use the canonical EXP-0076 harmonic fit, 35 radii, simultaneous modes 1–6, 2.5 arcsec sky beam and its supported amplitude/coverage gates. Native and projected synthetic orientation are fixed at orthographic 22° inclination, PA 0°. M51 uses its inherited approved geometry. Keep the same contiguous radial windows, 65–95, 95–125 and 125–150″, and nominal/54° wedge supports. The upper included radius is 150″. Compare wrapped 5″ phase increments only when the intermediate sample and both endpoints survive within the same window. Report their q10–q90 width. Compare phase offsets between pairs using their common radial support and subtract the circular-mean offset from the first window. All primary strata use the 35 common samples overall. Roughness alone is not a valid semantic measure of morphology. Branch switching, incomplete visibility or compact point flux can change the aggregate m=2 phase.

Two optically thin projected source interventions reuse the EXP-0079 2,200 DISC/DIFFUSE_STELLAR packets, spectra and geometry. The first replaces the in-plane covariance axes with their geometric mean while preserving each 3D determinant and stellar weight. The second splits packets with a fixed hash into two groups, then restores each sampled group’s original continuum budget by cylindrical 5″ source annulus and age group. Leave any stratum with a zero subgroup unperturbed. The split tests finite packet sampling under fixed generator controls and changes effective angular sampling; it does not generate different galaxies or control a galaxy morphology population. The revised stock projection agrees with both archived EXP-0079 phase curves within (10^{-11}).

## Measurement

| Pair or diagnostic | Result |
| --- | --- |
| Ordinary vs control companion channel, offset-corrected phase RMS | 0.0004–0.0017° |
| Ordinary vs neutralized raster extinction, RMS nominal / wedge | ≤1.032° / ≤2.742° |
| Packed diffuse projection vs full native continuum, RMS nominal / wedge | 2.43–19.47° / 6.03–20.76° |
| Equal-area normal width intervention, RMS across both supports | 0.63–7.58° |
| Finite packet split, RMS across both supports | 1.78–17.92° |
| Outer adjacent 5″ winding q10–q90 width, packed diffuse nominal | 0.26–0.67 rad per log radius |
| Outer adjacent 5″ winding q10–q90 width, native nominal / wedge | 2.01–4.85 / 7.28–11.39 rad per log radius |
| Outer adjacent 5″ winding q10–q90 width, M51 I and R nominal / wedge | 2.94, 3.09 / 4.87, 3.99 rad per log radius |

The intrinsic response and diffuse projection have much smoother local phase than the full linear raster. Neutralizing raster extinction alone cannot account for the interval-scale source-to-full gap. Covariance choices and finite source sampling can affect phase, especially off the global fit. The full native stage does not show a uniform local winding deficit against M51. This coexists with excess global de-wound coherence and argues against adding generic phase variation to the full synthetic continuum. Comparisons are relative shapes of approved I/R and F814W mixtures. They do not establish the sign or physical identity of an individual arm’s winding.

## Scoped native discriminator

At the exact EXP-0080 fixed camera and equal F814W bands, accumulate full ordinary output X, one selected direct emission group Y, and all remaining direct/inscattered contributions Z without changing any geometry, weight, ordering, transmittance, visibility, skip predicate, or hardware allocation rule. Select direct source terms at each accumulation site. Verify stock control independent repeats, full X byte identity, raw per-pixel Y+Z closure, and exact opacity/overdraw if their buffers are exposed. The new evaluator also checks an explicit recorded raw probe SHA. Compare total and separate emitted groups on the same 35 radius grid and two masks. The plain diffuse archetype includes bulge, bar, ring and halo. Distinguishing the exact archived DISC subset needs physical component ID 4 as well as diffuse archetype 0. The tile shader already keeps the original packed slot in its projected primitive lookup; pass its verified component identity without assuming projected flags encode component. Label an aggregate archetype result accordingly. Use raw raster readback where possible because a display/readback clamp can invalidate additive attribution of signed complementary emission.

If the selected diffuse native path reproduces the packed projected stage while the complement adds most local winding scatter, isolate that complementary population next. If the selected path itself differs from the packed projection, test shader footprint and population/class membership at the same camera before modifying the galaxy. A neutralized-X companion may be added after separately establishing native additivity and exact unchanged X in the first experiment. No finite packet split can settle a galaxy-morphology sampling hypothesis; that needs fresh stratified realizations with fixed scientific eligibility and DEV comparison support.

## Replay

The raw source bundle and source report are the EXP-0079 scratch inputs. The archived selected raster directory is the EXP-0080 spiral_raster_extinction_control directory. Their bytes and the relevant established analysis scripts are identified in report.json.

```sh
shasum -c manifest.sha256
OPENBLAS_NUM_THREADS=1 python radial_attribution.py "$ROSSE" "$EXP0079/source-input.json.gz" \
  "$EXP0079/source-report.json" "$EXP0079/diagnostics_0076.json" "$EXP0080" > replay.json
cmp report.json replay.json
```

Optional use after the native selector has captured full/selected/complement float32 planes. The expected hash is mandatory. The 2×10⁻⁶ relative (L_1) threshold is a proposed numerical diagnostic, not a frozen project's acceptance criterion.

```sh
python native_intervals.py "$ROSSE" "$EXP0080" "$SEED" "$RAW_RGB" "$PROBE_SHA256" \
  --scope diffuse_archetype > native-phase.json
```

The EXP-0143 archived baseline replayed byte-identically. See native-closure-note.md for the separate EXP-0145 clamped-stage diagnostic. If an approved interpretation is needed after the additive gate fails, use the documented `--diagnose-clamped` read-only mode. It requires the measured clamp signature and reports the failure alongside the supported interval measurements.
