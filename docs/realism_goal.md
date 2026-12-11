> **FROZEN SPECIFICATION:** This file is frozen. Thresholds, judge prompts, HOLDOUT rules, and camera paths must not be edited by the realism loop. Only the user changes this file.

# GOAL: Realistic, physically grounded, fast procedural splat galaxies at every scale

## Objective
Push the fully procedural splat engine as far as it can go, until renders are:
1. visually convincing compared with real observations, in every band;
2. physically sensible (structure, placement, interactions, light transport);
3. detailed and smooth at every scale, from a distant galaxy to a camera
   inside the disc;
4. fast at every scale on the target hardware.
Work autonomously in a loop: research → critique against real references
and physics → change → re-render → re-measure, until the success criteria are
met or progress stalls. No ML/neural components in this goal: everything stays
procedural.

## Constraints
- Work only in the s0-splats worktree. Rosse stays untouched.
- No MPS load while training runs are active (CPU-only PyTorch; WebGPU for
  rendering).
- Judge prompts, HOLDOUT sets, thresholds and camera paths are frozen once
  defined. Never edit them after seeing results.
- Log every change (what, why, which critique it addresses, metric deltas).
- Build each feature (clumps, HII regions, dust filaments, star fields, PSF /
  spikes, etc.) as a separate, toggleable module with a common interface,
  deterministic from node IDs, that redistributes flux rather than adding it.
  Removing a module must leave a valid, flux-consistent render.

## Render modes
- Mode A, native (default, the product): clean, full-resolution renders
  with super-resolved detail. No survey noise, sky, survey PSF or
  pixelation. Display PSF/spikes only if toggled on.
- Mode B, survey-matched (optional): Mode A passed through a survey's
  forward model (pixel scale, band PSF from the band registry including
  instrument diffraction spikes, sky, noise incl. correlated noise,
  saturation/bleed, depth, the survey's exact stretch, format and
  compression). A separate post-process that never modifies the scene.
  Also exposed to the user as "view as SDSS / HST / JWST / Euclid / Roman".
- Degradation is never baked into the generator, splats or default renderer.
  Any change that improves Mode B scores by degrading Mode A (blurring,
  adding noise, removing detail) is not allowed.

### Survey comparisons = sharp render, degraded only at comparison time
- Always render Mode A (full-resolution, sharp) first. To compare with a
  survey, make a COPY and pass it through that survey's full forward model
  to produce Mode B, then compare Mode B with the survey cutouts.
- The forward model is not a plain resize. It must:
  1. convolve with the survey band's PSF (from the band registry, including
     instrument diffraction spikes), sampled at the object's position
  2. resample onto the survey's pixel grid (pixel scale, orientation,
     sub-pixel offsets)
  3. add the survey's sky background and noise (including correlated noise
     for coadds), saturation/bleed for bright stars, and depth limits
  4. apply the survey's exact stretch, format and compression
  A plain downscale stays far sharper than real survey images and is not
  allowed for comparisons.
- Degradation happens ONLY at comparison time. The Mode A render, the
  scene, splats, dust and all generator parameters are never blurred,
  smoothed or simplified to improve a survey-match score.
- If Mode B fails to match surveys, fix either the galaxy structure (in a
  way that keeps or improves Mode A detail), or the forward model if the
  forward model itself is wrong. Never fix it by reducing Mode A detail.
- What survey comparisons can and can't tell you:
  - Use them for large-scale properties: overall shape, colours,
    brightness profiles, dust lanes, arm structure, merger morphology,
    bright-star appearance.
  - They cannot judge detail finer than the survey resolves. Fine
    detail is judged only against the high-resolution reference set.
- Consistency check (run at every milestone): Mode A degraded through each
  survey's forward model must be statistically consistent with that
  survey's real HOLDOUT images, while Mode A itself meets the
  high-resolution detail metrics. Both must pass; neither may be traded
  for the other.
- Add a test: render Mode A, run the forward model, and assert Mode A's
  pixels and detail metrics are unchanged afterwards (the forward model
  must never modify its input).

### Mode A target: an ideal space telescope at every scale
Mode A should look like a deep, high-fidelity image from a space telescope
(Hubble / JWST / Roman quality or better) at EVERY zoom level, as if a
telescope with enough resolution were always available for the current
view.
- Effective resolution follows zoom: at any scale, structure should be
  resolved down to ~1–2 screen pixels, like a diffraction-limited space
  telescope whose pixel scale matches the current view. Detail must never
  "run out" or turn soft as you zoom.
- Look: deep, low-noise, high-dynamic-range space-telescope imagery: crisp
  star-forming knots, fine dust filaments and lanes, resolved star clusters
  and, at close range, resolved individual stars; sharp but not aliased.
- Optional "telescope optics" toggle for Mode A: an idealised space
  telescope PSF scaled to the screen pixel (very tight core, optional
  instrument-style diffraction spikes on bright stars, e.g. HST or JWST
  style). Off = perfect optics. Never a survey PSF; those belong to Mode B.
- Colour: match HST/JWST/Euclid/Roman-style colour composites for the
  selected bands (rich, deep colour with high dynamic range), consistent
  with the calibrated colours checked elsewhere.

### Raise the baseline, not just protect it
- The Mode A detail metrics are now targets, not just a floor: at each
  scale checkpoint, renders must reach the detail statistics of HST/JWST
  (and Roman, when available) reference images at the same physical scale:
  small-scale power spectrum, clump/cluster size and luminosity
  distributions, filament width and contrast, arm and spur widths, number
  of resolved features per area.
- Add "Mode A fidelity" as a tracked feature in realism_state.md with its own
  scorecard per checkpoint (S1–S5), and include it in the next-target
  selection like any other feature.
- High-resolution reference set: prioritise PHANGS-HST/JWST, PHAT (M31),
  PHATTER (M33), HST/JWST imaging of nearby galaxies, ESA/Hubble and
  ESA/Webb full-resolution releases, Euclid ERO, and Roman first-light /
  prompt data as it becomes public. Compare at matched physical scale and
  full resolution (crop tiles; never downsample references).
- Beyond the resolution of any real data (deep zoom, interior close-ups),
  procedural detail must continue the statistics measured at the finest
  real scales (e.g. clump/cluster distributions, filament structure,
  stellar density) in a physically consistent way, so there's no visible
  change in "look" when crossing from data-supported to extrapolated
  scales. Check this with a continuous zoom test, and judge the
  extrapolated range for plausibility and consistency (labelled
  unverifiable, as before).

### Rules (unchanged, restated)
- Mode B (survey-matched) is always made by degrading a COPY of Mode A
  through the survey forward model at comparison time.
- Nothing may reduce Mode A detail, resolution or fidelity to improve any
  other score or performance.

## Scale checkpoints (fixed camera paths, used for visual, physics and perf)
- S1 Distant: whole galaxy small in frame.
- S2 Galaxy-filling: survey-like framing.
- S3 Arm-scale: arm segment, bar end, ring.
- S4 Complex-scale: individual star-forming complexes, dust filaments.
- S5 Interior: camera inside the disc, looking along the plane, out of it,
  and towards the centre (Milky Way-from-Earth-like views).
- S6 Fly-through: continuous paths S1 → S5 and back.
A change that improves one scale but breaks another is a regression.

## Phase 1: Research (first, and ongoing)
Research literature AND existing code. Write a notes file per topic: what
each source does, what's reusable, licence, what we adopt and why.

Splat rendering and optimisation:
- LOD/hierarchy: Hierarchical 3DGS (Kerbl et al. 2024), Octree-GS, LODGE.
- Compression/pruning: LightGaussian, Compact3D, Mini-Splatting (quantised
  attributes, fp16/packed storage, pruning low-contribution splats).
- Faster rasterisation, fewer artefacts: Speedy-Splat, StopThePop,
  tile-based rasterisation and culling.
- Web/WebGPU viewers: gsplat.js, antimatter15/splat, PlayCanvas SuperSplat,
  Spark (sorting, packing, culling techniques).

Dust, gas, nebulae and light transport:
- Astrophysical radiative transfer codes: SKIRT, RADMC-3D,
  Hyperion/Powderday, DIRTY, TRADING (dust geometry, scattering,
  absorption, emission, edge-on disc models).
- Real-time volumetrics: froxel volumetric fog (Hillaire, Frostbite 2015),
  physically based sky rendering, sparse volumes (NanoVDB-style), blue-noise
  jitter + temporal reprojection, half-resolution volumetrics with
  depth-aware upsampling, empty-space skipping.
- Space renderers: Gaia Sky (open source; Milky Way from inside), and
  published galaxy-rendering talks from games/simulators (Elite Dangerous,
  SpaceEngine). Note what makes interior views convincing and what fails.
- ISM physics: dust lanes on the concave side of arms, filaments and spurs,
  molecular clouds, HII regions (ionisation fronts, pillars), diffuse ionised
  gas, HI beyond the stars, reflection nebulae, wavelength-dependent
  attenuation.

Stellar populations: use an established population synthesis library
(FSPS/python-fsps, BC03 or BPASS) and published dust emission templates
(Draine & Li 2007). Don't hand-synthesise spectra.

## Phase 2: Reference library (real data, with provenance)
Collect references per category, with survey, band, pixel scale,
coordinates, source catalogue and licence:
- Galaxy types (spirals, barred, flocculent, ringed, edge-on, ellipticals,
  irregulars): Galaxy Zoo DECaLS/DESI vote catalogues → Legacy Surveys
  cutouts; SDSS; HSC; Euclid (Q1 / DR1-Foundation); HST and JWST (MAST).
- Mergers: Galaxy Zoo merger votes, Darg et al. merger catalogue, Arp atlas;
  range of stages and mass ratios.
- Shells and streams: deep imaging (e.g. MATLAS, Legacy Surveys LSB work).
- Strong lenses: SLACS, SuGOHI, Legacy Surveys lens candidates.
- Foreground stars and artefacts: Gaia-selected bright stars per survey
  across magnitudes (spikes, saturation bleed, halos, ghosts, trails,
  cosmic rays).
- Multi-band: same objects across GALEX, SDSS, Legacy Surveys, HST, JWST
  NIRCam/MIRI, Euclid, Roman (when available).
- High-resolution detail (for Mode A): PHANGS (HST/JWST/MUSE/ALMA), LEGUS,
  archival HST of nearby galaxies.
- Edge-on: NGC 891, NGC 4565, NGC 5907, M104 (several bands).
- Milky Way from inside: Gaia all-sky maps, ESO/Brunier and Mellinger
  panoramas, Planck dust, HI4PI, Dame et al. CO, WHAM/SHASSA Hα, 3D dust maps
  (Edenhofer et al. 2024, Bayestar, Lallement et al.).
- Nebula close-ups: Orion, Carina, Eagle (Pillars), NGC 3603, 30 Doradus
  (HST/JWST); Spitzer/WISE Galactic plane.
Rules:
- Calibrated survey images for all quantitative checks and blind tests.
  Press-release/amateur images for qualitative look only.
- Split each category into DEV (critics/tuners see these) and HOLDOUT
  (never seen during tuning). Aim for ≥50 HOLDOUT images per category where
  data allows. Rotate in a fresh HOLDOUT slice after 3 uses.
- Cache locally with a manifest.

### Visual references from other renderers and simulations
These are visual references only: never ground truth for physics,
colours or calibration, and never part of HOLDOUT "real" sets.

1. Space renderers (experience and visual benchmark):
   - SpaceEngine, Gaia Sky (open source), OpenSpace (open source),
     Celestia, Universe Sandbox, Elite Dangerous galaxy views.
   - Use for: flight feel, distance-scaled speed, LOD transitions without
     popping, interior/in-disc views, UI patterns, and (open-source ones)
     reading their code for rendering and performance techniques.
   - Do NOT tune Mode A to match their appearance; they're approximations
     too. Match real observations instead.
   - Copyright: screenshots and assets are for internal comparison only.
     Never copy their assets or include their images in anything published.
     Record source and licence in the manifest.

2. Benchmark category in blind judge tests:
   - Add renders from these tools (matched framing, same processing) as a
     third category alongside real HOLDOUT images and our renders.
   - Report their fool rate next to ours. Milestone: our Mode A fool rate
     exceeds theirs for the same categories.

3. Simulation-based mock images (references for views no telescope can
   take: inside the disc, arbitrary angles, sub-resolution close-ups):
   - TNG50 / Illustris / Auriga / FIRE galaxies post-processed with SKIRT
     or similar radiative transfer codes (published mock image sets, or
     generate a few ourselves).
   - Use for 3D structure, edge-on/interior appearance and dust geometry,
     and as a sanity check alongside the physics checklist. Note that
     simulations have their own resolution limits and known biases.

4. Data-informed illustrations (artistic guidance only):
   - e.g. NASA/JPL-Caltech (R. Hurt) Milky Way illustration, ESA Gaia
     Milky Way illustrations.
   - Use for overall layout and look of the Milky Way-like interior views.
     Lowest weight of all references.

Priority when references disagree: real calibrated observations >
full-resolution space-telescope releases > simulation mocks >
illustrations > other renderers.

### Galaxy Zoo 2 (SDSS DR7) reference set
Location: the GZ2/SDSS DR7 corpus (zoo2MainSpecz, ~230k galaxies, ~30 GB)
on /Volumes/X10 Pro. First inspect the directory layout, file formats
(images/FITS, bands, cutout sizes, pixel scale), and the metadata/vote
tables. Document what you find in docs/realism_research/gz2_corpus.md.

#### Rules for using it
- READ-ONLY. Never modify, move, re-encode or write into the corpus or its
  caches. It's used by active Galaxy-JEPA runs. Copy small samples into
  the worktree if needed.
- Don't run heavy I/O over the whole corpus while a JEPA training run is
  active. Sample subsets.
- Use RAW vote fractions only. Debiased vote fractions are forbidden in
  this project.
- Select galaxies with SDSS PhotoObj metadata too: axis ratio (expAB_r,
  deVAB_r) for inclination, size/redshift for physical scale.

#### Fair comparisons (Mode B, SDSS-matched)
- Render through the SDSS forward model so renders look exactly like the
  GZ2 images: SDSS pixel scale (0.396″/px), gri bands, SDSS PSF/seeing,
  sky and noise levels, depth, the same cutout size and framing rule as
  the GZ2 images (check how they were scaled, e.g. relative to Petrosian
  radius), and the same colour composite/stretch and file format. Degrade
  a COPY of the Mode A render only (existing rule).
- Match like with like using the vote fractions: build reference classes
  from votes, e.g. smooth vs featured, edge-on, bar, spiral arms, arm count
  (1/2/3/4/more), arm winding (tight/medium/loose), bulge prominence,
  bulge shape for edge-ons, mergers/odd features, rings. Set thresholds on
  raw vote fractions plus minimum vote counts, and record them.
- For each render, set the generator's parameters to the intended class
  (e.g. barred, 2-arm, loose winding, inclination from axis ratio), then
  compare it only with GZ2 galaxies of the same class, similar axis ratio
  and similar apparent size. Log the matching criteria for every
  comparison.
- Use these comparisons in: the visual critique loop (DEV split), the
  population-level checks (vote-fraction distributions of real vs a
  rendered population), quantitative metrics, and the Mode B blind judge
  tests (HOLDOUT split).
- Split by galaxy ID into DEV and HOLDOUT. Avoid overlap with any splits
  that matter for Galaxy-JEPA evaluation if that's documented; if not,
  note the choice.

#### Limits
- GZ2/SDSS images are low resolution and shallow. Use them for large-scale
  morphology, colours, population statistics and survey-matched realism
  only, never for fine detail (that's the high-resolution set's job).
- Galaxy Zoo labels are human votes: noisy and affected by image quality.
  Use them as soft labels.

#### Bonus
- Keep the SDSS forward model reusable: it's also the "synthetic
  degradation" tool Galaxy-JEPA's imaging-depth experiments could use later.

## Phase 3: Forward model (before tuning galaxy features)
Implement Mode B fully (see Render modes). If renders differ from references
in pixel scale, PSF, noise, sky, depth, stretch or format, judges detect the
pipeline, not the galaxy.

## Phase 4: Critique-and-tune loop (subagents, in parallel)
Features (one visual critic AND one physics critic per item):
- spiral arms (pitch, spurs, flocculence, arm/interarm contrast)
- bars, ansae, rings
- bulges and ellipticals (profiles, isophote shapes, colour gradients)
- dust lanes and volumetric dust (face-on, inclined, edge-on, interior)
- gas and nebulae (HII regions, diffuse ionised gas, HI)
- star-forming regions (size/luminosity distribution, colours, clustering)
- mergers / interactions
- shells and streams
- strong lensing
- foreground stars (PSF core, halos, spikes per instrument, bleed)
- other artefacts and background (sky noise, faint background galaxies)
- multi-band appearance per survey (UV, optical, NIR, MIR, FIR)
- interior views (S5)

Each iteration per feature:
1. Render batches at the relevant scale checkpoints, in Mode A and (where
   comparing with surveys) Mode B, matching DEV references in survey, band,
   scale and type.
2. Visual critic: compares renders with DEV references side by side and
   returns structured differences (what, where, severity 1–5, likely cause),
   researching how the feature forms and looks where needed.
3. Physics critic: reviews generator code, parameters and renders against
   the physics checklist below. For each check returns: correct / acceptable
   approximation / wrong / not modelled, with reasoning, literature
   references, and a quantitative test (with result if run). Says so when
   something can't be checked.
4. Tuner: changes parameters, shaders and generators to address the top
   issues, citing which critiques each change addresses. Where look and
   physics conflict, physics wins unless the deviation is an explicitly
   labelled artistic option, off by default.
5. Re-render; run the full metric, physics and performance suites (not just
   this feature's) to catch regressions.
6. Log iteration, changes, before/after images, metric deltas.
Stop iterating a feature when its metrics stop improving for 3 iterations
or it meets its thresholds.

## Physics checklist

Structure and placement:
- Density-wave arms: dust/shocks on the concave (upstream) side, young HII
  just downstream, older clusters further downstream; age gradient across
  the arm consistent with pattern speed and rotation.
- Bars: length consistent with corotation; dust lanes on leading edges;
  rings at resonance radii relative to bar length.
- Disc vertical structure: scale height increases with population age
  (gas/dust/young stars thinnest); outer flaring and warps.
- Bulges/ellipticals: profiles, shapes and colours consistent with old,
  metal-rich populations; boxy/peanut bulges linked to bars.
- Radial gradients in metallicity, age and colour in the observed direction
  and size.
- Outer disc: gradual fading or realistic break; HI beyond the stellar disc.
- Mergers: tails, bridges, shells and streams from tidal physics (e.g.
  restricted N-body / test-particle integration, not hand-placed shapes);
  gas and stars behave differently; star formation where gas is compressed;
  morphology consistent with stage and mass ratio.
- Satellites and globular clusters: plausible numbers, sizes, colours,
  distribution.

Stellar populations and gas:
- Colours consistent with assigned ages/metallicities via the SPS library.
- Mass-to-light ratios consistent with populations.
- Nebular emission set by the local young population's ionising photon
  rate, not an independent dial; HII region sizes scale plausibly with that
  rate and gas density (Strömgren-type).
- Star formation tracers agree (UV, Hα, IR; Kennicutt-type relations); star
  formation follows gas density (Kennicutt–Schmidt-type).
- Whole galaxies sit within the scatter of observed scaling relations
  (size–luminosity, colour–mass, mass–metallicity, star formation main
  sequence; Tully–Fisher if kinematics are modelled).

Light transport:
- Real extinction curves (Milky Way/Cardelli-type, SMC/LMC variants);
  wavelength-dependent absorption and scattering (albedo, Henyey–Greenstein
  or similar phase function).
- Energy balance: absorbed UV/optical light re-emitted in the IR.
- Inclination dependence as observed (edge-on redder/fainter; near side of
  an inclined disc shows stronger lanes than the far side).
- Stars and dust mixed (not only a foreground screen); dust layer thinner
  than the stellar disc.
- Interior: extinction along every line of sight from the camera; distant
  disc appears as a band with dark rifts.
- Validate the real-time approximation against an offline reference (e.g.
  SKIRT): render the same 3D stars + dust for test galaxies and compare
  images, attenuation curves and IR emission. Report differences.

Units, conservation, scale consistency:
- Physical units throughout, dimensionally consistent.
- Flux and colour conserved across LOD levels and optional detail modules.
- Same physical parameters give consistent results across S1–S5 and all
  bands.
- Sub-resolution procedural detail consistent with its parent's age,
  density, dust content and arm direction.

Approximations register: keep a file listing every simplification (what,
how, why, valid regime, measured error where possible, e.g. vs SKIRT).
Undocumented approximations count as defects.

## Volumetrics and interior-view requirements
- One consistent 3D dust/gas field giving sharp lanes from outside (S2–S3)
  and surrounding dark clouds/filaments from inside (S5).
- Multi-scale dust: large-scale structure plus deterministic procedural
  sub-structure (filaments, clouds, cores) appearing with zoom.
- HII regions as emissive gas volumes (or volumetrically shaped emissive
  splats), with ionisation fronts and pillars at close range, not only round
  blobs.
- Interior: nearby stars as points with proper PSF/glare, not screen-filling
  Gaussians; handle splats near/behind the near plane (clamp, split or cull);
  distant structure via cached impostors (e.g. cube maps refreshed as the
  camera moves) blended seamlessly with nearby splats.

## Performance requirements
- Target: the user's Apple Silicon MacBook in Chrome/WebGPU (also report any
  other available GPU). 60 FPS at 1080p at every checkpoint S1–S6; never
  below 30 FPS on any checkpoint path. Define per-pass frame budgets up front.
- Measure first: GPU timestamp queries per pass and a CPU frame profiler.
  Record a baseline at every checkpoint before optimising. Optimise the
  biggest measured cost first; re-measure after each change.
- Techniques to evaluate (adopt what measurements justify): GPU culling and
  LOD selection with indirect draws (no per-splat CPU work per frame); GPU
  radix sort if sorting is used; packed/quantised attributes; pruning,
  screen-space size and overdraw limits; reduced-resolution dust ray-march
  with depth-aware upsampling, blue-noise jitter + temporal accumulation,
  early termination, empty-space skipping; caching/impostors; generation and
  tree updates in workers, never blocking the render loop.
- Automated perf test: scripted S1–S6 camera paths recording frame-time
  p50/p95/p99 and GPU time per pass. Fail if a checkpoint misses budget.

## Quantitative metrics (HOLDOUT vs renders; check at milestones only)
Per category, survey and band, compare distributions with confidence
intervals:
- morphology: statmorph (Gini, M20, concentration, asymmetry, smoothness,
  Sérsic n), radial surface-brightness profiles
- colours and colour gradients
- image statistics: power spectrum, pixel histograms, noise properties
- classifier agreement: Zoobot (or similar) vote-fraction predictions on
  renders vs real, per category
- embedding distance in a pretrained astronomy encoder (Zoobot or AstroCLIP,
  FID-style). Not our own Galaxy-JEPA encoder.
- bright stars: spike length/width vs magnitude, halo profile, bleed rate
- real-vs-fake CNN: trained on DEV real vs renders, evaluated on HOLDOUT
  real vs fresh renders (100% = obviously fake, 50% = indistinguishable)
Mode A additionally:
- consistency: Mode A degraded to a survey must match that survey's real
  images; super-resolved detail must not contradict what the survey shows;
  flux and colours conserved on downsampling
- fine-detail realism vs HST/JWST at the same physical scale (clump
  size/luminosity distributions, filament widths/contrast, arm and spur
  widths, small-scale power spectrum)
- zoom beyond any real data: judged for internal consistency (no popping,
  conservation, no visible artefacts/repetition) and plausibility only,
  labelled unverifiable in reports

## Automated physics tests (add more per feature; state tolerances and
## sources before running)
- arm offsets: dust ridge upstream of HII peak upstream of older population
- disc scale heights ordered by population age
- energy balance: absorbed UV/optical ≈ emitted IR within tolerance
- inclination series: attenuation and colours vs inclination
- Hα consistent with ionising photons from young splats
- whole galaxies within scatter of observed scaling relations
- LOD conservation: band fluxes and colours match across levels and with
  detail modules toggled

## Blind judge test ("fool the agent"; milestones only)
- Each image to a fresh, context-free agent (e.g. Claude Opus 5.5) with a
  fixed prompt written once:
  "Here is an astronomical image. Where do you think it comes from
   (telescope/survey/band)? Is it a real observation or computer-generated?
   Give a probability that it's real and explain briefly."
- Mode B: mix HOLDOUT survey cutouts and Mode B renders ~50/50.
- Mode A: mix Mode A renders with HOLDOUT high-resolution HST/JWST images.
- Identical processing for real and rendered: size, format, stretch; random
  filenames; strip all metadata (EXIF, PNG text chunks, FITS headers).
- Also a two-choice test: one real + one render, random order, "which is
  the real observation?"
- Per category and survey; ≥50 renders per test; binomial confidence
  intervals.
Metrics: fool rate (renders judged real, p > 0.5); real-image pass rate
(calibrates the judge); two-choice accuracy (50% = indistinguishable); survey
identification accuracy. If the judge rejects many real images, compare fool
rate against the real-image pass rate rather than fixed numbers.

## Judge feedback (fast iteration)
- Feedback judge (every iteration, DEV only): a fresh context-free agent is
  shown a mix of DEV real images and new renders (same processing as blind
  tests) and asked: "Some of these images may be computer-generated. For
  each image, say whether you think it is real or generated, and list every
  specific visual or physical tell you notice, ranked by how strongly it
  suggests generation." Feed its tells into the critique alongside the
  visual and physics critics.
- Scoring judge (milestones only, HOLDOUT): uses the frozen prompt and,
  where possible, a different model from the feedback judge. Its
  explanations are logged, but never given to the tuner per image. After
  each milestone, only tells that recur across many images may be added to
  "Top open issues", in aggregated form.
- Treat judge explanations as hypotheses: prioritise tells that recur across
  images and judges, or that a quantitative metric confirms. Log tells that
  turn out to be wrong.
- Track tells over time in realism_state.md ("Judge tells": tell, first
  seen, frequency, status, fixed in iteration). A tell that reappears after
  being fixed counts as a regression.

## Success criteria
Per category and survey (Mode A and Mode B reported separately):
- Tier 1: fool rate ≥ 33%, two-choice accuracy ≤ 75%, real-vs-fake CNN
  accuracy ≤ 85%.
- Tier 2: fool rate ≥ 50% (within noise of the real-image pass rate),
  two-choice accuracy ≤ 60%, CNN accuracy ≤ 70%.
- No quantitative metric distribution clearly outside the real
  distribution (test and threshold stated before starting).
- Physics: no outstanding "wrong" verdicts; all automated physics tests pass
  or failures documented in the approximations register; SKIRT (or
  equivalent) comparison done for a face-on spiral, an inclined spiral and an
  edge-on disc in several bands.
- Performance: every checkpoint S1–S6 meets its budget; S6 fly-through has
  no visible popping, flicker or discontinuities.
- Visual review passes at every checkpoint, including S5 interior views
  against Milky Way and nebula references.
- Research notes exist for every topic, with what was adopted and why.
Overall: core categories (spirals, barred, edge-on, ellipticals, bright
stars) at Tier 1; mergers, shells and lenses reported separately.

## Ratcheting thresholds
- Start at Tier 1 (fool rate ≥ 33%). When a category meets its current
  threshold at two consecutive milestones on fresh HOLDOUT slices, raise it:
  fool rate +10 percentage points, two-choice accuracy target −5 points.
- The final target is parity with real images: fool rate within the
  confidence interval of the real-image pass rate, and two-choice accuracy
  within the confidence interval of 50%. Never set a fool-rate target above
  the real-image pass rate.
- Use at least two different judge models, rotated across milestones.
  A category only counts as passing if it passes for every judge.
- Quantitative metrics, physics tests and performance budgets are hard
  constraints: a judge-score gain that breaks any of them is reverted.
- Every 3 milestones, write a summary for the user to
  docs/realism_reports/milestone_<n>.md (galleries + scorecards) and
  CONTINUE. Never pause or wait for the user.

## Anti-overfitting rules
- Critics and tuners see only DEV. HOLDOUT only for milestone metrics and
  blind tests.
- No judge-specific tricks (text, watermarks, artefacts copied from specific
  images).
- If fool rate rises while quantitative or physics metrics get worse, treat
  it as a failure.

## Reporting (after each milestone)
- Scorecards (category × survey × mode): metrics, fool rate, two-choice and
  CNN accuracy, tier; physics scorecard per feature; performance table per
  checkpoint (before/after optimisation).
- Side-by-side galleries (HOLDOUT real vs renders) per category, band and
  scale checkpoint.
- Top remaining failure modes from visual critics, physics critics and
  judges.
- Change log since the last milestone; approximations register updates.
Stop when success criteria are met, or when no category improves over two
consecutive milestones; report what's still failing and why.

## Unattended operation (overrides anything that implies stopping)
- This loop runs unattended for a very long time. The user is not
  available. Never ask questions or wait for approval: make the most
  reasonable decision, log it under "Decisions" in realism_state.md, and
  carry on.
- "End the iteration" means finish this run cleanly so the next one can
  start. It never means stop the loop.
- Setup steps are ordinary iterations: complete one (or part of one),
  record progress, end the iteration. The next iteration continues.
- If blocked (download fails, dependency missing, test infrastructure
  broken, rate limit), log the blocker in realism_state.md, then switch
  to the next most useful unblocked target. Retry blocked items in later
  iterations. Never stop because of a single blocker.
- If an iteration breaks the build or tests, fix or revert it within the
  same iteration so the repo is always in a working state.
- Commit at the end of every iteration.
- The ONLY conditions for ending the whole loop:
  (a) final parity targets met for all core categories, every
      checkpoint within performance budget, no outstanding physics
      failures; or
  (b) no measurable improvement in any feature, checkpoint or
      performance metric across the last 10 milestones, AND all logged
      blockers retried at least 3 times.
  In either case write docs/realism_reports/final.md before ending.

## Mode A sharpness, detail & high-resolution reference rules (user-authorised)
Mode A is the product and must never be degraded (blurred, smoothed,
downsampled, contrast-crushed, or contaminated by Mode B survey
degradation).

### Mode A sharpness/detail hard constraint
- Maintain an automated sharpness/detail metric suite for Mode A across
  `S2–S5`:
  1. high-frequency power (radially averaged 2D power spectrum above a
     fixed spatial frequency);
  2. gradient energy;
  3. Laplacian variance;
  4. number of distinct resolved features (clumps, star clusters/stars,
     filaments) per unit area.
- Mode A detail metrics are a **hard constraint** like performance: any
  change that lowers them at any checkpoint `S2–S5` (beyond noise) must be
  reverted, even if Mode B or other scores improve.
- Performance work must never reduce native render resolution, DPR/scale,
  texture/volume resolution, LOD depth, or splat/dust detail. Find
  algorithmic optimisations instead.

### High-resolution references for Mode A (never downsampled)
Mode A must be compared **ONLY** with high-resolution references, never
with coarse survey cutouts (survey cutouts are used only for Mode B).
Maintain a dedicated HIGH-RES Mode A reference set (`DEV` / `HOLDOUT`
split, cached locally at full native resolution, never downsampled):
- **Calibrated FITS for quantitative checks:** PHANGS-HST and PHANGS-JWST
  mosaics; Hubble Legacy Archive / MAST HST imaging of nearby galaxies;
  PHAT (M31) and PHATTER (M33) mosaics (resolved stars, for deep zoom);
  JWST nearby-galaxy programmes; Euclid Early Release Observations.
- **Full-resolution processed images for visual look and Mode A judge
  tests:** ESA/Hubble and ESA/Webb image releases (large TIFFs/PNGs,
  CC BY 4.0, credit recorded in manifest), NASA/STScI full-resolution
  releases, Euclid ERO images. These are the right appearance target for
  Mode A as a display product, and must never be used for flux/colour
  calibration.
- **Interior / Milky Way (`S5`):** high-resolution Galactic plane surveys
  (e.g. DECaPS, VVV, Spitzer GLIMPSE) plus all-sky panoramas.
- **Nebula close-ups at full resolution:** Orion, Carina, Eagle (M16), and
  30 Doradus from HST/JWST.
- Always compare at matched physical scale and matched output resolution:
  render Mode A at the reference's native pixel count (or crop full-res
  native tiles rather than shrinking/downsampling references to fit).

## Roman first images (released 7 Dec 2026): priority references
Source page: https://science.nasa.gov/mission/roman-space-telescope/first-images/
(including the Milky Way Core image: #Milky-Way-Core)

- Fetch the page and collect ALL of Roman's first images, at the highest
  resolution available (full-size downloads, not page previews). Record
  for each: title, target, filters/bands, pixel scale/field if stated,
  credit and licence.
- Also check MAST for the underlying calibrated Roman commissioning /
  first-look data products behind these images, and add those to the
  calibrated reference set when available.
- Uses:
  - Mode A look: these are the target "ideal space telescope" appearance
    for Roman's near-infrared bands (colour composites, sharpness, depth,
    dynamic range, how stars and diffraction spikes look in Roman images).
  - Milky Way Core image: primary reference for S5 interior views looking
    towards the Galactic centre: stellar density, dust lanes and clouds
    against the bulge, colours, and bright-star appearance in the NIR.
  - Galaxy / field images: references for NIR galaxy appearance, faint
    background galaxies and star fields at Roman resolution.
  - Roman band presets: check that the Roman survey preset's colour
    mapping, PSF and spikes match these images.
- Processed release images are for visual reference and the Mode A judge
  mix. Flux/colour calibration uses the calibrated MAST products only.
- Split into DEV / HOLDOUT like other references (keep at least the
  Milky Way Core image and one galaxy image in HOLDOUT for judge tests if
  enough images exist; otherwise use crops of different regions as
  separate DEV and HOLDOUT tiles).
- Keep checking the page and MAST for new Roman releases (more first-light
  and early science images are expected) and add them as they appear.

### Mode A judges and critics
- Feedback and scoring judges for Mode A use **only** the high-resolution
  reference set, at full native resolution (crop native-resolution tiles
  if needed rather than downsampling).
- Visual critics for Mode A must be instructed explicitly:
  `"Penalise blur, lack of fine structure and soft edges as strongly as any other flaw. The target is the sharpness and detail of HST/JWST images."`
- Survey cutouts are used **only** for Mode B.

## Additional priorities (user-authorised)

### 1. Reference coverage: every telescope and survey, high quality
- Build the reference set across ALL supported instruments, at full
  resolution: GALEX, SDSS, Legacy Surveys/DESI, HSC, HST (ACS/WFC3), JWST
  (NIRCam/MIRI), Euclid (VIS/NISP), Spitzer, WISE, Herschel, Roman (when
  available), plus ESA/Hubble, ESA/Webb and Euclid ERO full-resolution
  releases for the look of Mode A.
- For each instrument/survey: at least 30 DEV + 30 HOLDOUT references
  spanning galaxy types, inclinations and features, including dust lanes,
  bright stars and busy backgrounds.
- Colour matching per survey: compare colour–colour distributions,
  colour gradients and component colours (bulge, arms, HII regions, dust
  lanes, stars) between renders and references in calibrated units, and
  check that each survey's composite colour mapping follows that survey's
  published conventions. Colour mismatches are scored like structural ones.
- Structure matching: every physical structure in the references (arms,
  bars, rings, dust lanes, HII regions, bulge shapes, outer discs, tidal
  features, background galaxies, bright saturated stars) must have a
  counterpart that matches in shape, scale, contrast and colour, and is
  astrophysically justified under the physics checklist.

### 2. Seamless flight (SpaceEngine-like) and close-range performance
Goal: free flight anywhere, from far outside the galaxy to inside the disc,
with no lag, hitching or popping, at every point along the way.
- Flight controls: free 6-DOF fly mode plus an orbit mode; smooth
  acceleration/deceleration; speed that scales automatically with distance
  to the nearest structure (logarithmic), so the same controls work from
  100 kpc to 1 pc; "go to" (click a target to fly there smoothly); no
  clipping into splats.
- Streaming detail: prefetch LOD/detail ahead of the camera along its
  velocity; generation and tree updates in workers; per-frame work budgets
  so nothing blocks rendering.
- Smoothness targets on the target Mac (Chrome/WebGPU), measured on
  scripted fly-throughs S1–S6 including fast flights into and along the
  disc: p50 ≤ 16.7 ms, p99 ≤ 25 ms, no frame > 50 ms, no main-thread long
  tasks > 50 ms, no GC pauses visible as hitches.
- Close range and interior are the priority: overdraw from large nearby
  splats, near-plane handling, dust ray-march cost and LOD churn when
  moving fast. Profile these first.
- Never fix performance by reducing native resolution or detail (existing
  rule).

### 3. Fix performance monitoring (trustworthy telemetry)
- Audit the FPS counter and frame-time measurement (CPU submit time vs
  actual frame time; wrong averaging; vsync caps or throttled
  background/headless tabs; non-rAF timers; missing/misread GPU timestamp
  queries).
- Replace it with: frame times from rAF timestamps (rolling p50/p95/p99 +
  a small frame-time graph), GPU time per pass via timestamp queries (when
  supported; report clearly when not), CPU time per frame, splat counts per
  LOD level, and dropped/long frames.
- Validate it: compare against Chrome DevTools Performance recordings on
  the same camera path. Numbers must agree within ~5%. Document the check.
- The automated perf suite must use the same validated measurements, run
  in a real (non-throttled) browser window, and record results in
  realism_state.md.

### 4. GUI redesign
- Replace the current mess of sliders and panels with ONE collapsible side
  panel, organised into clearly labelled sections, for example:
  Galaxy (type/preset, structure) · Stars & populations · Dust & gas ·
  View (survey/band, Mode A/B, tonemap) · Camera & flight · Performance.
- Sensible defaults; advanced settings hidden under "Advanced" in each
  section; presets at the top; search/filter for settings.
- Remove the camera-controls info panel. Replace it with a compact help
  overlay (press ? or H) and tooltips.
- Optional pop-out/floating windows (draggable, dockable back into the
  panel) for performance telemetry, band/spectrum view and comparison with
  reference images.
- A clean "presentation" mode that hides all UI (toggle with a key).
- Keyboard shortcuts for common actions, listed in the help overlay.
- Visual style: minimal, dark, consistent spacing and typography, readable
  over the render; no overlapping panels.
- Add the GUI to the visual critique loop: a UI critic reviews screenshots
  for clarity, organisation and consistency each time the UI changes.

### 5. Priority order for the next iterations
1. Complete Mode A sharpness/detail restoration & baseline, and fix
   performance monitoring (so all later perf numbers are trustworthy).
2. Close-range / interior performance and seamless SpaceEngine-like flight.
3. Reference coverage across all instruments (`≥30 DEV + ≥30 HOLDOUT` each,
   full resolution) + colour and structure matching per survey.
4. Single-panel GUI redesign + UI visual critic.
Then continue the normal loop under all rules.

## Scientific workflow extensions (user-authorised)

### 1. Ablation studies (every 3 milestones)
- For each toggleable module/mechanism, render with it switched off and
  re-run the metric suite and feedback judge on the same DEV sample.
- Record in docs/realism_ablations.md: mechanism, metrics with/without,
  change in judge detection rate, physics test changes.
- Note: this shows a mechanism's importance within our model, not that it
  uniquely explains real galaxies. Word conclusions accordingly.

### 2. Mechanism discovery log
- Maintain docs/realism_mechanisms.md: one entry per new physical or
  morphological mechanism introduced (e.g. "dust lanes tied to density-wave
  shocks", "Hα set by ionising photons"): iteration introduced, what it
  replaced, why (which critique/metric), measured effect, ablation result.

### 3. Branching on stalled features
- If a feature hasn't improved for 3 iterations, try 2–3 genuinely
  different approaches on separate git branches (different mechanism, not
  just different parameters), evaluate each with the full suite, merge the
  best, and log the alternatives and their scores. Keep losing branches
  for reference.

### 4. Population-level realism
- Sample a population of galaxies (≥200) from the generator's parameter
  prior and compare distributions, not just individual galaxies, against
  real populations: Galaxy Zoo vote fractions (arm count, bar, bulge
  prominence, edge-on, merger), colour–magnitude distribution, size–
  luminosity, inclination distribution.
- Flag missing diversity (types or features the real population has that
  the generator rarely or never produces).

### 5. Viewing-angle (3D) consistency
- Render the same galaxies at many inclinations/orientations and check
  that inclination-dependent statistics (attenuation, colours, apparent
  axis ratios, dust lane visibility) match observed trends and stay
  physically consistent between views.

### 6. TNG50-SKIRT Atlas benchmark
- Add the TNG50-SKIRT Atlas (multi-wavelength mock images of TNG50
  galaxies from several viewing angles, with dust-free versions and
  physical property maps) to the reference set as simulation references.
- Use it to test geometry and light transport separately: compare our
  dust-free renders with its dust-free images, and our attenuation (ratio
  of with-dust to dust-free) with its attenuation, per band and inclination.
- Simulation references keep their lower priority versus real
  observations.

### 7. Galaxy-JEPA encoder as a diagnostic (only after JEPA runs finish)
- Do NOT start this until no Galaxy-JEPA training run is active. CPU
  inference only.
- Use a frozen checkpoint. Compare embedding distributions of real (SDSS-
  like) galaxies vs Mode B SDSS-matched renders, and use its known
  latent directions/probes to produce diagnostics like "bars too
  prominent", "multi-arm spirals under-represented".
- Diagnostic only: it may feed "Top open issues", but it must never be an
  optimisation target or part of pass/fail criteria, and it's only valid
  for SDSS-like Mode B renders. Keep it out of the judge suites.

### 8. Related work (add to research notes; verify each citation exists and is described correctly before relying on it)
- AlphaEvolve (LLM-driven evolution of programs against evaluators)
- "Procedura" (2026; agents writing procedural 3D as code with a visual
  critic): verify
- Neural anomaly detection for rating galaxy simulations against
  observations (2024): find the exact paper
- ERGO-ML (comparing simulated and observed galaxies in learned
  representation spaces)
- "SE3D" (2026; radiative transfer emulation with parametric 3D models):
  verify
- Smith et al. 2022, realistic galaxy image simulation with score-based
  generative models (includes real-vs-synthetic comparisons)
Note anything closely overlapping our approach, for an eventual write-up.

### Unchanged
- Physics, performance and Mode A detail remain hard constraints, not
  terms in a weighted sum.
- The loop never modifies the evaluation framework, judges, HOLDOUT or
  thresholds.

## New issues and priorities (user-authorised)

### 1. Stars: realistic occlusion, extinction and brightness
- Every star (foreground, disc stars, background stars) and every
  background galaxy must have its brightness and colour set by the dust
  along its actual line of sight to the camera, computed through the same
  3D dust field as everything else:
  - in front of the disc: full brightness, large PSF and spikes
  - behind/inside the disc: dimmed and reddened by the line-of-sight
    optical depth, with a smaller apparent PSF/spikes; invisible behind
    thick dust
  - background galaxies seen through the disc: visible through thin
    regions, hidden behind dense lanes (as in real overlapping-galaxy
    images)
- PSF size, halo and diffraction spike length/brightness must follow the
  star's observed (post-extinction) flux, using the same rules that
  determine saturation and spike size in real instruments. Spikes never
  appear on stars that are too faint after extinction.
- Must update continuously as the camera moves (in fly and orbit modes),
  including when flying into the disc: stars move from in front of dust to
  behind it and dim smoothly.
- Bug check: stars look different between orbit and fly camera modes.
  Find out why and make both modes render the same stars identically.
- Performance: per-star extinction via cheap lookups (e.g. precomputed or
  cached optical depth along view rays, low-res τ maps, or GPU ray marches
  amortised across frames). Measure the cost.
- Look for other uses of the same system (e.g. dimming and reddening of
  star clusters and HII regions behind lanes, background galaxies used as
  a visual cue for dust depth).

### 2. Light that feels like light
- Physically based HDR pipeline: linear radiance, exposure, PSF-based
  glare and bloom (from the optics/PSF model, not a generic blur), so
  bright stars and cores glow like real images.
- Reactive lighting: dust and gas respond to nearby light: reflection
  nebulae (blue scattered light near young stars), illuminated cloud
  edges, emission nebulae lit by their ionising stars, dust silhouettes
  against bright backgrounds. Most visible at close range and inside the
  disc.
- Compare with HST/JWST nebula close-ups (Orion, Carina, Eagle, 30 Dor)
  and Roman first images.

### 3. Photorealistic artefacts (optional toggles, Mode A and B)
- Diffraction spikes per instrument with correct structure (e.g. HST
  4-spike, JWST 6+2-spike with hexagonal structure, ground-based telescopes
  per their spider vanes), length and brightness scaling with flux,
  chromatic structure where real.
- Saturation and bleed trails (CCD column bleeding), halos and ghosts,
  satellite trails (realistic width from the PSF, brightness variation and
  glints, correct orientation and length), cosmic rays (in single exposures).
- Match each against real examples from the reference library, per
  instrument. Score them in the critique loop like any other feature.

### 4. Micro-scale structure (top visual priority)
The large-scale structure is broadly right; the small-scale structure is
too repetitive, too round and artificial.
- Replace round blobs for star-forming regions and nebulae with
  hierarchical, irregular structure: clusters within complexes within
  arm segments, following observed clustering (power-law two-point
  correlation of young clusters); HII regions with irregular shapes,
  shells, bubbles, ionisation fronts and filaments, not discs.
- Use turbulence-like density fields (lognormal statistics, power-law power
  spectra similar to measured ISM spectra) with anisotropy along arms; no
  visible repetition or tiling at any scale.
- Measure against high-res references (PHANGS-HST/JWST/MUSE, M51, M74,
  M83, nebula close-ups): small-scale power spectra, structure functions,
  clump size/shape/luminosity distributions, clustering statistics.
  Add a "repetition" check (autocorrelation peaks, duplicate patterns).

### 5. Dust: turbulent, not stripy
- Research how dust structure is measured and simulated (ISM turbulence,
  PHANGS-JWST dust/PAH maps showing filaments, feathers, bubbles and holes;
  radiative transfer codes' dust models).
- Dust should be multi-scale and turbulent: filaments, feathers/spurs at
  angles to arms, clumps, holes and bubbles cleared by star formation,
  irregular edges. Avoid regular parallel stripes.
- Compare with references using power spectra, anisotropy (orientation
  distribution of dust structures), filament width/contrast
  distributions and covering fraction, per band.

### 6. Mergers (major rework)
- Research how mergers are properly simulated and rendered: classic
  restricted three-body models (Toomre & Toomre 1972) for tails/bridges;
  self-gravitating N-body (+ gas) simulations; public merger simulation
  databases (e.g. GalMer) and merger snapshots from cosmological
  simulations (TNG50, with SKIRT mocks where available).
- Likely root cause: the current merger dynamics are too crude. Options to
  evaluate:
  - precomputed N-body merger snapshots (from a database or run offline,
    e.g. GADGET-4/SWIFT or a custom N-body) used as the 3D scaffold, with
    procedural detail added on top
  - a GPU (WebGPU) N-body with softening, dark matter halo potentials and
    dynamical friction, run once per merger configuration and cached
  - in both cases: stars and gas evolve differently; star formation
    triggered in compressed gas (bridges, nuclei, overlap regions); dust
    follows the gas
- References: Antennae, Mice (NGC 4676), Tadpole, Cartwheel, Arp atlas,
  Galaxy Zoo mergers, HST interacting-galaxy images, sorted by stage and
  mass ratio. Match tail lengths, widths, surface brightness, colours,
  clumpy star formation along tails, and overall morphology per stage.
- Mergers are scored as their own feature with their own physics checks
  (tidal features consistent with the encounter geometry and stage).

### 7. Performance (again)
- Re-profile with the validated monitoring, focusing on: per-star
  extinction, glare/bloom, close-range and interior views, mergers (N-body
  cost), and turbulent dust at high zoom. Same targets as before: p50 ≤
  16.7 ms, p99 ≤ 25 ms, no frame > 50 ms on the target Mac.

### Priority order for the next iterations
1. Orbit vs fly camera star inconsistency (bug).
2. Micro-scale structure (star-forming regions, nebulae) and turbulent dust.
3. Star extinction/occlusion + light/glare pipeline (followed by physically
   based camera).
4. Mergers rework.
5. Photorealistic artefacts.
6. Performance re-profiling (throughout; never trade away Mode A detail).

## Physically based camera (user-authorised)
One camera model used by both modes: Mode B sets it from each survey's
real instrument; Mode A exposes it to the user.

### Parameters
- Aperture (telescope diameter): sets collecting area (brightness) AND
  diffraction-limited resolution (PSF width ∝ λ / D). A larger aperture
  should visibly sharpen the image.
- Focal length / f-ratio: sets pixel scale and field of view.
- Exposure time and number of stacked exposures: set signal and noise.
- Detector: quantum efficiency per band, gain, full-well capacity
  (saturation level), read noise, dark current, sky background.
- Optics: obscuration and spider vanes (which set the diffraction spike
  pattern), optional optical imperfections (halos, ghosts).
- Presets: e.g. "Hubble ACS/WFC", "JWST NIRCam", "Roman WFI", "Euclid VIS",
  "ground survey (Legacy Surveys/DECam)", "amateur telescope + camera",
  "human eye (naked eye)". "Ideal space telescope" stays the Mode A default.

### PSF from pupil geometry (Fourier optics)
- Define each camera's pupil: aperture shape and diameter, central
  obstruction, spider vanes (count, width, orientation), mirror segmentation
  (e.g. JWST hexagonal segments), optional wavefront errors.
- Compute PSF(λ) = |FFT(pupil(λ))|² and integrate over each band's
  throughput to get a polychromatic PSF per band. Precompute into textures
  (per camera preset and band), with high oversampling and enough extent
  to capture long spikes and halos; recompute only when the camera
  changes.
- Diffraction spikes, Airy rings, halos and their colour fringing must come
  from these PSFs, not hand-drawn shapes. Apparent spike length and halo
  extent follow from each star's flux (after extinction) relative to the
  noise/sky level and saturation.
- Validate against published instrument PSFs (e.g. STPSF for HST/JWST/Roman,
  TinyTim for HST) and real bright stars in the reference library.
- For bright stars, render the PSF with a cheap sprite/texture lookup
  (scaled by flux) so many spiky stars stay within the frame budget.

### Consistency rules
- Noise, saturation, bleed trails, diffraction spikes, halos and glare must
  all follow from these parameters and each star's observed flux (after
  dust extinction): a longer exposure means more stars saturate, longer
  spikes and bleeds, lower relative noise. No independent "spike size" or
  "noise" sliders that contradict the camera settings.
- Mode B uses each survey's real camera configuration through the
  forward model (unchanged rules: applied to a copy at comparison time).
- In Mode A, "perfect optics/no noise" remains available and default for
  the ideal-telescope look; realistic camera effects are optional toggles.

### HDR and exposure
- Render linear radiance in HDR (float buffers) throughout; tonemap only at
  the end.
- Tonemapping options: astronomical (Lupton asinh, survey conventions) and
  cinematic (filmic/ACES-style). Keep colours consistent with calibration.
- Auto exposure: metering modes (whole frame, centre-weighted, spot on the
  target galaxy), based on a luminance histogram with percentile clipping,
  and smooth temporal adaptation (eye-adaptation style, configurable speed)
  so flying from dark space into a bright core adapts gradually without
  flicker. Manual exposure override.
- HDR display output where supported (e.g. WebGPU canvas extended
  tone mapping with a float16 canvas format in browsers that support it),
  with an SDR fallback.
- Optional motion blur for fast flight (off by default).

### Tests
- Doubling aperture halves PSF width (at fixed wavelength) and increases
  collected flux by 4×.
- Doubling exposure doubles signal and improves SNR by √2 in the
  sky-noise-limited regime.
- Stars saturate at the full-well level, and the saturation radius and
  spike length grow with flux as in real data (compare with reference
  stars per instrument).
- Auto exposure: no flicker on scripted fly-throughs; adaptation time
  within the configured range.
- Performance: the camera/HDR/auto-exposure pipeline stays within the
  frame budget (histogram via GPU compute, reduced resolution).
