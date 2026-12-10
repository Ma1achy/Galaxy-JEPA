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
