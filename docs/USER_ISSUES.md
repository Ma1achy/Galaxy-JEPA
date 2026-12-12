# User issues backlog: Galaxy Splat / Rosse photoreal renderer

Compiled 2026-12-12 from the transcripts listed below. Nothing in them was acted on.

**Limits of coverage**

- Long pasted messages were read in part: the ink-session pastes up to 600 characters, and some Codex specs by section only.
- Antigravity's `history.jsonl` cuts pastes at about 8 KB. That cut both goal texts (filled in from the archived `realism_goal.md`) and the 12-10 22:52 and 22:57 pastes.
- `~/.gemini/antigravity` and `~/.gemini/history` returned no renderer matches.
- Research notes 14–19 were grepped, not read in full.

## Sources and labels

- **CC-main**: the Claude Code session of 11–12 Dec 2026 that restructured the renderer. Includes his mid-turn messages.
- **CC-ink**: the Claude Code session in the Rosse repo, 9 Oct – 10 Dec 2026. It covers the **hand-drawn ink engine**, which is an ancestor of this renderer, so only complaints that carry over are kept. Ink-only tweaks (pen wobble, knockout halos, asset scans) are left out.
- **CX**: his own short messages in the Codex session of 11 Dec 2026 (02:05–15:47).
- **CX-spec**: the long specs he pasted into that Codex session, apparently LLM-drafted. They are counted once per paste.
- **AG**: his own messages to Gemini in the Antigravity CLI, 9–11 Dec 2026.
- **AG-spec**: the goal and addendum texts he pasted into Antigravity, 10 Dec 2026.
- **AG-fb**: model-written image feedback he pasted into Antigravity, 12-10 01:54.
- **DOC**: `docs/RENDERER_ARCHITECTURE.md` (ARCH), `AGENTS.md` and `docs/realism_bugs.md`.
- **critic**: the renderer findings from `datasets/splat_realism_bench/critic/matrix_v1/table.md` ("most actionable issues") and `calibration_v1/table.md` (example critiques). The harness caveats are applied: Euclid cells ran JWST optics, and close-up cells sit inside the structure.

The Galaxy-JEPA ML session (Sep–Nov) and the Four and Principia sessions have no renderer content.

## Columns

- **Recurrence (×n)** counts distinct occasions: one source at one time, with a pasted spec counted once.
- **Status**:
  - **done** means he said it was fixed, or a commit shows it.
  - **addressed-by-plan** means a migration step in ARCH delivers it.
  - **open** means neither.
- **Track** uses the ARCH steps:
  - J1–J4, C and A;
  - G (galaxy model), O (observation), S (spectral) and U (scale).
- **UNPLANNED** means no migration step delivers the item. Some of these are only mentioned in a research amendment. They come in two kinds:
  - **Structural gaps**: the plan has no home for the item, or contradicts it.
  - **Loop content**: the look of individual elements (arms, dust, HII, bulge and so on). By design this is left to the optimisation loop after the migration, but no step or loop target names it either.

## Backlog

| id | area | issue | source(s), recurrence | status | track / step |
|---|---|---|---|---|---|
| M1 | Mergers | "Mergers look awful" / "completely wrong and different" / "weird and buggy and messy". Merger scenes do not resemble real interacting galaxies (tails, bridges, stage-dependent look). | CC-main 12-11, 12-12; AG 12-09 22:52, 12-10 01:56; AG-spec 12-10 18:18 §6, 22:57; CC-ink 10-10, 10-11 (×3), 11-11; DOC AGENTS known gaps; critic; ×11 | addressed-by-plan | G2, G3, G5 |
| M2 | Mergers | Mergers go through a separate, older code path: progenitors at t=0 differ from isolated galaxies (tightly wound, concentric rings, 6–7 radial bands). One generator must build both. | CC-main 12-11 16:29; AG-spec 12-10 22:59; CC-ink 10-10 ("unify the merger path"); DOC ARCH (three galaxy paths); ×4 | addressed-by-plan | G1–G3 (zero-mass invariant) |
| M3 | Mergers | Merger dynamics unrealistic: arms do not rotate, galaxies fling apart then "rearrange back into a spiral". Asked for dark matter halos, enough mass, a real N-body including gas. | CC-ink 10-11 (×2), 10-13, 11-11 (×2); AG-spec 12-10 18:18 §6, 22:57 §4–5; ×6 | addressed-by-plan (partial) | G3 (N-halo + test particles, dynamical friction) |
| M4 | Mergers | Full self-gravitating N-body with gas ("do a full N body", "for every star") rather than restricted test particles; hot components are authored, not simulated. | CC-ink 11-11 (×2); AG-spec 12-10 18:18 §6; ×2 | open | UNPLANNED (ARCH Risk 2 calls it a separate project) |
| M5 | Mergers | Progenitor character destroyed: all mergers end up the same jumble; a spiral should keep its arms next to an elliptical. | CC-ink 10-10; ×1 | addressed-by-plan | G3 (deform the component model) |
| M6 | Mergers | Needle-like radial streaks, "explosions" round nuclei, straight diffuse tails, weak bridges, saturated starburst centres. | AG-spec 12-10 22:57; CC-ink 11-11 (straight strokes); critic decals/merger; ×3 | addressed-by-plan | G3 (J replaces fallback normal), G5 (capped shock SF) |
| M7 | Mergers | Mergers should appear at random stages (fly-bys, early, late remnants) and cover a range of mass ratios. | CC-ink 10-09 22:17; AG-spec 12-10 02:16 (reference stages); ×2 | addressed-by-plan | G3 (JSPAM / Identikit presets as scene data) |
| M8 | Mergers | Time scrubbing must be path-independent: no accumulated deformation or stale buffers when scrubbing backward or revisiting t. | AG-spec 12-10 22:59 §5; ×1 | addressed-by-plan | G3 (map against reference state) |
| M9 | Mergers | Clumpy star formation along tails and in compressed gas; gas and stars behave differently; dust follows gas. | AG-spec 12-10 02:10, 18:18 §6; ×2 | addressed-by-plan | G5 |
| M10 | Satellites | Satellites placed close to the core look artificial; vary type and placement (compact dEs near, diffuse dwarfs far out). | AG-fb 12-10 01:54; ×1 | addressed-by-plan | G2 + research amendment (b) satellites |
| D1 | Dust | Dust needs far more realistic structure: "too streaky and layered", not "3D cloud-like"; turbulent, filamentary, feathers, holes and bubbles, not parallel stripes. | CC-ink 10-09 ("dust is unrealistic"); AG 12-10 00:43, 21:56; AG-spec 12-10 14:55, 18:18 §5; CX-spec 12-11 04:43 §3; CC-main 12-11 23:12; critic; ×8 | open | UNPLANNED (loop content; (d) names ray-marched noise volumes, but no step builds them) |
| D2 | Dust | Dust lanes on the concave or leading edge of arms and bars, with a dust → HII → blue-cluster sequence across each arm and inner lanes spiralling into the nucleus. | AG-spec 12-10 02:10, 14:55; critic bar (lane centred on bar axis); ×3 | open | UNPLANNED (loop content) |
| D3 | Dust | Dust behaves wrongly by band: tan glowing lanes in UV instead of dark silhouettes; too much contrast in NIR; absorption compositing applied in MIR emission palettes. | AG-fb 12-10 01:54; critic roman/edge-on, jwst_miri; ×2 | addressed-by-plan | S1 (Draine opacity; no scattering above 5 µm) |
| D4 | Dust | Two dust curves coexist, and the scrubber's hand-made curve is about 2× too steep in the FUV. | DOC ARCH (research amendment c); ×1 | addressed-by-plan | S1 |
| D5 | Light transport | Energy balance and reactive light: absorbed UV/optical re-emitted in IR; reflection nebulae, lit cloud edges, god-rays; dust heated by local starlight. GS-12: the balance check compares a field with itself. | AG 12-10 00:43 ("godrays"); AG-spec 12-10 02:10, 18:18 §2; CX-spec 12-11 02:37; DOC bugs GS-12; ×4 | open | UNPLANNED (probe cache is in amendment (d); no S/O step delivers it) |
| D6 | Interior | Inside the disc: gaps, dark areas or clipping; the camera should sit inside the dust, and the far disc should read as a Milky Way band with dark rifts. | AG 12-10 17:10; AG-spec 12-10 02:06; ×2 | addressed-by-plan (partial) | U2, U3 (shells, camera-centred clipmap) |
| H1 | HII / star formation | Star-forming regions read as "glitter" and round coloured blobs. Wanted: hierarchical, irregular complexes (clusters inside complexes inside arm segments) with shells and ionisation fronts. | CX-spec 12-11 04:43 §2, §4; AG-fb 12-10 01:54; AG-spec 12-10 14:55, 18:18 §4; AG 12-10 22:06; CC-main 12-11 23:12 ("bits of nebulae"); critic; ×7 | open | UNPLANNED (loop content) |
| H2 | HII / star formation | Hα and other lines set by the local ionising photon rate, not by an independent dial; replace the shader [OIII]/Hα tints. | AG-spec 12-10 02:10; DOC ARCH (c) one ionising budget; ×2 | addressed-by-plan | S2 |
| H3 | Gas | Diffuse gas is a saturated fog with no filaments, bubbles or cavities; pink emission is disconnected from its environment. | CX-spec 12-11 04:43 §4; critic phangs_jwst/merger; ×2 | open | UNPLANNED (loop content) |
| H4 | Scatter | Uniform sprinkle of blue points outside the arms, a sparkly particle halo, and a dotted circular artefact at the disc edge. | AG-fb 12-10 01:54; AG-spec 12-10 14:55; ×2 | open | UNPLANNED (loop content) |
| S1 | Stars | Far too few stars inside galaxies ("majorly increased so it's actually realistic", "endless, infinite sea"); zooming should reveal more and more stars. Intended design: (a) the resolved/unresolved split is set by the camera's limiting magnitude at the current distance; (b) resolved stars are drawn on demand per LOD cell, seeded, from the population's luminosity function; (c) resolved light is subtracted from the diffuse component, so flux is conserved; (d) brightnesses follow the LF. | AG 12-09 19:47, 22:52, 12-10 21:54; CC-main 12-12 01:52; CX-spec 12-11 04:43 §6; ×5 | open | UNPLANNED by the stated rule. Note 17 §4.4 and ARCH (a) give (b)–(d): brightest-first per cell, levels opened by apparent flux, unresolved remainder carried as the expectation. Neither ties the split to the instrument's limiting magnitude (a). Would sit in G4 (in-galaxy star streaming) and U4 |
| S2 | Stars | Stars all look the same size, brightness and colour; they need a steep (power-law) luminosity function and perspective-correct apparent brightness. | AG 12-10 22:34; AG-fb 12-10 01:54; CC-ink 10-09 21:49; critic (identical field stars); ×4 | addressed-by-plan (partial) | U4 / note 17 (IMF sampling); O2 |
| S3 | Stars | Stars flicker or pop in and out inside the disc. | AG 12-10 16:54, 22:34; DOC GS-07, S6 flux discontinuity; ×3 | addressed-by-plan | O2 (point-source list), U1 (Philox RNG) |
| S4 | Stars | Close stars should become sharp points with PSF and spikes, not "remaining fuzzy" Gaussians; zoom should sharpen. | AG 12-09 22:52; AG-spec 12-10 02:06 (interior), 14:53; ×3 | addressed-by-plan | O2 (a star is a unit-integral PSF) |
| S5 | Stars | Resolved sparkle appears where distance and PSF could not resolve it; sub-PSF knots render as hard 1–2 px squares. Visibility must follow angular size versus PSF. | AG-fb 12-10 01:54; CX-spec 12-11 04:43 §6; critic (star_too_sharp, field_population); ×3 | addressed-by-plan | O2 (stamping + extended convolution) |
| S6 | Stars | Occlusion: stars behind or inside the disc must dim and redden through the same dust, and spikes and bloom shrink with obscuration. Currently "doesn't always properly work". | CC-ink 10-09 21:21, 21:22, 23:28; AG-spec 12-10 18:18 §1; AG 12-10 22:03; ×5 | addressed-by-plan | O2 (per-band flux after extinction, PSF stamped later) |
| S7 | Stars | Stars render differently in orbit and fly camera modes. | AG-spec 12-10 18:18 §1; ×1 | open | O1 (preset placed at the camera); verify after O2 |
| S8 | Stars | Bright stars should bloom and glow from the optics/PSF model, not a generic blur; HDR throughout. | AG 12-10 22:03; AG-spec 12-10 18:18 §2, 18:19; ×3 | addressed-by-plan | O2, O5 |
| S9 | Stars | Star sprites and star groups do not billboard or move correctly in 3D ("drawn over the camera"). | AG 12-10 21:33; CC-ink 10-09 (×2), 10-09 21:18; ×3 | addressed-by-plan | O2 (point sources are scene objects) |
| S10 | Stars / sky | Milky Way foreground stars make no sense when orbiting or inside another galaxy: remove the big spiky ones; skybox tiny dots appear in the disc; background stars come from the MW field, not the deep field. Contradicted: at 21:51 he liked the subtle 3D MW stars, keeping the 3D starfield skybox. | AG 12-10 20:48, 20:49, 21:51, 22:17, 23:59; ×5 | open | UNPLANNED (ARCH (d) keeps MW foreground stars in the point list; no context rule) |
| S11 | Stars | Field-star density wrong per survey: too crowded and uniform (SDSS, GALEX, NIRCam), yet absent from SDSS stamps after the forward model; UV fields should drop cool stars; resolved giants coloured hot. | AG-fb 12-10 01:54; critic matrix + calibration (×6 empty field); ×3 | addressed-by-plan (partial) | O2–O3 + amendment (e) field content; density calibration unassigned |
| S12 | Stars | Stars sit too far out of the disc plane; the disc is too thick (ink engine). | CC-ink 10-09 21:45, 22:05; ×2 | open | G1 (scale heights by population); Rosse-ink, transfers |
| P1 | Spikes / PSF | Nearby stars with big spikes "need a lot of visual improvement": per-instrument structure (HST 4, JWST 6+2), length and brightness scale with flux, from pupil FFT, not hand-drawn; rings too repetitive. | AG 12-10 01:56; CX-spec 12-11 04:43 §7; AG-spec 12-10 18:18 §3, 18:20; CC-main 12-11 23:12; DOC GS-06, GS-09; critic; ×6 | addressed-by-plan | O1, O2 |
| P2 | Camera stack | The camera/telescope/PSF/filter simulation must be global, applied to everything that emits light: "it all needs to be global". No per-subsystem PSFs, no display-only instrument, no separate Python forward model. See the cross-check below. | AG 12-10 20:51; CC-main 12-12 01:48; AG-spec 12-09 18:10 §6; CX-spec 12-11 02:44 §1; DOC AGENTS known gaps; ×5 | addressed-by-plan (partial) | O1–O5. The second (Python) forward model is UNPLANNED: P3 |
| P3 | Camera stack | `tools/realism_loop/forward_model.py` (and the Python twin) remain a second observation model. The survey-matched stamps that loop scoring judges come from it, not from the GPU stack. | CC-main 12-12 01:48 (via coordinator); DOC ARCH O gate, verdicts; ×1 | open | UNPLANNED. The O gate compares it with the GPU stack on the scene tap, but no step retires it, and loop.py still builds survey stamps with apply_mode_b_forward_model, not with the GPU stack |
| P4 | Spikes / PSF | Validate PSFs against STPSF/TinyTim and real calibration stars (FWHM, encircled energy, wings); stamps must not be truncated squares. | AG-spec 12-10 18:20; CX-spec 12-11 02:44 §6; critic (square 165 px stamp); ×3 | addressed-by-plan | O2 |
| P5 | Spikes / PSF | Missing instrument pupils and presets: no Euclid pupil, no DECaLS grz, no HST ACS-only, no VIS/NISP-only presets. | critic capability gaps; ×1 | addressed-by-plan | O1 (TelescopePreset as data) |
| C1 | Camera | A real camera in space: exposure, aperture, focal length, f-ratio, QE, gain, full well, read noise. Saturation, spikes and noise all follow from them, with no contradicting sliders. "Choosing JWST should look like JWST." | CC-main 12-11 16:16; AG 12-10 20:54; AG-spec 12-10 18:19; CX-spec 12-11 02:44 §3; ×4 | addressed-by-plan | O1, O3 |
| C2 | Camera | HDR and adaptive exposure (metering modes, smooth adaptation, manual override, HDR display); two overlapping "exposure" controls exist. | CC-main 12-11 16:16; AG-spec 12-10 18:19; AG 12-10 22:10; ×3 | addressed-by-plan | O5 (meter calibrated), A |
| C3 | Detector | Noise must come from a physical model (Poisson, read, sky), not a grain overlay; it is currently uniform deviates with a clamp that biases faint flux. | CX-spec 12-11 04:43 §8; AG-fb 12-10 01:54; DOC ARCH corrections; ×3 | addressed-by-plan | O3 |
| C4 | Artefacts | Artefacts "don't look good": satellite trails are straight vector lines (achromatic, too bright, no noise); ghosts are random discs; cosmic rays are 7 static segments. GZ2 trails and reflections should be emulated better. | CC-main 12-11 16:16; AG 12-10 01:56; AG-spec 12-10 18:18 §3; CX-spec 12-11 02:44 §10; critic survey_artefacts (×4); ×5 | addressed-by-plan | O4 (+ amendment e) |
| C5 | Artefacts | Artefacts at the correct pipeline stage, fixed to the detector, "like raindrops on a windshield": they must not zoom with the scene; detector artefacts currently bypass noise and PSF. | CC-main 12-11 16:16; CC-ink 10-09 14:51, 21:18, 10-11 19:57; DOC AGENTS known gaps; ×4 | addressed-by-plan | O4 |
| C6 | Artefacts | Artefact rates statistically realistic (often none); independent observation seed; ground-truth masks. | CX-spec 12-11 02:44 §11; ×1 | addressed-by-plan (partial) | O4, O5 (mask plane) |
| C7 | Outputs | Scientific export: FITS with WCS, variance/exposure maps, artefact masks, physical component maps. | CX-spec 12-11 02:44 §17; ×1 | open | UNPLANNED (readback taps only) |
| C8 | Instruments | Atmosphere and seeing for ground surveys; interferometric (ALMA/VLA) and X-ray photon-counting acquisition. | CX-spec 12-11 02:44 §7–8; ×1 | open | UNPLANNED (`detector_type` field only) |
| C9 | Survey match | Survey-matched output must equal the real pipeline (pixel grid, PSF, sky, depth, stretch, format); plain downscaling is not allowed. SDSS sky moats and extended wings. | AG-spec 12-10 01:58, 14:38, 23:02; DOC amendment (e); ×3 | addressed-by-plan | O3, O5 |
| C10 | Modes | Mode A (native super-resolution) is the product; Mode B is a degraded copy. Never reduce Mode A detail to win Mode B or performance. | AG-spec 12-10 02:01, 14:36, 14:38, 14:53; ×4 | addressed-by-plan | O1 (ideal-instrument preset), stage taps |
| L1 | Palettes | Survey palettes and per-band colouring should match each survey; more palettes, more natural colour distribution. | AG 12-09 22:52, 12-10 20:54; CC-main 12-11 16:16, 23:12; AG-spec 12-10 14:49 §1; CC-ink 10-10 14:02; ×5 | addressed-by-plan | O5 (N→3 palette; GZ2 and Legacy stretches) |
| L2 | Colour / size | Renders are too blue (g−r about 0.32 mag low), bulge-poor and too compact (r50 about 1.4″ low) against SDSS; angular size is a framing knob, not physical h_R and D_A(z). | DOC AGENTS + ARCH (b); critic calibration (×6); ×2 | addressed-by-plan | G1 (physical size, colour priors), O2–O3, S1 |
| A1 | Arms | Arms too procedural: ribbons, hard edges, concentric rings, empty interarm, too symmetric; arms need pitch variation, branching, spurs, feathers, flocculence; "arms still need a bit of work". | CX-spec 12-11 04:43 §1; AG-fb 12-10 01:54; AG-spec 12-10 14:55; AG 12-10 21:56; critic (bead-strings, rings); ×5 | open | UNPLANNED (loop content) |
| A2 | Arms | Two-arm spirals often have both arms on the same side; arms should leave opposite bar ends at about 90°. | CC-ink 10-10 22:03, 12-07 15:41, 12-08 14:50; ×3 | open | UNPLANNED (loop content); fixed in the ink engine, unverified in photoreal |
| A3 | Bar | Bars look empty and sparse; bars must connect to arms and bulge astrophysically; bar barely recognisable (HST) or a flat saturated slab (MIRI). | CC-ink 12-08 18:16, 18:17; AG 12-09 22:52, 12-10 21:56; critic bar; ×4 | open | UNPLANNED (loop content) |
| A4 | Bulge | Bulges need a lot of work: compact intense nucleus, not a soft orange glow; core clipped to a flat plateau; too bright/warm in UV; bulge-poor at SDSS. | CC-ink 10-09 20:23, 10-10 18:30; AG 12-10 21:56; AG-spec 12-10 14:55; AG-fb; critic nucleus (×4); ×6 | open | UNPLANNED (loop content); core clipping → O5 |
| A5 | Ellipticals | Ellipticals "look like ass and unrealistic": flat-topped inner ellipse with a step to the halo, too blue, sharp edge instead of fall-off. | AG 12-09 22:52; CC-ink 10-10 10:05, 10-11 19:57; critic euclid/elliptical; ×3 | open | UNPLANNED (loop content) |
| A6 | Disc | Disc structure: age-ordered scale heights, outer fade or break, interarm filled with older light; outer disc built from blobby puffs or hard-truncated. | AG-spec 12-10 02:10, 14:55; critic outer_disc + calibration; ×2 | open | UNPLANNED (loop content) |
| A7 | Detail | "Very smudgy… no detail"; detail must keep increasing with zoom (HST/JWST sharpness at every scale); renders were getting blurrier. | AG 12-09 19:47, 22:52, 23:30; AG-spec 12-10 14:36, 14:53; ×4 | open | UNPLANNED (loop content; the raise-only detail metric was later dropped as untrusted) |
| A8 | Splat texture | Splats look round, streaky, "hairy" or like fractal camouflage; try noise inside splats, non-round shapes, blue noise; use other techniques where better. | AG 12-10 22:06, 22:07, 12-11 00:05; CC-main 12-11 16:16; critic (40 splat_rendering issues); ×4 | open | UNPLANNED (loop content) |
| A9 | Streams / jets / halo | Stellar streams, shells and jets must exist in 3D and look better; radio jets are "generic weird squiggles"; UV halo too bright. | CC-ink 10-09 22:20, 22:21, 10-11 19:57; AG-fb; ×3 | addressed-by-plan (partial) | S3 (jets/lobes), amendment (b) particle-spray streams |
| A10 | Component physics | Components must be physically related: arm offsets, age gradients, scaling relations, Strömgren HII sizes. | CC-ink 12-07 15:46, 12-08 18:17; AG-spec 12-10 02:10; CX-spec 12-11 02:41 §10; ×4 | open | UNPLANNED (loop content) |
| R1 | Presets | Many morphologies built by one component model; presets must take effect (an S0 renders as a two-arm spiral with HII; a dwarf irregular as a grand-design spiral). | CC-main 12-11 16:16; critic phangs_jwst/lenticular, jwst_miri/irregular; ×2 | addressed-by-plan | G1 (presets → scene-spec data) |
| R2 | Presets | Port all Rosse default scenarios; GZ2 vote-driven, super-resolved splat versions of GZ2 galaxies. | AG 12-09 22:52; CC-main 12-11 16:05; ×2 | addressed-by-plan | G1 (from-votes outputs a GalaxySpec) |
| R3 | Presets | Cover all the galaxy types and structures IllustrisTNG has. | AG 12-09 19:57; ×1 | open | UNPLANNED |
| R4 | Lensing | Lensing "needs a shitload of work": a white ghostly halo with no colour from the lensed source; it should lens the actual scene (foreground and background); stacked lenses; grazing arcs become straight lines. | CC-ink 10-09 (×4), 10-11 19:57, 11-11 20:16, 11-14, 12-07; AG 12-09 22:52, 12-10 22:04; ×9 | open | UNPLANNED (ARCH keeps the current remap) |
| R5 | Ink look | Keep the hand-drawn pen and chalk modes; photoreal is a separate mode. | AG 12-09 16:07–16:09; ×1 | done | photoreal/ package in Rosse (b46871b) |
| R6 | Ink look | Eventually port the improved physics back so the pen/chalk look benefits. | AG 12-09 16:08; ×1 | open | UNPLANNED (ARCH deletes splats-to-samples.wgsl, the port-back adapter) |
| T1 | Light transport | Accurate light transport and band simulation is an invariant: "we must always have accurate light transport physics". | CC-main 12-11 16:05, 16:16; AG 12-10 22:45, 22:47, 12-11 00:06; CX 12-11 13:23; ×6 | addressed-by-plan | S1 + (d) light-transport table |
| T2 | Conservation | "The whole render pipeline needs to be physically based maintaining mass, heat, light": units, conservation across LOD and detail modules, a conservation ledger end to end. | CC-main 12-12 01:52; AG-spec 12-10 02:10 (units, conservation); AG 12-10 22:52 (multiscale proposal); ×3 | addressed-by-plan (partial) | LOD moment guards + flux unit in readback; a pipeline-wide mass/energy ledger is UNPLANNED |
| T3 | Multiscale | Children conserve mass, luminosity and first/second moments; coarse dust carries effective τ for clumping. | AG 12-10 22:52; ×1 | addressed-by-plan | Existing split guards; amendment (c) sub-voxel clumping |
| T4 | Validation | Validate against offline RT (SKIRT, TNG50-SKIRT Atlas) and analytic slabs. | AG-spec 12-10 02:10, 16:22; ×2 | addressed-by-plan | S gates (mcrt_reference; ladder in amendment d) |
| W1 | Bands | Multi-wavelength from gamma and X-ray through UV, optical, IR to radio, from physical emitters; X-ray, gamma, radio are currently missing. | CC-main 12-11 16:16; AG 12-09 16:13; CX-spec 12-11 02:37 §3; DOC AGENTS; ×4 | addressed-by-plan | S3, S4 |
| W2 | Bands | Non-optical appearance wrong (UV bulge too warm, optical leaking into UV); all bands need improving against real references. | AG-fb 12-10 01:54; AG 12-09 22:52, 12-10 22:10; ×3 | addressed-by-plan (partial) | S1–S2; then loop |
| W3 | Bands | One galaxy across bands: changing wavelength must never regenerate the scene; dust consistent across bands. | CX-spec 12-11 02:37 §3, 02:52 §14; ×2 | addressed-by-plan | C (Scene/Instrument separation) |
| W4 | Bands | Real-time sweep from X-ray to radio; composites of more than 3 bands. | CC-main 12-11 16:16; AG-fb (showcase sweep); ×2 | addressed-by-plan | S (registry), O5 (N→3 palette) |
| W5 | Bands | Molecular gas (CO) and cold-dust submm tracers. | CX-spec 12-11 02:37 §3; ×1 | open | UNPLANNED (note 15: CO not modelled) |
| U1 | Scale | SpaceEngine-like: orbit a single star, zoom out to the galaxy, then to groups and clusters, with relative coordinates for precision. | CC-main 12-11 16:16, 16:43; AG 12-09 19:54; AG-spec 12-10 14:49 §2; CX-spec 12-11 04:34 §11; ×5 | addressed-by-plan | U1–U5 |
| U2 | Navigation | Flight feel: fly-camera mouse look "completely fucked", orbit camera buggy, zoom limit; wants distance-scaled speed, go-to target, no clipping into splats. | AG 12-09 19:06, 19:47, 22:52, 22:54; AG-spec 12-10 14:49 §2; ×5 | open | UNPLANNED (A rebuilds controls only) |
| U3 | Interior | Interior and close-range views realistic (Milky Way-from-Earth look); camera behaviour close in. | AG-spec 12-10 02:06; CX-spec 12-11 04:34 §5–7; AG 12-09 22:52; ×3 | addressed-by-plan (partial) | U2–U4; look is loop content |
| U4 | LOD | Blocky, pixelated "censoring" patches and a box-shaped blurry centre; LOD blending must be seamless; S6 popping. He noted it happens "not nearly as often" (12-10 22:00). | AG 12-09 22:52, 23:32, 12-10 13:21, 16:54, 22:00; DOC S6 flux p95; ×5 | addressed-by-plan (partial) | O2 (S6 star term), U2–U3; blocky-patch root cause unassigned |
| U5 | Rendering | Banding and horizontal lines when viewing the disc at grazing angles (a layering bug). | AG 12-09 19:47, 12-10 16:28; critic decals/edge-on stripes; CC-ink 10-09 21:25 (ink edge-on lines); ×4 | open | UNPLANNED |
| U6 | LOD | The refinement hierarchy was "half arsed": do it properly (it is a 4-ary split, not an octree). | AG 12-07 15:34, 12-09 17:46–17:47, 18:10 §5; ×3 | addressed-by-plan | U1–U3 (node bounds, shells, clipmap) |
| U7 | LOD | Seeded detail: revisiting a place must look identical. | AG 12-09 19:54; ×1 | addressed-by-plan | U1 (Philox keyed RNG) |
| U8 | Interior | Near-plane overdraw from huge nearby splats. | AG-spec 12-10 02:06; ×1 | addressed-by-plan (partial) | U2 |
| N1 | N-galaxy | "Multigalaxy, merger and single galaxy… one system": N galaxies per scene, optional gravity, satellites. | CC-main 12-11 16:40; AG 12-10 21:54; ×2 | addressed-by-plan | G2, G3 |
| N2 | N-galaxy | Galaxy group or cluster around the subject (3D parallax neighbours) instead of a flat skybox. | AG 12-10 21:51, 21:54; CC-main 12-11 16:16; ×3 | addressed-by-plan | U5, G2 |
| N3 | Background | Background galaxies are "neat… cartoon-like spirals": they should be tiny faint ellipses, filtered by band. Skybox is a cube, not a sphere; the deep field is not 3D and turns the screen blue at max. | AG-fb 12-10 01:54; AG 12-09 22:35, 22:38, 22:52, 12-10 20:48; ×4 | addressed-by-plan (partial) | U5 (far galaxies as LOD0 specs); deep-field shell calibration unassigned |
| I1 | UI | "The gui… is a mess": wants a professional, data-driven reorganisation, with duplicate controls merged, one panel, presets, search, a help overlay and a hide-all mode. | CX 12-11 03:52; AG 12-10 22:10, 12-09 23:03; AG-spec 12-10 14:49 §4; CC-main 12-11 16:16; ×5 | addressed-by-plan (partial) | A; Codex 2a1c4fd reorganised it once |
| I2 | UI | Scrolling over a slider changes its value. | AG 12-10 22:10; ×1 | open | UNPLANNED (A scope does not list it) |
| I3 | UI | Slider behaviour: dead zones then jumps (star forming at about 0.14); deep-field density cannot reach zero; tidal-tail and foreground-star sliders do nothing; a slider at 0 deletes the element. | AG 12-09 22:52, 23:14; CC-ink 10-10 11:02, 10-11 19:57, 19:58; ×5 | open | UNPLANNED (A removes dead options only) |
| I4 | Mobile | GitHub Pages build on every merge to check from his phone; orbit controls must work on mobile. | CC-main 12-11 18:49; ×1 | done | b46871b (touch orbit, pinch, pan; unverified on a phone) |
| I5 | UI | Viewer with wavelength selection, debug overlays (splats, octree), orbit and WASD/QE/scroll-speed fly modes. | AG 12-09 19:06; ×1 | done | existing UI (main.ts, debug-overlay.ts) |
| I6 | Tooling | Automated flybys and tests must always use the current code ("looks like the old version wtf"). | CX 12-11 13:22, 15:38–15:40; CC-ink 10-09 21:18, 23:45; ×3 | done | e5fbdb7; AGENTS rule |
| I7 | Tooling | Performance monitoring was unreliable; frame times from rAF and GPU timestamps, validated. | AG-spec 12-10 14:49 §3; ×1 | addressed-by-plan (partial) | J1 telemetry, perf_benchmark.mjs |
| F1 | Performance | 60 fps on his Mac at every scale; frame drops and lag spikes, very slow inside the galaxy; "never want to sacrifice visual fidelity". He noted it was "way better" by 12-10 22:01. Currently 0/6 budgets met. | AG 12-09 22:52, 23:30, 12-10 16:39, 17:09, 22:01, 12-11 00:01; CX-spec 12-11 02:37 §9; DOC 0/6; ×6 | open | UNPLANNED (no performance track; only J2 + U2 for raster cost) |
| F2 | Performance | "Shouldn't be building the splatter in python… we should be doing it in like rust?" | AG 12-09 20:13; ×1 | done | renderer is WebGPU/TS; Python is only the twin |
| F3 | Performance | Generation in workers, prefetch along the flight path, no main-thread hitches. | AG-spec 12-10 14:49 §2; ×1 | addressed-by-plan | (a) expand() in lod-worker |
| J1 | Loop | Agentic splat optimiser: research, critics comparing against real images, agents to fool, LeJEPA distribution match, ending in inspectable procedural code. | CC-main 12-11 16:05; AG 12-10 01:56, 23:58, 12-11 00:02; CX-spec; ×5 | addressed-by-plan | tooling done (loop.py); iterations start after the migration |
| J2 | Judges | Blind "fool the agent" test with context-free Claude; fool rate of a third, then a half. | AG 12-10 01:56; AG-spec 12-10 01:58; ×2 | done | visual_judge.py (odd-one-out) exists. Its smoke run had Sonnet and Opus pick out the render 8/8, so the target is not yet met |
| J3 | Judges | Claude API tiers Haiku → Sonnet → Opus balancing cost against accuracy, within about $100. | CC-main 12-11 16:52 (×3); ×1 | done | 8cc8492, calibration_v1 |
| J4 | Judges | Varied critique: nebulae, dust, gas, single stars, spikes, palettes, morphologies, bands, scales; Sonnet/Opus on high-quality images. | CC-main 12-11 16:47, 20:29, 23:12; CX-spec; AG-spec 12-10 02:16 §4; ×4 | done | critic matrix 97b4dde (44 of 1,329 cells critiqued so far) |
| J5 | References | "Keep finding loads of different reference images and data" across every instrument (HST, JWST, Roman, PHANGS, GZ2, MW interior). | CC-main 12-12 01:24; AG-spec 12-10 14:36, 14:49, 16:12, 23:02; CX-spec 12-11 04:34; ×5 | done (ongoing) | 9876236 high-res library |
| J6 | Judges | Add energy distance to the primary metrics. | CC-main 12-11 23:07; ×1 | done | bf83d8f |
| J7 | Judges | LeJEPA's role. 12-10: not the main judge, diagnostic only. 12-11: coarse-scale feedback only. Yet 12-11 also wants to fool the encoder. Contradicted; now one primary loop metric with real-vs-real floors. | AG-spec 12-10 01:58, 16:22 §7; CX-spec 12-11 03:11; CC-main 12-11 16:05; ×3 | done | loop.py score |
| J8 | Judges | Physics critic per feature, approximations register, automated physics tests. | AG-spec 12-10 02:10; ×1 | open | UNPLANNED (loop; dropped in the 4ba1b6a cleanup) |
| J9 | Judges | Population-level checks (≥200 galaxies vs GZ vote distributions), ablations, inclination consistency. | AG-spec 12-10 16:22; ×1 | open | UNPLANNED (loop) |
| J10 | Judges | Look at the actual images, not just metrics. | CX-spec 12-11 (requirements); CC-main 12-11 16:47; ×2 | done | AGENTS loop step 4 (contact sheets) |
| J11 | Research | Find and save arXiv papers on light transport and related topics. | CC-main 12-11 16:44; AG 12-09 22:52, 12-09 23:32, 12-10 00:43; CC-ink 12-08 22:34; ×5 | done | 54cf89a (notes 14–19, BIBLIOGRAPHY.bib) |
| X1 | Process | No bureaucracy: no experiment logs, preregistrations or EXP records; a fast loop; code plus git are the record. Contradicts his own pasted Codex specs (12-11 02:59–03:02: experiment records, agent registry) and Gemini's frozen rules. | CC-main 12-11 16:06, 16:16; CX 12-11 14:06; ×3 | done | 4ba1b6a; tag archive/realism-loop-iter17 |
| X2 | Process | Rethink and deduplicate the architecture first, then the loop ("do the whole architecture first then start"). | CC-main 12-11 16:16, 18:47; AG 12-09 17:47; CX-spec 12-11 02:52 §11–19; ×4 | addressed-by-plan | J1–J2 done, J0 in progress; J3, J4, C, A, G, O, S, U to do |
| X3 | Process | Work in his Rosse repo on a long-lived feature branch with CI and Pages per merge, never to main ("I asked, like, multiple times"). Contradicts Gemini's 12-10 constraint "Rosse stays untouched". | CC-main 12-11 18:49; CX 12-11 13:09; AG-spec 12-10 01:58; ×3 | done | feat/photoreal-splats, b46871b |
| X4 | Process | Reconcile the Codex and Gemini threads so any agent can resume. | CC-main 12-11 16:16; CX 12-11 02:06; ×2 | done | AGENTS.md + ARCH Status column |
| X5 | Process | Work autonomously without stopping; "stop leaving stuff undone" (make a to-do list and finish it). | CC-main 12-11 18:53; AG 12-10 02:58–03:00; CC-ink 12-08 14:50–14:51 (×3); ×3 | open | standing rule (AGENTS.md) |
| X6 | Process | Maximal parallelism with real subagents. | CC-main 12-11 16:06; AG 12-10 01:56; CX 12-11 14:08; ×3 | done | AGENTS loop step 2 |
| X7 | Process | Procedural now; a neural seam later; components separable and learnable. | CC-main 12-11 16:16; AG 12-09 19:51; ×2 | addressed-by-plan | Neural seam (SplatSource, SplatResidual) |
| X8 | Process | No overclaiming ("exact", "100%"); constants in config, not code. | AG 12-09 18:10 §8; ×1 | addressed-by-plan | J4 (config codegen) |
| K1 | Dust | Dust/PAH looks like thresholded fractal "camouflage" with hard edges, not tied to arms or bars (MIRI barred; HST barred). | critic matrix_v1 (sonnet + opus); ×1 | open | UNPLANNED (loop content) — see D1 |
| K2 | Splat texture | Strongly anisotropic, streaky "hairy" splats: brush-stroke combs in disc light, gas and merger cores (GALEX, MIRI, DECaLS merger). | critic matrix_v1; ×1 | open | UNPLANNED (loop content) — see A8 |
| K3 | Bar | Bar dust lane is a uniform red S-ribbon centred on the bar axis; HST bar missing or round; MIRI bar a flat saturated slab. | critic matrix_v1; ×1 | open | UNPLANNED (loop content) — see A3, D2 |
| K4 | Presets | S0 renders as a two-arm spiral with HII knots; dwarf irregular renders as a grand-design spiral. | critic matrix_v1 (whole-scale cells); ×1 | addressed-by-plan | G1 — see R1 |
| K19 | HII | SDSS irregular: star formation is one large feathery fractal cloud, not discrete knots with a size and luminosity hierarchy. | critic matrix_v1 sdss/irregular (sonnet + opus); ×1 | open | UNPLANNED (loop content) — see H1 |
| K5 | Edge-on | Edge-on: knots far above and below the midplane; glassy midplane slab; dust without a vertical scale-height limit. | critic matrix_v1 decals/edge_on; ×1 | open | UNPLANNED (loop content); partly framing — check whole-scale cell |
| K6 | PSF | Knots and stars drawn as hard 1–2 px squares, sharper than the frame PSF (DECaLS, GALEX, MIRI, lone star). | critic matrix_v1; ×1 | addressed-by-plan | O2 — see S5 |
| K7 | Field | Field stars too crowded and uniform (SDSS, GALEX, NIRCam) with hot colours; yet absent from SDSS survey stamps. | critic matrix_v1 + calibration_v1; ×1 | addressed-by-plan (partial) | O2–O3 — see S11 |
| K8 | Spikes | JWST spikes short, fat, multi-lobed; chromatic lattice core; PSF stamp truncated to a square. (Euclid showing a JWST 6+2 pattern is a harness choice: no Euclid pupil exists.) | critic matrix_v1; ×1 | addressed-by-plan | O1, O2 — see P1, P5 |
| K9 | Artefacts | Satellite trails are straight, smooth, achromatic, over-bright lines at display resolution with no noise. | critic matrix_v1 (×4); ×1 | addressed-by-plan | O4 — see C4 |
| K10 | Bulge | Nucleus is a flat, desaturated plateau with no peak or nuclear point source (Roman close-up; may be the camera sitting inside the bulge). | critic matrix_v1; ×1 | open | O5 (highlight clipping) + loop content — see A4 |
| K11 | Dust | Dust contrast too strong in NIR; absorption compositing applied in the MIR emission channel. | critic matrix_v1; ×1 | addressed-by-plan | S1 — see D3 |
| K12 | Ellipticals | Elliptical has a flat-topped inner ellipse with a step to the envelope, and is too blue. | critic matrix_v1 euclid/elliptical; ×1 | open | UNPLANNED (loop content) — see A5 |
| K13 | Mergers | Merger cores bristle with needle splats; no long thin tails; the bridge is a uniform glow. | critic matrix_v1 decals/merger; ×1 | addressed-by-plan | G3, G5 — see M6 |
| K14 | Gas | Diffuse gas is a saturated pink-orange fog with no filaments or bubbles. | critic matrix_v1 phangs_jwst/merger; ×1 | open | UNPLANNED (loop content) — see H3 |
| K15 | Outer disc | No fall-off to dark sky (constant haze pedestal); hard fractal truncation in GALEX; outer disc built from blobby Gaussian puffs. | critic matrix_v1 + calibration_v1; ×1 | open | UNPLANNED (loop content); sky pedestal → O5 |
| K16 | Arms | Arms are thin bead-strings detached from the disc, or near-circular rings; at SDSS scale they wash out into a featureless oval. | critic matrix_v1 + calibration_v1 (×6); ×1 | open | UNPLANNED (loop content) — see A1 |
| K17 | Calibration | SDSS S2 spirals: too blue, bulge-poor, too compact, empty field (scores 4.5–6.0/10). | critic calibration_v1 (opus + sonnet, 3 galaxies); ×1 | addressed-by-plan | G1, O2–O3, S1 — see L2 |
| K18 | Capability | No DECaLS grz preset; no radio/X-ray/FIR presets; no Euclid pupil; no single-instrument HST/Euclid presets; batch cannot aim at a placed star; no linear readback of the display frame. | critic matrix_v1 capability gaps; ×1 | addressed-by-plan | O1, S3, J3/O5 (display tap) |
| B1 | Bugs | Renderer bug register: open GS-06 (spike-contrast test), GS-08 (perf/S6), GS-09 (repeated cyan/orange rings), GS-16 (non-deterministic exports); confirmed but unrepaired GS-11 (companion filters change FUV flux), GS-12 (energy balance self-compare), GS-15 (merger gas on fixed rings), GS-17 (point-star extinction jumps by packed order). | DOC realism_bugs.md; ×1 | open | GS-11/14/17 → O2; GS-15 → G3; GS-12 → UNPLANNED (D5); GS-06/09 → O2; GS-08 → UNPLANNED (F1); GS-16 → U1 |

## Cross-check for P2: is the camera, PSF and filter simulation global?

He believes there are obvious architectural problems here (CC-main 12-12 01:48). The current-state column comes from ARCH and the earlier renderer survey, plus a check of `loop.py`. I did not re-read the shaders.

| Current state | Plan home | Verdict |
|---|---|---|
| The FFT PSF is sampled only around up to 256 queued bright stars per tile and is never convolved over extended light (`sky-and-lensing.wgsl:944-1050`). | O2: every point source is stamped, and extended light gets a core kernel plus a mip pyramid. Full FFT is the batch oracle. | Planned |
| Extended splats carry their own PSF as Gaussian variance inflation (`tile-cull-count.wgsl:382`), plus a 3×3 "excess focal PSF" blur. That is a per-subsystem PSF. | O2 replaces it with the stack's optics stage. | Planned, but the removal of the per-splat inflation is not stated explicitly. Confirm in O2. |
| Spikes, trails, ghosts, cosmic rays and the lens critical line all go into `extra_disp_rgb` after noise and gain, so they bypass the PSF, noise and band weighting. | O4: artefacts move to the stage where they physically arise. The overlay holds only debug and the critical line. | Planned (J1–J4 keep the bug on purpose) |
| The linear readback returns before spikes, artefacts and Mode B, so the display path and the measured path differ. | Stage taps (J3, O). | Planned |
| Five overlapping instrument enums plus `PHYSICAL_CAMERA_PRESETS` and `SURVEY_PRESETS`, so the "Mode A" optics are a display-only instrument. | O1: `TelescopePreset` as data; Mode A becomes the ideal-instrument preset. | Planned |
| Auto-exposure meters only `fg_emission`, so sky and stars are excluded. The CPU exposure and saturation helpers are dead code. | O5: meter the `calibrated` stage; delete the dead helpers. | Planned |
| Noise is uniform deviates with a fixed shot factor and a clamp. | O3 | Planned |
| The Python `forward_model.py` (and the Python twin renderer) is a second observation model. `loop.py` builds its survey stamps with `apply_mode_b_forward_model`. | The O gate compares it with the GPU stack on the same scene tap; nothing retires it. | **UNPLANNED** (P3): the loop should judge stamps from the GPU stack. |
| Stars look different in orbit and fly modes. | Implicitly O1, where a preset is "that telescope placed at the camera". | Verify (S7) |

## Star count (S1): the intended design against the plan

He wants (a) the resolved/unresolved split set by the camera's limiting magnitude at the current distance, (b) resolved stars drawn on demand per LOD cell from the luminosity function, with seeds, (c) resolved light subtracted from the diffuse component so flux is conserved, and (d) luminosity-function brightnesses.

Note 17 §4.4 and ARCH research amendment (a) state (b), (c) and (d) explicitly:

- Stars are drawn brightest-first per cell.
- Each level is "opened by apparent flux".
- The diffuse splat carries `L_c − Σ L_resolved` as the expectation.

They do not tie the threshold to the **instrument's limiting magnitude** (detector depth, exposure and PSF). The threshold is a mass cut `m_l` that falls with LOD depth. The coordinator's rule needs both (a) and the flux-conservation rule stated in the plan, and (a) is missing, so S1 is marked **UNPLANNED**. Its natural home is G4 (canonical-space star streaming) and U4.

## Top 15 by recurrence and severity

1. **M1 Mergers look wrong.** ×11 across all three tools plus the critic; the most repeated complaint since October. Planned in G2/G3/G5. M2 (separate code path, ×4) and M3 (unrealistic dynamics, ×6) go with it.
2. **R4 Lensing.** ×9, a ghostly halo that does not lens the real scene. **UNPLANNED.**
3. **D1 Dust structure.** ×8 plus the critic. UNPLANNED (loop content).
4. **H1 HII "glitter" and blob star-forming regions.** ×7. UNPLANNED (loop content).
5. **F1 Performance.** ×6; 0/6 budgets met. **UNPLANNED**: there is no performance track.
6. **T1 Accurate light transport and bands as an invariant.** ×6. Planned in S1 and (d).
7. **P1 Spikes and nearby stars.** ×6. Planned in O1/O2.
8. **A4 Bulge and nucleus.** ×6. UNPLANNED (loop content).
9. **S1 Too few stars, no resolved stars when zooming.** ×5. **UNPLANNED**: flux conservation is designed, but the limiting-magnitude split is not.
10. **P2 Camera simulation not global.** ×5. Planned in O1–O5 except the Python forward model (P3).
11. **C4/C5 Artefacts unrealistic and at the wrong stage.** ×5 and ×4. Planned in O4.
12. **S6 Star occlusion and extinction, with spikes scaling.** ×5. Planned in O2.
13. **U4 Blocky LOD patches and popping.** ×5. Partly planned; the root cause of the blocky patches is unassigned.
14. **U2 Flight and camera controls.** ×5. **UNPLANNED.**
15. **S10 Milky Way foreground stars and skybox dots in the wrong context.** ×5. **UNPLANNED** (the plan keeps MW stars).

Close behind: I3 slider behaviour (×5, UNPLANNED), A1 arms (×5), I1 GUI (×5, A), L1 palettes (×5, O5), A3 bars (×4), U5 grazing-angle banding (×4, UNPLANNED).

## UNPLANNED

### Structural gaps (no home in the plan, or contradicted by it)

- **R4** Lensing rework: the plan keeps the remap.
- **F1** No performance track, and GS-08 is open.
- **U2** Flight feel: mouse look, distance-scaled speed, go-to, zoom limit.
- **U5** Banding and horizontal lines at grazing angles.
- **S10** Milky Way foreground stars and skybox dots shown regardless of viewpoint.
- **S1** Star count, with the resolved/unresolved split set by the instrument's limiting magnitude.
- **P3** Python forward model and twin as a second observation implementation.
- **D5** Energy balance, scattering and reactive lighting. The probe cache appears in amendment (d) but no step builds it, and GS-12 is unrepaired.
- **T2** A pipeline-wide mass, light and heat conservation ledger. Only flux and LOD moments are covered.
- **M4** Full self-gravitating N-body with gas (Risk 2).
- **I2, I3** Slider behaviour: scroll capture, dead zones, zero deleting the element, sliders that do nothing. Step A only removes dead options.
- **C7** FITS/WCS export, variance maps and masks.
- **C8** Atmosphere and seeing; interferometric and X-ray photon acquisition.
- **W5** CO and cold-dust tracers.
- **R3** IllustrisTNG feature coverage.
- **R6** Porting the physics back to the ink look. The plan deletes the `splats-to-samples.wgsl` adapter.
- Partial or unassigned:
  - deep-field shell brightness and colour (N3);
  - blocky-patch root cause (U4);
  - field-star density calibration (S11).

### Loop content (element realism that no step or loop target names)

- **D1, D2, K1, K11** Dust structure and lane placement.
- **H1, H3, H4, K14, K19** HII, diffuse gas, and the glitter sprinkle.
- **A1, A2, K16** Arms.
- **A3, K3** Bars.
- **A4, K10** Bulge and nucleus.
- **A5, K12** Ellipticals.
- **A6, K15** Disc and outer disc.
- **A7** Detail increasing with zoom.
- **A8, K2** Splat texture.
- **A10** Physical relations between components.
- **K5** Edge-on vertical structure.
- **J8, J9** Physics critic and population-level checks.

## Items he said were fixed, or that commits show done

- **Performance.** "Way better… rarely ever get very many frame spikes" (AG 12-10 22:01). The interior was still slow.
- **Blocky LOD patches.** "Doesn't happen nearly as often" (AG 12-10 22:00), but still occurs.
- **Dust.** "A lot better than it was" (AG 12-10 21:56), but still streaky.
- **Pen strokes on the camera plane in ink mergers.** "They aren't occurring now" (CC-ink 11-11).
- **Stale test builds.** Fixed in e5fbdb7.
- **Bureaucracy removed.** Done in 4ba1b6a.
- **Rosse feature branch with Pages and mobile touch.** Done in b46871b.
- **J1 and J2.** Done in 2a2c407 and d6a2d8e. J0 is still in progress.
- **Judges.** The energy-distance metric, the visual judge tiers, the critic matrix, the high-res references and the research notes are all committed.

## Contradictions to resolve

1. **Process weight.**
   - His pasted Codex specs of 12-11 02:59–03:02 ask for experiment records, an agent registry and a lab notebook. His Gemini goal of 12-10 asks for frozen rules and logging.
   - He then called all of that bureaucracy (CC-main 12-11; CX 14:06).
   - Current state follows the later position.
2. **LeJEPA.**
   - The Gemini goal says "do not use our own Galaxy-JEPA encoder as the main judge", diagnostic only (12-10).
   - CC-main (12-11) wants to fool the encoder.
   - C4 is now one primary loop metric with real-vs-real floors.
3. **Rosse.**
   - "Rosse stays untouched" (AG-spec 12-10).
   - "We should be using my Rosse repository… I asked multiple times" (CC-main 12-11).
   - Resolved: a separate `photoreal/` package keeps the ink modes intact.
4. **Milky Way 3D stars.**
   - Liked as a background at AG 12-10 21:51.
   - The big ones were to be removed at 22:17.
   - The plan keeps MW foreground stars, so this is unresolved.
5. **Mode A detail metric.**
   - He made the raise-only sharpness metric a hard constraint (AG 12-10 14:36).
   - The Codex-era review later judged it untrusted, and it was cut.
   - His underlying wish, for detail that never runs out, has no metric now (A7).
6. **Order of work.**
   - "Work on the look first and then slowly optimise it" (AG 12-09 22:52).
   - "60 fps on my mac" as a goal (AG 12-09 23:30).
   - "Never sacrifice visual fidelity" (12-10 22:01).
