# EXP-0257 · Native merger playback at frozen survey geometry

## Design

Use the preserved inherited EXP-0252 web source and only its checksummed timeline patch. The native stock source is the archived candidate with that patch reversed and verified against all 15 frozen hashes. No diagnostic shader or application code edits. Deterministic synthetic DUT only, with no astronomical observations or HOLDOUT.

Keep one default orthographic preset pose each for the Antennae analogue (4038) and the 1:6 minor-merger analogue (5194). Pin 448 × 448 px, orbit geometry, angle/zoom, 36 px per h_R at side 256, 22 Mpc and redshift zero with identical three optical filters F814W, F657N and F555W. Retain attenuation. Disable lensing, instrument PSF, extra volumetric scattering, scene artefacts and auto exposure. Set procedural foreground count to zero and measure whether base starfield count actually follows it. Use the raw raster linear WebGPU readback, excluding image tone mapping. The display event loop is suppressed before application boot through Playwright, while production generation and WebGPU readback remain intact. No clicking or animating.

At the same timeline settings in each arm, sample time 0, 10, 24, an adjacent repeat at 24, and the three endpoints restored after the sequence. For each old dead-zone boundary 9.999 and 10.001, compare symmetric probes with epsilons 1e−4, 1e−5 and 1e−6. Include an interior pair at 9.9995/10.0005 and normal-motion pairs centered at 9.998 and 10.002 with epsilon 1e−5. Compare matched timestamps derived from the midpoint of each pre- and future-terminal step interval in EXP-0252. Each arm/scene has the same 27 records, with time direction and arm order counterbalanced across scenes.

## Gates and interpretation

Require WebGPU with no trapped errors, expected scene/render controls, finite nondegenerate pixels and exact frozen selected parameters. Require within-arm same-time byte hashes for adjacent 24 and across the endpoint excursions, and between-arm all three endpoint hashes. Compare packed macro and residual data and tile pre-cull demand/cap hashes to localize any failure. Count/cap are inputs to scatter, not observed committed lists. If A/A or endpoint equality fails, archive failures and report attribution separately from exploratory image differences. Do not replace failures with a looser tolerance.

Use native pixel difference L1, symmetric total flux denominator, total band flux change, positive-flux-normalized image L1 and flux-weighted centroids. Keep per-band results and analyze stock, candidate and matched terminal comparisons. The CPU witness reports true solver-core displacement in model units and its same-camera analytical pixel projection, plus solver shock change. Distinguish raw geometry change, positive flux normalization and image redistribution. A centroid can move due to light redistribution and normalized L1 does not disentangle dust, changing source positions and bright components. Downstream generated samplers and tile selection can introduce their own changes; report these separately from continuous core interpolation. The original GUI itself samples timeline to three decimal digits when playing, so eps probes test the renderer/scene API, not perceptibility or native UI cadence.

Inspect matched image panels with common stretch and residual scale if native exact gates hold or when investigating a failed gate. This is playback behavior on two synthetic fixtures, with no claim of encounter photorealism, quantitative instrument calibration, or throughput.

## Replay

`node runner.mjs --plan` requires no browser and prints the static manifest. Build each web root with `npm run build`. Once granted exclusive GPU access, serve each dist directory on separate loopback ports and run `node runner.mjs http://127.0.0.1:PORT1/ http://127.0.0.1:PORT2/ ./capture`. Analyze with `python3 analyse.py capture`. Preserve raw arrays by hash outside shared Git.
