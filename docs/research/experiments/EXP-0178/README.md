# EXP-0178 · Native full-bar diffuse covariance A/B

**Decision:** keep as a diagnostic and decline promotion. Common-stretch inspection found no clear improvement, and the experiment uses synthetic fixtures with no matched real bar-tip observation.

## Provenance and controls

The only source difference is the already archived EXP-0175 covariance switch and its tapered perturbation in the thin diffuse stellar emitter. The exact stock code comes from Git 3f2a2d7e0af91bf6e1849d4056e26efb28f2aeac. The enabled patch and disabled patch are in the EXP-0175 reproduction archive, SHA-256 2aba21b0c7a4eb71d4b545b4051c33f302fc3a64aa2e847c1e3545cfff386217. The full plan was pinned before capture and its SHA-256 is a78402fbe78b523756c3b5bf111ec2c58c92d6440bd92d2aa8d90d8bc710bccf.

The eight 768×768 native Mode A views contain full-bar seed 7, 628 and 941 overviews, close-ups at both tips of seed 7 and one fixed tip each for 628 and 941, and a weak-bar placebo. The zoom and pan targets are fixed by the stock arm continuation, independent of candidate output. Main camera and observation settings are in plan.json and exact runtime values are in capture-manifest.json. The capture uses ACS F814W continuum, WFC3 F657N narrowband, and WFC3 F555W continuum together. No auto-exposure, foreground dataset, detector noise or survey simulation is used. The optical aperture response of the HST instruments is not being tested. The display composite maps these three filters to colour channels without a natural-colour claim.

The native run compares separate fresh browser contexts for stock A, stock B, a disabled-patch source tree, enabled candidate and stock restoration. Raster, linear scene, and production display checks pass in all 24 control snapshots for each stock B, disabled and restoration branch. The enabled weak-bar placebo adds three exact checks. All seven full-bar rows change in three stages with the enabled option, 21 changed stage hashes. No browser errors. The capture manifest preserves local WebGPU adapter and camera settings. Readback wall times include renderer invocation, transfers and encoding. They provide no rendering-throughput benchmark or frozen performance result.

## Linear changes

Normalized absolute changes below are sums of the absolute pixel differences divided by the sum of stock pixel values in that region. Signed sums use the same denominator. Close-up regions are the fixed central 384×384 crop, and overview regions use the union of two projected stock-tip masks, each radius 0.28 disk scale lengths. Remaining frame pixels contribute separately to full-frame totals.

| Fixed close view | F814W scene L1 | F657N scene L1 | F555W scene L1 | Maximum local absolute 8-bit display change |
| --- | ---: | ---: | ---: | ---: |
| Seed 7 tip 0 | 0.433% | 0.238% | 0.525% | 2 |
| Seed 7 tip 1 | 0.325% | 0.205% | 0.340% | 2 |
| Seed 628 tip 0 | 0.735% | 0.508% | 0.928% | 6 |
| Seed 941 tip 1 | 0.258% | 0.131% | 0.263% | 2 |

Across the three overview masks, F814W L1 is 0.196–0.377%, F657N 0.079–0.220%, and F555W 0.189–0.443%. Across all measured regions and bands, the largest absolute signed scene sum is 0.1381% of stock. Pixel delta remains under 1% of the stock regional 99th-percentile signal in every band and each reported region. That statistic uses the region-wide high-signal reference and is unrelated to each pixel's own percentage change. Contributions can extend outside the projected tip masks because the affected Gaussian footprints can cross the mask boundaries and participate in common transport. EXP-0175 preserves physical input budgets and covariance eigenvalues exactly. This native test has no separate per-ray opacity or cull-count instrument, so it does not decompose changes into those pathways.

## Image reading

The stock and candidate images share one stock-derived asinh stretch per crop and band, with F814W and F657N reported separately. Amplified signed residuals show a smooth redistribution from the bright curved arm lane toward its flanks. Individual stars, dust filaments and dominant line-emitting structures remain visually similar across the same-stretch pairs. This is an experimenter inspection, not a blind or observational critic result. The overview sheet shows the native display, with absolute channel differences separately brightened ×16. Independent review opened the three comparison sheets and 12 full-resolution display images. It found no consistent change in arcs, dust gaps or knots in the unamplified pairs. F657N shows the total in-band signal. The display uses native pinhole conversion, while the linear captures use literal camera geometry. Each route compares stock and candidate with identical camera inputs. Individual native display pixels are preserved as PNGs. The scene linear evidence suggests a local diffuse change and does not establish physical correctness or agreement with the appearance of real bar tips. An independently derived resolved comparison remains required.

## Replay and retention

The [compact replay archive](replay.tar.gz) has SHA-256 `13050d3eb18d614bf07a2313b0b97f63e699ef1b9697152fec14301a7000c36a`. Inspect the [overview](overview-display.jpg), [F814W tip crops](tip-continuum-f814w.jpg), [F657N tip crops](tip-narrowband-f657n.jpg) and [metrics](metrics.json).

Prepare three immutable Git trees at the pinned revision. Apply the archived EXP-0175 disabled patch only in off and its enabled patch only in candidate. Set up matching Node and Playwright dependencies and a Chrome browser with a supported local WebGPU device. From this archive directory, place those trees at stock, off and candidate.

```sh
node plan.mjs /path/to/EXP-0175/candidate.diff > plan.json
bash run.sh
python analyse.py > metrics.json
shasum -a 256 -c frames.sha256
```

The 48 exact raw frames are held outside Git at datasets/splat_realism_bench/iteration16_takeover/exp0178-bar-tip-native/frames on the Rosse worktree. Their checksum manifest was independently rechecked after copying. The compact shareable archive includes the protocol, capture manifest, analysis and colour/linear comparison sheets. A separate lossless display archive contains the individual PNG pairs. No HOLDOUT was used and no tracked file was changed.
