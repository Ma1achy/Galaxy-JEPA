# EXP-0123 · Native and linear-mode evaluation of the H II emissivity floor

Private experiment prepared against `8142fd0`. The isolated candidate floors the final H II emission multiplier at zero in the textured and non-textured WGSL functions and the non-textured PyTorch twin. The blend expression for nonnegative samples and the code for opacity, stratification, scheduling and other sources are unchanged. The patch contains three changed lines. No repository production changes or frozen benchmark edits were made.

## Controls and scope

All 13 stock outputs reproduced byte for byte in independent browser contexts. The five seed-628 raster control hashes also matched the archived EXP-0118 captures. Those controls established exact repeatability before candidate capture. The unchanged camera and spectral settings are recorded in `capture-plan.json`. The three synthetic DEV seeds include two spiral sets and one barred set. Seed 628 reproduces the previous donor views, and seeds 7 and 941 target bright generated H II roots at zoom 12. No actual observations or HOLDOUT data were used.

The native captures use 1280×1280 literal orthographic orbit cameras. The capture mode is the viewer's existing spectral mode 2 readback path. The raster stage is before the observation sky and extra scattered light, and the scene stage includes the linear scene composite. Neither passes through detector simulation or the full display pipeline. Each capture uses duplicated F657N and one F814W plane. The duplicated channel agrees exactly for both versions. F657N includes continuum and line contributions. F814W is a broad comparison band. These two measurements do not isolate spectral line flux or establish multiwavelength realism. The unchanged attenuation code and the earlier selected-ray diagnostics support a source-emission mechanism, but EXP-0123 did not read back full-frame optical-depth or transmission fields.

## Results

Every saved raster passed its SHA-256, shape, finite-value and nonnegativity checks. No candidate pixel decreased in either band, and no positive raster pixel became zero.

| View | Integrated F657N change | Integrated F814W change |
| --- | ---: | ---: |
| Wide raster, three seeds | +1.403–1.440% | +0.114–0.122% |
| Close raster, six poses | +3.589–12.797% | +0.255–1.861% |
| Close scene, four poses | +4.885–12.781% | +0.382–1.845% |
| Seed 941 at zoom 12, center 256×256 raster | +16.222% | +5.034% |

The actual stock and candidate crops share a stretch within each pair. Individually scaled signed difference images show changes distributed over filamentary emission, with small dark patches filling in most clearly in F657N. Bright resolved point positions and broad structure appear consistent in these crops. This synthetic comparison measures where the model changes and does not establish improved astrophysical morphology. [Image pairs and residuals](native-hii-pairs.jpg)

The independent PyTorch pointwise replay kept all previously nonnegative values exact. At details 1.3203125 and 1.35, it mapped 27 and 38 negative values to zero out of 65,536 samples per detail. This finite random sample is a regression control and does not estimate the prevalence of negative regions in a rendered nebula.

## Engineering validation

Candidate production build, 61 web units, 15 WGSL validators and 12 PyTorch renderer and hierarchy tests passed. The first Python invocation lacked tracked configuration files in the scratch copy. Restoring the pinned configs resolved that setup failure. Both stock and candidate passed the eight-scene native mode-0 GPU parity check against the frozen PyTorch references. The matching rounded parity metrics indicate those archived fixtures have low sensitivity to this repair. They are separate from the direct CPU regression control and the EXP-0121 isolated GPU sign probe.

The capture harness took 58.31 seconds from the stock Vite ready log timestamp to the completed capture manifest. This includes browser setup, native capture, readback, base64 encoding and timings. Production display timings are recorded separately. They are two sequential five-frame measurements at each zoom after two warm-up frames, on the same GPU, with the default display observation. The z5 median GPU raster was 42.37 ms stock and 44.55 ms candidate, and the median GPU span was 54.26 and 56.10 ms. At z48, raster was 75.01 and 73.16 ms and GPU span 87.09 and 85.26 ms. This short ordered sample has opposite shifts and cannot resolve a performance effect. The existing browser throughput assertion of <16.67 ms failed on both clean stock and candidate at 24.99 and 24.98 ms respectively in its orbit subtest. Image parity and the other browser test passed for both versions. The frozen throughput threshold remains unmet.

## Decision

Preserve as an unaccepted repair hypothesis. Establish flux calibration against independent resolved H II narrowband and continuum data, characterize zero-emissivity structure, validate near-camera and internal projection plus other spectral regimes, and rerun the frozen performance and visual checks with independent review before promotion. The old implementation's nearby comment asserting approximately unit Gaussian-weighted emission is still historical code text. Correct and substantiate that claim when calibrating a production fix. The floor adds integrated flux under all thirteen measured conditions.

## Reproduction

Export the `web` tree at the pinned source commit into both `stock/` and `candidate/`. Export `src`, `configs`, `tests` and `pyproject.toml` into `candidate/` for the Python and browser tests. Keep a stock `src/galaxy_jepa/splats/renderer.py` copy at `stock/renderer.py` for the isolated CPU replay. Install the pinned web dependencies, then apply `nonnegative-hii.patch` with `git apply --unidiff-zero` in the candidate tree. Both Chrome Vite variants run locally with GPU execution enabled.

```sh
node make-plan.mjs
bash run-native.sh 5322 5323
python3 analyse.py > spectral-summary.json
MPLBACKEND=Agg python3 contact.py
PYTHONPATH=candidate/src python test-cpu-hii-floor.py > cpu-hii-floor.json
```

The local `rasters/` holds all 26 full float rasters. The reproducibility archive includes their hashes, configurations and representative images. It omits the large raw arrays, which the replay regenerates.
