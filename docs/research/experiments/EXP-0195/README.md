# EXP-0195 Native along-arm opacity owner capture

## Decision

The post-LOD opacity inputs, projected point centres and stock frame were captured successfully. This is a workload and input-custody diagnostic. It supports testing an indexed finite analytic transfer candidate with explicit opacity ownership. Material equivalence, diffuse event allocation and device performance remain open.

## Build and capture

The private scratch source was the exact EXP-0171 historical commit 3f2a2d7e0af91bf6e1849d4056e26efb28f2aeac. The admitted exact along-arm configuration is Grand design seed 628, 480×270, fly pose with literal geometry, HST raster, dust enabled and scattering, external sky stars and deep field disabled. The witness adds copy usage flags and a readback command after atlas resolve and after cull. The original authoring and cull shaders are unchanged. Source bytes were restored after two witness frames, checked with cmp, and run in a fresh browser. Stock, both no-copy and both copied frames in the instrumented browser, and two fully restored frames reproduce the exact EXP-0171 raster SHA-256 81bf5f325fc6d17af20e56c3a78f4af74ba32bc75d48d5537dd0225bb7a0b8bb. Both raw witness sets agree bitwise. The atlas reproduces the archived 2ad7d52546116c4f61a6ea2c57331bf817fde3c22519a962fd5301123bf5fa6b. Both camera uniforms also reproduce their prior hashes. Chrome used Apple Metal 3. TypeScript type-check completed without diagnostics.

Capture payloads include all final GPU input base records, residuals, LOD weights, copied hierarchy parent keys and render uniforms. Post-cull payloads contain the projected primitive and its support bounds. This supports active frame ownership through macro root slot and seed, hierarchy block key and child ordinal where applicable, or local packed seed. The seed identifies an append record in this frame. There is no verified stable cross-pose mapping for all camera-local append records. No full tile-pair stream was copied. The 8,405 points are the actual positive-flux in-galaxy cull-offered point centres, which may include offers later removed by allocation. Actual per-pixel multihit detector, scatter or diffuse integration streams are unavailable.

## Physical eligibility

The 67,306 input slots contain 4,657 positive weighted dust inputs above the shader thresholds. 185 are categorised as fully fine by the native routing geometry and size. Exactly 41 have a six-sigma raw covariance AABB fully enclosed by the untapered fine region. Among these, 16 are macro records and 25 are camera-local append records. There are 17 FRACTAL_DUST, 20 HII_NEBULA and 4 AGN_OUTFLOW records. No eligible hierarchy children or duplicate seeds appear in the frame. Summed projected minor-axis weighted tau for these records is 3.18343. Independent CPU fixed-point deposition predicts a positive authored contribution for each of these 41. The atlas is a summed witness. The per-owner atom replay is a CPU prediction, not a hardware per-owner write log.

All 41 satisfy geometric conditions for a finite Gaussian replacement of their shared attenuation field. Material-specific raster extinction is modulated. Hence there are no independently validated production-eligible owners under this experiment. Separate molecular dust, PDR and AGN controls are required. Preserve the owner budgets and post-LOD provenance when introducing a shared attenuation path.

## Exact finite-ray workload

Use the eye and pinhole rays reconstructed from the actual observation uniform. Pixel rays start at the projected near plane. Prefixes are fixed at 0.25, 0.5, 1 and 2 model radial scales and at the coarse box exit. For native points, the endpoints are the actual admitted positive in-galaxy point centres reconstructed from the authored world paths plus residuals. Their projected coordinates agree with the device output to 5.68e-5 pixels. Point-centre distances range from 0.01557 to 6.21004 model radial scales. The fixed predeclared camera ray experiment uses all 129,600 pixel centres.

| Ray set, six sigma | Rays | Candidate owner boxes | Exact ellipsoid hits | Hit count p95 / max |
| --- | ---: | ---: | ---: | ---: |
| Native point centres | 8,405 | 141,460 | 81,831 | 15 / 17 |
| Native pixel centres, 0.25-radius prefix | 129,600 | 1,738,977 | 935,358 | 16 / 18 |
| Native pixel centres, coarse exit | 129,600 | 1,826,883 | 992,785 | 16 / 18 |

The axis-aligned hierarchy has four-owner leaves and uses conservative covariance support AABBs. Exact ellipsoid intersections and segment-clipped integrals agree with a full scan over all 8,405 point rays and every 257th pixel ray for each fixed endpoint and radius. The complete pixel prefix visits 2,953,958 BVH nodes and tests 2,718,519 leaf-owner boxes. A near camera has substantial local opacity even though there are only 41 selected records. Treat visits as work counts. No timing is measured for an analytic shader.

The six-sigma tail contribution is bounded by 2.22e-7 in V-band optical depth across all selected owner records and every ray. The eight-sigma reference has a global tail bound of 1.85e-13. The largest six- versus eight-sigma measured difference is 1.50e-8 on full pixel rays and 1.32e-8 at actual point centres. The four-sigma support lowers exact hit counts to 475,615 complete pixel hits and 49,015 point-centre hits. Its measured differences reach 3.60e-4 and 4.11e-4 respectively, with a looser analytic bound of 4.887e-3. A lower-cost radius is an experiment subject to the optical loss budget. Point and pixel counts remain separate from diffuse shader recurrence and source reuse.

The diagnostic figure shows the actual native F555W raster and fixed-scale six-sigma hit and optical-depth fields. The selected optical depth is a CPU contribution map, with no dust removal or replaced raster. High analytic owner incidence extends into dark regions, making visible-feature samples a poor bound on worst per-pixel work.

## Replay and verification

The archive carries the complete two captured witness sets, reports and source patch. Vite and Chrome are needed only to repeat the capture. The fixture uses the historical web source with the current compatible locked dependency installation available locally. The same stock renderer is copied to renderer.original.ts before applying the witness patch. The exact native hashes gate each test. No external network asset or observational data is used.

    OWNER_MODE=stock bash run.sh 5569
    python3 patch.py web/src/photometric/renderer.ts
    bash run-restoration.sh
    OPENBLAS_NUM_THREADS=1 python3 analyse.py .
    MPLBACKEND=Agg python3 plot.py .
    shasum -a 256 -c manifest.sha256

The CPU-only analysis reads and checks the bundled data. Redirect its JSON stdout to analysis.json to regenerate that artifact. The full source commit, file hashes and run logs are retained. The projected point stream is a native endpoint witness. The diffuse prefix intervals are explicit evaluation scenarios. No full raster equivalence, atmospheric calibration, new observations or HOLDOUT claim follows from this capture.

The full verified replay archive is in `datasets/splat_realism_bench/iteration16_takeover/exp0195-opacity-owners/replay.tgz` in the renderer worktree. It hashes to `8cfc4bb752bea57a24c38c0a567b4d5f2f62831efd004a2de2c4d9c8b0338ad1`. [Native raster and ray footprint](native-ray-footprint.png) · [Copied-frame custody](witness-report.json)
