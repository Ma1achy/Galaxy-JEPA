# EXP-0207 Native finite-owner intersection microbenchmark

## Scope

Fixed-runtime test preparation for the exact EXP-0201 owner fixture. Compare a per-ray median BVH with four-owner leaves and 16-pixel covariance tile lists stored in CSR, fixed16, fixed24 and fixed32 layouts. All paths call the same finite six-sigma Gaussian kernel and write a two-word owner mask, optical depth, and fallback route. Timing excludes preprocessing, bin construction, buffer upload, readbacks, other renderer stages, diffuse source quadrature, shadow/scattering and area-specific material modulation. No claim about a full Rosse render, physical replacement, or eligibility follows from this standalone kernel. The 129,600 diffuse opportunities terminate at the coarse exit and do not reproduce the renderer's diffuse event stream.

## Accuracy and control protocol

1. Check the EXP-0201 binary and every aligned part against their recorded SHA-256 hashes. Exact expected masks and f64 optical depths cover all 8,405 cull-offered positive native point-centre rays and 129,600 fixed diffuse camera rays. The ray origin and endpoints come from EXP-0195.
2. Independently reconstruct the world inverse covariance and solve the finite closest-point quadratic in f64. Predeclare only the observed ray/owner pairs for which the squared six-sigma boundary distance lies within 0.00025 of 36. This explicitly allows 14 diffuse pairs and zero point pairs. The largest ambiguous owner contribution is bounded by 2.06e-11 in V-band optical depth. Differences at all other identities fail. Retain all differing IDs and compare each route independently with brute on the same device. This comparison allows only the same predeclared tangent pairs. Optical depth must remain finite and nonnegative with absolute error at most 3e-6 + 2e-5 times the f64 reference. Both values and differing boundary identities are written to the report.
3. Verify the native geometric control counts. Fixed16 sends exactly 2,702 in-view point rays and 29,184 diffuse rays through the complete CSR overflow path. Forced overflow sends every in-view ray through CSR. All tile routes invoke BVH for the 76 cull-offered point centres projecting outside the viewport. A stack overflow fails. No accepted result can omit owners on overflow. Verify BVH4 default output bytes exactly before and after all alternate executions. Verify the complete input buffer hashes from the device after the run.
4. Warm every measured mode twice using identical 64-thread groups and fixed workload batches. In each of ten rounds execute a cyclic position rotation for five modes with the second block reversed so that all modes occupy each dispatch position twice. Measure device timestamps around each batched compute pass. Each pass dispatches the same number of point or diffuse rays for every method. Queue waits and query reads happen outside timed windows. The batches are 32 whole point dispatches and four whole diffuse dispatches. Two fresh GPU devices in the same browser repeat the entire A/A and timing protocol. Retain every raw timestamp and report per-group median, p95 and paired speedup. Quantized timestamps, batching and single-device sampling limit inference.

The CPU float32 arithmetic check returned zero owner mask differences. Maximum optical-depth error is 1.0261e-6 at points and 1.2917e-6 on full diffuse opportunities. Offline WGSL parsing confirmed the 144-byte uniform layout and compute entry. Availability and numerical results of the actual device are separate gates.

## Native result

Both final executions used Apple Metal 3 and independent GPUDevice instances within the same Chrome process. Both workloads and all seven dispatch routes agreed exactly with every reference owner identity. None of the 14 permitted tangent ambiguities fired. The largest optical-depth differences were 1.226e-6 for point rays and 1.359e-6 for diffuse ray opportunities. Natural and forced overflow counts matched exactly, including the BVH fallback for 76 off-view point centres. Both workload correctness and default output restorations completed before timing. The default bytes and full uploaded fixture agreed again after timing.

| Method | Point median, repeats 1 / 2 (µs) | Diffuse median, repeats 1 / 2 (µs) |
|---|---:|---:|
| BVH4 | 100.55 / 101.82 | 470.47 / 473.61 |
| 16-pixel CSR | 50.23 / 49.94 | 139.55 / 138.62 |
| Fixed16 + CSR overflow | 66.09 / 65.81 | 163.69 / 163.88 |
| Fixed24 | 50.78 / 50.41 | 153.70 / 154.14 |
| Fixed32 | 51.30 / 51.34 | 161.44 / 163.15 |

Paired median CSR speedups versus BVH4 were 1.986× and 2.038× at the point workload and 3.379× and 3.417× on full diffuse ray opportunities. CSR won all 20 round comparisons per workload. A diffuse fixed16 repeat had a 316.52 µs p95 despite a 163.88 µs median. CSR diffuse p95s were 163.78 µs and 140.05 µs. Preserve the per-round values and rerun on a second physical adapter before generalising. Prebuilt table costs, per-owner raster material modulation, diffuse event streams and frame time remain unmeasured here.

An initial smoke run completed the same gates and timing sequence with restoration after timing. It was superseded by the final runs, which explicitly restore all controls before and after timing.

## Commands

Set `exp0195` and `exp0201` to the extracted and verified prior packets and `rosse_web` to an installed Rosse web checkout. Run the following commands from the unpacked EXP-0207 archive.

    OPENBLAS_NUM_THREADS=1 python3 prepare.py "$exp0195" "$exp0201" .
    OPENBLAS_NUM_THREADS=1 python3 verify-f32.py . > static-f32.json
    node --check run.mjs
    node --check probe.mjs
    shasum -a 256 -c manifest.sha256

Only after the GPU is explicitly assigned for this fixture, run the native client. Playwright serves the fixture through its route interception and opens no local TCP listener.

    node run.mjs "$rosse_web/package.json" native-report.json
    python3 summarize.py native-report.json native-report.repeat.json > summary.json

Stable owner identifiers belong to EXP-0195. A production integration would separately require complete source mappings, correct per-material extinction and lighting parity, and robust capacity fallbacks. This microbenchmark cannot establish those properties.

## Native result

Both fresh Apple Metal 3 device instances preserved the exact owner masks across all seven routes. This includes the fourteen predeclared near-tangent pairs. Maximum absolute optical-depth error was 1.226 × 10⁻⁶ for point rays and 1.359 × 10⁻⁶ for full diffuse rays. Deliberate overflow and off-screen fallback counts matched the fixtures. Both input bytes and the BVH output restored exactly.

With 16-pixel covariance CSR, median paired native kernel speedups were 1.986× and 2.038× for point queries and 3.379× and 3.417× for full diffuse queries. Each route was faster in all twenty paired per-group comparisons. The diffuse fixed16 layout had a 316.52 µs repeat p95 at a 163.88 µs median. The CSR diffuse p95 was 163.78 µs and 140.06 µs on the two repeats. Bin creation, upload and total frame cost remain unmeasured.

Use the verified local replay packet `datasets/splat_realism_bench/iteration16_takeover/exp0207-native-opacity-index/replay.tgz` (SHA-256 `b9cada306a6fc84edb953ea4a9f54fa3f80a08dbff533fb486d9a38b1a7567d7`). Its manifest covers the complete binary fixture and raw device timestamp reports. The tracked summary retains the grouped measurements.
