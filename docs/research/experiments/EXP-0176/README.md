# EXP-0176 · CPU readiness screen for low-cost ordinary H II calibration

This DEV diagnostic checks whether the frozen EXP-0173 fifteen-knot linear policy can be built with a materially smaller Sobol sample count while meeting both intrinsic target checks. It uses CPU emulation of the canonical textured shell, the same q ≤ 11.2 Gaussian measure and the established six wavelength tints. It evaluates ordinary camera H II detail half-word 15647 (1.2802734375), distinct from the macro detail 15688 (1.3203125) tested in EXP-0173. Detail half-word 16200 uses the remnant/shock branch and is excluded. All cases come from procedural seed 628.

## Exact packed custody

The CPU exporter replays the EXP-0115 archived camera scheduler and matches the populated dynamic packed, active-weight and owner SHA-256 hashes at every ascending camera pose for each of the three archived target centres. It also matches the original macro buffer hash. The dynamic absolute index is the macro count plus the shader hierarchy child pool reserve plus the base star count plus the dynamic row index, as used by the renderer buffer upload. The shader phase is packed seed ID XOR the unsigned sum of that absolute index × 747796405 and scene seed. Derivation is from the pinned Tile Cull WGSL and renderer indexing; this is no GPU readback of projection or visibility.

At the first permitted zoom, 64×, there were 1,844 eligible ordinary H II rows across the three camera targets, 504, 648 and 692 per frame. The predeclared hash order selected four rows after excluding earlier tested phases and duplicate source/phase IDs.

| Pan macro slot | Absolute slot | Packed seed ID | Effective phase |
| ---: | ---: | ---: | ---: |
| 3364 | 66639 | 1908519650 | 4077352365 |
| 3364 | 65822 | 1226191391 | 172002485 |
| 3364 | 67249 | 761822041 | 2594209728 |
| 3892 | 66988 | 3484597906 | 2311145346 |

The ten held q8 profiles are 62, 71, 77, 89, 99, 107, 117, 124, 133 and 141, paired with every selected source. Here an effective log₂ diameter is q8 code / 16. The held profiles are declared CPU shape anchors independent of the selected cameras' projected sizes.

## Fail-closed method

The fit ladder tests 256, 1,024, 4,096, 16,384, 65,536 and 262,144 points in each of two nested Sobol scrambles. Every rung takes a prefix of the fully generated scramble and normalizes it by its own point count. There are two separate 524,288-point scrambles for fixed high-profile knot and held profile integrals. Those use independent coordinates from the fit sets, with common random numbers across profile and phase within each split. Each estimate is a correlated sensitivity check across splits, not an independent draw across all root/profile combinations.

For held positive/signed band integrals P/S and estimated integrals P̂/Ŝ, the assigned test uses P/P̂ − 1 and compatibility uses (P/P̂)(Ŝ/S) − 1. Run each fitted table through the same reference pair and their pooled moments, with final candidate moments rounded to float32. Incremental error compares the normalization factors (1/P̂ for assigned and Ŝ/P̂ for compatibility) with the pooled higher-sample knot table at the same profile. Absolute error must stay at most 1%, incremental error at most 0.5%, and every relevant integral must be positive and finite. Both criteria apply to both fits and all six wavelengths, with the 0.6567/0.8057 µm primary pair also tracked explicitly. Readiness additionally requires the high validation splits to agree with pooled held moments within 0.5% and the high-fit interpolant to pass both 1% held checks. Shape, rendering attenuation and scientific normalization remain as earlier diagnostic constraints.

## Build work and phase lifetime

A 15-knot, two-target table stores six float32 moments per knot, 360 bytes per root before alignment. A single build evaluates 15N shell points. For one sample at every knot, the current direct shell calls take 54 filtered texture evaluations in total. These are shader sample operations, not texel reads or measured GPU latency.

| Sobol points/profile | Shell evaluations/root | Filtered texture evaluations/root | Shell evaluations at 692 ordinary roots |
| ---: | ---: | ---: | ---: |
| 256 | 3,840 | 13,824 | 2,657,280 |
| 1,024 | 15,360 | 55,296 | 10,629,120 |
| 4,096 | 61,440 | 221,184 | 42,516,480 |
| 16,384 | 245,760 | 884,736 | 170,065,920 |
| 65,536 | 983,040 | 3,538,944 | 680,263,680 |
| 262,144 | 3,932,160 | 14,155,776 | 2,721,054,720 |

Common-coordinate evaluation may share the two base taps, six fine texture coordinate patterns and two parsec coordinate patterns across all knots, implying a theoretical 10 filtered taps per sample across the whole knot set. This reuse is unimplemented, would need its own native parity check, and leaves shell basis and moment accumulation work. Table lookups apply only after calibration. Measured median CPU times for a complete single-root table build (three repeats, including coordinate generation) are 8.3 ms, 19.4 ms, 60.4 ms, 234.5 ms, 1.008 s and 4.340 s from lowest to highest rung. These timings describe the local NumPy path and do not bound GPU execution time.

A root-only cache key fails even under exact byte identity across camera frames. Between the archived 48× and 64× poses for pan slots 3364, 3892 and 3418, 364, 454 and 470 ordinary H II packed identities recur. Every recurring identity has disjoint effective phase sets between those poses because the slot changes. A valid cache must include the effective phase and any additional physical-profile/calibration identity. The measured phase churn limits amortization assumptions for current camera-driven geometry.

## Results and decision

The high-fit held reference passes the 1% absolute checks for all 120 observer combinations per target. Worst six-wavelength errors are 0.4524% assigned and 0.1408% signed compatibility. The direct high observers agree with pooled held integrals within 0.3007% and 0.0656%, respectively, inside the declared 0.5% stability bound.

| Points/profile | Assigned absolute | Assigned incremental | Signed absolute | Signed incremental |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 22.5337% | 22.4918% | 3.6740% | 3.6561% |
| 1,024 | 6.9572% | 6.9121% | 2.0685% | 2.0571% |
| 4,096 | 3.4666% | 3.3876% | 1.0852% | 1.0743% |
| 16,384 | 2.2154% | 2.0482% | 0.6541% | 0.6517% |
| 65,536 | 1.2010% | 0.9865% | 0.3078% | 0.2211% |
| 262,144 | 0.9057% | 0.6572% | 0.1899% | 0.1035% |

These are maxima across the two candidate fit scrambles, both direct observers and their pool for absolute error, or the two fits against the pooled high table in the incremental columns. The primary counts and maxima appear in summary.txt. Signed compatibility first passes both criteria at 65,536 points/profile. Assigned first passes the absolute criterion at 262,144 points/profile (240/240), but still fails the incremental check in 11 of 80 fit/held combinations, across 11 distinct physical cells, with 49 failed band values. Its worst incremental case is slot 65822, q8 107, fit B, 0.6567 µm. At 65,536 it misses the absolute six-band check in 17 of 240 combinations.

**Decision: readiness fails at every tested budget.** The new detail code supports the intrinsic high-sample table in this bounded CPU test. The 15-knot architecture alone does not make its assigned coefficient fit cheap enough for these gates. The positive source normalization requires resolving more QMC variation than the signed ratio in this panel. The shared samples can make ratio and absolute estimates behave differently. Signed compatibility passing does not establish the physical assigned amplitude, native transport closure or a practical per-frame calibration.

## Reproduction

Extract the [replay archive](replay.tar.gz), SHA-256 `7d5a6ec5bfd1ca71f33054a953fccbcae589e3261623762e1b6a5234e64c0625`. The [preregistration](preregister.json), [numerical summary](summary.txt), [phase lifetime](cache-check.json) and [measured build timing](benchmark.json) are available directly.

This archive includes the exact camera rows, historic selection inputs, report and complete failure ledgers. The deterministic fit uses the existing NumPy/SciPy environment and records its scope numerically. To check exact phase bank export, use the pinned clean source with its installed modules.

```sh
shasum -a 256 -c manifest.sha256
node export-camera.mjs /path/to/pinned/web | cmp - camera-packed.json
python cache-check.py | cmp - cache-check.json
bash replay.sh /path/to/turbulence.npy > replay-report.json
cmp report.json replay-report.json
python compact.py replay-report.json
OPENBLAS_NUM_THREADS=1 python benchmark.py /path/to/turbulence.npy
```

Omit the optional replay texture argument to regenerate the same source texture. The first full numerical pass took 149.92 s. The full numerical replay using the exact verified source texture produced a byte-identical report in 159.87 s. Timing reports record separate measurements. The program and manifest contain no source observational data, GPU work or production edits.
