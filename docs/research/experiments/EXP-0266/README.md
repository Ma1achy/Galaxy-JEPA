# EXP-0266 — time-scaled reciprocal thresholded drag

Decision: pass the preregistered numerical screen for a frozen-geometry operator. This is a scoped mechanism experiment. It claims no new production realism, frame performance, or scientific acceptance of uncapped merger interactions. There are no GPU, timing, radiance, or shared-source changes.

## Operator

For pair separation direction n, define closing speed s = (v_i-v_j) dot n and inherited sound threshold c. Let eta_ref denote the inherited kernel-weighted attenuation for a single duration 0.056. In a fixed contact the rate k = -log(1-eta_ref)/0.056 leaves excess speed s-c to decay as exp(-k dt) while the pair closes above threshold. Below threshold the operator is inactive. A stable implementation uses log1p and expm1. The loss in closing speed is delta = [1-exp(-k dt)](s-c). Opposite central impulses of magnitude mu*delta, with reduced mass mu, preserve linear and angular momentum. Kinetic energy transferred out of the pair is 0.5 mu delta (2s-delta). This nonnegative amount is a mechanical energy ledger. Density, pressure, thermal energy and radiative emission are outside this operator.

Relative velocities and fixed separation govern activation and direction. A common inertial boost leaves the pair impulse unchanged. At duration 0.056 the impulse scale agrees algebraically with legacy. The archived 172 EXP-0264 Float32 pair fixtures, including inactive tide and oblique controls, reproduced the exact legacy Float32 velocity payload at this interval.

## Results

A total of 3,612 analytical pair comparisons cover three integration durations and seven substep levels. Maximum absolute analytical closing-speed error was 1.12e-15 in Float64 and 4.34e-7 in Float32. The absolute analytical energy-ledger residual reached 6.94e-16 in Float64 and 2.40e-7 in Float32. Float32 accumulation limits further refinement for some pair cases.

The many-body controls use the prior mixed interacting trio and a fixed mixed tetrahedral group. Both groups keep positions fixed for duration 0.056. The private split traversal uses the same eligible geometry at each substep and visits positions by the prescribed slot permutation with descending subsequent slots. There is no coarse-grid gravity or orbit. An independent fixed-step RK4 force reconstruction uses a lexicographic loop and per-pair forces. Its 1024- and 2048-step results differ by at most 1.25e-15 in the full velocity vector. The table gives the worst absolute velocity-vector residual over all slot permutations and the maximum residual between any two permutations.

| Group | Substeps | Scaled residual | Scaled cross-order spread | Legacy unscaled residual |
|---|---:|---:|---:|---:|
| Trio | 1 | 0.028376 | 0.055809 | 0.028376 |
| Trio | 8 | 0.003378 | 0.006719 | 0.228720 |
| Trio | 32 | 0.000841 | 0.001680 | 0.287014 |
| Trio | 64 | 0.000420 | 0.000840 | 0.287896 |
| Tetrahedral | 1 | 0.023341 | 0.036397 | 0.023341 |
| Tetrahedral | 8 | 0.002700 | 0.004466 | 0.280944 |
| Tetrahedral | 32 | 0.000670 | 0.001116 | 0.286233 |
| Tetrahedral | 64 | 0.000335 | 0.000558 | 0.286241 |

Both cases clear the locked convergence requirement. Their approximately first-order trend is expected for this sequence of exact pair subflows. Finite-step slot dependence remains. The largest boosted and rotated output residual was 4.91e-15 and the largest momentum drift in the untransformed Float64 groups 3.65e-16. The energy ledger closes within 1.15e-16 in the grouped Float64 cases. The fixed-geometry legacy unscaled impulse tends toward excessive dissipation at increasing applications per unit time. It is not physically equivalent to the time-scaled operator under finer cadence.

The raw legacy shock tally is independently logged, in its own proxy units, after each closing condition passes. The first permutation of the trio gives actual energy losses 0.02977 and 0.03057 at one and 64 applications while raw proxy sums grow from 0.2690 to 12.9332. The tetrahedral counterpart gives 0.02350 and 0.02311 while its proxy grows from 0.5407 to 25.6258. The raw proxy excludes the production decay, per-tracer double book entry, saturation and SFR smoothing. The experiment does not establish a replacement calibration or imply that physical energy maps directly to star formation.

## Reproduction

With Node 22.14.0, run from the unpacked directory:

    node run.mjs > reproduction.json

The archive contains the EXP-0264 raw pair witnesses. Source hash and measured operator inputs are traceable through that report. All controls, including 30 permutations and 7 substep levels, are retained in the raw output. A subsequent moving-contact experiment would have to resolve entry and exit from the interaction radius, force coupling and independent time sampling, then separately validate gas density, shock observables, materials and timestep quality against physical evidence.
