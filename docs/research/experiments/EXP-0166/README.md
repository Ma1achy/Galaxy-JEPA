# EXP-0166 · Independent hold at fresh H II profiles and packed phases

This DEV CPU replication tests the frozen EXP-0165 eight-transition-knot linear interpolator. The experiment compares its calibration error with the original six-knot linear interpolator and a direct fixed-profile numerical control. Positive intrinsic normalization and legacy signed integral compatibility have separate targets. No GPU, production source or HOLDOUT data were used.

## Design

Four previously untested packed H II phase IDs were selected by a predeclared SHA-256 ranking from the EXP-0150 seed-628 macro sidecar. The selection excludes the eight EXP-0165 IDs and slot 3106 and holds packed detail at half code 15688 (1.3203125). The selected slots and phase IDs are 2922 / 3217726978, 2968 / 3256555646, 2842 / 3523491266, and 3201 / 1399461330. These are independent phase witnesses within a single underlying procedural galaxy, and each witness still gets its own knot calibration.

The fixed check uses 13 interior held q8 codes (log₂ profile = code / 16) and two separately scored outside-knot tail codes. None coincide with previous held points or either policy's training knots. The preregistration check rejected code 108 because it occurs in the original calibration knots. Adjacent code 109 replaced it before numerical measurement and the original preregistration and failed check are retained.

Calibration uses a newly scrambled Sobol set of 2¹⁷ samples (seed 601607). Validation uses a different 2¹⁸-sample scramble (seed 601643). Both draw from the EXP-0150 Gaussian truncated at q = 11.2. The CPU shell, turbulence table, q support, moment basis and redshift-zero wavelength tint definitions are reused from the previous work. The policy interpolates separate sets of three positive and three signed moments in log₂ profile, then rounds the six resulting moments to float32. Tail evaluation clamps to the nearest endpoint, as in EXP-0165.

If P and S are the held positive and signed integrals for one wavelength and P̂ and Ŝ are estimated counterparts, assigned error is P/P̂ − 1. Signed compatibility error is (P/P̂)(Ŝ/S) − 1. This distinguishes consistency with a prescribed positive source amplitude from consistency with the old signed intrinsic integral. The six wavelengths are 0.19, 0.498, 0.6567, 0.8057, 2.10 and 7.70 µm. The 0.6567/0.8057 µm samples are the primary F657N/F814W wavelength proxies. No full filter passband, detector or transported image is evaluated.

## Results

Counts enforce the 1% absolute relative limit jointly across the indicated bands for each root/profile cell.

| In-domain policy | Target | Primary pass | All six pass | Worst primary | Worst all six |
| --- | --- | ---: | ---: | ---: | ---: |
| Eight transition knots | Assigned | 46/52 | 45/52 | 1.603% | 1.615% |
| Eight transition knots | Signed compatibility | 52/52 | 52/52 | 0.806% | 0.841% |
| Original six knots | Assigned | 31/52 | 30/52 | 2.882% | 2.895% |
| Original six knots | Signed compatibility | 47/52 | 47/52 | 1.655% | 1.729% |
| Direct fixed profile | Assigned | 52/52 | 52/52 | 0.797% | 0.835% |
| Direct fixed profile | Signed compatibility | 52/52 | 52/52 | 0.276% | 0.301% |

All eight tail cells passed across all six wavelengths for each policy and target. At these two tested tails, the eight-knot worst was 0.779% for assigned and 0.292% for signed compatibility. For the eight-knot interpolation, the worst interior result in both targets is slot 2842 at q8 101 and 0.498 µm. All 29 eight-knot assigned band failures are retained, covering slot/q8 cells 2842/90, 2842/95, 2842/101, 2922/63, 2968/63, 2968/70 and 3201/101. The original six-knot compatibility failures cover 2842/95 and all four roots at q8 101.

The compatibility result replicates the earlier narrow intrinsic numerical screen on fresh profiles and packed phases with fresh validation points. The direct fixed-profile control bounds observed numerical sampling error at these cells. The eight-knot table still fails the assigned intrinsic budget, and the fresh cases all use the same detail and seed-628 source population. Success does not establish accuracy for arbitrary phases, detail codes, filters, native projection, attenuation or performance. Keep the eight-knot candidate limited to compatibility research. Any future native test needs predeclared optical-depth and signed controls and should evaluate assigned and compatibility behaviours independently.

## Reproduction

The program records file SHA-256s, the packed-buffer hash, texture byte hash, NumPy/SciPy versions, split seeds, per-case moments and every failed band value in report.json. Run with compatible NumPy 2.4.6 and SciPy 1.16.3. The first CPU run was 32.26 s wall time on the local machine. The original turbulence data and packed-root sidecar stay external to this compact archive.

```sh
shasum -a 256 -c manifest.sha256
bash replay.sh /path/to/EXP-0165/report.json \
  /path/to/EXP-0150/packed-seeds.json /path/to/EXP-0150/turbulence.npy > replay.json
cmp report.json replay.json
python compact.py replay.json
```

Use the shared `moments.py` from [EXP-0150](../EXP-0150/) and `textured_cpu.py` from [EXP-0125](../EXP-0125/) in a scratch copy. These match the original replay digests in the preregistration and report.
