# EXP-0327 · Adaptive F657N nebular coefficients

**Status.** The isolated lookup prototype passes coefficient checks. Runtime parity, native images and acceptance remain open.

Using the same spectra and filter response as [EXP-0326](../EXP-0326/README.md), the prototype adds F657N-specific redshift knots in the interval 0–0.05 and preserves the old values exactly at 0, 0.025 and 0.05. It refines the signed nebular coefficient only. The existing continuum, other filters and coefficients outside the interval are controls for runtime integration.

The 58-knot prototype covers 110 age and metallicity rows. It was constructed from 2,001 calibration redshifts and evaluated at 2,000 distinct midpoints excluded from calibration. Across the held midpoints, maximum absolute error falls from 24.8600 to 0.142574 and maximum scaled error is 0.288579%. The scaled denominator has a floor of 0.0033333 coefficient units, so the latter is an absolute error test near zero. These numerical holdbacks contain no astronomical HOLDOUT data. The 38,905-byte candidate table remains in the ignored local result directory. [Table generation receipt](result.json)

Replay using the four checksummed filter profiles and the verified raw template from EXP-0326.

```sh
python docs/research/experiments/EXP-0327/refine.py "$PWD" docs/research/experiments/EXP-0326 /tmp/pre-fix-sed.json datasets/splat_realism_bench/iteration17/EXP-0326/svo /tmp/f657n-nebular-redshift-v1.json
```

The runtime candidate must share one sidecar between Python and TypeScript and preserve custom Python library behaviour. The native comparison needs matched physical scenes, fixed dust and camera, and line and continuum planes with PSF and detector processing accounted for separately.
