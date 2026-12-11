# EXP-0327 · Adaptive F657N nebular coefficients

**Status.** The isolated lookup prototype passes coefficient checks. Runtime parity, native images and acceptance remain open.

Using the same spectra and filter response as [EXP-0326](../EXP-0326/README.md), the prototype adds F657N-specific redshift knots in the interval 0–0.05 and preserves the old values exactly at 0, 0.025 and 0.05. It refines the signed nebular coefficient only. The existing continuum, other filters and coefficients outside the interval are controls for runtime integration.

The 58-knot prototype covers 110 age and metallicity rows. It was constructed from 2,001 calibration redshifts and evaluated at 2,000 distinct midpoints excluded from calibration. Across the held midpoints, maximum absolute error falls from 24.8600 to 0.142574 and maximum scaled error is 0.288579%. The scaled denominator has a floor of 0.0033333 coefficient units, so the latter is an absolute error test near zero. These numerical holdbacks contain no astronomical HOLDOUT data. The 38,905-byte candidate table remains in the ignored local result directory. [Table generation receipt](result.json)

Replay using the four checksummed filter profiles and the verified raw template from EXP-0326.

```sh
python docs/research/experiments/EXP-0327/refine.py "$PWD" docs/research/experiments/EXP-0326 /tmp/pre-fix-sed.json datasets/splat_realism_bench/iteration17/EXP-0326/svo /tmp/f657n-nebular-redshift-v1.json
```

The runtime candidate must share one sidecar between Python and TypeScript and preserve custom Python library behaviour. The native comparison needs matched physical scenes, fixed dust and camera, and line and continuum planes with PSF and detector processing accounted for separately.

## First native attempt

The [registered native comparison](NATIVE-PREREGISTRATION.md) stopped during its first stock frame before launching the candidate. The resident GPU LUT and viewer's cached LUT match. Comparison against the offline Node oracle found exactly one differing word among 1,324, in the metallicity-axis header. Chrome's word is positive zero and the Node oracle retained negative zero. The other 1,323 words match, including every emission and dust coefficient. Preserve the [failure receipt](native-first-failure.json). The next test requires an independently reproduced production-build LUT prediction before any native coefficient or image comparison.

The preflight and stopped native frame are in the ignored iteration17 EXP-0327 archive. The original manifest SHA-256 is `4dfd1ce542294697c55edd6b88d4fb4c13b61da0e68fba960d5c69e26cef4677`.

## Native synthetic comparison

The [recovery preregistration](RECOVERY-PREREGISTRATION.md) regenerated all expected words using a separate Vite production build. It reproduces the stopped stock LUT exactly, including the positive zero. The original scenes, assets, verifier and exact gates remain in force. The [native verification](native-verified.json) passed all 12 registered control and candidate frames. The recovery manifest SHA-256 is `93cfbd2076d5cdb4904621ab0e1b2cf921b6cfa39458cd76521fba3135b49f76`.

At z=0.023 the F657N raster flux sum falls **5.19%** in the F657N-only readback and **5.15%** in the mixed readback. The GPU changed only the preregistered F657N nebular LUT words. All frames were unthinned with paired tile counts exact. Standalone broadband observations, exact-knot observations at z=0.025, and same-arm repeats were byte-identical. Tile counts do not prove packed membership identity. The mixed F814W and F555W raster planes both change at 41 pixels, with relative L1 changes of 5.90e-7 and 1.62e-6. Mixed companion invariance is therefore not established.

An independent visual critic in a new context inspected the actual [comparison sheet](native-comparison.png). Both F657N cases show compact negative residuals, strongest just left of the core and scattered along parts of the arcs. The critic saw no broad displacement in the nucleus, diffuse arms or background. The mixed F814W view has a tiny residual at its narrower display scale. The exact-knot image appears identical at its display scale and is byte-identical in the numeric checks. This is a labeled synthetic diagnostic with a paired visualization stretch. It provides no visual assessment of real versus synthetic imagery. Use `python plot_native.py /path/to/native-recovery /tmp/native-comparison.png` to regenerate the sheet.

**Decision.** Advance this correction to observationally matched validation. These native results establish a change in the intended synthetic signal and delimit cross-band coupling. They do not establish actual HST photometry, unchanged FPS, or sufficiency for the frozen acceptance gates. The [NGC 1365 metadata record](../EXP-0330/README.md) identifies an in-passband candidate with independent spectral measurements once the bounded observations and full aperture can be verified.
