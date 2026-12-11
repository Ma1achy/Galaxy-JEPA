# EXP-0326 · F657N nebular redshift interpolation audit

**Decision.** Direct integration reproduces the stored grid and identifies an error in the interpolation between grid points. The comparison concerns coefficients for fixed input spectra. It does not establish on-sky calibration or scene-level flux agreement.

The [registered assay](PREREGISTRATION.md) takes the exact accepted SED table, raw nebular template and checksummed throughput curves. At every stored redshift in the four filters, the direct calculation agrees with all 110 template coefficients to within 5e-7. For the solar-metallicity 1 Myr template at redshift 0.02203, interpolation returns 3.7867805 in HST WFC3 F657N versus 0.6828020 from integration, a factor of 5.55. At 0.020 the factor is 8.26. The steep response comes from shifting the emission lines through the narrow passband. The broadband controls at 0.02203 differ by +0.22% for WFC3 F555W, +0.31% for ACS F814W, and −4.15% for SDSS r. The two broadband HST samples use different instruments. [STScI WFC3 F657N throughputs](https://hst-docs.stsci.edu/wfc3ihb/appendix-a-wfc3-filter-throughputs/a-2-throughputs-and-signal-to-noise-ratio-data/uvis-f657n)

The separate screened MUSE patch has a local Hα peak near 6704.3 Å after applying the air-to-vacuum convention. The F657N profile throughput there is only about 0.08% of its peak. That is a throughput check at a local line location. It does not equate a single line to the integrated broadband or nebular continuum. [Local patch provenance](../EXP-0315/README.md)

The [numeric result](results.json) reproduced byte for byte, and the [four-filter comparison](redshift-response.png) shows why agreement at tabulated knots misses the error. The ignored `datasets/splat_realism_bench/iteration17/EXP-0326/svo/` directory contains the four validated original filter profiles. Replay from the repository root with the corresponding Python environment.

```sh
git show 538f42a2fa16bf51deb4e5de1b13d2e7b1b7b1a5:configs/spectra/default_sed_v2.json > /tmp/pre-fix-sed.json
python docs/research/experiments/EXP-0326/audit.py "$PWD" /tmp/pre-fix-sed.json datasets/splat_realism_bench/iteration17/EXP-0326/svo
```

The follow-up tests denser F657N nebular redshift sampling, matching Python and WebGPU input coefficients and preserving broadband controls. Compare rendered line and continuum planes before considering promotion.
