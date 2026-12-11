# EXP-0329 · Held dust-depth profile exchange

**Decision.** The original one/five/nine sampling proposal fails its usefulness criterion. Nine held optical rays remain a bounded reference for a native test. No renderer change is accepted.

The [registered test](PREREGISTRATION.md) uses nine fully visited nonopaque footprints from [EXP-0320](../EXP-0320/README.md), with three higher-opacity collar footprints explicitly excluded. Replay holds source-local RGB terms fixed, keeps exact native source ordering, and swaps coarse and fine recorded dust-depth updates. All nine endpoint and hybrid controls pass.

Holding the coarse emitter terms fixed, the exchanged fine optical profiles increase seventh-ring flux by 9.12%, 11.34% and 14.61% in F814W, F657N and F555W. The corresponding first-ring changes are −2.37%, −3.54% and −2.81%. Switching between zero and positive updates contributes under 0.004 percentage points in both ring tests. Changes in the depth of already contributing dust explain nearly all of the effect in those areas. The hybrid does not reevaluate source terms, shade gates, materials or opaque ray termination. Native responses to changed optics still require a separate experiment.

The five-node experiment escalates every dusty footprint to nine nodes and uses one node on the three clearer controls. Fixed five-node sampling exceeds the 1% screen on four of six dusty footprints. The maximum five-node error is 3.94%. Record this as a negative cost-reduction result. The proposed next comparison uses a held one-or-nine optical-only arm and a separate cost estimate without changing source admission, sampling of the stellar emission, or exposure.

Reproduce [the measurements](results.json) with `python3 -B replay.py /path/to/refined-seal /path/to/refined-native/capture` using the archives specified in EXP-0320.

## Fixed-projection native test

The [registered native test](OPTICAL_NATIVE_PREREGISTRATION.md) passed exact centre and signed closure against held stock. It moved only the optical evaluation points within the coarse pixel. The coarse projected diameter, source order, texture, original emitter terms and exposure remained fixed, so the shifted values are distinct from a complete 1344² rerender.

At the first ring the native optical arm changes F814W, F657N and F555W by −3.71%, −4.17% and −3.82%, matching the sign of the prior fine-depth reference in all three bands. At the seventh ring the arm changes those bands by −3.44%, −4.33% and −5.34%, opposite the +9.12%, +11.34% and +14.61% fine-depth reference. Only three of six region-band pairs recover at least half the reference correction with the correct sign. [Native result](native-summary.json)

**Decision.** Reject the hypothesis that shifting optical sample positions alone at fixed coarse projected support explains the registered two-ring discrepancy. It remains plausible in the first-ring cohort alone. A follow-up needs to isolate projected diameter and texture-detail dependence from sampling position using the same held emission and geometry. No cost or full-image accuracy was measured. The local archive retains `native-seal/` and `native-capture/`. The seal hash is `db701152b1e000a8169a5ad6bfb94d094046077d4231bea865a52efe54657966`.

The aligned [diameter audit](geometry-diameter.json) factors the seventh-ring depth shift of −0.5432 into +0.0011 from the evaluated geometric factor and −0.5443 from the realized texture multiplier. The multiplier combines texture coordinates and diameter-dependent weights. The separate diameter-only DEV screen EXP-0333 stopped on zero-donor event drift before any treatment. It gives no causal result. The ignored iteration17 EXP-0333 archive retains the seal and stopped capture.

EXP-0337 substitutes only verified projected diameter codes in private input records for the same compiled optical pipeline. After a two-line local runner shadowing fix, the unchanged private clone, original reads and all exact gates pass. Seventh-ring fixed-emitter flux increases by 13.11%, 16.55% and 21.31% at the single registered offset. This passes the preregistered extension trigger. It leaves the nine-offset aggregate, image detail, performance and other optical modes unmeasured. [Single-offset screen](diameter-offset-screen.json)

EXP-0341 passes the full nine-offset screen under exact no-change controls. The seventh-ring donor changes flux by +9.68%, +12.08% and +15.61% relative to the coarse centre for F814W, F657N and F555W. The independent fine-depth reference changes the same bands by +9.12%, +11.34% and +14.61%. The signed correction slightly overshoots, recovering 104–105% of the gap from the unchanged optical arm. Clear-control leakage is at most 0.00563%. This establishes a diameter-dependent texture mechanism in the held regime. It leaves physically justified filtering, native detail, opacity outside the selected rays and timing to separate tests. [Nine-offset result](diameter-nine-screen.json)
