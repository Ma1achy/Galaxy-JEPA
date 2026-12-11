# EXP-0245 · Budgeted multi-veil prefix stress

The locked prefix correction is **not eligible for a general 1% transport gate** on these manufactured fields. Five-node integration passes all compact, optically thick pair controls where one conditional sample fails. Both fail on separated diffuse and competing oblique width pairs under the frozen budget. Both pass the crowding triple crossover and fail its fixed-order counterpart. This was a CPU-only stress test with no production changes, GPU use, observations or protected data.

## Fixed borrowing and ownership

This experiment starts from EXP-0241's one-veil result and creates fresh 142-emitter ridge fields with crossing and fixed relative source-depth assignments. Calibration and held veil centres, positive optical depth, three-dimensional axis lengths, oblique rotations and competing emitter/absorber dispersions are enumerated in design.json. Two or three opacity owners contribute once each. Both observer signs retain the same projected source luminosities, geometry envelopes and per-view full-screen optical budget. Zero τ returns the same clear scene. Full unattenuated image hashes match across conditions.

For an orthographic ray, obtain each rotated Gaussian's conditional line-of-sight centre, scale and full column from its precision matrix. The exact reference sums all finite owner columns at the same emitting depth and exponentiates once per quadrature node, then averages across that emitter. An independent repository general finite-ray oracle matches the conditional columns within 4.33e−15 absolute τ. The 96/160-node reference detector relative L1 difference is below 2.38e−9.

A deterministic score uses projected-centre mean column correction, including the local tilted depth, tail width and legacy centre bit. A Gaussian-width-scaled depth gate is followed by ranking by both observer signs' maximum score. Retain at most 31 of 142 emitters, and at most two veil corrections per emitter. Within the selected set replace a legacy 0/full prefix term with the finite one, retaining other terms once. The one-sample candidate exponentiates the corrected conditional mean column. The five-node candidate uses shared emission depth across corrected veils, so their column fluctuations are correlated before exponentiation. Neither candidate averages per-owner transmissions independently. Centre order and quantized tie-only averaging serve as controls.

Calibration selected multiplier 2.0 before evaluating any held cases. The best worst calibration L1 was already 1.252%, above the 1% target. The held evaluation proceeded unchanged as a scope stress. The maximum realized held bound is 31 selected emitters and 38 corrected terms per branch, with 38 one-sample or 190 five-node conditional evaluations before per-pixel footprint accounting. These are fixture operation counts, not native timing.

## Held error and scope

Percent relative L1 in the registered detector ROI, taking the worst result of both branches and observer signs per case.

| Held control | Centre order | Tie average | One conditional sample | Five nodes |
| --- | ---: | ---: | ---: | ---: |
| Separated diffuse pair | 5.584 | 5.584 | 1.704 | 1.705 |
| Compact thick pair | 6.326 | 6.326 | 3.783 | 0.775 |
| Crowded triple | 4.004 | 4.781 | 1.665 | 1.911 |
| Competing oblique widths | 17.431 | 17.431 | 6.615 | 6.669 |

One sample passes 2 of 16 held branch/view combinations and five nodes passes 6 of 16. The cheap case is both signs of the crowded triple crossover, below 0.684% with one sample or 0.810% with five nodes. Where compact, thick column fluctuations compete with a wide emitter, the one-sample prefix produces systematic local under-transmission and fails in all four cases; shared-depth integration passes all four. The directly inspected held-controls.png shows the one-sample compact-pair deficit and its reduction on the same residual scale, contrasted with broad errors that remain almost identical for both methods under the competing-obliquity budget.

A labeled post-hoc attribution uses exact 160-node integration on only the already-selected prefix terms. It leaves worst held errors of 1.705%, 0.797%, 1.911% and 6.669%, respectively. That demonstrates irrespective of the quadrature estimator that the current capped selection is insufficient in the separated diffuse, crowded-triple fixed-order and competing-widths controls. Using the same depth/score trigger without the emitter or per-emitter cap brings all four exact partial-prefix case maxima below 0.582%. That is an unbudgeted diagnostic and not a proposed candidate or a reason to reopen held choices. Better optimization would first require a demonstrably more effective bounded selection. Increasing quadrature alone cannot recover omitted prefix terms.

No calibrated galaxy data, wavelength-dependent dust, finite native shader float arithmetic, runtime opacity indexing or end-to-end visual assessment enters this scope. The plateau in calibration and fresh held failures limit the safe conclusion to the named manufactured regimes.

## Replay

Run sh replay.sh GALAXY_JEPA_ROOT ROSSE_SPLAT_WORKTREE EXP0241_PACKAGE_DIR. This verifies the preregistration and deterministic CPU report. Optionally pass a third argument to stress.py to regenerate private manufactured pixel arrays for plot.py. The compact package includes the derived fixed-scale visual and excludes those arrays.
