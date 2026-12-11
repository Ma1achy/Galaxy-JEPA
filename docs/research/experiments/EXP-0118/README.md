# EXP-0118 · Native spectral split on clean young-association owner 3418

Iteration 16 DEV diagnostic on archived
`d631bc2940c8a1af40611be3ca93ebc0e11505b6`, with the EXP-0115
target-centred literal orthographic camera and the F657N, duplicate
F657N and F814W channels. The primary native poses bracket the
scheduled-child arrival at 4×/5× and departure at 48×/64×. The
acceptance precision gate failed. This experiment provides no
production promotion.

## Native controls and ownership

A separate clean stock page reproduces the full native raster twice
at each pose. The probe's original and restored captures reproduce
every stock pose SHA-256 exactly across all channels. The runtime
macro, dynamic packed records, weights and owner sidecar hashes agree
with the corresponding EXP-0115 CPU reference. The renderer in the
probe uses the actual frame's opt-in `outSourceAnchors` prefix and
the kind-1 anchor's `macroRootSlot`. Both the ordinary cull and
radiative-raster shaders remain byte-identical to the clean archive.

The probe adds an after-sort selected-source emission pass. All
interventions share projected primitive geometry, cull bounds,
tile-count and capacity fingerprints, active allocations,
and unmodified source transfer. Selective terms are derived from
the original WGSL LUT interpolation compiled into that private pass.
For the split, change only the selected parent's Y component
(the duplicate F657N channel). Full-frame F657N X and F814W
match the unsplit parent-only case byte for byte in every pose and
intervention of the split. With both selected parent and owned
children suppressed, subtract the same-family-off frame before
measuring each direct term.

All GPU LUT bytes equal the browser's compiled binding in every
probe mode. The CPU and browser wavelength tables and header have
equal numeric values. Exactly one raw 32-bit word differs, at
metallicity header word 3, which is −0 in the Node witness and +0
in Chromium. Continuum, nebular and dust data words are otherwise
exact. The first instrumentation attempt hit a stale metadata field
name. After that repair, the initial strict CPU-LUT SHA gate caught
the signed zero. Neither issue changed a rendered comparison.

The owned children counts at 4×, 5×, 48× and 64× are 0, 1, 1 and 0.
At 5× the selected child emits positive direct native light and
has nonzero cull bounds. At 48× the same packed child seed
(1330149225) remains scheduled at small weight. Extrapolating its
measured 5× centre through the same camera pan and literal
orthographic scale places it at (−3,108.70, −1,224.75) pixels on the
1,280 pixel field. The 48× cull bounds are all zero and the observed
native child margin is zero. Its projection buffer can retain stale
payload on the cull early return, so only bounds establish present
projection support there. This is viewport clipping in a fixed pose,
separate from the general tile-capacity behavior measured in EXP-0117.

## Spectral and debit results

| Zoom | Native nebular fraction of parent F657N | Full-frame split relative L1 | Continuum-debit native superposition relative L1 |
| --- | ---: | ---: | ---: |
| 4× | 0.789953 | 4.12e-5 | 5.84e-4 |
| 5× | 0.789898 | 1.46e-4 | 1.20e-3 |
| 48× | 0.789894 | 1.52e-4 | 2.55e-3 |
| 64× | 0.789907 | 1.24e-4 | 2.07e-3 |

The projected F657N nebular fraction is approximately 0.789966,
consistent with the independently decoded CPU LUT terms to within
1e-6. The common-stretch contact sheet uses the total parent peak
to normalize all three term panels within each pose and preserves
detector orientation. The native term panels display the expected
co-spatial parent morphology with nebular signal dominating the
selected root. This is a forward-model attribution of one mixed
tabulated emitter. It establishes no physical ionizing luminosity
or measured narrowband line flux.

The split does not meet the strict 2e-5 full-frame relative L1
precision gate. The continuum-preserving debit prediction also
fails full-frame precision at all four poses. Its scalar comparison
and absolute residuals are retained separately in the machine-readable
report. At 5×, observed signed F657N increase of the continuum-preserving
debit over the scalar debit is 0.277609 native units, while the
independent split-based prediction is 0.277500. At 48× the respective
values are 0.595987 and 0.567585. The apparent agreement of the integrated
change at one pose does not resolve the failed pixelwise gates.
At 4× and 64× the two zero-debit policies
preserve identical complete frame hashes. At 48× the two total
F657N duplicates in one continuum-debit frame differ by one Float32
ULP in the projected root channel; in the completed frame this
yields 1.58e-8 relative L1. All stock duplicate channels agree exactly.

## Pre-clamp localization

A follow-up capture reads the existing raw Float32 foreground emission
and transmittance buffers at the 12 largest absolute split residual
pixels each for 5× and 48×. Every trace raster reproduces its first
capture SHA. Foreground transmittance and overdraw are byte-identical
between all interventions at these pixels. All sampled output values
reproduce exactly from the raw foreground buffer using the
readback's per-channel positive clamp followed by the Float32 area
factor. This localizes the sampled split discrepancy to the nonlinear
zero clamp acting on a negative raw source mixture.

For the worst 5× Y pixel, the pre-clamp unsplit parent, family-off,
continuum and nebular totals are +0.518031, −0.864674, −0.574259
and +0.227616. Their split closure is exact before clipping. After
clipping and area scaling, the residual is −0.0116166. The worst
48× after-clamp residual is −0.0423493. Maximum pre-clamp absolute
residuals over the trace sets are 4.88e-4 and 2.77e-6 in raw raster
units. The area factor is about 0.04. These event-focused traces
are not a full-frame unclipped closure measurement. The negative
upstream emission term remains unattributed. Repair and verify that
scientific inconsistency independently of any handoff change.

## Reproduction

With a clean private `control/web` at the documented source commit
and a separate `probe/web` copy, verify the preserved source file
checksums and Node dependencies. Run `python stage.py` to add the
private renderer instrumentation. The two servers are localhost-only.

```sh
node cpu-lut.mjs > cpu-lut.json
bash run.sh 5322 5323
python analyse.py "$CAPTURE" --figure "$CAPTURE/parent-band-split.jpg"
bash run-trace.sh 5322 5323
python analyse-trace.py "$CAPTURE"
```

The raw Float32 stacks remain local. The trace manifest retains
the exact sampled raw pre-clamp buffers and the targeted frame
hashes so the residual localization can be audited explicitly.
