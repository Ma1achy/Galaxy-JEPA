# EXP-0112 · Native selected-source young association debit

A private candidate for the continuum luminosity handoff observed in
EXP-0109 and EXP-0110. It uses two archived seed 628 macro roots with
zero local nebular fraction (3364 and 3892), their linked kind-1
anchor children, and centred literal orthographic cameras at zoom 4
and 36. It adds no new observational evidence and does not establish
production acceptance or a scientifically correct distribution of
alternate young-star structure.

## Mechanism and ownership proof

Let (B) be the uninhibited root intrinsic r-band continuum luminosity
and (C) the sum of owned scheduled children's r-band luminosities
weighted by their existing positive LOD weights. Maintain the original
nominal diameter-based fade (f) as a debit ceiling. Subtract
(D=min(C,(1-f)B)) from the parent, and retain fraction (D/C) of the
child pool (zero if (C=0)). The parent retains (1-D/B). This fills
unmaterialised budget and prevents an artificial increase to the few
available child emitters. The separate half-debit stress at zoom 36
uses (D/2) to exercise child coefficient 0.5. It leaves the same
overall r-band target.

The private scheduler reuses EXP-0109 owner metadata attached to the
cached cell emissions. It asserts one kind-1 donor at the exact
position of a unit-LOD, continuum-only macro parent and verifies child
archetype and continuum-only status. The GPU's active dynamic packed
data and weights are copied back and matched to the exact EXP-0109
packed and weighted arrays. The selected slots' actual packed
population words, stable seed IDs and weights also match the owner
witness. GPU projection, cull bounds, and global tile count and
capacity records agree across each pose's modes except the expected
XYZ spectral multipliers. The child post-cull bounds are nonzero in
all seven owned child slots at zoom 36. The finite experiment requires
at most eight owned children. It neither implements general
production provenance nor treats its capacity as a scientific limit.

An initial approach with new inner-raster branches failed the far
control SHA gate (actual `4e7432d3eec69c23a74136e3a778263d0743fab292fb8403e0af075657f33ebd`;
expected archived `0cfdf2cce972ce4e6592d57c169bc81eb8e19d94dea2a167ad89f8eb08495784`).
It stopped before near modes. No scientific measurement uses it.

The successful revision keeps the archived raster shader byte-for-byte
unchanged. A private nine-slot pass applies only in active experimental
modes, after culling, light precompute, tile admission and ordering.
It scales only the projected source-flux XYZ words used by the ordinary
raster. To attain parent coefficient (p), apply (p/f) to that
parent's projected spectrum before the unchanged raster multiplies by
(f). Geometry, source opacity, shared extinction, other emission and
the retained order remain in place. The half-debit stress executes
the same shader path. This after-sort intervention holds admission
fixed for diagnosis. A future intrinsic production change has to
validate admission, scattering and side effects independently.

## Controls and measurements

The untouched far control matches EXP-0067 and all four untouched near
captures and restorations match EXP-0110 byte for byte across all three
channels. The dynamic-prefix SHA, projected geometry bits and global
tile diagnostics stay fixed within each pose. At zoom 4, no positive
owned schedule exists. The all-off captures match the earlier parent
omission exactly. The no-fade altered captures differ from the
EXP-0110 integrand-level variant within 3.89e-7 relative L1 because the
point of multiplication moved. The balanced zoom 4 captures are
byte-identical to the new unfaded-parent-only controls.

| Pose | Owned raster children | Stock family / unfaded parent F814W | Balanced family / unfaded parent F814W | Stock family / unfaded parent F657N | Balanced family / unfaded parent F657N |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3364 / 4× | 0 | 0.418787 | 1.000000 | 0.418787 | 1.000000 |
| 3364 / 36× | 4 | 0.064716 | 1.001340 | 0.064820 | 1.001444 |
| 3892 / 4× | 0 | 0.178013 | 1.000000 | 0.178013 | 1.000000 |
| 3892 / 36× | 3 | 0.060876 | 1.000239 | 0.060903 | 1.000266 |

The full debits at zoom 36 are approximately 0.33762% and 0.06370%
of the two donor budgets. The live original-fade parent fractions
are 6% at that scale. The ownership-specific child light measured in
native F814W is about 0.47163% and 0.08756% of the corresponding
unfaded-parent direct margins. The contact sheet shows the restored
diffuse light and the few individual child images. The right column
uses its own contrast and circles significant point-image pixels.

The intrinsic continuum-r debit ledger closes within 5.40e-8 relative
when using the GPU scales. With both source terms masked as the common
background, combine the independent unfaded-parent and stock-child
margins using those scales. Relative L1 superposition closure is
≤1.80e-7 in both F814W and F657N across the balanced and half-debit
trials. The duplicated F657N channels agree exactly. They provide one
narrow band on continuum-only selected sources, alongside fixed
background nebular emission, so they establish no line-source
conservation result.

Matching the pre-transfer intrinsic r-band budget does not demand
identical emergent F814W or F657N. Child spectra, source positions and
their extinction differ from the root's. The observed differences
range from 0.024% to 0.144% relative to the unfaded root for the 36×
balanced cases, within this small fixture. The ratios are native
F814W/F657N direct emission through fixed transfer, before optics and
acquisition, and cannot establish full multiwavelength or view-dependent
conservation. This test addresses the diagnosed handoff light gap.
An independent production test must cover continuous scale changes,
crowded/capacity-limited poses, spectral regimes, arrival/departure of
owner children, source-linked gas and dust, and performance before
adopting a replacement budget.

## Reproduction

Start from a private, source-verified copy of EXP-0067 at `probe/web`.
Install its original Node dependencies. Run the owner-sidecar
instrumentation followed by the after-sort pass instrumentation.

```sh
python stage-owners.py "$CAPTURE/probe"
python stage.py
bash run.sh 5320
python analyse.py "$CAPTURE" --earlier-captures "$EXP0110_RASTER_ARCHIVE"
python contact.py "$CAPTURE"
```

The browser is Chrome WebGPU with ANGLE Metal, and exact hashes gate the
original device-state controls. The optional earlier raster directory
provides the documented changed-mode parity. Raw rasters are local.
