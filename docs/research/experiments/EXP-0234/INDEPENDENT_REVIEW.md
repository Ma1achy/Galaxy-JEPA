# Independent EXP-0234 review

The design SHA matches the locked EXP-0231 fixture. I recomputed five off-centre oblique samples by nested scalar quadrature through the unrotated emitter and dust densities along independently transformed rays. Integrated intrinsic and finite absorption results agree with EXP-0234 within 3.33×10⁻¹⁶ absolute across both observer signs and all four queried wavelengths. The observer is at a fixed finite depth of ±4 in the registered transformed coordinate system and transfer integrates from each source point to that eye plane. The rotated Schur complement sets conditional variance σ_y²σ_z² / Var(y_sky) and depth regression Cov(y_sky,z_view) / Var(y_sky). Total unattenuated source projection includes the correct WIDTH / sky-width factor.

I recomputed the monochromatic coefficients from the Python reference powers and Drude terms and obtained exactly the reported values. The source evaluates a rest-frame curve at 0.15, 0.55, 0.81 and 1.99 µm, rather than integrating any instrument response. The supplied curve gives 1.00001516084 at 0.55 µm because its numerator includes weak silicate wings and the denominator includes only the base and UV bump at V. The face-on historical reproduction uses scale exactly 1; this tiny naming distinction does not change the stated classifications. Measured transfer is pure absorption with identical arbitrary source amplitude in every probed wavelength.

## Apertures and null

An independent dense detector-cell overlap calculation in physical sky coordinates reproduces the cumulative integration and confirms the phase sign in the aperture coordinates. It uses the archived global x cut positions relative to the 0.25-arcsec stamp centre and both detector registrations. The ±1-arcsec background sideband and primary ridge windows match the linked designs. The shape-comparison figure was independently inspected. It depicts CPU finite-ray emission before detector blur and shows ridge movement and blending against the fixed windows with viewing angle.

The fixed-order construction shares the native y ridges, total intrinsic flux, unordered depth pair at each x, and dust field. It shares the projected intrinsic image face-on. Once tilted, projecting a different pairing of native y and depth changes projected ridge separation. The pre-instrument intrinsic image relative L1 between the two branches reaches 0.7547266 at either 12° tilt and 0.9461633 at either 24° tilt, while the total remains equal within floating-point error. Therefore the tilted control is a different projected-structure comparator. The fixed windows measure registered observability and can abstain when peaks move or blend. This experiment cannot conclude that physical depth-ordering has no effect on tilted views.

The published classifier requires each sampled peak location to lie within the fixed window, but allows its adjacent comparison samples to fall outside it. A stricter variant requiring both adjacent samples inside the same window changes 72 method-row labels. All are −24° fixed-order cases (24 consistent-to-abstain for each of finite, conditional mean and whole column). The crossing results and proxy-only reversal calls remain identical. Distinguish the peak-centre-in-window definition from the stricter interior definition when reporting fixed-order category counts.

## Whole-column proxy and findings

The proxy gives a source whose centre lies on the far side the entire projected dust column from that opposite infinity to the finite eye plane. A near-side source receives no column and a source exactly on the hard ordering boundary receives half. This model uses projected source centre ordering, while the conditional-mean approximation uses local conditional depth and evaluates a finite dust column to that depth. The exact test integrates over the emitting sheet depth distribution. Neither approximation is identified here with the production Rosse renderer, and the reported native_relative_L1 is a CPU fine-grid pre-instrument metric.

At face-on orientation, the finite and conditional-mean methods report the same 16 reversals at 0.55 and 0.81 µm. Every tilted crossing case abstains on the registered criterion. The whole-column proxy keeps all 16 finite reversals and produces two additional positive calls at 0.15 µm with 0.30 arcsec seeing and zero detector phase, one for each observer side. Both exact crossing and exact fixed-order cells abstain there. These are proxy-only reversal calls under the predeclared contrast gate, not evidence of a false astronomical interpretation or independently confirmed counterpart absence. The conditional-mean maximum pre-instrument relative L1 is 0.001417 and the whole-column maximum is 0.050632 across this particular grid. Conditional-mean agreement here does not establish a general equivalent operator.

This bounded synthetic study supports sensitivity to depth integration under specific resolution and fixed-aperture conditions. It does not establish tilt invariance, causal inference for any observed astronomical structure, or a single physically optimal graphics representation.

## Replay

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python independent.py input /path/to/rosse > review-replay.json
cmp report.json review-replay.json
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python strict-aperture.py input /path/to/rosse > strict-replay.json
cmp strict-aperture.json strict-replay.json
```
