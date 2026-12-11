# EXP-0234 · Chromatic two-ridge diagnostic under camera tilt

The same manufactured 3D depth crossover produces a clear reversal in the fixed windows face-on at 0.55 and 0.81 µm. It abstains across every nonzero tested tilt at the same windows. This is a visibility and measurement effect under a known scene. It gives no estimate of physical topology, viewing angle or extinction in Orion.

## Numerical controls

Each column projects an emitting Gaussian in the registered sky frame, then uses its depth distribution conditional on sky position. The narrow dust veil is integrated to each emitting depth. The observer lies at signed depth ±4 in the tilted frame. For 18 independently evaluated oblique rays the closed Gaussian columns agree with the repository finite-ray oracle to 1.56 × 10⁻¹⁵ in V-band optical depth. The 12- and 24-node emitting-depth quadratures differ by at most 6.1 × 10⁻¹³ in native scene intensity. The zero-opacity case matches intrinsic light and the integrated intrinsic brightness is invariant to within the set 5 × 10⁻¹³ relative tolerance. The face-on 0.55 µm unit-opacity reference reproduces the source control to 0.001 in log-contrast. The monochromatic probes use Rosse's existing curve at 0.15, 0.55, 0.81 and 1.99 µm and a shared artificial intrinsic spectrum.

Both observer sides, both detector phases and both seeing settings give 16 qualified reversals out of 160 crossing rows. The 0.15 µm and 1.99 µm face-on cases abstain under the paired positive local-peak and contrast rules. All ±12° and ±24° cases also abstain. The fixed-order scenes yield 59 consistent and 101 abstaining rows, with zero reversals under the exact finite-ray control. The local peak must lie inside its fixed window. Its adjacent comparison samples may fall outside. Requiring both comparison samples inside moves 24 fixed-order rows at −24° from consistent to abstaining for each transport method, with no changes in the crossover rows. The two physical scenes have identical intrinsic projection at zero tilt. Changing angle shifts the projected ridge positions according to depth, so at other tilts they remain paired in emitted light and depth values but need separate intrinsic projections. An independent calculation measures crossing-to-null intrinsic image L1 differences of 75.5% at 12° and 94.6% at 24° relative to the face-on equality. The [actual synthetic comparison](viewing-angle.png) shows this shift against the unchanged cut and peak windows.

| Transport calculation | Category disagreements in 320 rows | Maximum native image L1 relative to finite transport |
| --- | ---: | ---: |
| Single sample at conditional emitting mean | 0 | 0.142% |
| Whole-column, centre-order proxy | 5 | 5.06% |

Independent scalar integration in the original coordinates matches the reported finite intensity at five tilted locations across all four wavelengths to 3.33 × 10⁻¹⁶. The whole-column proxy added two crossing classifications that the finite-ray calculation withheld and converted three fixed-order abstentions to consistent classifications. Its thresholds isolate the fully foreground or fully background approximation, without turbulence or scatter. The one-sample agreement is specific to this narrow, smooth emitting-depth distribution. EXP-0229 independently rejects sparse sampling of structured native dust. Native renderer performance and realism remain unknown.

The first pass used the zero detector phase and allowed a fixed-window endpoint to supply the peak. The corrected replay adds the second frozen phase and requires actual local peaks. The invalid intermediate is retained in the ignored `exp0234-ridge-projection` archive. No observational fit, protected data or GPU run entered this experiment.

## Replay

Run from this experiment's directory using the workspace scientific Python environment, with the Rosse worktree path as the first argument.

```sh
python compare.py "$rosse_worktree" "$scratch/exp0234-maps.npz" > "$scratch/exp0234-report.json"
python plot.py "$scratch/exp0234-maps.npz" "$scratch/exp0234-viewing-angle.png"
```

Check the report fields and use floating-point tolerance for replay across numerical environments. The input scene is the exact separately preregistered EXP-0231 design. The final script imports Rosse's own monochromatic attenuation curve and the existing detector and finite Gaussian oracles.

The digest of the preserved incomplete first-pass report is `be0f41bf90ffe301272d906781f608f3a2f1375db4ef981eef6be5a1ba346220`.
