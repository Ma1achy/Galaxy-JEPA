# EXP-0155 · Fixed-seed stellar spawn mask

Test a GPU storage bitset for the existing seven stellar-shell spawn guards. [EXP-0154](../EXP-0154/README.md) established the size and supplied the enumerator. The probe loads 759,880 bytes at startup for seed 628 only. It tests one bit before computing the voxel hash, while surviving cells still run the original hash, radial support, spawn and latitude guards. A single outward f32 step bounds the offline roundoff at the spawn threshold. The candidate uses no offline radial rejection. Other seeds and coordinates outside the layout follow the existing path.

The initial stock A/A covers eight pinned fixtures and a changed-seed control. The candidate first orbit was native-raster and full-linear exact. It differed in the display digest and the exact gate stopped before timing.

A second capture independently reproduced the full orbit and measured three display pixels with one code-value change each. The stellar-shell-off control differed at two of those pixels. Deep-field-off and all-sky-off differed at five and six pixels. The seed-941 fallback differed at seven pixels. All changes were one channel code value, and native and full-linear arrays were byte-identical in all five follow-up fixtures. The difference persists when the occupancy gate is bypassed. These tests bound its observed impact and do not establish its cause or demonstrate a workload gain.

The exact output requirement remains in effect. Keep this experiment isolated. It has no measured timing, no scientific promotion and no HOLDOUT use.

## Replay

Prepare two scratch copies of the EXP-0137 candidate as stock and candidate. Copy `probe.py` from [EXP-0154](../EXP-0154/) alongside `stage.py`. Pass the stock shader and pinned EXP-0130 orbit audit into `python stage.py STOCK_SHADER ORBIT_AUDIT`. Check `mask.json` against the tracked hash. Build the candidate and run `paired.mjs` via the EXP-0137 launcher with the archived reference inputs. The second capture uses `bash run-capture.sh 5364 5365` and `python compare.py`. The raw linear and RGBA files remain in the local `stellar_spawn_occupancy_probe` archive at the recorded hashes.
