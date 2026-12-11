# EXP-0135 · Individual sky-layer timing attribution

This stock-only DEV diagnostic repeats EXP-0131 on the clean `8142fd0` renderer. Both independent pages use seed 628, 1440×900, desktop_96k, HST Heritage plus H-alpha, three warmups and the same 24 orbit poses. Their ablations run in reverse order and are bracketed by stock. The exact EXP-0131 stock and combined-sky-off fingerprints are checked before interpreting this run.

The existing observer flags permit these interventions:

| Diagnostic | Existing flag change |
| --- | --- |
| Deep field off | `enableDeepField=false`, `deepFieldDensity=0` |
| Stellar shells off | `enableMilkyWayStars=false` |
| Integrated Flux Nebula off | `cirrusStrength=0` |
| All three off | Combine the three changes |

Cirrus requires at least one sky flag, which stays active in both independent source-population switches. The stellar-shell flag gates Milky Way foreground shells and target-galaxy internal shells. At these orbit settings the shader's observer radius is about 5.692 scale lengths. It assigns approximately 0.758 weight to the exterior foreground and 0.242 to the internal component. The available flag therefore cannot distinguish those costs by itself. This wide view uses both populations. The separately captured underlying galaxy raster is the same in all variants.

| Replay and case | Median GPU span | Median composition |
| --- | ---: | ---: |
| A stock | 23.691 ms | 10.144 ms |
| A stellar-shell flag off | 17.735 ms | 4.146 ms |
| A deep field off | 20.038 ms | 6.508 ms |
| A IFN off | 23.592 ms | 10.021 ms |
| A all three off | 15.175 ms | 1.581 ms |
| A stock restore | 23.912 ms | 10.140 ms |
| B stock | 23.926 ms | 10.190 ms |
| B stellar-shell flag off | 17.758 ms | 4.153 ms |
| B deep field off | 20.109 ms | 6.523 ms |
| B IFN off | 23.525 ms | 10.053 ms |
| B all three off | 14.964 ms | 1.490 ms |
| B stock restore | 23.703 ms | 10.187 ms |

The timed pass selection and the fixed snapshot CPU encode trace retained the same GPU passes across the four ablations. Native raster, full linear scene and actual BGRA display snapshots all replayed exactly across stock A/A, restoration and opposite ablation ordering. The native raster also matched stock for each ablation. Linear scene and display digests changed where expected. Stellar-shell ablation had the largest mean absolute display RGB change, about 0.878 8-bit levels. The deep-field ablation changed the most pixels among the single switches. [Fixed display comparison](sky-components-contact.jpg)

Against the mean of the bracketing stock span medians, disabling stellar shells saves about 6.06 ms, deep field 3.71–3.76 ms and IFN 0.21–0.29 ms. Combined-off saves 8.63–8.85 ms. These effects overlap, and ablations remove visible source contributions. Neither the ablations nor the offscreen timing replace the frozen full-feature throughput comparison.

## Candidate mechanisms for independent testing

- In the pinned stellar shell function, a hashed candidate's final admission compares its spawn draw to `spawn_prob * lat_mod`, where `lat_mod` is at most one in real arithmetic. An early rejection using a conservative f32 upper bound immediately after the unchanged voxel hash can skip position construction, square root and normalization for impossible candidates. Keep the existing geometric, latitude and photometric tests and their arithmetic, including source visitation order. Gate on byte-exact stock and candidate raster, scene and display output over external views, the shell handoff and interior views before timing.
- The deep-field D2 shell redoes the radius-152 sphere intersection already computed for its spatial conditioning field. Passing the identical existing hit to both clients could avoid repeated math. Other shells require their own hit and full lens-aware ray direction.
- The deep-field color evaluation calculates the H II spectral term even when its spatial H II coefficient is exactly zero. Guarding the term can avoid unnecessary three-band evaluation. Validate exact output and GPU timings on optical, infrared, resolved and lensed configurations before adopting. Compiler behavior and branch occupancy can outweigh nominal operation savings.

No shader or performance acceptance limit was changed. No HOLDOUT, true observation or unrelated test suite was accessed. Exact input configuration and per-frame timings are in `sky-components.json`. Full-resolution snapshot assets remain in scratch.

Copy the checked EXP-0130 `orbit-audit.json` and EXP-0131 `ablation.json` to the scratch replay as `exp0130-reference.json` and `exp0131-reference.json`. Run `bash run-ablation.sh 5327` against a stock Vite build at the pinned source with installed dependencies and local Chrome WebGPU. Run `python3 analyse.py > summary.json` and `python3 contact.py` after capture. Both readbacks and display source images are represented by digests in the archive.
