# EXP-0216 Native dust coefficient and texture custody

## Result

The unchanged production material function has an arithmetic mean below unity under a uniform primary texture-chart measure, with a size-dependent reduction. Two independent native bakes agreed at all 2,097,152 RGBA8 texels. Apple Metal 3 read one 8,388,608-byte texture and 17,476 bytes of tiny reductions and controls. Archived material outputs were restored byte for byte after the alternate shader arm. No renderer source, accepted model, or GPU frame-time benchmark changed.

| log₂ size | Archived stock coefficient mean | Isolated worktree alternate mean |
|---|---:|---:|
| 2.0 | 0.712602 | 0.712602 |
| 4.8 | 0.589640 | 0.589640 |
| 6.5 | 0.359871 | 0.359871 |
| 8.2 | 0.274415 | 0.245340 |
| 9.2 | 0.274415 | 0.218445 |

These means use the 48 cubed grid, three fixed offsets and two real detail endpoints. The alternate includes an additional close-Mach term appearing above 7.2 in an isolated uncommitted worktree snapshot. It is not the accepted historical or committed baseline. Both arms call the canonical extracted coefficient and execute on the same authored texture, sampler and controls. The sampler, unity, finite bound, two-bake and A/B/A checks passed. An independent CPU oracle reading those actual native bytes gives maximum mean discrepancy 0.0002713 and sparse sample discrepancy 0.0005398, also within the preregistered gates.

## Archived cloud probes remain inconclusive

The 17 nominal archived cloud inputs used the actual projected phase word, packed microdetail, reconstructed half-quantized aspect, and q8 size. The tested nominal log₂ sizes range from 3.8125 to 6.1875 and never activate the isolated worktree term. Both revision outputs agree for these rows. Gaussian-weighted expectations use three tensor Gauss-Hermite orders on the archived phase and aspect. Order 28 nominal values span 0.41387–0.73828, with median 0.57847. Across nominal and sensitivity rows, the 20→28 absolute change has a median of 0.06572 and a maximum of 0.27267. The phase-weighted integrals have not converged. The chart mean is not an optical-budget correction and the cloud estimates are not physical optical-depth measurements.

The raw plan labels its shared cap 4.8 cases faint_or_occluded. Treat those as common fixed-size sensitivity probes. The actual archive raster at 3f2a2d7 uses a cap of 5.4 when g_perp is below 0.008. The inspected worktree raster instead caps at 4.8 unless g_perp is at least 0.022 and accumulated transmittance at least 0.05. Three captured owners have nominal sizes above 4.8 and only one is above 5.4. Neither branch's actual per-sample visibility process was measured. Historical branch usage cannot be inferred from the hypothetical 4.8 control.

The actual raster uses a closest-approach material sample and mixes cumulative transmittance, chord measure, g_perp taper, clipping and source illumination. These operations change which material inputs occur and how they affect the image. Validate the sampled clouds with independent converged opacity quadrature and native source-of-truth material probes before proposing normalisation. Scientific realism requires separate matched observational evidence and multiband transport validation.

## Independent replay correction

The original CPU texture replay used the macro curl for the third B-channel billow, while both actual bake sources use the micro curl. In CPU-generated versus native bytes this affected 2,002,153 blue texels by up to 70 values. Changing that one input leaves 68 mismatched blue texels, and 259 texels total across all RGBA channels. Every remaining difference is one quantization code. This does not change any native result. The previously corrected uvw2 axis/sign replay is present in the frozen CPU source. Both the observed flawed CPU output and corrected byte comparison are preserved. Native results are independently replayed from the captured native bytes, so neither synthetic CPU bake supplies their texture data.

The first native compile rejected a reserved name in the diagnostic wrapper. The identifier was renamed with no change to the frozen case inputs or historical and alternate coefficient bodies. The original rejection and both preflight manifests are retained.

## Replay

    OPENBLAS_NUM_THREADS=1 python3 oracle.py . exp0212-cpu-replay-observed.py > native-oracle.json
    OPENBLAS_NUM_THREADS=1 python3 verify-bake.py . exp0212-cpu-replay-observed.py > cpu-bake-delta.json
    python3 summarize.py . > summary.json
    MPLBACKEND=Agg python3 plot.py .
    shasum -a 256 -c manifest.sha256

The native PNG plots native chart means and Gaussian-weighted convergence, not images of any cloud or observation. The native runner requires the existing Rosse web Playwright dependency and explicit exclusive adapter access. It opens no local TCP listener or network resource. To re-run native, pass the Rosse web package.json path to node run.mjs. The original CPU texture is regenerable from the included replay. The binary present in the packet is the single actual native texture.

No HOLDOUT, renderer candidate edits or protected observational data were used.

Local native replay archive `datasets/splat_realism_bench/iteration16_takeover/exp0216-native-dust-coefficient/replay.tgz` has SHA-256 `b3e9e1f6f827fb7b7a59ba80cdec92e1033903438cc32eb18cf99272b4f9261d`.
