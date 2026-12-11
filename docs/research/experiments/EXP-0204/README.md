# EXP-0204 · Exposure census for the faint LOD defect

Across 30 fixed default-preset scenes and 256,821 packed roots, 714 roots fell below the native band-emission cutoff. All 714 were fractal dust at the same packed log amplitude, −16.1180954. None carried a nonzero encoded opacity word or the −22 writer sentinel. None of the default roots passed the static split class at the tested root counts of 2,906–14,792. An independent repeat on the pinned source, using default hierarchy settings and native camera geometry, offered no root splits in 90 centred views. Its manufactured 1,000-root positive control offered the one eligible faint diffuse CLUMP root.

The supplementary low-budget panel uses 500 stellar and 160 dust roots per scene. Two of 3,960 roots were below the cutoff, with four offers to split across 18 poses. Both faint roots occurred at seed 628, in the spiral and edge-on presets. Neither carried a nonzero opacity word or the sentinel. This separately establishes exposure in the low-count branch. It gives no received radiance, retained raster contribution or prevalence estimate outside the declared panels.

The original scheduling harness uses level 2, a 4,096-child pool, a 16-pixel fade and cold centred poses. The independent audit uses the pinned production hierarchy defaults for the primary panel and verifies its packed hashes. The supplementary counts describe the original harness. Interactive scrubbing, dynamic octrees, layer residuals, user-imported splats and the inherited overlay remain outside scope.

## Reproduce

From the Rosse worktree root with the existing web dependencies installed, set `record=docs/research/experiments/EXP-0204`. Extract the immutable renderer source with `git archive "$(cat "$record/source-head.txt")" web/src | tar -x -C "$scratch"` into an empty temporary directory. Run these with the recorded Node version.

```sh
node "$record/census.mjs" "$scratch/web" web > "$scratch/default.json"
node "$record/low.mjs" "$scratch/web" web > "$scratch/low.json"
node "$record/audit.mjs" "$scratch/web" web "$record/report.json" > "$scratch/independent.json"
cmp "$record/report.json" "$scratch/default.json"
cmp "$record/low.json" "$scratch/low.json"
cmp "$record/independent.json" "$scratch/independent.json"
```
