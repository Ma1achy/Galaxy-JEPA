# EXP-0169 · Native extinction sampling on fixed atlas texels

Iteration 16 synthetic DEV diagnostic. The independent radiative transfer agent replayed 84 fixed finite rays across 13 CPU-authored atlas layouts with the verbatim WebGPU sampler from `10b80bc18db38c102db1efba6f415b543885a36c`. Each ray uses identical atlas texels, camera direction, source endpoint and FUV, g and F770W coefficients across the three sampling methods. The focused method assigns five points per active cascade across its occupied spans. CPU code prepares those spans and all integration nodes from [EXP-0167](../EXP-0167/README.md).

| Fixed-atlas sampling | Worst native transmission difference from native four-node cell integration | Worst absolute CPU–native transmission difference for the same rule |
| --- | ---: | ---: |
| Five equally spaced midpoints | 0.605043 | 0.001030 |
| Four nodes per split cell segment | Reference | 0.000118 |
| Five focused points per active cascade | 0.003717 | 0.000395 |

All 252 comparisons repeated exactly across separate WebGPU devices in Headless Chrome 158 on Apple Metal-3. All nine transparent comparisons returned exact unit transmission and zero optical depth. All 13 packed R16 hashes match at upload. The compiler and device reported zero errors. The maximum per-node difference also includes f32 coordinates and hardware interpolation. This comparison does not separately measure their effects. [Native summary](native-summary.json)

The focus rule reduces sampling error relative to the same texels. [EXP-0162](../EXP-0162/README.md) identifies remaining atlas bias separately. The GPU fixture used CPU-authored opacity and CPU-selected nodes. Renderer-authored atlas fidelity, on-device occupancy search, real image effects and runtime are open. No scientific baseline promotion or HOLDOUT access.

## Replay

The [187,757-byte replay archive](replay.tar.gz) has SHA-256 `7a8c4f6aac78e805f1f64c92cf97e8d53010a811b5baf630f42d5531150af7b9`. It contains synthetic inputs only, shader extraction, all raw A/A results, verification scripts and notes for native-authored atlas readback. Run from the worktree root after installing the web development dependencies.

```sh
fixture_root=$(mktemp -d)
tar -xzf docs/research/experiments/EXP-0169/replay.tar.gz -C "$fixture_root"
fixture="$fixture_root/EXP-0169"
(cd "$fixture" && shasum -a 256 -c manifest.sha256)
node "$fixture/validate.mjs" "$PWD/web/package.json"
python3 "$fixture/audit-native.py" "$fixture/native-report.json" > "$fixture_root/summary.json"
cmp "$fixture_root/summary.json" "$fixture/native-summary.json"
node "$fixture/run.mjs" "$PWD/web/package.json" http://127.0.0.1:5546/ "$fixture_root/new-native-report.json"
```

The archive contains precomputed nodes and exact textures, so the replay can start from them directly. The native run needs a local Chrome installation and WebGPU. Playwright serves the fixture through route fulfillment. Independent archive verification reproduced every manifest checksum and the summary byte for byte, and passed the shader ABI and input checks.
