---
name: run-experiment
description: Run one renderer hypothesis through the loop - worktree, change, render, score, compare, keep or drop.
metadata:
  version: 2
---

# Run an experiment

1. **Hypothesis.** One sentence naming the gap and the metric it should move, e.g. "discs are too compact: raise h_R; r50 delta shrinks". Check `docs/loop_log.md` first so a dropped idea is not retried blind.
2. **Worktree.** One hypothesis per worktree; 3-5 run in parallel. From `.worktrees/s0-splats`:
   ```
   git worktree add ../exp-<name> -b exp/<name> feat/s0-photometric-splats && cd ../exp-<name>
   ln -s ../s0-splats/datasets datasets && ln -s ../../s0-splats/web/node_modules web/node_modules
   uv sync --extra dev --extra data --extra eval --extra realism
   ```
   `datasets/` is gitignored. The symlink gives the worktree the bench, the C4 banks and the one shared GPU lock.
3. **Baseline.** Render and score the unchanged tree once per cell and seed, or reuse a baseline batch from the same sha:
   ```
   uv run python tools/realism_loop/loop.py render --cell S2-spiral-isolated-sdss --n 12 --seed 0 \
       --out datasets/splat_realism_bench/loop_batches/<name>-base
   uv run python tools/realism_loop/loop.py score datasets/splat_realism_bench/loop_batches/<name>-base
   ```
   The render step takes the shared GPU lock (`datasets/splat_realism_bench/.gpu.lock`) and waits if another agent holds it. Never delete a lock you did not create unless it is older than 30 minutes; `loop.py` does that for you.
4. **Change.** Edit `web/src` (or pass a knob-only change as `--overrides o.json` with keys `params`, `obs`, `camera`, `preset`, `base_scale_factor`). Field content (foreground stars, background galaxies) is on by default; keep it on.
5. **Candidate.** Same `render` and `score` commands with `--hypothesis "..."` and a new `--out`. Same cell, `--n` and `--seed` as the baseline, or `compare` refuses.
6. **Look.** `loop.py contact-sheet <batch>` and open the PNG. See critique-render.
7. **Decide.** `loop.py compare <base>/score.json <cand>/score.json [--primary morph.r50_arcsec]`.
   - KEEP needs one primary metric closer to the reals by more than its real-vs-real noise and nothing worse by more than `--tolerance` (1 noise unit).
   - C4 distances are measured against the matched DEV reals, not zero.
8. **Record.**
   - KEEP: commit in the worktree with the hypothesis and the compare lines in the message (what changed, which metric moved by how many noise units, batch path), then merge back. See checkpoint-git.
   - DROP: `loop.py log --compare <cand>/compare.json`. That one line is the whole record. Remove the worktree.

Batches live under `datasets/splat_realism_bench/loop_batches/` (gitignored). Each batch's `manifest.json` records the pixel scale and flux unit of every readback. A 12-target batch takes about 30 s on the GPU plus the build.
