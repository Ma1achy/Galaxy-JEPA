---
name: evaluate-lejepa
description: Score a render batch with the frozen C4 LeJEPA survey-match judge and read the result correctly.
metadata:
  version: 2
---

# Evaluate with C4 LeJEPA

C4 measures coarse SDSS morphology only. A good C4 score says nothing about fine-scale physics, dust or stellar structure.

**Normal path:** `loop.py score <batch>` runs C4 for you, with the spiral bank for spiral-type cells and the 20k population bank otherwise. It reports three rows:
- the renders;
- the cell's matched DEV reals, as the target the renders should approach;
- the real-vs-real floor at the renders' n.

The GPU lock is taken while encoding on MPS.

**Direct use** (`tools/realism_loop/judge.py`):
- Linear readbacks need both units, or the judge refuses:
  `judge.py score BATCH_DIR --pixel-scale 0.099 --flux nmgy` for a `loop.py` batch, whose `batch.json` readbacks are already calibrated to nMgy.
  Old pilot batches use `--flux catalogue-r --targets <catalogue.json>`. That normalises the whole-frame r sum, so it is wrong once field stars are in the frame.
- Already forward-modelled 256² FITS: `judge.py score DIR --fits`.
- Morphology-selected batches need `--matched-reals DIR` or the spiral bank (`--bank datasets/splat_realism_bench/c4_bank/c4_bank_n5000_seed0_t04_spiral_a08_spiral_fraction_ge0.8.npz`). Otherwise even real two-arm spirals score about 2x the floor.
- Controls: `judge.py control --kind real|blob|noise --n 12`. A blob batch must score worse than any galaxy batch.

**Reading the numbers**
- Sliced Wasserstein and energy distance: lower is better. Coverage, precision and recall: higher is better.
- Compare a batch's excess over its own floor with the matched reals' excess. Raw scores at different n are biased.
- Intervals cover reference draws only, not render resampling. The noise unit for keep/drop is the floor's 95% half-width.
- Reference points (2026-12-11, spiral bank, n=12):
  - two-arm pilot renders with no field: SW 4.19
  - their matched reals: SW 3.03
  - floor: SW 1.99
  - Gaussian blobs: SW 4.75
  - loop baseline `S2-spiral-isolated-sdss` (field on, seed 0): SW 4.50 against matched reals 2.75

**Rules**
- The encoder (`/Volumes/X10 Pro/galaxy-jepa/runs/exp_v1/c4_lejepa_d4/encoder.pt`) is frozen and sha-checked. Never fine-tune on it or use it as an optimisation target inside the renderer.
- Banks exclude HOLDOUT and probe val/test ids, and `judge.py` refuses any that leak. Never point it at HOLDOUT.
