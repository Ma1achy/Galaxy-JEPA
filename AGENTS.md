# Galaxy Splat — agent brief

Shared by Claude, Codex and Gemini. Read this file, then `git log --oneline -20`. That is the whole handoff.
The Galaxy-JEPA ML research code (`src/galaxy_jepa/` outside `splats/` and `observation/`) follows `CLAUDE.md`.

## What we are building

A procedural, physically grounded WebGPU galaxy engine (`web/`). It is a take on the owner's Rosse engine (`web/src/rosse-core/`, upstream `Ma1achy/Rosse`).

- **Photorealistic and scientifically accurate.** Procedural code and physical simulation only for now. Keep a clean seam for learned/neural splats later.
- **Any technique that looks most real.** Splats where they fit, volumetrics, billboards, noise.
- **Real light transport** through dust and gas, wavelength-dependent.
- **Multi-wavelength views** from gamma and X-ray through UV, optical and IR to radio, from physical emitters.
- **A physical camera that emulates a real telescope:** exposure, aperture, focal length, HDR/auto-exposure, PSF, diffraction spikes, pixel scale, noise, survey palette. Choosing JWST should look like JWST.
- **Survey artefacts each at the correct pipeline stage:** satellite trails, ghosts, bleed, cosmic rays.
- **SpaceEngine-like scale:** orbit one star, pull out to the whole galaxy, then to groups and clusters.
- **Many morphologies, all built by one component model.** Mergers included; no separate code paths that look different.
- **Galaxy Zoo 2 goal:** super-resolved 3D splat versions of GZ2 galaxies (`from-votes-photometric.ts`).

## The loop

Fast, parallel, and judged by evidence. No preregistrations, no per-experiment write-ups, no checksum files.

1. **Pick a hypothesis.** The highest-impact gap between renders and reality, or between the code and the physics.
2. **Fan out.** 3–5 subagents work on independent hypotheses, each in its own git worktree.
   - GPU work runs one at a time behind the mkdir lock `datasets/splat_realism_bench/.gpu.lock`. `loop.py` takes and waits for it.
   - A lock untouched for 30 minutes is stale.
3. **Change the renderer**, then render a survey-matched batch of the current tree:
   `uv run python tools/realism_loop/loop.py render --cell S2-spiral-isolated-sdss --n 12 --seed 0 --out datasets/splat_realism_bench/loop_batches/<name> [--overrides o.json] [--hypothesis "..."]`
   - Cells come from `configs/visual_judge.yaml`. Targets are DEV reals that pass reference QA (`tools/realism_loop/reference_qa.py`), each rendered from its own catalogue row.
   - Field stars and background galaxies are on by default.
   - Every readback in the batch's `manifest.json` carries its pixel scale and flux unit.
4. **Judge:**
   - **Look at the images** against real references, always: `loop.py contact-sheet <batch>`.
   - **Survey match:** `loop.py score <batch>` runs three checks against the cell's DEV reals. Each sits beside its real-vs-real floor.
     - C4 LeJEPA, using the spiral bank for spiral cells.
     - Morphology deltas: r50, g−r, Sérsic n, concentration.
     - Optionally `--visual haiku|sonnet|opus --max-cost <usd>`. This is the blind odd-one-out critic on the Claude API.
   - **Performance:** `perf_benchmark.mjs`.
5. **Keep or drop:** run `loop.py compare <base>/score.json <cand>/score.json`.
   - KEEP means some primary metric moves toward the reals by more than real-vs-real noise and nothing regresses beyond tolerance.
   - Commit winners with the compare lines in the message.
   - Losers get one line: `loop.py log --compare <cand>/compare.json`, which appends to `docs/loop_log.md`, so they are not retried blind.

The skills in `.agent/skills/` describe how to do each step. The skills plus git history are the record.

## Judges and data

- **Real reference galaxies:** `datasets/splat_realism_bench/manifest.json` (DEV and HOLDOUT split; cutouts in `cutouts_f32/`, untracked). Source: `/Volumes/X10 Pro/galaxy-jepa/raw/probe_v2`.
- **C4 LeJEPA encoder:** `/Volumes/X10 Pro/galaxy-jepa/runs/exp_v1/c4_lejepa_d4/encoder.pt`, sha256 `a2f0df46…`.
  - Load with `galaxy_jepa.models.vit.load_frozen_encoder`, embed with `encoder.encode(x)`, which gives 384 dimensions (mean_b11).
  - Input: SDSS g,r,i in nMgy at 0.396″/px, 256², asinh(q=4), normalised per `configs/pretrain_v2.yaml`.
  - MPS runs about 150 images/s.
  - C4 measures coarse SDSS morphology only. It is not evidence for fine-scale physics.
- **Pre-encoded real stamps:** `/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache/eab81d17…/` holds 1.06M stamps (`galaxy_jepa.data.cache.TensorCache`).
  - It **contains HOLDOUT and probe-test galaxies.** Filter by objID against the bench manifest and the probe split before using any row.
- **Every judge needs a real-vs-real control** before its numbers are trusted. Small-n FID and the old "Mode A detail" metrics are not trusted.

## Rules

- Work on branch `feat/s0-photometric-splats`, worktree `.worktrees/s0-splats`. Commit each coherent, validated unit and push often. Never push to `main` or force-push.
- `/Volumes/X10 Pro` and the HOLDOUT set are read-only. Routine loop agents never see HOLDOUT.
- Don't stash, reset or blindly `git add` over someone else's uncommitted work.
- Test and benchmark builds must come from the current tree. A Vite dev server on :5173 is the owner's live view; leave it running.
- Renderer refactors (J1–J4 and any behaviour-preserving change) must pass `make golden`: it captures the pinned scenes in `configs/golden_scenes.yaml` and diffs them against the anchor under `configs/golden_tolerances.json`. Intentional changes are measured with it and re-anchored deliberately.

## Now

- **2026-12-11.** The process machinery was removed; everything before it is at tag `archive/realism-loop-iter17`.
- **Current work:** the full architecture restructure in `docs/RENDERER_ARCHITECTURE.md`. The serial joints J0–J4 come first, then tracks G, O, S and U run in parallel worktrees. The owner decided (2026-12-11) that no optimisation-loop iterations start until the whole architecture is done. Loop tooling (judges, `loop.py`) may be built meanwhile.
- **Known gaps:**
  - Merger galaxies look unlike isolated ones (separate code path).
  - Renders are too compact and too blue against SDSS.
  - Detector artefacts are added after noise.
  - The PSF is never convolved over extended light.
  - f32 absolute positions and galaxy-sized hard bounds block star-to-cluster scale.
  - There is no X-ray, gamma or radio.
  - 0/6 perf budgets are met at 1080p.
- The old Codex handoff (`.agent/CURRENT_TASK.md`, `HANDOFF.md`) is superseded. Ignore it.
