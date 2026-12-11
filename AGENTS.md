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
2. **Fan out.** 3–5 subagents work on independent hypotheses, each in its own git worktree. GPU renders run one at a time; batch them.
3. **Change the renderer**, then render a batch headless (`tools/realism_loop/webgpu_batch_render.mjs`, which always builds the current tree).
4. **Judge:**
   - **Look at the images** against real references, always.
   - **Survey match:** forward-model (`tools/realism_loop/forward_model.py`), then compare against real DEV galaxies with the C4 LeJEPA distance, statmorph shape and colour.
   - **Performance:** `perf_benchmark.mjs`.
   - **Critics:** subagents shown shuffled real/render galleries try to pick the render.
5. **Keep or drop.** Commit winners with a message that says what changed and the evidence. Losers get one line in `docs/loop_log.md`, so they are not retried blind.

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
