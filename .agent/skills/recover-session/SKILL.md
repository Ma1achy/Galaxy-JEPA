---
name: recover-session
description: Pick up interrupted Galaxy Splat work from the repository alone.
metadata:
  version: 2
---

# Recover a session

1. Read `AGENTS.md`. It holds the goal, the loop, the judges and the rules.
2. `git log --oneline -20` on `feat/s0-photometric-splats`. Kept work and its evidence are in the commit messages.
3. Read `docs/loop_log.md`, one line per dropped or kept trial, so you can see what was tried and what not to retry blind.
4. `git status --short` and `git worktree list`: uncommitted work and open experiment worktrees. Treat anything you did not make as someone else's. Don't stash, reset or overwrite it.
5. Check whether the GPU is in use: `ls -ld datasets/splat_realism_bench/.gpu.lock`. Leave a lock alone unless it is more than 30 minutes old.
6. For renderer design, read `docs/RENDERER_ARCHITECTURE.md`, starting with the "Research amendments" section.
7. Resume with the highest-impact open gap from `AGENTS.md` "Now" or the last log lines, via run-experiment.

`.agent/CURRENT_TASK.md` and `HANDOFF.md` are superseded; ignore them. Everything before 2026-12-11 is at tag `archive/realism-loop-iter17`.
