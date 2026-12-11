# Replay

Recover the worktree source corresponding to `control-source.sha256` and the recorded source tip. The snapshot includes inherited revisions beyond that tip. Keep staging outside the live source. Copy the control camera-starfield file beside the scripts as `control.ts` and run `python stage.py control.ts candidate.ts`. In that directory, run `python law.py` with SciPy and Node available. Run `node probe.mjs path/to/worktree/web` against the pinned worktree and its dependencies. The probe reuses the EXP-0034 spectral helper and the selected local source overlay.

For GPU replay put the pinned web source and dependencies in separate `control/web` and `candidate/web` directories. Apply the generated camera-starfield file to the candidate tree. Run `bash run.sh` with Chrome WebGPU, then use `compare.py` with the worktree on `PYTHONPATH`. Retained samples depend on the documented cameras, warm-up and system timing.
