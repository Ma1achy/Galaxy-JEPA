---
name: checkpoint-git
description: Commit and push validated renderer work on the Galaxy Splat branch without touching anyone else's changes.
metadata:
  version: 2
---

# Checkpoint to git

1. Branch: `feat/s0-photometric-splats`, worktree `.worktrees/s0-splats`. Experiment worktrees branch from it and merge back. Never push to `main` and never force-push.
2. Look before staging: `git status --short` and `git diff`. Other agents work in the same tree, so stage only your own paths with `git add -- <paths>`. Never use `git add -A`, `git stash`, `git reset` or `git checkout --` over changes you did not make.
3. Validate the staged version:
   - the relevant tests (`uv run python -m pytest -q tests/<file>`, `npm --prefix web run test:unit`);
   - `uv run ruff check <your files>`;
   - for renderer changes, a `loop.py` render + score.
4. Before every commit and push, run `uv run python tools/credential_check.py`. It must print zero hits. Never commit `.env`, tokens, HOLDOUT products, encoder weights or anything under `datasets/`.
5. Message: a scoped subject such as `feat(render): ...` or `fix(loop): ...`. The body says what changed and the evidence: the `loop.py compare` lines (metric, baseline → candidate, gain in noise units), the batch path and the tests run. A KEEP from the loop always carries its evidence in the message.
6. Push: `git push origin HEAD:feat/s0-photometric-splats`. If the push is rejected because the branch moved, fetch, rebase your own commits onto it (no force), rerun the tests and push again.
7. Commit each coherent, validated unit and push often. A dropped experiment gets no commit, only its line in `docs/loop_log.md`, which is committed with the next real change.
