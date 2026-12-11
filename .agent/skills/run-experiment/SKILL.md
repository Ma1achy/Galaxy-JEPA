---
name: run-experiment
description: Design, run, and record a controlled Rosse or Galaxy Splat experiment against a reproducible baseline.
metadata:
  version: 1
---

# Run a controlled experiment

Use [the methodology](../../../docs/research/METHODOLOGY.md), [the experiment index](../../../docs/research/EXPERIMENT_INDEX.md), and [the frozen evaluation rules](../../../docs/realism_goal.md). For an internal-view experiment, record observer coordinates, sightline and distance support, transfer boundaries, and the associated external control in the manifest. Follow the [internal-view protocol](../../../docs/research/INTERNAL_GALACTIC_OBSERVATIONS.md#internal-view-experiment).

## Screen, validate, accept

- **Screen.** Pin a baseline, hypothesis, changed factor and a few DEV controls. Reuse compatible observations and renders. Render only what distinguishes the hypothesis, inspect the images when it concerns appearance, and run focused checks. Reject or refine cheaply. Use a short result ledger entry without a workflow task for every trial.
- **Validate.** Expand promising comparisons to the relevant scales, bands and populations. Run targeted physics, performance and regression checks. Request the independent criticism needed for the claim.
- **Accept.** Apply all applicable frozen gates before updating the accepted baseline. Apply the frozen milestone cadence independently of candidate trials. Use the separate protected workflow for authorised HOLDOUT evaluation.

Run `python -m tools.realism_loop.agent_controller record-screen /path/to/record.json` for routine DEV decisions. Supply `id`, `track`, `title`, `hypothesis`, `change`, a `config` reference with source/seed provenance, a `measurements` object, `artifact_paths`, `decision`, and `limitation`. Use one stable ID per recorded trial. Point at shareable artifacts or provenance for ignored evidence. Select candidate, diagnostic, rejected, revised or blocked. The controller supplies the current iteration, baseline and non-promoting DEV scope, with duplicate-ID checks. If a subagent actually ran, add its handle, role, bounded task, returned finding, status, and available harness/model in optional `agent_runs`. Batch related trials in a checkpoint. Keep fuller evidence for consequential, accepted or milestone work.

## Matched comparisons

1. Pin the accepted baseline and candidate source state. Identify the research question or defect, falsifiable hypothesis, what changes between arms, quantities to measure, and decision criteria. Reuse an existing experiment ID when continuing the same comparison and record new revisions as separate runs.
2. Match seeds, scenes, cameras, sample counts, precision, bands, observing and processing settings, warmup, and resource budgets where they affect attribution. Keep intrinsic linear outputs, calibrated instrument products, and displayed images distinguishable. Use DEV data for exploratory runs. The frozen milestone procedure alone governs HOLDOUT evaluation.
3. Run the narrow discriminator first. Verify output integrity, such as frame validity, readback dimensions, units, and band order, before scoring. Use an independent reference or control appropriate to the claim. Follow with the relevant existing tests, larger paired comparisons, performance checks, and independent review before promotion.
4. Save exact commands, revision and configuration identifiers, seeds and dataset provenance, raw output locations, metrics and uncertainty, and any failures or missing measurements. Use the existing index and result schema. Record a rejected, inconclusive, or blocked result with the same care as a successful result.
5. Apply the existing acceptance rules, update the state with the evidence and next experiment, and preserve private logs, protected observations, and large artifacts in their authorized local locations.
