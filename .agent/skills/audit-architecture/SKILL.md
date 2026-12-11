---
name: audit-architecture
description: Trace Rosse implementation ownership and verify the equivalence of scientific contracts across renderer and tooling paths.
metadata:
  version: 1
---

# Audit implementation architecture

Start with [the architecture audit](../../../docs/realism_architecture.md), [the scientific scorecard](../../../docs/realism_science_audit.md), and the relevant normal entry points.

1. Follow actual inputs through generation, representation compilation, LOD, camera, transport, observation, export, and display as far as the question requires. Record the owning code, downstream callers, input/output shapes and units, identity and random-stream rules, and resource budgets.
2. Inspect shared formulas and intentional backend mirrors. Compare actual call paths through browser, headless, CPU, and GPU as applicable. Identify source-line evidence of dead paths, accidental duplication, or conflicting physics. A duplicated-looking implementation requires equivalence evidence before consolidation.
3. Reproduce affected behavior with concrete inputs, including legacy data, saturation, or boundary cases when pertinent. Choose checks for the contract at stake, such as packed-field parity, seed replay, camera parity, conservation, per-band flux, or performance. Note existing independent reference paths and preserve their role in testing.
4. Record findings ordered by user or scientific impact. Separate confirmed issues from hypotheses, state evidence limits, and identify the smallest authorized change and the tests required to preserve caller behavior. Seek independent review of substantive changes under the project's stated workflow.
