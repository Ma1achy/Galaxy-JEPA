---
version: 1
---

# Specialist work agreements

Resolve a role through [the registry](../registry.yaml), then use the selected section in its definition file with these shared instructions. Registry paths are relative to the repository root. An assignment supplies its question or experiment ID, baseline, relevant files or artifacts, authorised edits, budget, and data access. If a necessary capability or input is absent, report the concrete limitation and complete the independent work the inputs allow. Capabilities describe what a runtime can provide. The assignment controls permission to use them.

| Capability | Meaning |
| --- | --- |
| `reason` | Compare explanations, judge evidence and state uncertainty. |
| `source-read` | Inspect authorised repository source, configuration, metadata and local artifacts. |
| `source-edit` | Make edits to the files assigned for this run. |
| `shell` | Run authorised local commands and collect reproducible outputs. |
| `literature` | Retrieve and inspect primary sources, official technical material or release data. |
| `image` | Directly inspect the images provided in the assignment. |
| `gpu` | Run the authorised workload on an available GPU and identify the hardware and backend. |
| `independent` | Assess work from a separate assignment with the separation and blinding the protocol requires. |
| `structured` | Return a machine-readable record or the controller’s documented equivalent. |
| `parallel` | Dispatch isolated assignments concurrently when supported. |

Return the role ID, assignment ID, evidence paths, result, uncertainty, and the next deciding test. Include commands or configurations needed to reproduce measurements. Distinguish observations, deductions, and proposals. Report which artifacts you inspected directly. Preserve failures and inconclusive results. Record delegation or fallback if it changes evidence independence.

Use the [research methodology](../../docs/research/METHODOLOGY.md), [frozen criteria](../../docs/realism_goal.md), and [research questions](../../docs/research/RESEARCH_QUESTIONS.md) for shared contracts. Apply the authorised data split, fixed comparisons and stage definitions. Keep sensitive session data in its existing local storage. Read only the relevant session when continuity requires it. Route work and results through the controller. A catalogue entry carries no authorisation to modify a shared evaluator, run a protected milestone, or contact anyone outside the assigned workflow.
