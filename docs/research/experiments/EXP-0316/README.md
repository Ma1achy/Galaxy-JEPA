# EXP-0316 · Recoverable portable research state

**Scope.** Operational repair under the independent infrastructure audit. Renderer and scientific acceptance gates are outside this experiment.

The checkpoint at `e97df668d830b2488d54606335f1f4c36e77221b` listed active EXP-0312 without an index entry or tracked experiment document. The controller checked the format of the ID and the Git SHA without resolving either. A session using only the remote checkout could find a predecessor's design but could not recover the active experiment. Local claims and private in-progress paths are intentionally excluded from Git.

The corrective action adds an offline portable recovery check to the existing controller. The check requires a reachable Git baseline, one canonical Markdown record, an exact index link and an explicit portable status. Planned and active records can omit results. A concluded record requires exactly one ledger row with a decision. Blocked entries preserve a reason, and completed or blocked tasks cite nonempty, in-repository evidence files. External data remain represented by tracked manifests or provenance documents. Local ownership and normal task actions retain their existing semantics.

The checkout validation is a structural guard. It does not open protected inputs, attest independently that an experiment ran, grant evaluation permission or determine that a milestone passed.

## Independent clean recovery

A fresh agent used a scratch `git clone --no-local --single-branch --branch feat/s0-photometric-splats` at `16743eeab67d6de40795cf5279cb663e4837abd3`. It started from the checkout's `AGENTS.md` with no prior context and none of the ignored local task or handoff files. On Python 3.12.2, `check` resolved 31 roles and nine workflows, `sync` recreated an ignored task ledger, and `next` returned seven available dependency-ready tasks. Four had no declared capability gaps under the selected capability list. It independently resolved the accepted Iteration 15 commit, active EXP-0316 and the overdue milestone's blocked prerequisites.

The independent agent replayed EXP-0319 from Git objects and reproduced the published JSON byte-for-byte. It had to infer the exact pre-fix commit and runner path from history. Those references are now explicit in EXP-0319. The cloned tracked state remained clean. This checks local Git transport and a separate context within the same harness. Provider switching, renderer and evaluation execution were outside scope.

**Decision.** Accept this portable checkpoint repair and retain the identified evaluator, native GPU and dataset prerequisites for their respective tasks.
