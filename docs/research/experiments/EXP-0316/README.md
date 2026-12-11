# EXP-0316 · Recoverable portable research state

**Scope.** Operational repair under the independent infrastructure audit. Renderer and scientific acceptance gates are outside this experiment.

The checkpoint at `e97df668d830b2488d54606335f1f4c36e77221b` listed active EXP-0312 without an index entry or tracked experiment document. The controller checked the format of the ID and the Git SHA without resolving either. A session using only the remote checkout could find a predecessor's design but could not recover the active experiment. Local claims and private in-progress paths are intentionally excluded from Git.

The corrective action adds an offline portable recovery check to the existing controller. The check requires a reachable Git baseline, one canonical Markdown record, an exact index link and an explicit portable status. Planned and active records can omit results. A concluded record requires exactly one ledger row with a decision. Blocked entries preserve a reason, and completed or blocked tasks cite nonempty, in-repository evidence files. External data remain represented by tracked manifests or provenance documents. Local ownership and normal task actions retain their existing semantics.

The checkout validation is a structural guard. It does not open protected inputs, attest independently that an experiment ran, grant evaluation permission or determine that a milestone passed.
