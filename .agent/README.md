# Rosse agent operations

Read the [constitution](constitution.md), [research programme](../docs/research/MASTER_RESEARCH_PROGRAMME.md), [science state](../docs/realism_state.md) and [experiment index](../docs/research/EXPERIMENT_INDEX.md). The [role registry](registry.yaml), [capability vocabulary](capabilities.yaml), [workflow directory](workflows/) and [skill directory](skills/) are provider-independent. Prefer existing deterministic scripts for scientific measurements. The [adapter notes](adapters/README.md) give currently verified entry points.

Start with the accepted baseline and concise next actions in [current research state](../docs/realism_state.md), the local current task when present, and the relevant experiment. For a small trial, run the [screening loop](skills/run-experiment/SKILL.md) and append a result to the existing ledger. Use tracked task claims for work that needs handoff, ownership or dependencies. Bring in specialist agents only where their evidence is needed. The [optimisation workflow](workflows/optimisation.yaml) sends promising candidates through validation and the frozen acceptance gates.

The tracked [state](state/current.json) is the portable resume checkpoint. Local task claims are in ignored `state/local.json`. The lead agent owns promotion from local to tracked state. Keep local paths or prior conversation identifiers in the ignored handoff, and durable research evidence in the tracked experiment registry. A task owner can complete or release a claim. On interruption, verify ownership explicitly before recovery. Never auto-steal a task. After verifying that a blocker is resolved, the lead can use `reopen <task> --reason <evidence>`. The reason is preserved in local task metadata.

Run from the photometric working tree using the project Python environment. The controller makes no network or provider calls.

```sh
python -m tools.realism_loop.agent_controller check
python -m tools.realism_loop.agent_controller sync
python -m tools.realism_loop.agent_controller next
python -m tools.realism_loop.agent_controller next --capability reason --capability source-read --capability shell
python -m tools.realism_loop.agent_controller claim render-merger-continuity --owner local-render-session
python -m tools.realism_loop.agent_controller finish render-merger-continuity --owner local-render-session --status done
```

Run `sync` after verifying a new tracked checkpoint. It refreshes task definitions and adds newly published tasks under the local ownership lock. Compatible local claims and progress survive. If the checkpoint conflicts with an active owner or omits local-only work, the controller reports the affected task before writing anything.

Inspect [repository configuration](repository.yaml) before using the [checkpoint skill](skills/checkpoint-git/SKILL.md). The configured target owns the photometric work. The upstream ink renderer is a distinct repository under the bridge contract.

The portable `check` requires a reachable baseline commit, an indexed active experiment record and readable tracked evidence references. A planned experiment may have no result. Record an explicit reason and evidence for a blocked task. Use a tracked provenance record when a required dataset or output remains external. This check validates recovery metadata without evaluating the scientific evidence or claiming independent execution.
