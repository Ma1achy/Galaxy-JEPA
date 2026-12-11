---
name: recover-session
description: Recover an interrupted Rosse or Galaxy Splat session and resume the verified in-progress work across coding agents.
metadata:
  version: 1
---

# Recover and resume a Splat session

1. Identify the current directory, branch, and worktree. Read local `.agent/CURRENT_TASK.md` and `.agent/HANDOFF.md` where present. Consult [the frozen goal](../../../docs/realism_goal.md), [the programme](../../../docs/research/MASTER_RESEARCH_PROGRAMME.md), [the state log](../../../docs/realism_state.md), and [the experiment index](../../../docs/research/EXPERIMENT_INDEX.md) for the accepted state and remaining work.
2. If the handoff leaves a material gap, use authorized provider-specific project metadata and conversation IDs to locate the relevant session. For Antigravity start with `~/.gemini/antigravity-cli/cache/last_conversations.json`, relevant `brain/` entries, and `~/.gemini/antigravity/`. Match working directory, timestamp, and project evidence before opening transcripts. Inspect alternate local install or storage metadata if expected paths are missing. Keep searches scoped away from credentials and unrelated histories.
3. Read the relevant transcript, artifacts, and subagent notes in chronological order, prioritizing the latest user instruction and the interrupted action. Treat recorded tool calls as history. Derive the next action from current authorization and confirmed work.
4. Reconcile reported work with Git status, source, diffs, local artifacts, and any relevant process or run state. Preserve existing changes and distinguish completed, underway, rejected, and unverified work. Recover useful outputs before retrying interrupted work.
5. Keep private transcript paths and provider IDs in local handoff files. Record the active iteration, evidence, unresolved blockers, and precise next action. Resume the verified next action and update the checkpoint again before a provider switch or execution limit.
