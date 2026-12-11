# Provider handoff

Use the [research methodology](../../docs/research/METHODOLOGY.md) and [the handoff schema](../schemas/handoff.schema.json) for the corresponding structured record. Keep the live handoff local. When copying this template to `.agent/HANDOFF.md`, adjust relative links.

| Field | Entry |
| --- | --- |
| Updated time in UTC, provider and role | |
| Worktree, branch and accepted baseline commit | |
| Candidate revision and actual dirty state | |
| Active iteration, experiment and task | |
| Running jobs and latest verified output | |
| Exact next action and prerequisites | |
| Interruption or blocker | |

## Verified state

Link accepted decisions, relevant bug entries, retained artifacts and the latest shareable experiment record. Distinguish completed checks from ongoing or deferred investigations. Point to recorded negative results that constrain the next experiment.

## Local recovery details

Keep relevant session IDs, transcript locations and access restrictions here. Keep credentials and protected evaluation material outside shared records. Reconcile session claims with Git state and retained evidence before resuming.
