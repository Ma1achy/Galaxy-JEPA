# EXP-0317 · Overdue milestone and complete-response guard

**Decision.** Accept the manufactured-data response integrity repair. Milestone 1 is overdue and remains blocked. Neither protected scoring nor a ratchet was executed.

At the reviewed revision `e97df668d830b2488d54606335f1f4c36e77221b`, independent inspection found milestone cadence was recorded for tuning iteration five, overall Iteration 14, without a corresponding evaluation task or receipt. The scope of historical and current evidence is detailed in the [milestone audit](MILESTONE_AUDIT.md). Catch-up is independent of Iteration 16 renderer promotion. Its exact execution snapshot still needs preregistration and separately verified custody.

A separate source inspection reproduced a false pass with manufactured image and pair records. The old scorer silently omitted missing or invalid responses. With two judge labels, partial or empty responses and supplied physics and CNN flags could yield both milestone success and final parity. The [independent review](RESPONSE_REVIEW.md) records the other limitations.

The corrective patch requires an exact response-ID bijection against the supplied keys, valid probabilities and declared choices, and complete minimum sample counts. Aggregate records now include integer numerators. The ratchet rejects counts or rates that disagree with one another, repeated judge labels and an unsupported parity flag. The frozen prompt text, cutoff thresholds, binomial calculations, slice logic and ratchet increments are preserved. Tests use only manufactured inputs and reproduce the valid scores and progression. Judge labels remain caller metadata and cannot alone demonstrate different models or isolated execution.

Keep the overdue milestone blocked pending a private executor and a fresh qualified per-scope cohort, authenticated evaluator and judge identities, independent prompt and corpus custody, and a manufactured end-to-end isolation test. These requirements address the existing frozen procedure. No change to a threshold or cadence follows from this repair.
