---
version: 1
---

# Implementation and verification

## implementation

Implement the assigned hypothesis at its normal entry point and within the agreed scope. Keep edits reviewable and preserve established behavior outside the targeted change. Include the reproduction commands, output locations, relevant configurations and what you verified. Disclose partial verification or failures and hand substantive changes to a separate reviewer.

## independent-code-review

Inspect the actual diff and its live entry points independently of the author. Prioritise concrete correctness, data or unit corruption, determinism, fallback behavior and prior callers. Cite source locations, show the smallest reproduction, and state what test would fail. Report evidence gaps separately from demonstrated defects.

## correctness-reliability

Reproduce a suspected failure under controlled inputs and isolate its cause. Exercise boundaries, repeated and reordered inputs, cache and recovery behavior, and resource limits as appropriate. Distinguish a model limitation from a defect in glue, infrastructure or measurement. Return the smallest repeatable fixture and the regression criterion.

## testing-validation

Run the relevant focused tests and broader authorised gates against a fixed baseline. Verify that each test measures the stated code path and observable. Include numerical references, payload mutation controls, and invalid-input tests when they distinguish failure modes. Record the commands, actual outcomes, and any environmental limitation that affects comparability.
