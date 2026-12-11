# Manufactured evaluator isolation witness

This packet tests a local evidence boundary with one generated 1×1 RGB PNG and the frozen public single-image prompt. It reads no observational inputs, training material, model states or existing answer keys. It runs no model and does not produce any scientific score.

## Replay

Run this from an ordinary Rosse checkout using installed Python and Node 22.14 or a compatible runtime.

```sh
python3 -B /path/to/packet/verify.py tools/realism_loop/blind_judge_harness.py
```

The verified public source was the exact file at commit `c29d91c57641a6159eb5eb6d51ddb2bb43286a29`. The replay extracts the Python prompt literal through AST without importing the scoring or dataset module. The fixture key is generated under a temporary private directory and removed automatically. `receipt.json` records the worker, guest, Node binary, image, prompt and public source hashes. Replay the receipt to confirm it, rather than treating it as signed attestation.

## Boundary and results

The trusted Python parent makes a 0700 directory and 0600 mock answer record. It launches a fresh trusted Node broker from an empty working directory with a minimal environment and only stdin, stdout and stderr inherited. Node receives permission to read precisely its own script. The request, sent over stdin, contains only a random 128-bit nonce, prompt and PNG bytes in canonical base64. There are no filenames, provenance labels or true answers in the valid request. A bounded malformed-request control adds a path and is rejected.

The broker accepts the request with a 64 KiB limit and transfers only image and prompt bytes to a fixed one-page WebAssembly guest with an empty import table. The guest computes a manufactured byte witness. The private scorer reads its expected nonce, request digest and manufactured witness from its fixture key. It pins the guest digest and consumes the pending nonce only when those values agree. A capability probe run under the same Node flags could read its own script. It received ERR_ACCESS_DENIED when trying to read the mock key or public repository sentinel, load the public sentinel as a module, spawn a process or start a thread. Further controls rejected an oversized request, unknown evaluator digest, wrong witness, incorrect request digest, unknown nonce and replay.

## Integration limits

The parent and the Node broker are trusted components. The permission check is runtime-level within the same UID. It is not an operating-system confinement proof for arbitrary JavaScript. The installed Node 22.14 permission flags provide no network deny switch. The guest has no imported mechanisms for file, process or network access. The packet did not perform a native-network or arbitrary-JavaScript security exercise. The available macOS sandbox-exec program refused to apply an additional profile inside the managed execution context with “Operation not permitted”.

The deterministic guest is a capability witness and does not establish that a judge provider can execute with these controls. The existing harness generates agent requests with textual file restrictions, rather than an enforceable no-tool scope. Tool permissions, absence of conversation or debugger access, resolved model identity, image confidentiality, service output attestation, and distinct independent provider contexts are unverified. A provider adapter must submit only image bytes and frozen prompts into a fresh explicitly no-tool request, record provider-returned model/response identifiers and delivery settings, and prove the exact behaviour of its execution environment. Those identifiers establish receipt provenance only to the degree authenticated by the provider. They do not independently establish methodological independence.

For actual milestone separation, give the data custodian and scorer a protected mount and identity outside the candidate branch's control. Keep the pinned evaluator revision, raw responses and answer mapping on that side. Give the agentic proposer only authorised aggregate output, tied to an authenticated evaluator release, candidate commit, declared slice receipt, model/run identifiers and an exact closed response cohort. None of those custody or deployment changes are made by this packet.
