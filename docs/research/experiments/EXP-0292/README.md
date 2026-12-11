# EXP-0292 · Native shader compile preflight

**Decision** · Accept the opt-in engineering tool. The scientific renderer remains at the previous accepted baseline.

EXP-0284 reflected the diagnostic shader successfully before the live Chromium/Dawn compiler rejected the reserved identifier `patch`. The recovered shader changed the identifier only. A compile-only check of both archived inputs distinguishes source-module validity before allocating camera or storage resources, or launching the five-frame replay. Keep the normal offline entry point and use the existing Playwright dependency only when native compilation is requested.

## Reproduction

From `web/`, run `npm run validate:wgsl` for existing reflection, and `npm run validate:wgsl -- --native` for Chrome compilation of the same discovered modules. Pass explicit shader paths to check scratch modules as independent files in the same session. The validator expands its existing import format. Use the renderer's explicitly resolved source when it expands imports differently. The native pass creates shader modules and inspects structured diagnostics on Chrome's default WebGPU adapter. It uses a local routed document and submits no pipelines or GPU work. The launch and compilation waits have host limits, and the browser and device are closed on completion.

## Results and review

- Offline reflection passed all 15 current modules and both archived EXP-0284 controls. Unknown flags exit with code 2.
- Chrome 158 on the local Apple GPU rejected the archived original at line 669, column 42 with a reserved-identifier error and returned exit code 1 for the paired command. The renamed control produced no compile error. The two exact source hashes are listed in EXP-0284's [manifest](../EXP-0284/current-packet.sha256).
- A clean native command passed all 15 current modules. A host sandbox abort on the first browser launch required running the local Chromium validation with approved execution. No dataset access, rendering, pipeline binding validation or scientific performance claim follows.
- The independent source reviewer checked opt-in resources, lifecycle, diagnostics, flags and import assumptions. The final host deadline addresses stalled compilation. Separate pipeline and render validation remains required because the native diagnostic only validates modules on the selected adapter.

The reserved-word and module-diagnostics definitions are documented by W3C. [WGSL](https://www.w3.org/TR/WGSL/#reserved-words) · [WebGPU](https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo)
