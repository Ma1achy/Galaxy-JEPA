# EXP-0328 · Native compose support rejection

**Decision.** The candidate is pixel-exact on the registered held poses. Performance is inconclusive because the timestamp gate failed before collecting an accepted timing sample. No renderer promotion.

The candidate skips expensive evaluation for stellar shell fragments outside both the accepted radial PSF support and the conservative saturation bleed rectangle. It retains the accepted zero addition. The radius check includes both squared and square-root comparisons because Float32 rounding can make them disagree at the boundary. The change remains in scratch.

The stock renderer at `37d8abbf4a1469e869b31002a9cc1ce6476d3344` supplied identical held GPU resources to both compose pipelines. Ten frozen 1920×1080 views span S1–S6, including four fixed S6 poses. Each passed full-frame BGRA8 and Mode 2 RGBA32F comparisons across stock, its repeat, the candidate and restored stock. All twenty entries are finite, nonblank and exact. This establishes parity for the held inputs. Motion, other optics configurations and pipeline performance remain open.

The first native timestamp batch failed the preregistered positive-duration and monotonicity assertion. The [receipt](receipt.json) contains all parity checks, no accepted timing samples, and the original failure. As the assertion occurred before the per-pass words were persisted, its exact trigger cannot be recovered from this run. Retain every raw query in a separately registered diagnostic before applying timing validity checks. The original failure stays in the record.

The ignored `datasets/splat_realism_bench/iteration17/EXP-0328/` archive holds the independently reviewed seal and actual stopped capture. The manifest hash is `6740442635edb6326b846789b3f03f846a60d843b19c05aba8faafaf5f7bd14d`. Its launcher takes a new absolute scratch output and the manifest hash. It uses the sealed builds on loopback and preserves failure evidence.

## Timestamp recovery and disposition

**Final decision.** Reject the compose support candidate on held performance. The follow-up repeated all 20 exact image comparisons and saved every timestamp before validating it. In all ten original shared command buffers, the start of a pass precedes the preceding pass's end for all 31 adjacent pairs. The shared-batch failure is an overlap in timestamp intervals, with positive within-pass durations. The isolated serialized schedule has all 320 intervals positive and ordered.

The eight balanced blocks per pose yield positive median candidate-minus-stock compose time at every pose. The increase ranges from 0.061 ms to 0.647 ms, with a median across pose deltas of 0.306 ms. These are controlled pass durations on one Apple Metal-3 Chrome build. They do not measure full-frame throughput or quantify the impact of the branch on every observation setting. [Timestamp summary](timestamp-summary.json)

The ignored checkpoint also preserves `timestamp-seal/` and `timestamp-capture/`, including the complete decimal uint64 query receipts. The follow-up manifest hash is `36f502e063b967ffd4ddcb32796e2f3f9599a16846a6100b441cbfe833ecf5fe`. Future compose timing needs a declared schedule and a report of overlap or discontinuities with the raw GPU timestamps. The renderer should keep the current compose path pending a better performance candidate.

### EXP-0374 native Fourier glare sample demand

The stock-only counter pass reproduces the held native color exactly. All four glare directions exercise the same GPU-provided coefficient words without any mismatches. Direct native display requests total 76 at S1, 9,568 at S2 and 12,149 at S5 pillars. Mode 2 has zero requests. At S5 pillars 1,922,863 pixels enter the local brightness gate, but few proceed to a texture sample. These measured counts oppose optimizing coefficient prefetch in these views. Earlier source-neighbour gate work is a separate question. No timing or candidate sampling substitution ran. [Native census](native-glare-demand.json)

### EXP-0378 native HST glare destination mask

The held 1920 × 1080 S5 pillars candidate matched the stock image in both
native epochs, including post-timing checks. Both shadow buffers reproduce
the archived per-pixel gate and request counts. The unchanged S1/S2 and Mode 2
controls passed. Foreground emission and transmission digests were stable.
The timing envelope includes clearing and filling the bitmap followed by
compose.

The independent replay verified all 32 serialized GPU envelopes. The
candidate was slower in six of eight blocks, with a paired median increase
of 0.144 ms and an observed range from −0.282 to +0.247 ms. Reject the
bitmap for this held screen. These intervals cover one camera and device.
Full colour and foreground equality use the native comparisons and
hashes. Independent per-pixel parsing covers both shadow buffers.
[Timing reduction](glare-mask-native.json) · [Raw timestamps](glare-mask-timestamps.ndjson)

The local EXP-0378 archive preserves both native receipts and the sealed
packet. Seal `b1361667f82028b2bd7dd0fd4bc1066431ecbf8c774d204bbcaabc541119819f`.
