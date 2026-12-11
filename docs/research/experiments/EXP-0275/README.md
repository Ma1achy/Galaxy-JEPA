# EXP-0275 · Held deterministic admission distribution and replay draft

**Decision** · Exact CPU fixed-order assignment is feasible. The candidate does not reproduce observed stock winner statistics at this anchor. The isolated write/restore code is staged for independent review and has not executed natively.

## Distribution

All three input sets of EXP-0269 and eleven real repeated stock-scatter survivors from EXP-0260/0269 share the exact same packed producer/census state. All stock retained slots are contained in their matching complete eligible sets. In 8,192 fixed independent salts, the separate PCG over physical slot and a global per-scene salt resembles a conditional uniform selection on the live quantile-filtered eligible sets. Stock atomic arrivals select a materially different mix in this single anchor.

| Pressure tile | Eligible / retained | Stock mean omitted singles | PCG salt mean | Exact hypergeometric mean |
| --- | --- | ---: | ---: | ---: |
| 41 | 4098 / 4096 | 1.273 | 0.511 | 0.509 |
| 71 | 3546 / 3544 | 0 | 0.574 | 0.579 |
| 713 | 3761 / 3753 | 0 | 2.195 | 2.195 |

Tile 713 stock omissions have mean q16 45022 versus 27869 for salted PCG and 27929 for uniform draws. Both the two and eight omission thresholds are near complete admission, so changes in written output are small in count while still selective. The stock realizations are a small convenience set on one scene and one driver. Their means and standard errors are descriptive and establish neither a portable stock distribution nor an expected morphologic effect. Physical light/opacity and temporal stability remained unmeasured.

Tiles 41 and 71 share 1,222 eligible slots. With one common salt and slot priority, PCG shares 0.439 omitted identities per draw on average versus 0.545 in the archived stock draws and 0.000244 in an independent-per-tile uniform reference. The selected fixture seed 4038 omits two common identities. Cross-tile dependence is meaningful for seam tests. Independent uniform marginals alone cannot predict it. Tiles 41/713 and 71/713 have no shared eligible slots at this camera. The proposal preserves inherited eligibility and common capacity but is a choice-rule difference. It cannot be accepted as distribution-preserving on the basis of these data.

## Isolated write-after-validation draft

The prototype holds a complete independently observed frame rather than recapturing or solving every frame. The Node planner validates all existing exact eligibility records against the archived live bounds, including class/rank/depth, duplicate and cursor guards. It produces sorted native winners only for actual pressure tiles. Absolute native destinations come from each tile's live stock offset, while the immutable payload names the tile and ordinal. No replacement quotas. A second independent Python implementation reproduces the full resulting 136,716-byte three-word-per-entry payload, SHA-256 b1e5512fb21d70da81abeb4dd51f29b94aea8103c690713d6e14fe0076cb58f9. The Node tests reverse raw arrival order and inject duplicate or partial records. Outputs are invariant or rejected without staging respectively.

The opt-in isolated renderer binds existing resources only after one native frame. It stores identities of all bound resources and skips the route if renderer buffers were replaced. After normal sort, separate compute passes compare every live active packed bound and live census word against the held reference, accumulate expected pressure writes, validate ordered complete per-tile destinations and packed slot/depth, and save the original words in a private buffer. The writer makes no native store unless the aggregate gate and exact total pressure count are valid. After the unchanged raster, it restores the saved words with the same gate. Stock paths remain selected by default, and classes, caps and default allocations are unchanged. This deliberately heavy fixed-state diagnostic adds stages only when explicitly armed. It is unsuitable as a production continuous policy and has no measured performance standing.

The native protocol must independently verify fail-closed handling for bad census, bounds, and missing writes, and compare pre-write saved stock, observed selected-raster and the exact restored native words at untouched viewport coordinates. The private restore saves only affected positions. Full unchanged native allocation needs native observation, and missing geometry/pool coverage remains a separate uncertainty. Browser/WebGPU compilation and actual writer use remain untested.

## Replay

See PREREGISTRATION.md for the exact gates. Reproduce distributions with python3 measure_distributions.py and the local EXP-0269 and EXP-0260 capture directories. Set ROSSE_0275_ELIGIBLE to the former when replaying Node selector tests. Build web and run verify-wgsl.mjs for exact resolved shader/bindings and alignment. No GPU launched, no protected data, no tracked source files modified.
