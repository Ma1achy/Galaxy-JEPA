# EXP-0226 · Compact clean-stock overflow records

An eight-byte record preserves retained memberships in the exact EXP-0209 replay. The 31 measured pressure cohorts in each capture keep the same sorted depth/index words in all four prescribed arrival orders. This gives 248 exact comparisons and checks 270,754 eligible records across the two captures, including four unchanged no-overflow controls. Both starting captures have identical eligible input bytes. They differed in the unstable stock output before deterministic selection.

The clean collector specifies the physical slot as the sample identifier. The format stores the native 13-bit depth and 19-bit slot in the first word, and a 16-bit rank and one-bit pool in the second. The remaining bits are reserved. A different sample identifier, out-of-range record, duplicate input slot, unsupported class or malformed word fails the respective validation check. Mixed-pool tests validate ordering under a supplied two-per-pool quota with depth and rank ties, boundary value round-trips and 40 arrival permutations. Production quota derivation remains the canonical clean shader's explicit policy. A renderer using an independent sample identifier needs a different format or a complete fallback.

| EXP-0217 captured workload | Previous scratch estimate | Compact estimate |
| --- | ---: | ---: |
| 31 pressure tiles | 3,054,532 bytes | 1,527,700 bytes |
| 210 pressure tiles | 20,756,448 bytes | 10,374,552 bytes |

This reduces record storage by twelve bytes per eligible visit. It preserves the staging words and metadata in those estimates. The EXP-0222 forward map adds its separately measured 6,416 bytes. Static WGSL reflection verifies an 8-byte array stride. Native execution, global validation before commit, source variants that use stable sample IDs, per-frame resource cost and mixed-pool admission still require their own controls.

## Replay

From this directory, use the workspace scientific Python interpreter, the checked local EXP-0209 archive and the tracked EXP-0217 budget. All immutable experiment inputs are verified by `inputs.sha256`.

```sh
python pack.py "$exp0209_raw_root" ../EXP-0217/budget.json inputs.sha256 > reproduced.json
cmp report.json reproduced.json
node reflect.mjs "$rosse_web" > reflected.json
cmp reflection.json reflected.json
```
