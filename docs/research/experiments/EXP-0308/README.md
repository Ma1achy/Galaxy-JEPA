# EXP-0308 · Bounded native source-group witness

The CPU preflight fixes 12 coarse pixels and all 108 aligned fine children for a future read-only observer. All survive the complete native pressure and either-pool thinning masks. The design measures the actual foreground transmission and signed term at each contributing source, plus local self transfer and the path through support and shade gates. Terminal transmission is retained for closure only. No diagnostic WGSL was executed.

## Archived sizing

| Bound in the baseline off arm | 448² | 1344² |
| --- | ---: | ---: |
| Selected rays / unique native tiles | 12 / 11 | 108 / 13 |
| Maximum retained entries on one ray | 2,353 | 1,777 |
| Reserved per-ray sorted-rank rows | 15,326 | 95,736 |
| Private trace bytes at 64 B/row | 980,864 | 6,127,104 |
| Selected native sorted entry copy | 51,892 B | 46,600 B |
| Pair of terminal RGBA targets | 384 B | 3,456 B |
| Complete selected workgroup entry-lane upper bound | 3,321,088 | 2,982,400 |
| Optional projected payload copy upper bound | 1,037,840 B | 932,000 B |
| Optional bounds copy upper bound | 207,568 B | 186,400 B |

The trace capacity is exactly the sum of selected ray lengths. A safe implementation may align allocations, but should reject any live extent beyond the archived count and its corresponding ray slice. Global allocation or GPU timing is not inferred from these local sizes. The existing archived matched RGB and cropped RGBA bytes were checked per ray. All coarse terminals and 27 fine collar-side terminals are already archived. Remaining fine terminals require new stock readback.

The earlier EXP-0269 CPU walk reproduces every 448² selected archived sorted entry across all eleven tiles, with 5,479 distinct slots. The macro/residual hashes and entire census coincide. EXP-0269 does not directly pin the camera-base hash, and it does not hold the fine lists. The observer must capture both current ordered lists and current packed source identity. Pixel distance and q support, the foreground-dependent gate/termination, yielded local emission, local self treatment and observed foreground product receive separate statuses/values.

These few rays span positive and negative local scale responses already visible in the archived RGB. Three first-ring pixels give −0.65/−1.16/−0.42% fine-minus-coarse, while three seventh-ring pixels give +9.03/+11.43/+14.51%. This preregistered cohort is a mechanism probe. Keep the existing full-aperture EXP-0303/0304 result separate.

## Replay and source custody

`python preflight.py LOW_CAPTURE FINE_CAPTURE LAYOUT_448 EXP0269_CAPTURE EXP0269_ORACLE` uses NumPy and explicit input paths. The low/high paths are the EXP-0296/0298 capture directories. Layout is EXP-0298's `layout-448.json`. The final argument is the existing EXP-0269 `oracle.py` with the independent overlap walker. Reproduction only reads archives. The portable packet contains the program and measured JSON, rather than hundreds of megabytes of earlier archive data.

Both exact native shader manifests pass. Relevant anchors are the archived EXP-0298 `web/src/shaders/photometric/tile-radiative-raster.wgsl` at lines 205–243 for shared traversal, 304–319 for point contribution, 386–412 for diffuse and volume tests, 423–459 for local shape and Bok treatment, 503–507 and 593–613 for transfer and terminal output. The captured renderer at lines 868–899 specifies buffer usages. The separate EXP-0269 collector only has packed bounds and pressure-selected eligibility, with no projection/shading authority. See [the observer design](DESIGN.md) for the proposed binding layout, identity gates and readout algebra.

No GPU, protected data or shared-source edits.
