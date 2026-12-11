# EXP-0331 · Real-to-real LeJEPA half-split reference

All 462 registered splits use six approved DEV galaxies per arm. Median sliced Wasserstein is 2.144 for real to real, 4.191 for the archived synthetic baseline and 3.257 after angular-size matching. The matched-size condition improves both metrics in every split, but both remain above their corresponding real-to-real reference in every split. This supports size matching as a useful diagnostic control and leaves a morphology or observing-domain gap. Overlapping splits of a single 12-galaxy optical cohort provide no independent significance or parity test.

Replay the [registered comparison](PREREGISTRATION.md) with `python -m docs.research.experiments.EXP-0331.controls /path/to/approved/banks`. The [numeric result](results.json) identifies the cached bank hashes. No source images, model weights, or HOLDOUT were opened.

A separately spawned adjudicator independently checked complementary splits, the shares and the scope of the saved results. The adjudicator noted that the refined distribution overlaps the upper end of the pooled real range. The 100% comparisons refer to the matching split only. The script now pins the originally used projection count and seed explicitly.

EXP-0356 independently reproduced the 462-split result byte for byte and checked the scope of the available admitted optical DEV evidence. The three compatible existing caches share the same 12 real rows. The separate EXP-0089 shortlist has 16 previously screened objects and no cached C4 embeddings. Only two quality-witnessed entries meet the pilot's basic size, magnitude and seeing counts, and the shortlist's redshift range (0.0151–0.0250) is entirely below the pilot range (0.0305–0.1240). The observed-count ceiling therefore remains 12 for the matching pilot population. The next metadata-only search should target eight new matched pairs within one populated, unbarred two-arm optical stratum at redshift 0.045–0.075. Predeclare the vote-reach, observing conditions, unique identity and DEV footprint gates before any pixel work. The SSD remained read-only, and no new objects were admitted or encoded. [Scope and replay measurements](dev-bank-scope.json)

### EXP-0358 metadata feasibility for the larger real-only control

The narrow prospective stratum supplies six dual-assigned DEV rows before separation. Four are known identities, leaving only two prospects. A separate count used a wider envelope covering the original pilot range with the same raw votes and reach criteria. Of 566 dual-assigned rows in that envelope, 29 were excluded by known identity and seven by footprint separation, leaving 530 metadata prospects. This is enough to investigate matched pairing. It supplies no approved pixels or embeddings. Use fixed match calipers and an exact positive allowlist before any image reads. The source was accessed read-only and the metadata table checksum is included. [Counts and parameter bounds](prospective-stratum.json) · [Replay script](prospective_stratum.py)

Replay from the repository root with `PYTHONPATH=src python docs/research/experiments/EXP-0331/prospective_stratum.py CORPUS BENCHMARK PILOT_MANIFEST`. Add `--stratum pilot-envelope` for the wider count. The script reads metadata only and emits aggregate counts.

### EXP-0363 an independent six-pair optical DEV control

Additional corpus-level identity and full-stamp sightline checks left 310 metadata candidates. The predeclared balanced four-stratum allocation could not find a caliper-compatible bright/large pair. A separately registered three-stratum attempt kept the same selection and safety gates and chose eight distinct pairs. Replay recovered the exact allowlist, and a second validation checked the positive assignments, votes and pair constraints before any image was opened. The 16 source FITS were read from the mounted SSD and checksummed in place. All were finite in the expected CHW format. Fourteen passed the previously registered completeness cutoff; two stamps failed because padding left 83.20% and 95.31% nonzero triplets. The corresponding two pairs were dropped without replacement. Six complete pairs remain, all in the small-apparent-radius strata and disjoint from the pilot.

This provides a separate six-vs-six sample with known selection and calibration provenance. It leaves the larger-cohort objective, broad population coverage and learned-space results open. No weights or embeddings were opened. The exact local allowlist, split replay, source digests, contact sheet and native quality records are archived under EXP-0363. [Tracked aggregate and hashes](second-dev-cohort-quality.json)

The native contact sheet shows foreground sources in pair 2, a vertical streak across one target in pair 5, and a bright spiked star adjacent to one target in pair 7. Preserve these as pre-embedding nuisance annotations, with no additional image-based substitutions. Any later full-stamp result needs to report this sensitivity.

### EXP-0369 frozen C4 real-to-real measurements on the second cohort

The read-only CPU run verified the documented completed local training deployment and repeated a fresh process scan before reading the frozen C4 checkpoint. The checkpoint, exact native stamp hashes, original transform and float16 cache round trip all passed. Six distinct matched pairs yielded two 6×384 penultimate-mean banks. The fixed pairing gives sliced Wasserstein **1.44248** and squared energy distance **17.03388**. Swapping arm orientation within the six pairs gives descriptive ranges 1.27768–1.66288 and 13.90481–21.93345 across 32 complementary allocations. An independent sorted-projection and pairwise-distance calculation reproduced both metrics and the allocation ranges to 10⁻¹².

The independent cohort is restricted to small apparent radii and includes the known foreground and streak nuisance annotations. This is an additional within-domain control, distinct from the original pilot and no test of renderer improvement, cross-scale detail or independence of cases inside the 32 reallocations. No model training or protected data access occurred. The bank, exact image-receipt chain, clearance, mock and dry-run tests, and runner remain local under EXP-0369. [Aggregate and reproducibility hashes](independent-real-c4.json)

### EXP-0381 · Synthetic SDSS comparison bank

The frozen six-pair real-only control now has 12 bound synthetic observations.
They were rendered in separate browser contexts from the clean committed
renderer tree `23cc6c019eec7fc2c3709fac569b3be30f5e40fd`, with an exact
independent-context repeat of the first native frame. The clean production
build passed TypeScript and Vite. Its usual chunk-size warning and the local
static server's missing optional favicon did not affect the native arrays.

The stock SDSS forward operator produced 12 checksummed g/r/i FITS with 256 ×
256 samples at 0.396 arcsec/pixel. The known PSF centroid offset remains
documented in [EXP-0379](../EXP-0047.md#exp-0379--sdss-pre-detector-centring-check).
Brightness closure verifies the prescribed common-band amplitude. Size,
measured brightness agreement, background differences and frozen C4 synthetic
comparisons require separate checks.
[Native and forward receipt](second-dev-synthetic-receipt.json)

The scratch render and forward packet is archived locally under
`datasets/splat_realism_bench/iteration17/EXP-0381`. No real observation
images, model weights or protected partitions were read to create these
synthetic products.

### EXP-0382 · Paired photometry and blind DEV description

All original and generated FITS passed their hash and shape checks. The
synthetic r-band half-light radius was smaller in all 12 stamps, with median
paired difference −1.42 arcsec. Synthetic g−r was bluer by a median 0.323 mag.
The same trend persisted in the subset without prior foreground or trail
annotations. Central brightness normalization therefore needs to be treated
separately from apparent size and colour.

A separate native visual critic opened both blinded contact sheets and
identified the observational panel correctly in all 12 comparisons. The
critic chiefly used field sources, spikes and streaks in the full frames.
The central crops also showed systematic differences in compactness,
elongation and colour. This is one exploratory DEV critic on six matched
pairs. It does not supply an independent milestone or distinguish an
intrinsic morphology gap from observational differences. Observe the
target-only and field-context metrics separately in follow-up work.
[Aggregate measurements and image hashes](second-dev-blind-audit.json)
