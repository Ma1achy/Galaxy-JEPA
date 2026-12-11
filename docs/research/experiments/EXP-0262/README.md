# EXP-0262 — stable nested-grid enumeration

Decision: passed the preregistered primary CPU performance screen and exact-state checks. Investigate further only once the scientific status of the complete interaction model has been established. Both private paths bypass the shipped 18-record cap. The complete ordered reference changes physically meaningful allowed pairs relative to stock, as measured in EXP-0255. This scheduling experiment provides no acceptance evidence for that change.

## Geometry and ordering

The unchanged coarse grid has cell width 18/28 h_R. The new index subdivides each coarse cell into eight half-width cells. The original binning pass builds the fine lists in descending global gas ID order. An occupied-cell directory allocates fine heads and masks only for occupied coarse cells. Empty coarse cells never expose stale fine metadata, and resetting an occupied-cell mask hides uninitialized heads. The query bounds expand each axis by the exact interaction radius plus 1e-12 h_R and select overlapping fine cells. Any positive strict in-radius pair must be inside that rectangular candidate envelope. Euclidean screening, the lower degeneracy cutoff, the tidal condition, velocity mutation, and accumulation statements remain the inherited implementation. The unchanged coarse traversal also preserves the order and work of the tail-self-gravity calculation.

If every occupied subdivision overlaps the query envelope, the candidate uses the original coarse list. If one subdivision overlaps, it walks that single descending list. If several overlap, scanning their next records and taking the highest ID returns exactly the survivor sequence from that coarse cell. Records at or below the current query ID end their corresponding lists. A cell with no eligible subdivision performs no collision distance checks.

Additional typed element storage at 800 gas tracers is 59,132 bytes including a 43,904-byte directory, 19 bytes per tracer and 28 bytes of lookup and cursor arrays. The candidate constructs compact lists during existing binning and does not scan or clear an entire fine volume per collision stage. Dense geometric coverage falls back to the original coarse list, although insertion and mask overhead still apply in dense regimes.

## Verification

The four exact EXP-0255/0256 scene seeds produced 968 collision-step hashes and 32,929,933 accepted ordered interactions. Complete and finer-grid traces match one another, independently restarted modules, and all archived EXP-0256 comparator steps. They also match the exact independent all-pair sequence at 16 fixture-and-step combinations per arm. The final mTime 1, 10 and 24 published state hashes matched all 12 pinned EXP-0255 comparator payloads. The latter two times recover snapshots from the cached trajectory and have no new collision sweep. Timed candidate outputs also matched their complete reference. The same-stock coarse lookup and full reference have the existing edge-of-domain participation restrictions.

| Fixture | Full distance checks | Grid distance checks | Reduction | Coarse fallbacks | Multi-stream sites |
|---|---:|---:|---:|---:|---:|
| Antennae 628 | 31,016,568 | 16,585,466 | 46.53% | 236,936 | 196,166 |
| Antennae 101 | 27,873,231 | 15,463,037 | 44.52% | 271,933 | 167,650 |
| Mice 628 | 25,536,930 | 13,104,217 | 48.69% | 231,385 | 145,290 |
| Minor 628 | 28,811,341 | 14,859,629 | 48.42% | 166,146 | 130,716 |

The raw output keeps the inherited field name `walkBlocks` for the grid candidate's distance-check count. The log also includes empty, single and multi-stream sites and cursor inspections. A reduction in distance candidates does not count those additional cursor inspections as free work.

## Primary CPU results

Six warmed module pairs used cold seeds 701, 719, 733, 761, 787 and 809, alternating run order on the single arm64 macOS 27.0.1 (26A434) host running Node 22.14.0. Respectively, their paired stage improvements were 11.19%, 9.14%, 5.13%, 18.85%, 6.36% and 7.63%, with median 8.39%. Median paired end-to-end evaluation improvement was 7.14%. The stage includes shared bin population, added insertion/indexing, and traversal timing. It excludes the preceding shared cell-head reset. Timing and output are specific to the tested CPU implementation and workloads.

## Reproduce

Unpack the archive. From the unpacked directory run:

    node run.mjs /path/to/rosse-worktree > replay.json

The program requires the exact inherited source SHA-256 and compiles both variants from the worktree with the checkout's esbuild. The observed Git HEAD was 7bed9e743df6f4c6e7f61dae931a2b72ba5f019f. No files in that checkout were modified. The two old result reports pin the complete comparator payload and trace. The executable snippets and raw report permit fresh reproduction. The first compile detected a collision with an existing local name, corrected by naming the merge heads fineCursor before the primary run. The repeat uses an explicit union annotation for the local coarse/fine typed array and makes no JavaScript behavior change. There was no GPU or observation access.

Repeat paired stage improvements were 10.21%, 6.26%, 5.42%, 20.15%, 7.93%, 5.98%. The median stage improvement was 7.09%, and median end-to-end improvement was 6.58%. The repeat returned byte-identical correctness records and all corresponding timed state hashes. Raw timings for both runs are retained.
