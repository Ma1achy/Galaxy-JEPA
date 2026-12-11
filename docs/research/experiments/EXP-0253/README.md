# EXP-0253 · Sparse sky-tile optical-depth prefix

A 16×16 tile-local ray record with uniform 0.04 scene-depth knots and packed half optical depth passes all 24 fresh manufactured configurations, including empty support, 0/1/2/4/8/12 opacity owners and both observer signs. Worst relative detector L1 is 0.3194% against the exact finite 160-node oracle. This is a concrete packed-format prototype. It does not demonstrate a GPU win or replace existing storage.

## Layout and support

The flat directory reserves 16 bytes per sky tile. A resident tile contains a 32-byte row bitmask and 32-byte row prefix-rank array, followed by ray-major optical depth. Use the row mask plus countOneBits for the local compact ray index. Uniform modes reconstruct depth nodes from the fixed interval and spacing. Adaptive mode stores f32 knots. Each per-tile stream record aligns to 16 bytes. The u32 half pairs decode into f32 and then interpolate linearly within adjacent stored intervals. The checked CPU path decodes actual serialized bytes, not only uncompressed floating-point originals. Absolute τ is nonnegative and nondecreasing along the observer-oriented depth direction before and after storage. Interpolation clamps to neighboring endpoints. There is no trilinear lookup across distinct sky rays.

Sky rays enter storage only when there is positive exact manufactured emitter support and retained opacity. Each owner enters a tile at most once. The max full-column contribution over selected rays bounds any owner dropped there. The worst additive omitted optical-depth bound is 7.73e−6. A nonresident transparent tile returns zero depth. The experimental adaptive tile exceeding 96 knots carries its exact owner list instead of a stored prefix. An unsupported query on a resident tile must go to the caller's coherent exact route. The format relies on fixed source-support evidence and a common scene/observer revision. Changing depth placement alone reproduced the same packed streams for the same view in this fixture.

The directory fields are three byte offsets and one metadata word. Bits 0–8 hold resident ray count, bits 9–17 hold resident knot count or fallback owner count, bit 28 marks resident, and bit 29 marks packed half when resident or the exact-list route when nonresident. The first offset indexes mask/rank bytes, the second adaptive knot or fallback-owner-list bytes, and the third the optical-depth stream. Empty tiles use an all-zero header. The exact-owner-list stream belongs to the fallback caller. prefix-reader.wgsl is an offline syntax/reflection-checked reader sketch. It has no entry point, was not compiled on a GPU, and makes no claim of native parity.

## Fresh cases and quantitative limits

Preserve the fixed manufactured source budgets and approximate 0.30″ target detector beam. Integrate the original oblique covariance columns at identical shared emitter depths. The exact-five control isolates storage from quadrature error; the independent 160-node reference checks overall transport with 96-to-160 convergence better than 9.53e−8 relative ROI L1. The existing independent finite-ray oracle verifies the projected Gaussian conditional columns case by case.

| Format | Configurations within 1% | Worst vs exact 160 | Largest serialized fixture | Main limitation |
| --- | ---: | ---: | ---: | --- |
| Uniform 0.10, f32 | 22/24 | 1.1078% | 400,624 B | Narrow 12-owner overlap |
| Uniform 0.10, packed half | 22/24 | 1.1080% | 201,776 B | Same depth undersampling |
| Uniform 0.04, packed half | 24/24 | 0.3194% | 491,024 B | Increased cold construction and read traffic |
| Adaptive, packed half plus exact fallback | 24/24 | 0.2720% | 535,920 B | All active tiles fall back in 4- and 12-owner cases |

At fixed nodes, half-vs-f32 maximum relative image L1 is 8.60e−6 uniform and 8.52e−6 adaptive. Adaptive accuracy for four/12 owners is achieved by direct evaluation of every relevant ray. Its 1,680/2,448 byte active structures are fallback metadata, not evidence of compact stored optical depth. The empty eight-owner corridor has nine 0.04 resident tiles out of 81 and 328,528 B total. The zero-opacity control builds only the 1,296-byte directory, with exactly unchanged clear outputs.

The inspected tile-prefix.png places the 0.10 and 0.04 twelve-owner residuals on the same signed scale. The finer grid reduces the localized ridge error. Its maximum representation-only error vs the exact-five control is 0.1717%, while the exact-five vs exact-160 reference can itself differ by 0.2720%. Depth tabulation and emitted-depth quadrature must be tested separately.

## Work and renderer allocation context

On the small twelve-owner witness the 0.04 prefix performs 2,928,636 finite owner evaluations at a cold build and 36,156 separate candidate-bound evaluations, versus 2,291,880 repeated direct five-node owner evaluations for one image. It reads up to 286,396 u32 prefix words plus directory/rank loads. Uniform depth uses arithmetic brackets, while the one-needle adaptive format incurs about 23,457 depth comparisons when one search is shared per emitter/tile/node; unshared traversal is separately tracked. Work units and optical-depth reads are distinct quantities. A frozen same-view depth-only pair can reuse the prefix, but the fixture does not measure native caching rate, build kernel, simultaneous owner access, upload or latency.

The checked renderer source declares a 96×96×64 RGBA16F opacity volume of 4,718,592 nominal bytes and a 2,359,296-byte u32 accumulator. This is 7,077,888 bytes jointly. The declared default and target tile-entry payloads are 58,720,256 and 134,217,728 bytes. These are source declarations, not runtime allocation or comparable hardware traffic. The small fixture's 491,024-byte packed prefix is an occupancy-specific count. With every sky ray active, 81 knots and one half per knot, the optical values alone would reach 335,923,200 B at 1920×1080 before directories, rank masks, fallback or staging. A native design therefore needs an explicit device budget and fallback with conservative occupancy, build residency and bounded reuse measurements. Scope must include both signed views and independent materials before extension beyond this aligned Gaussian witness. No GPU run or shared edit occurred.

## Replay

Run sh replay.sh GALAXY_JEPA_ROOT ROSSE_SPLAT_WORKTREE EXP0241 EXP0245 EXP0248. It regenerates CPU measurements and the offline WGSL reflection record. An optional fifth path to witness.py preserves exact serialized byte streams and manufactured image arrays in an isolated output directory. These local binary artifacts remain out of the compact manifest.
