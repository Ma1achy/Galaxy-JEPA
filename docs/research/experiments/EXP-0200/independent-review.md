# Independent EXP-0200 review

The copied manufactured EXP-0193 packed fixtures, task/uniform buffers, native controls and products are byte identical to the original archive. Each raw SHA-256 checks. The SED table matches the pinned source at SHA-256 c005ee1b0eb39f9650858ef25a69a2089bfee5932c2f1e9bb9e7ebba38d1f5a3. The original EXP-0200 report replays byte-for-byte.

I decoded the native output instances independently, including wrapping child slot math, four unique destinations per task, positive optical-depth flags, packed child seeds and original geometric input. Report quantities use analytic Gaussian extinction from the packed records, with physical central depth along the shortest axis. For Gaussian scale σ and V-band depth τ, opacity coefficient τ/(√(2π) min σ) integrates to V-band extinction volume 2π τ prod(σ)/min(σ). The factor 2π cancels in the proxy ratios. Stock and overlay give the same relative optical volume errors, +1.294×10⁻⁴ for H II, −5.558×10⁻⁵ for rotated dust and −1.886×10⁻⁴ for thick dust.

A covariance-precision form independently recomputed all 720 rows, each with 81 transverse rays, matching all audited metrics within 1.39×10⁻¹² absolute. The finite endpoint travels from the negative boundary to an observer-facing slab coordinate defined by the parent directional sigma. Taking the reciprocal ray to that same physical point and summing both segments reproduced the complete column within 2.32×10⁻¹². The ±8 largest-parent-sigma columns differ by at most 1.89×10⁻¹¹ from a much longer baseline. A first independent implementation formed the perpendicular quadratic through subtraction of large terms and hit a 4.24×10⁻¹² cancellation error. The archived stable evaluation works directly from the residual vector at closest approach without changing geometry or tolerances.

Fully refined worst local FUV changes below are absolute transmission differences, with unit transmission spanning 0–1.

| Dust fixture | Stock finite | Overlay finite | Stock full | Overlay full |
| --- | ---: | ---: | ---: | ---: |
| Rotated | 0.114289 | 0.180626 | 0.104466 | 0.131220 |
| Thick, permuted axes | 0.291005 | 0.236597 | 0.201832 | 0.192882 |

The rotated overlay worst finite change is from 0.34591 to 0.52654 transmission, at transverse coordinates (+1,+2) in the selected ray-plane axis scales. The thick stock worst goes from 0.45192 to 0.16091, and thick overlay worst goes from 0.45192 to 0.68851, at depth −1 directional sigma and off-centre ray-plane samples. Those thick parent paths have V-band depth ≈0.16145, despite central prefix depth ≈14.9136. Centre saturation therefore masks the location at which the largest absolute FUV discrepancy occurs.

The parent-to-split opacity weighting is a schematic controlled cross-fade at 0.5 and 1.0. No camera schedule, cull/quantized projected support, turbulent opacity, scattering, emissive interaction, observational image or shader transport pass was run by EXP-0200. The source data is native split output for synthetic fixtures and not observations or camera frame captures. The transverse grid uses projected marginal scales of an arbitrary orthonormal ray-plane basis. It samples specific offsets and is not a distribution or continuous ray-domain error bound. Equal integrated extinction and better moment closure can therefore coexist with directional transport regressions within these tested rays. The reported overlay acts differently in the two dust fixtures, and these tests do not isolate which individual inherited overlay change caused that difference.
