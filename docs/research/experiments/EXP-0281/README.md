# EXP-0281 · Native wavelength edge diagnostic

**The bounded HEAD results favour numeric air with nearest-centre or bin-overlap selection. Exact archive membership remains blocked.** All four probes returned strict 206 metadata. No FITS or ZIP body bytes, science data or variance values were requested or read. The only network requests were the four frozen single-band HEAD probes.

| Frozen sub-band probe | Reported total bytes | Template-compatible channel count |
| --- | ---: | ---: |
| Blue, lower-wide | 3,323,520 | 10 |
| Blue, upper-wide | 2,684,160 | 8 |
| Red, lower-wide | 3,323,520 | 10 |
| Red, upper-wide | 2,684,160 | 8 |

The exact parent DATA and STAT headers agree on linear observed-air wavelength. They specify 3,681 spectral channels and native 0-based relation `λ_AWAV(i) = 4750.21142578125 Å + i × 1.25 Å` in the archived barycentric frame. The pinned IVOA SODA specification describes metre input and a vacuum example descriptor. The FITS standard distinguishes the physical wavelength conventions, and the IVOA spectral model declares generic `em.wl` to be vacuum. The test separated numeric use of native air coordinates from a vacuum-to-air conversion using the pre-existing standard dry-air optical relation from EXP-0267. [IVOA SODA 1.0](https://www.ivoa.net/documents/SODA/20170517/REC-SODA-1.0.html) · [IVOA spectral model](https://www.ivoa.net/documents/REC/DM/SpectrumDM-20071029.html) · [FITS spectral coordinates](https://www.aanda.org/articles/aa/abs/2006/05/aa3818-05/aa3818-05.html)

The two pairs produced the same (10,8) length signature. Within the frozen 200×200 two-plane FITS template this jointly agrees with numeric-air/nearest-even and numeric-air/inclusive-bin-overlap. It excludes the tested numeric-air outward rule (10,10) and vacuum-converted outward rule (11,9), as well as the other preregistered hypotheses. Nearest and overlap share the tested non-tie intervals. Both also predict `[1516,1543)` for the previously observed nominal blue header. That comparison uses the EXP-0272 result diagnostically and leaves its failed cross-response identity test intact. A translated native channel window of the same size, spatial shape and framing can have the same byte count. The result identifies an endpoint-rule family under the stated template, without proving the member WCS or exact index of any retrieved science value. [Frozen predictions](predictions.json) · [Raw HTTP receipts](receipts.json) · [Offline interpretation](interpretation.json)

## Unissued exact-window metadata candidate

For the selected family, use numeric archive-air bounds at channel-coordinate endpoints `L−0.25` and `U−0.75` for the desired native half-open `[L,U)`. Both remaining endpoint rules predict the exact windows in `predictions.json`. This avoids a half-channel tie. The route, target, 20″ circle, query order red/line/blue, and the 108 intended channels remain fixed. The previously advertised 35,896,565-byte ZIP used different nominal edge requests. Its size cannot validate these proposed exact-bound requests. No exact-bound ZIP query was sent.

## What a single-response verification can establish

- With independently authorized staging of this exact footprint, one complete TLS response can be bound to one saved local digest with no range stitching, retries within a snapshot, or splice across server generations. Strict wire/payload caps, whole ZIP framing, member CRCs and native FITS checksums support integrity. A bounded parser can examine the complete ZIP directory, require exactly the three expected science members, and verify the complete PRIMARY/DATA/STAT layout, provenance, signed native spatial and spectral WCS, and one-to-one exact planned membership for every DATA and STAT slice before exposing scientific arrays to analysis.
- These checks can establish what is in that exact immutable local object when all gates pass. They cannot make a prior HEAD receipt a validator, certify a dynamically regenerated GET, or restore EXP-0272 linkage. They also occur after a full archive has crossed the wire. If excluded content may not be transferred in the first place, acquisition still requires authoritative pre-transfer certification of the three member channel sets, parent/guard, and byte bounds, or explicit prior authorization of an opaque quarantine transfer whose bounded scope is independently established. Positive HEAD lengths cannot supply any of those commitments. No such new permission was assumed.
- The 108 planned channels, exact member axes and frozen split checks precede observational work. Common finite science and strictly positive variance under the fixed angular mask, and local chromatic effective PSF, remain separate unresolved gates. A transport result contributes no scientific score.

## Offline replay

Activate the existing Python environment with Astropy and NumPy. Run `python scope.py | diff - predictions.json`, `python interpret.py | diff - interpretation.json` and `shasum -a 256 -c manifest.sha256`. The HEAD script is included for provenance and is unnecessary for offline verification.
