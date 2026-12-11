# EXP-0297 exact Antennae North moment-map preflight

Offline only. The operation is prepared for independent clearance. No authorization record exists, no response was requested and no science bytes were read.

## Frequency and product contract

The pinned EXP-0293 JVO target row identifies ALMA00000004 as a 500 × 500 × 1 × 1 image, 0.130″ pixels, with a listed **frequency range of 344.025–344.037 GHz** and **frequency resolution of 11.534 MHz**. For this matching singleton moment image, those fields support an interval check on the native FREQ reference and first-pixel coordinate plus an 11.534 MHz step within 2 kHz. The catalogue does not establish an exact CRVAL3 value, native spectral frame, or integrated velocity extent. The separate physical CO(3–2) laboratory rest frequency is 345.79599 GHz, with a 2 MHz header tolerance. The ALMA SV CASA guide distinguishes original TOPO data from LSRK output and shows the LSRK recipe for the same moment-image name. LSRK here is a conservative qualification requirement from the modern recipe. Legacy disagreement or missing frame creates a recorded rejection. [JVO target listing](https://jvo.nao.ac.jp/portal/alma/sv.do?action=target.info&target=Antennae_Galaxies&orderBy=dataset_id&order=desc&limit=20&offset=0&showAll=false), [NRAO CASA imaging guide](https://casaguides.nrao.edu/index.php?title=AntennaeBand7_Imaging)

The FITS gate additionally verifies Stokes I and the signed, separable native WCS with expected RA/Dec axis senses, native scale, archive sky cap and restoring beam. It rejects contradictory OBJECT or TELESCOP when present and records absent cards. It requires exact accounting for one four-axis float32 primary HDU, 38 header blocks followed by a padded 500 × 500 array, default or explicit identity scaling and no declared extensions. A valid legacy layout or metadata representation outside this deliberately narrow gate remains quarantined with explicit rejection. EXTEND=T by itself permits later extension HDUs and is consistent with actual single-HDU byte accounting and NEXTEND=0.

A successfully qualified receipt records the signed numerical WCS matrix and SHA-256 bindings to the opaque archive and staging/supervisor receipts. Beam correction, actual velocity window, sensitivity, covariances and usable support remain unresolved. No image arrays are decoded.

## Conditional one-response acquisition

The only candidate is the exact pinned HTTPS URL and archive HEAD record in contract.py. That prior HEAD returned 200, 1,111,680 bytes, FITS MIME, the exact disposition and Last-Modified, with no ETag. The future approved full GET sends identity encoding and If-Unmodified-Since, then requires matching Last-Modified and all pinned response metadata before reading a body. Last-Modified cannot establish cryptographic pre-transfer object identity, and a server could ignore a conditional validator. The recorded SHA-256 makes the resulting exact bytes replayable. The stream never exceeds the declared body size and rejects short or inconsistent responses. Multiple critical header values, transfer encodings, Content-Range, Location and an unbound ETag fail closed. The archived supervisor imposes 75 seconds to complete validated response headers and 120 seconds total, and an exclusive attempt reservation prevents reruns in this EXP directory. A timing, byte or hash failure leaves a quarantine receipt.

For clearance, the reviewer must independently approve a single opaque response, whose body remains unclassified until its landed FITS header qualifies. The transfer uses the reviewer-provided local JSON described in approval-contract.json and a digest of this completed packet. The header verifier should then operate only on the read-only archive in the quarantine directory, with the supervisor and transfer receipts. Raw archive responses and portal HTML are outside the shareable packet.

## Offline replay

Run python test_contract.py in an environment with Astropy and Requests, then python selftest_deadlines.py from this directory. The tests use generated header blocks, an opaque zero-filled fixture, response-header mocks and monitored local child processes. They do not initiate network or acquire observation data.

## Operational result

Automatic review rejected the proposed transfer before execution because it requires direct user authorisation for this opaque science-object transfer. Zero outbound requests, response bytes and science samples. The prepared packet and rejected operation remain the recovery point. No retry. [Operations receipt](operations-receipt.json)
