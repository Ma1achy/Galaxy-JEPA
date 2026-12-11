# EXP-0285 · Corrected native-channel ZIP HEAD

**Metadata gate passed. Science acquisition remains blocked.** One HEAD request to the official ESO SODA sync service returned the exact expected parent ZIP name, `ADP.2017-06-13T09:14:28.967.zip`, and a total of **34,934,495 bytes**. The status was 206, the reported range was `bytes 0-2879/34934495`, and the range Content-Length was 2,880. No redirect or encoding appeared in the response. Neither ETag nor Last-Modified was supplied. The client consumed zero bytes of the range body and sent no GET. [Raw HEAD receipt](head-receipt.json) · [Replayed metadata checks](verified-receipt.json)

The frozen numerical forecast was 34,934,645 bytes for the older 200×200 spatial grid, 42 header blocks per member and 6,005 bytes of empirical nominal ZIP overhead. The receipt was 150 bytes smaller. It was 962,070 bytes smaller than the prior nominal ZIP receipt. For comparison, the conservative 206×206 model predicts 37,042,805 bytes including framing and the same nominal ZIP overhead. The locked 206×206 raw DATA/STAT budget is 36,664,704 sample bytes, and the absolute ceiling is 41,943,040 bytes. The framing model describes an expected family under explicitly stated assumptions. A close match does not determine ZIP member count, header axes, channel registration or exact raw bytes.

## Frozen query and geometry

The opaque publisher identifier is `ivo://eso.org/ID?ADP.2017-06-13T09:14:28.967`. The circle remains 20″ about `(4.711308322721476°, −10.372470834230176°)` in ICRS. Its conservative native rectangle `[90,131,296,337)` remains inside the previously screened `[50,50,341,339)` guard. Prior metadata-only split receipts indicate one DEV alias, zero protected aliases and clearance above 120″ in both registries. No split was reopened or altered for this experiment. The circle remains the planned scientific aperture.

| Order | Exact BAND metres | Model-selected native channels |
| --- | --- | --- |
| Red | `6.8111489257812503e-07 6.8405239257812501e-07` | `[1649,1673)` |
| Line | `6.7061489257812498e-07 6.7792739257812503e-07` | `[1565,1624)` |
| Blue | `6.6461489257812506e-07 6.6767739257812500e-07` | `[1517,1542)` |

Both remaining numeric-air models from EXP-0281 select exactly these 24 + 59 + 25 channels under the archived signed barycentric AWAV grid. This verifies the locally predicted set after serialization. It does not certify the archive observations themselves. The EXP-0272 result remains blocked by different digests from separate dynamically generated responses. A preflight HEAD cannot certify a future full response or stand in for an independent exact-science admission. An authorized isolated staging experiment can verify actual immutable archive/member CRCs, checksums, WCS and scope, subject to prior authorization of exactly what may cross the wire. Common finite coverage and the local chromatic ePSF remain open. [Official ESO access documentation](https://archive.eso.org/cms/eso-data/programmatic-access.html) · [IVOA SODA 1.0](https://www.ivoa.net/documents/SODA/20170517/REC-SODA-1.0.html)

## Offline verification

In the existing Python virtual environment, run `python plan.py` to replay the exact geometry from the official source header, `python preflight.py | diff - preflight.json` to validate the exact query and size forecast, and `python audit.py | diff - verified-receipt.json` to replay the observed receipt checks. Use `shasum -a 256 -c manifest.sha256` to verify the complete package. No fresh network operation is necessary.

## Artifact custody

The original evidence packet is in the ignored `datasets/splat_realism_bench/iteration16_takeover/EXP-0285/` directory. Verify `manifest.sha256` SHA-256 `1556f44e8572fe360efa3e35d9058375df92d11a20becf5b00cf7a9e2f32507f`. Run the original manifest verification in that directory, which includes the raw archive metadata responses.
