# EXP-0144 · Multispectral and camera parity of the stellar-shell guard

Isolated fixed-output coverage extension for EXP-0137. The pinned stock is `8142fd0`. The candidate applies only the existing conservative early stellar-shell spawn rejection. Both tested Vite builds use the same intrinsic seed 628 spiral configuration, 1440×900 desktop_96k and one Chrome WebGPU Metal environment. There are no tracked changes, observation data, HOLDOUT references or quality promotion.

The matrix contains twelve nondefault instrument and camera combinations plus the archived HST Heritage plus H-alpha reference. Each configured observation is exercised from a wide orbit, a lensed orbit, and a fly pose inside the target's stellar-shell regime. The four nondefault observation configurations are:

| Configuration | Band identifiers | Display optics |
| --- | --- | --- |
| HST narrowband and ACS optics | WFC3 F657N, ACS F814W, WFC3 F438W | Existing HST ACS camera profile |
| SDSS optical | SDSS i, r, g | Built-in SDSS optical preset |
| JWST NIRCam | NIRCam F335M, F200W, F115W | Built-in JWST NIRCam preset |
| JWST MIRI | MIRI F2100W, F1130W, F770W | Built-in JWST MIRI preset with its configured channel mixture |

The tracked spectrum registry has WFC3 F657N and ACS F814W. It does not have a distinct ACS narrowband filter. The first observation therefore tests a registered HST narrowband with an ACS camera profile. It does not simulate an unregistered ACS F658N response. The SDSS observation uses the built-in display passbands, with no separate Mode B survey-forward validation.

Two fresh stock contexts run the entire ordered matrix before the candidate context. Each comparison records the native raster, full linear scene and actual offscreen display shader output. The lensed orbit changes the scene and display digests while preserving the corresponding unlensed native raster. The internal fly views use an eye position within 2.4 scale lengths, exercising the target stellar-shell branch. Effective observation and camera metadata are present for every run and intrinsic scene parameters are checked to remain identical.

All thirteen fixtures passed. The candidate matched stock A/A for all 39 stage digests, including all registered optical and infrared bands. The archived HST control also matched its prior raster, scene and display digests. The verification script checks the preset filter registry and rechecks the lens and camera coverage from the saved records.

The capture uses fixed snapshots and does not estimate throughput, dynamic continuity, spectral model accuracy, telescope calibration or cross-backend equivalence. The originally unmet frozen throughput gate remains outside this diagnostic. Full rendered arrays were reduced to exact digests.

## Reproduction

Export `web` at the commit in `source-head.txt` into distinct `stock/` and `candidate/` scratch trees. Install the original web dependencies, apply the [EXP-0137 patch](../EXP-0137/early-stellar-reject.patch) with `git apply --unidiff-zero` only to the candidate and build both before running the script. Copy the pinned diagnostic reference JSONs as described in EXP-0137.

```sh
(cd stock/web && npm run build)
(cd candidate/web && npm run build)
bash run-paired.sh 5332 5333
python3 verify.py > summary.json
```
