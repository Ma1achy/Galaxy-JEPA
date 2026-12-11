# EXP-0314 · Native fixed-starfield collar at 1344²

**Decision.** The preregistered native synthetic collar is measured. The fixed starfield is a diagnostic. No renderer promotion or calibrated observational comparison follows.

All eight preregistered captures completed. The live GPU probe matched the exact CPU 72,410-weight prefix and 1,264 packed dynamic words in each frame and both resolutions. Both same-arm pairs were bit-identical outside pressure at each extent, with all four archived 448² stock-to-locked matches exact. Each fine repeat compared 5,419,008 raster words and 352,800 words per cropped foreground and transmission sideband. Each low repeat compared 599,040 and 37,588 words, respectively, outside pressure. The low union {246, 509, 510, 538} repeats its earlier sampling restriction. No fine-frame tile has pressure. All five fixed windows have every one of their 360 rays at 1344². The 448² collar remains unmeasured with no eligible angles.

## Fine-grid effects

Values are dust relocation minus legacy at the same physical scene. Contrast subtracts the mean of the two registered shoulders from the centre. The raster columns report mean log-radius-sample contrasts for F814W, F657N and F555W respectively.

| Window | ΔV optical depth contrast | Δlog raster contrast |
| --- | ---: | --- |
| Collar | +0.2825 | −0.0780 / −0.0941 / −0.1126 |
| First ring | +0.0546 | −0.0054 / −0.0023 / −0.0039 |
| First inter-ring midpoint | +3.1835 | −0.2062 / −0.2428 / −0.2813 |
| Second ring | −0.9335 | +0.1729 / +0.2055 / +0.2434 |
| Third-ring control | −0.6260 | +0.1341 / +0.1596 / +0.1885 |

The collar centre brightens in absolute mean log radiance by +0.2601, +0.2940 and +0.3443. Both shoulders brighten by larger amounts, producing the negative contrast deltas in the table. Absolute centre and shoulder V optical depths fall by 4.0493 and 4.3318, respectively. This is consistent with the brighter core visible in the actual paired native crops. The first midpoint shows the opposite absolute response. There the centre V depth rises from 0.7714 to 10.7058 and the RGB log contrast changes from +0.1172/+0.1469/+0.1769 to −0.0890/−0.0959/−0.1044. The inspected images show a strong annular dimming alongside the brighter centre and finer small-scale structure after relocation.

Third-ring log raster contrast deltas remain positive at both grids. The low deltas were +0.1536/+0.1818/+0.2134, relative to +0.1341/+0.1596/+0.1885 at fine. Cross-grid equality of contrast or integrated radiance is not asserted. Optical depth is the native V-depth sideband, and transmission is the native end-of-ray term. Neither directly decomposes foreground and background radiation along the line of sight. F657N includes continuum. These results show that dust source placement alone changes several registered native contrasts for this second synthetic seed under exact fixed-starfield inputs. They do not establish resolved astrophysical validity, prove correctness of the transferred dust geometry or validate an instrument.

## Replay

Verify postrun.sha256 to check all actual arrays, manifests and reports. Canonical recomputation uses verify-analysis.sh with the pinned canonical repository, the two sealed capture directories and the actual EXP-0305 stock capture. The visualization uses native-figure.py from this directory and the fine capture. The local directory `datasets/splat_realism_bench/iteration16_takeover/EXP-0314` retains the native capture arrays and `portable-exp0314-result.tgz` (SHA-256 `36d8980178e7f216037a8a28e4902af46f8c63499e74699b3e3343d63d3e25b3`). Only derived summaries and the visual comparison are in Git.
