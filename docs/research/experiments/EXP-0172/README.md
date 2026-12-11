# EXP-0172 · A position-aware UKIDSS CMD at GLIMPSE l030

The bounded UKIDSS sample supports a descriptive colour–magnitude diagram. None of the four preregistered magnitude bins resolves a 0.20 mag north–south colour difference. The best-supported bin contains 170 red-clump-colour candidates, but its adjusted sampling interval spans −0.352 to +0.305 mag. The samples do not establish an extinction contrast or place cloud material relative to individual emitters.

## Selection and provenance

Before downloading object rows, the exact EXP-0170 100″ DEV gate was replayed against both frozen manifest hashes, and [the design](DESIGN.md) was checksummed. The archive queries retain the earlier nested ICRS rectangle [281.502142°, 281.541142°] by [−2.628642°, −2.589642°]. Its farthest corner is 99.227″ from the admitted centre. UKIDSS uses a 2″ diameter aperture for this point-source photometry. Local PSF and crowding completeness remain unmeasured. [Primary NOIRLab release](https://datalab.noirlab.edu/data/ukidss) · [GPS quality and calibration](https://academic.oup.com/mnras/article/391/1/136/1119342)

One server-side aggregate returned 2,698 raw detections, 2,115 primary seam representatives, 763 clean stellar K₁ denominators, 688 with usable H and K₁, 554 usable JHK₁ and 322 retained by the strict photometry sensitivity. Only the 763 K₁-selected records and 16 essential columns were fetched. The offline check recovered every server count from the K₁ tier down, checked uniqueness of IDs and verified all 763 coordinates within the exact admitted footprint. Two catalogue frame sets occur in the south and one in the north. Both share at least one frame set in bins with multiple JHK detections. The positional epochs range from 2006.445 to 2009.911. Those positional epochs are not per-filter exposure timestamps. The raw checksum, query and byte count are in [acquisition.json](acquisition.json); the raw rows remain under `local-raw/` and are excluded from the package.

## Observed support

[Position, CMD, colour-colour locus and conditional retention](cmd.png) uses observed WFCAM magnitudes. The two halves overlap substantially in the two-colour reddening sequence and CMD. Both halves populate the main two-colour locus and show scattered red outliers. The fixed colour strip retains 229 candidates, 109 south and 120 north. Their inferred population mixture is unknown. Three-band retention falls toward fainter K₁ in both halves and is lower in the north in each bin with populated halves. This is a property of the catalogue selection. [Published red-clump-colour and reddening parameters](https://doi.org/10.1088/0004-637X/782/2/86)

| Observed K₁ bin | South K₁ / JHK₁ / candidates | North K₁ / JHK₁ / candidates | North − south median J−K₁ (mag) | 98.75% bootstrap interval (mag) |
| --- | ---: | ---: | ---: | ---: |
| 9–11 | 0 / 0 / 0 | 1 / 1 / 0 | — | — |
| 11–13 | 13 / 12 / 7 | 22 / 18 / 12 | +0.326 | [−1.757, +1.087] |
| 13–15 | 76 / 68 / 20 | 96 / 73 / 20 | −0.038 | [−1.319, +1.520] |
| 15–17 | 268 / 190 / 82 | 287 / 192 / 88 | +0.026 | [−0.352, +0.305] |

In K₁ = 15–17 the observed JHK₁ fractions are 70.9% south (Wilson 95% 65.2–76.0%) and 66.9% north (61.3–72.1%). The bootstrap half-width is 0.328 mag, exceeding the 0.20 mag detectability bound. The K₁ = 13–15 contrast also changes sign under the predeclared colour/law sensitivities. The smaller apparent sampling noise in the faintest bin does not establish uniform completeness, matched depth or uniform population mixture. A foreground extinction contrast would require a calibrated selection model and a well-supported colour–distance population. Host-cloud attenuation additionally requires an independently associated cloud and control over the foreground column. The existing synthetic finite-column fixtures remain numerical transport tests.

## Replay and access

Run `PYTHON=/path/to/python sh replay.sh ROSSE_WORKTREE`. This verifies checksums and reconstructs the spatial gate directly from the archived EXP-0024 provenance and frozen manifest inputs. With checksum-matched `local-raw/sources.csv` present it also regenerates report and figure. PNG byte hashes can depend on Matplotlib, fonts and backend versions. Online use `archive.py counts ROSSE_WORKTREE` followed by `archive.py fetch ROSSE_WORKTREE` with the project Python. Both recheck the footprint and frozen design first. The individual TAP requests timed out and the SQL Query Manager returned HTTP 401; the one-pass TAP aggregate with unique non-reserved aliases and the bounded source query succeeded. No rows outside the admitted rectangle or new image pixels were accessed.
