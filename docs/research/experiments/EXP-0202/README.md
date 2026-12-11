# EXP-0202 · Stable local LOD amplitude conversion

**Decision:** the inverse-only diagnostic removes the measured leakage while losing the faint packed luminosity. The separately staged paired-local diagnostic preserves that budget and removes the false radiative contribution in the fixed fixture. No production source was selected or promoted.

Both variants are private patches against stock shader sources from dc77c65270b335867fe2f092a99f604215753210. Those shader inputs match 3e098556 used in EXP-0193 and EXP-0197. The inverse-only variant imports just the previously archived inverse-small-input formula. The paired-local variant additionally evaluates the earlier forward series inside the LOD shader for packed parent log amplitudes below −8. It uses the unchanged shared softplus for larger inputs. Other shader sources remain byte-identical. Geometry, covariance, dust yaw, microdetail, identifiers, depth weights, child support and material fields use the stock implementation.

## Actual native split

There are 19 controlled packed parents yielding 76 children. Stock, both variants and a separate original-source restoration each repeat byte-exact and preserve every uploaded byte in the zero-dispatch control. Stock and restoration match completely. Each variant changes 56 child amplitude words versus stock and zero other words. All 23 parent and unused records remain exact. The ordinary 0.375 and 0.02 child witnesses, trial 0.0101 and 0.01 edges, and large-intensity 21.5 child case are bit-exact across products. Explicit machine-readable fixture settings preserve float32 input rounding.

| Nominal fixture | Stock relative total error | Inverse-only | Paired local |
| --- | ---: | ---: | ---: |
| Per-child 0.0099, just below inverse series threshold | −7.75e-6 | +3.12e-7 | +3.12e-7 |
| Per-child 8.5e-5, above local forward switch | −8.71e-5 | +1.36e-4 | +1.36e-4 |
| Per-child 8.0e-5, below local forward switch | −1.72e-4 | +8.09e-5 | +7.91e-7 |
| Per-child 1e-6, legacy floor | +0.07288 | +0.01328 | −4.11e-7 |
| Per-child 1.08e-7, below ideal cull threshold | +8.934 | +0.10379 | +1.11e-6 |
| Near-faint nonuniform parent 2e-7 | +20.458 | +0.19209 | +1.02e-6 |
| Manufactured parent 2e-10 | +21456.69 | −1.00000 | +2.41e-6 |
| Canonical writer sentinel −22 | +15383.78 | −1.00000 | +1.76e-6 |

The inverse-only arm leaves 4.00e-37 luminosity in total for each ultra-faint fixture because shared parent decoding rounds those inputs to zero. In the 1.08e-7 case, the same forward quantization in inverse-only lifts all four decoded child logs above the renderer's −16 LUT threshold, even though the intended values lie below it. The paired-local arm keeps all four below. It preserves the mathematical encoded sentinel amplitude, about 2.78947e-10, rather than an unspecified original writer input. Some ordinary f32 numerical error remains. In the tested range immediately above the −8 boundary, the shared forward conversion is still approximate and the paired variant inherits it.

## Fixed downstream cull and raster

The replay preserves the EXP-0197 geometry, material branches, wavelengths and prepared LUT buffers. Its amplitude field comes from the actual same child slot in each native spawn product for both the manufactured faint and canonical writer-sentinel parent. All 78 cull/raster case rows repeat exactly in independent browser contexts. Both variants eliminate spurious raster emission for the spawned ultra-faint and sentinel amplitudes where the stock material/LUT emits. Optical-depth words, cull support, per-ray raster transmittance and native raster V optical depth stay exact in all active paired comparisons. Seed, position, scale, depth, weights and optical payload remain exact. The stock restoration reproduces all stock outputs. Normalized observed flux from a controlled packet remains a mechanism result, not a scientific acceptance measurement.

## Production path witness

A first fixed normal-count spiral capture was halted before candidate because no LOD work was admitted. A separately recorded small-root configuration runs the normal full renderer with 500 requested stellar roots and 160 dust roots, fixed spiral seed 628, zoom 6 and camera stars disabled. It schedules 384 actual LOD tasks on every observed hierarchy update. The initial full-stage stock comparison reproduces the raster and task histories but fails independent exact full-scene readback. This failure affects 1,536 pixels per band, with normalized L1 deltas 7.88e-5, 3.48e-5 and 5.37e-6 in continuum F814W, narrowband F657N and MIRI F770W. Both failed controls are preserved separately. No candidate was compared on the failed stage.

The final raster-only run in the same fixed view reproduces exact matched physical settings, task histories and stock A/A, inverse-only, paired-local and stock restoration raster hashes. It validates one visual pipeline stage and one tightly specified scene, not general scene reproducibility. Production frame data remain outside the compact archive. Production checksum lists and manifest reproduce their provenance.

## Reproduction

The archive provides complete single-split and fixed downstream binaries, pristine shader and LUT inputs, scripts and results. Rebuild the staged patches independently against the pinned revision or use the included immutable source snapshots. Chrome with local WebGPU, Node/Playwright, Python and NumPy are required. Run from the unpacked archive root.

```sh
bash run.sh /path/to/rosse/web
python oracle.py > report.json
(cd downstream && bash run.sh /path/to/rosse/web && python oracle.py > report.json)
```

The production folder includes the independently pinned plans, exact histories, runner and numerical failures. For a new replay, prepare directories stock, inverse and paired under production, each containing the matching web snapshot and installed dependencies. Apply inverse-only.diff and paired-local.diff to their corresponding trees. The archived full-stage runner uses full-stage-plan.json when installed as plan.json. Its historical failed hashes are diagnostic. No HOLDOUT, observed-reference improvement or performance result.

The full reproduction packet is retained in the local artifact archive as `datasets/splat_realism_bench/iteration16_takeover/exp0202-lod-amplitude/replay.tgz` (SHA-256 `8effafa3fce88cac1394bc346bf6502790d5e5de448c95ea29c47b153e6fdd12`). The tracked patches and numerical report preserve the candidate and decision for future replay.
