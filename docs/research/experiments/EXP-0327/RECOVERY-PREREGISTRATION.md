# EXP-0327 native recovery after a signed-zero prediction mismatch

The original authorization ended after one persisted stock interior-mono frame. Its strict hash gate rejected that frame before subsequent control or any candidate capture. Keep the original output untouched at `/tmp/rosse-exp0327-native-first`. The same raw first LUT and receipt are included here for inspection. `inherited-native-packet.sha256` records the complete original seal.

## Cause and one permitted protocol change

The original prediction was built with esbuild. It preserved the source JSON's `-0.0` solar-metallicity grid coordinate. Vite's production JSON transform serializes nested parsed values with `JSON.stringify`, and the resulting renderer asset includes positive zero for that coordinate. This appears as word 3 of the 44-word LUT header. The frame's browser CPU and GPU storage LUT match each other and differ from the original Node prediction at precisely that word. Exact header distance/redshift and all continuum, nebular and dust rows rule out a coefficient mismatch from viewer arguments, wavelength selection, or display augmentation in this observed frame.

The remedy is to compute complete exact predictors ahead of time using a separate Vite production library build of the canonical TypeScript fixture. Do not canonicalize or tolerate any raw differences in verification. The new independent oracle matches the first persisted LUT word for word after compilation. For the remaining prospective cases, each new expected array differs from the original esbuild array strictly at the same word. All original candidate/control coefficient deltas, continuum constraints, hashes comparing data between arms and validity conditions stay in place. Neither native app bundle, browser runner, experiment fixture, sequence, verifier, offsets nor limits change.

## Reproduction

From this isolated directory with both sealed trees available:

```sh
node vite-oracle.mjs
node oracle-dist/fixture-oracle.mjs mock-luts > replay-expected-lut.json
cmp expected-lut.json replay-expected-lut.json
python3 audit-lut.py /tmp/rosse-exp0327-candidate.vMkLae/native /tmp/rosse-exp0327-native-first/control
python3 test-verifier.py
shasum -a 256 -c native-packet.sha256
```

`first-failure-analysis.json` is the read-only result, including unchanged raw digests, exact mono channel data and independent prospective hash table. It establishes oracle parity on the one persisted stock frame. It supplies no native comparison between control and candidate.

The new seal is isolated. It reuses the original pinned builds via local symlinks and checks their source and asset manifests before any network or browser operation. From this isolated directory, after renewed approval and sole GPU lane assignment, run the same bounded sequence once into a new output folder:

```sh
./run-native.sh /absolute/new-output-root
```
