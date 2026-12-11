# Replay

Use `python analyse.py path/to/native_tile_pressure/raw.json` with NumPy and the matching binary maps. The analyser checks recorded map hashes before decoding. The raw data and timings live under the ignored Iteration 16 scientific archive.

For a rerun, copy the matching source snapshot to `control/web` beside the runner, verify `control-source.sha256` and apply `raf-gate.patch` only to the isolated viewer. The gate pauses the normal animation loop during explicit captures so a subsequent frame does not overwrite the buffers. Keep the Vite dependency tree available. Run `bash run.sh` on a supported Chrome WebGPU adapter, followed by `python analyse.py results/raw.json`. The saved camera manifest comes from the frozen S1–S6 configuration. Rerun timings are hardware-dependent.
