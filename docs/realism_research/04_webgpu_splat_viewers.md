# 04 — Open-Source Web & WebGPU Splat Viewers

Phase 1 codebase review of **PlayCanvas SuperSplat**, **Spark (`@sparkjsdev/spark`)**, **`gsplat.js`**, and **`antimatter15/splat`**, evaluating GPU sorting, packing, culling, and non-blocking architecture for Chrome/WebGPU on Apple Silicon.

---

## 1. Repositories & Licences

| Repository | Licence | Graphics Backend | Key Engineering Patterns |
| --- | --- | --- | --- |
| **PlayCanvas SuperSplat** (`github.com/playcanvas/supersplat` & `playcanvas/engine` `gsplat` module) | **MIT License** | WebGPU + WebGL2 | GPU compute frustum culling, prefix-sum stream compaction, GPU radix sort, `indirect` draw/dispatch arguments, chunked compressed `.ply` / `.sog` octree streaming. |
| **Spark** (`github.com/sparkjsdev/spark`, World Labs) | **MIT License** | WebGL2 / WebGPU-ready Three.js pipeline | Packed 16-bit/32-bit splat attribute records (`.spz` / packed cov3D), chunked LOD paging, dirty-gated buffer uploads (zero redundant host$\to$device copies when camera moves smoothly). |
| **`gsplat.js`** (`github.com/huggingface/gsplat.js`, Dylan Ebert) | **MIT License** | WebGL2 / TS modular SDK | Clean TypeScript separation of `Scene`, `Camera`, `OrbitControls` / `FlyControls`, off-thread WebWorker sorting/loading, standard `.ply` & 32-byte `.splat` serialization. |
| **`antimatter15/splat`** (`github.com/antimatter15/splat`, Kevin Kwok) | **MIT License** | WebGL | Minimalist 32-byte `.splat` binary format (`xyz` f32 + `scale` f32 + `rgba` u8 + `quat` u8) and 16-bit fixed-point bucket counting sort in a dedicated WebWorker. |

---

## 2. Technique-by-Technique Evaluation & Adoption

1. **Per-Tile GPU Bitonic/Radix Sort vs Global GPU Radix Sort vs CPU Worker Sort:**
   - `antimatter15/splat` and `gsplat.js` sort globally in a CPU WebWorker (`~6–18 ms` for `100k` splats + `ArrayBuffer` transfer lag, causing stale-order seams during fast camera motion).
   - `SuperSplat` uses a global GPU radix sort across all visible splats (or splat-tile `(tile_id, depth)` 64-bit keys), requiring 4–8 global VRAM scatter passes over `N_pairs` (`~2–6M` entries).
   - **Our WebGPU design (`tile-prefix-scatter.wgsl` + `tile-sort.wgsl`):** Because our per-tile primitive count is bounded (`MAX_PRIMS_PER_TILE = 2048`, `16 KiB` workgroup SRAM = **2× occupancy on Apple Silicon M-series GPUs**), we bin primitives directly into per-tile slices in 1 scatter pass and sort **entirely inside on-chip Apple Silicon threadgroup SRAM (`sh_entries`)** with zero global VRAM ping-pong passes! We will benchmark `tile-sort.wgsl` directly via WebGPU `timestamp-query` at `1920×1080` across `S1–S6` to confirm its exact sub-millisecond cost.

2. **Eliminating Per-Frame CPU Per-Splat Work & Redundant `queue.writeBuffer` Uploads (from SuperSplat & Spark):**
   - **Adopted:** Dirty-cell tracking (`splatsChanged === false` skips the `2.9 MB` dynamic octree `writeBuffer` on sub-cell camera motion) and cached `GPUBindGroup`s + cached `BandLutBuffer`.
   - **Next optimisation to evaluate against 1080p `S1–S6` timestamps:** Currently `renderer.ts` uploads `lodWeightsCpu` (`activeTotalSlots * 4` bytes $\approx 380\text{ KiB}$) every frame and runs `FourArySplatHierarchy.update` on the CPU. Moving L0–L2 screen-footprint `lod_weights` evaluation into a lightweight GPU compute pass (or uploading only when camera zoom/position changes beyond `0.25 px` hysteresis) eliminates per-frame CPU per-splat traversal completely.

3. **Standard Interoperability Formats (`.ply` & 32-byte `.splat`):**
   - **Adopted (`web/src/photometric/export.ts`):** Exports active radiative galaxy scenes to both binary little-endian `.ply` and `antimatter15` 32-byte `.splat` so scenes generated in Galaxy-JEPA can be inspected directly in SuperSplat, Spark, or `gsplat.js`.
