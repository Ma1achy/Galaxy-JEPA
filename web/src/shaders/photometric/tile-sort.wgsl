// #import ./splat-types.wgsl

// Pass 4: Deterministic workgroup-local Bitonic Sort per 16x16 screen tile.
// Sorts up to 2,048 (depth_bits_u32, prim_idx_u32) pairs front-to-back in exactly 16,384 B shared SRAM,
// tie-breaking by prim_idx_u32 so atomic scatter arrival order is completely erased.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> tile_cursors_ro: array<u32>;
@group(0) @binding(3) var<storage, read_write> tile_caps: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_entries: array<vec2<u32>>;

var<workgroup> sh_keys: array<u32, 2048>;
var<workgroup> sh_vals: array<u32, 2048>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let tile_id = wid.x;
  let num_tiles = u32(obs.tile_cfg.z);

  if (tid == 0u) {
    if (tile_id < num_tiles) {
      let off0 = tile_offsets[tile_id];
      let cnt0 = min(tile_cursors_ro[tile_id], tile_caps[tile_id]);
      tile_caps[tile_id] = cnt0;
      var np2: u32 = 2u;
      while (np2 < cnt0 && np2 < MAX_PRIMS_PER_TILE) {
        np2 = np2 << 1u;
      }
      sh_keys[0] = off0;
      sh_keys[1] = cnt0;
      sh_keys[2] = np2;
    } else {
      sh_keys[0] = 0u;
      sh_keys[1] = 0u;
      sh_keys[2] = 0u;
    }
  }

  let off = workgroupUniformLoad(&sh_keys[0]);
  let cnt = workgroupUniformLoad(&sh_keys[1]);
  let n_pow2 = workgroupUniformLoad(&sh_keys[2]);
  if (cnt <= 1u) {
    return;
  }
  workgroupBarrier();

  for (var base: u32 = 0u; base < n_pow2; base = base + 256u) {
    let i = base + tid;
    if (i < n_pow2) {
      if (i < cnt) {
        let e = tile_entries[off + i];
        sh_keys[i] = e.x;
        sh_vals[i] = e.y;
      } else {
        sh_keys[i] = 0xffffffffu;
        sh_vals[i] = 0xffffffffu;
      }
    }
  }
  workgroupBarrier();

  let half_n = n_pow2 >> 1u;
  let num_passes = (half_n + 255u) >> 8u;
  var k: u32 = 2u;
  while (k <= n_pow2) {
    var j: u32 = k >> 1u;
    while (j > 0u) {
      let low_mask = j - 1u;
      for (var pass_p: u32 = 0u; pass_p < num_passes; pass_p = pass_p + 1u) {
        let p_idx = tid + pass_p * 256u;
        if (p_idx < half_n) {
          let i = ((p_idx & ~low_mask) << 1u) | (p_idx & low_mask);
          let ixj = i + j;
          let ka = sh_keys[i];
          let va = sh_vals[i];
          let kb = sh_keys[ixj];
          let vb = sh_vals[ixj];
          let ascending = (i & k) == 0u;
          let a_gt_b = (ka > kb) || ((ka == kb) && (va > vb));
          if (a_gt_b == ascending) {
            sh_keys[i] = kb;
            sh_vals[i] = vb;
            sh_keys[ixj] = ka;
            sh_vals[ixj] = va;
          }
        }
      }
      workgroupBarrier();
      j = j >> 1u;
    }
    k = k << 1u;
  }

  for (var base: u32 = 0u; base < cnt; base = base + 256u) {
    let i = base + tid;
    if (i < cnt) {
      tile_entries[off + i] = vec2<u32>(sh_keys[i], sh_vals[i]);
    }
  }
}
