// #import ./splat-types.wgsl

// Pass 4: Deterministic workgroup-local Bitonic Sort per 16x16 screen tile.
// Sorts up to 4,096 (depth13 << 19 | prim_idx19) packed u32 entries front-to-back in exactly 16,384 B
// shared SRAM (the guaranteed WebGPU workgroup storage limit), tie-breaking deterministically by prim_idx.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> tile_cursors_ro: array<u32>;
@group(0) @binding(3) var<storage, read_write> tile_caps: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_entries: array<vec2<u32>>;

var<workgroup> sh_packed: array<u32, 4096>;

fn pack_depth_and_idx(depth_bits: u32, prim_idx: u32) -> u32 {
  // Positive IEEE-754 f32 depth in [2^-31 .. 2^+32]: 6-bit biased exponent + top 7-bit mantissa = 13 monotonic depth bits
  let exp_u = clamp((depth_bits >> 23u) & 0xffu, 96u, 159u) - 96u;
  let mant7 = (depth_bits >> 16u) & 0x7fu;
  let depth13 = min((exp_u << 7u) | mant7, 8190u);
  return (depth13 << 19u) | (prim_idx & 0x7ffffu);
}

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
      sh_packed[0] = off0;
      sh_packed[1] = cnt0;
      sh_packed[2] = np2;
    } else {
      sh_packed[0] = 0u;
      sh_packed[1] = 0u;
      sh_packed[2] = 0u;
    }
  }

  let off = workgroupUniformLoad(&sh_packed[0]);
  let cnt = workgroupUniformLoad(&sh_packed[1]);
  let n_pow2 = workgroupUniformLoad(&sh_packed[2]);
  if (cnt <= 1u) {
    return;
  }
  workgroupBarrier();

  for (var base: u32 = 0u; base < n_pow2; base = base + 256u) {
    let i = base + tid;
    if (i < n_pow2) {
      if (i < cnt) {
        let e = tile_entries[off + i];
        sh_packed[i] = pack_depth_and_idx(e.x, e.y);
      } else {
        sh_packed[i] = 0xffffffffu;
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
          let pa = sh_packed[i];
          let pb = sh_packed[ixj];
          let ascending = (i & k) == 0u;
          if ((pa > pb) == ascending) {
            sh_packed[i] = pb;
            sh_packed[ixj] = pa;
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
      let p = sh_packed[i];
      tile_entries[off + i] = vec2<u32>(p >> 19u, p & 0x7ffffu);
    }
  }
}
