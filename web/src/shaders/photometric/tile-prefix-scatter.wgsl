// #import ./splat-types.wgsl

// Pass 2 & Pass 3: Per-tile clearing, single-workgroup exclusive prefix sum over up to 65,536
// 16x16 screen tiles, and lock-free atomic scatter into contiguous per-tile slices.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> tile_bounds: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> tile_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> tile_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_caps: array<u32>;
@group(0) @binding(5) var<storage, read_write> tile_cursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> tile_entries: array<vec2<u32>>;

var<workgroup> sh_part: array<u32, 256>;
var<workgroup> sh_excl: array<u32, 256>;

@compute @workgroup_size(256)
fn clear_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  let num_tiles = u32(obs.tile_cfg.z);
  if (t >= num_tiles) {
    return;
  }
  tile_counts[t] = 0u;
  tile_caps[t] = 0u;
  atomicStore(&tile_cursors[t], 0u);
}

@compute @workgroup_size(256)
fn prefix_sum_tiles(@builtin(local_invocation_index) tid: u32) {
  let num_tiles = u32(obs.tile_cfg.z);
  let max_pairs = u32(obs.tile_cfg.w);
  let chunk = (num_tiles + 255u) / 256u;
  let start_t = tid * chunk;
  let end_t = min(start_t + chunk, num_tiles);

  var local_sum: u32 = 0u;
  for (var t: u32 = start_t; t < end_t; t = t + 1u) {
    let pk = tile_counts[t];
    let tot = (pk & 0xffffu) + (pk >> 16u);
    local_sum = local_sum + min(tot, MAX_PRIMS_PER_TILE);
  }
  sh_part[tid] = local_sum;
  workgroupBarrier();

  if (tid == 0u) {
    var acc: u32 = 0u;
    for (var i: u32 = 0u; i < 256u; i = i + 1u) {
      sh_excl[i] = acc;
      acc = acc + sh_part[i];
    }
  }
  workgroupBarrier();

  var running: u32 = sh_excl[tid];
  for (var t: u32 = start_t; t < end_t; t = t + 1u) {
    let pk = tile_counts[t];
    let tot = (pk & 0xffffu) + (pk >> 16u);
    var cap = min(tot, MAX_PRIMS_PER_TILE);
    if (running >= max_pairs) {
      cap = 0u;
    } else if (running + cap > max_pairs) {
      cap = max_pairs - running;
    }
    tile_offsets[t] = running;
    tile_caps[t] = cap;
    atomicStore(&tile_cursors[t], 0u);
    running = running + cap;
  }
}

@compute @workgroup_size(64)
fn scatter_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }
  let b = tile_bounds[idx];
  if (b.w == 0u) {
    return;
  }

  let tx0 = b.x & 0xffffu;
  let ty0 = (b.x >> 16u) & 0xffffu;
  let tx1 = b.y & 0xffffu;
  let ty1 = (b.y >> 16u) & 0xffffu;
  let depth_bits = b.z;
  let prio_tag = b.w;
  let tiles_x = u32(obs.tile_cfg.x);
  // Tile-independent deterministic hash so any high-density star thinning has zero 16x16 tile seams!
  var h_id = (idx * 747796405u + 2891336453u);
  h_id = ((h_id >> ((h_id >> 28u) + 4u)) ^ h_id) * 277803737u;
  h_id = h_id ^ (h_id >> 22u);

  for (var ty: u32 = ty0; ty <= ty1; ty = ty + 1u) {
    let row_off = ty * tiles_x;
    for (var tx: u32 = tx0; tx <= tx1; tx = tx + 1u) {
      let t = row_off + tx;
      let cap = tile_caps[t];
      if (cap == 0u) {
        continue;
      }
      let pk = tile_counts[t];
      let macro_cnt = pk & 0xffffu;
      let star_cnt = pk >> 16u;

      if (prio_tag == 1u) {
        // Macro structural splats (bulge, arms, dust, H II, clusters) ALWAYS take priority over sub-pixel point stars!
        if (macro_cnt > cap) {
          if ((h_id % macro_cnt) >= cap) {
            continue;
          }
        }
      } else {
        if (cap <= macro_cnt) {
          continue;
        }
        let avail = cap - macro_cnt;
        if (star_cnt > avail) {
          // Leave 12.5% binomial headroom ONLY when tile overflows MAX_PRIMS_PER_TILE!
          let star_budget = (avail * 7u) >> 3u;
          if (star_budget == 0u || (h_id % star_cnt) >= star_budget) {
            continue;
          }
        }
      }
      let slot = atomicAdd(&tile_cursors[t], 1u);
      if (slot < cap) {
        tile_entries[tile_offsets[t] + slot] = vec2<u32>(depth_bits, idx);
      }
    }
  }
}
