// Scratch ABI witness. No compute entry point or production shader wiring.
struct PrefixReadResult {
  tau: f32,
  state: u32, // 0 resident, 1 proven transparent, 2 exact list, 3 unsupported query
  owner_offset: u32,
  owner_count: u32,
}
@group(0) @binding(0) var<storage, read> tile_directory: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> rank_words: array<u32>;
@group(0) @binding(2) var<storage, read> depth_knots: array<f32>;
@group(0) @binding(3) var<storage, read> tau_words: array<u32>;

fn decode_rank_word(index: u32, tile_base: u32) -> u32 {
  let packed = rank_words[tile_base + (index >> 1u)];
  return (packed >> ((index & 1u) * 16u)) & 0xffffu;
}

fn decode_tau_pair(sample_idx: u32, value_offset_bytes: u32, use_half: bool) -> vec2<f32> {
  if (use_half) {
    let addr = value_offset_bytes / 2u + sample_idx;
    let pair = unpack2x16float(tau_words[addr >> 1u]);
    if ((addr & 1u) == 0u) { return pair; }
    let next_pair = unpack2x16float(tau_words[(addr >> 1u) + 1u]);
    return vec2<f32>(pair.y, next_pair.x);
  }
  let at = value_offset_bytes / 4u + sample_idx;
  return vec2<f32>(bitcast<f32>(tau_words[at]), bitcast<f32>(tau_words[at + 1u]));
}

fn node_z(i: u32, adaptive: bool, depth_base: u32, uniform_low: f32, uniform_step: f32) -> f32 {
  if (adaptive) { return depth_knots[depth_base + i]; }
  return uniform_low + uniform_step * f32(i);
}

fn lookup_prefix(
  tile: u32, local_x: u32, local_y: u32, oriented_z: f32,
  adaptive: bool, uniform_low: f32, uniform_step: f32,
) -> PrefixReadResult {
  if (tile >= arrayLength(&tile_directory) || local_x >= 16u || local_y >= 16u) {
    return PrefixReadResult(0.0, 3u, 0u, 0u);
  }
  let meta = tile_directory[tile];
  let resident = (meta.w & 0x10000000u) != 0u;
  let two = (meta.w & 0x20000000u) != 0u;
  let second_count = (meta.w >> 9u) & 0x1ffu;
  if (!resident) {
    if (two) { return PrefixReadResult(0.0, 2u, meta.y / 4u, second_count); }
    return PrefixReadResult(0.0, 1u, 0u, 0u);
  }
  let rank_base = meta.x / 4u;
  let mask = decode_rank_word(local_y, rank_base);
  if ((mask & (1u << local_x)) == 0u || second_count < 2u) {
    return PrefixReadResult(0.0, 3u, 0u, 0u);
  }
  let ray = decode_rank_word(16u + local_y, rank_base) + countOneBits(mask & ((1u << local_x) - 1u));
  let depth_base = meta.y / 4u;
  let first = node_z(0u, adaptive, depth_base, uniform_low, uniform_step);
  let last = node_z(second_count-1u, adaptive, depth_base, uniform_low, uniform_step);
  if (oriented_z < first || oriented_z > last) {
    return PrefixReadResult(0.0, 3u, 0u, 0u);
  }
  var j = 0u;
  if (adaptive) {
    var lo = 0u;
    var hi = second_count - 1u;
    while (lo + 1u < hi) {
      let mid = (lo + hi) >> 1u;
      if (node_z(mid, true, depth_base, uniform_low, uniform_step) <= oriented_z) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    j = lo;
  } else {
    j = min(u32(floor((oriented_z-uniform_low)/uniform_step)), second_count-2u);
    if (oriented_z > node_z(j+1u, false, depth_base, uniform_low, uniform_step)) {
      j = min(j+1u, second_count-2u);
    }
    if (j > 0u && oriented_z < node_z(j, false, depth_base, uniform_low, uniform_step)) {
      j -= 1u;
    }
  }
  let z0 = node_z(j, adaptive, depth_base, uniform_low, uniform_step);
  let z1 = node_z(j+1u, adaptive, depth_base, uniform_low, uniform_step);
  let at = ray * second_count + j;
  let endpoints = decode_tau_pair(at, meta.z, two);
  let v0 = endpoints.x;
  let v1 = endpoints.y;
  let f = clamp((oriented_z-z0)/(z1-z0), 0.0, 1.0);
  return PrefixReadResult(clamp(v0 + f * (v1-v0), v0, v1), 0u, 0u, 0u);
}
