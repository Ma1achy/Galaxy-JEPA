// Diagnostic selector, fed by the production cull/prefix representation.
const TAIL_BINS: u32 = 32u;
const ALL_RANKS: u32 = 65536u;
const INVALID_ELECTION: u32 = 0xffffffffu;

@group(0) @binding(13) var<storage, read_write> tail_histograms: array<atomic<u32>>;
// Per tile pool: (rank range upper edge, budget, cutoff or winner, locally admitted).
@group(0) @binding(14) var<storage, read_write> tail_selection: array<vec4<u32>>;

fn tail_pool_index(tile: u32, bound: vec4<u32>) -> u32 {
  return 2u * tile + ((bound.w & 3u) - 1u);
}

fn tail_rank(bound: vec4<u32>) -> u32 {
  return (bound.z >> 13u) & 0xffffu;
}

fn tail_cap_one_key(bound: vec4<u32>, idx: u32) -> u32 {
  return pack_tile_entry(tail_rank(bound) >> 3u, idx);
}

fn tail_span(bound: vec4<u32>, ty: i32, tiles_x: i32) -> vec2<i32> {
  return conic_row_tile_span_i32(
    unpack_tile_i16(bound.x), unpack_tile_i16(bound.y), unpack_tile_i16(bound.x >> 16u),
    unpack_tile_i16(bound.y >> 16u), ty, tiles_x, bound.w,
  );
}

@compute @workgroup_size(64)
fn init_tail_selector(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= 2u * u32(obs.tile_cfg.z)) { return; }
  let tile = p / 2u;
  let cap = tile_caps[tile];
  let budgets = compute_tile_budgets(cap, tile_counts[2u * tile], tile_counts[2u * tile + 1u]);
  let budget = budgets[p % 2u];
  let requested = tile_counts[p];
  var upper = 0u;
  var cutoff = 0u;
  var retained = 0u;

  if (cap == 1u) {
    cutoff = INVALID_ELECTION;
  } else if (budget > 0u) {
    if (budget == requested) {
      cutoff = ALL_RANKS;
      retained = requested;
    } else {
      let margin = max(64u, budget / 8u);
      // budget <= 4096. The numerator plus the number of primitive slots fits u32.
      upper = min(ALL_RANKS, ((budget + margin) * ALL_RANKS + requested - 1u) / requested);
    }
  }

  tail_selection[p] = vec4<u32>(upper, budget, cutoff, retained);
  if (upper > 0u) {
    for (var bucket = 0u; bucket < TAIL_BINS; bucket += 1u) {
      atomicStore(&tail_histograms[p * TAIL_BINS + bucket], 0u);
    }
  } else if (cap == 1u && budget == 1u) {
    atomicStore(&tail_histograms[p * TAIL_BINS], INVALID_ELECTION);
  }
}

@compute @workgroup_size(64)
fn count_tail_ranks(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = fixture_invocations[gid.x];
  if (idx >= obs.counts_pad.x) { return; }
  let bound = tile_bounds[idx];
  if ((bound.w & 3u) == 0u) { return; }
  let tiles_x = i32(obs.tile_cfg.x);
  let min_y = max(unpack_tile_i16(bound.x >> 16u), 0);
  let max_y = min(unpack_tile_i16(bound.y >> 16u), i32(obs.tile_cfg.y) - 1);
  let q = tail_rank(bound);
  for (var ty = min_y; ty <= max_y; ty += 1) {
    let span = tail_span(bound, ty, tiles_x);
    for (var tx = span.x; tx <= span.y; tx += 1) {
      let tile = u32(ty * tiles_x + tx);
      let p = tail_pool_index(tile, bound);
      let selection = tail_selection[p];
      if (q < selection.x) {
        let bucket = q * TAIL_BINS / selection.x;
        atomicAdd(&tail_histograms[p * TAIL_BINS + bucket], 1u);
      } else if (tile_caps[tile] == 1u && selection.y == 1u) {
        atomicMin(&tail_histograms[p * TAIL_BINS], tail_cap_one_key(bound, idx));
      }
    }
  }
}

@compute @workgroup_size(64)
fn resolve_tail_cutoff(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= 2u * u32(obs.tile_cfg.z)) { return; }
  var selection = tail_selection[p];
  let upper = selection.x;
  let keep_budget = selection.y;
  if (upper > 0u) {
    var retained = 0u;
    var cutoff = upper;
    for (var bucket = 0u; bucket < TAIL_BINS; bucket += 1u) {
      let n = atomicLoad(&tail_histograms[p * TAIL_BINS + bucket]);
      if (n > keep_budget - retained) {
        // Invert bucket=floor(rank*TAIL_BINS/upper) exactly.
        cutoff = (bucket * upper + TAIL_BINS - 1u) / TAIL_BINS;
        break;
      }
      retained += n;
    }
    selection.z = cutoff;
    selection.w = retained;
    tail_selection[p] = selection;
  } else if (tile_caps[p / 2u] == 1u && keep_budget == 1u) {
    selection.z = atomicLoad(&tail_histograms[p * TAIL_BINS]);
    selection.w = select(0u, 1u, selection.z != INVALID_ELECTION);
    tail_selection[p] = selection;
  }
}

@compute @workgroup_size(64)
fn scatter_tail_coherent(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = fixture_invocations[gid.x];
  if (idx >= obs.counts_pad.x) { return; }
  let bound = tile_bounds[idx];
  if ((bound.w & 3u) == 0u) { return; }
  let tiles_x = i32(obs.tile_cfg.x);
  let min_y = max(unpack_tile_i16(bound.x >> 16u), 0);
  let max_y = min(unpack_tile_i16(bound.y >> 16u), i32(obs.tile_cfg.y) - 1);
  let q = tail_rank(bound);
  let winner_key = tail_cap_one_key(bound, idx);

  for (var ty = min_y; ty <= max_y; ty += 1) {
    let span = tail_span(bound, ty, tiles_x);
    for (var tx = span.x; tx <= span.y; tx += 1) {
      let tile = u32(ty * tiles_x + tx);
      let cap = tile_caps[tile];
      let cut = tail_selection[tail_pool_index(tile, bound)].z;
      let admitted = select(q < cut, winner_key == cut, cap == 1u);
      if (cap == 0u || !admitted) { return; }
    }
  }

  let packed = pack_tile_entry(bound.z & 0x1fffu, idx);
  for (var ty = min_y; ty <= max_y; ty += 1) {
    let span = tail_span(bound, ty, tiles_x);
    for (var tx = span.x; tx <= span.y; tx += 1) {
      let tile = u32(ty * tiles_x + tx);
      let slot = atomicAdd(&tile_cursors[tile], 1u);
      if (slot < tile_caps[tile]) {
        tile_entries[tile_offsets[tile] + slot] = packed;
      }
    }
  }
}
