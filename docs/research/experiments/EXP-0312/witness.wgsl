// Private ABI, substituted in place of the two stock writable bindings.
struct WitnessPlan {
  grid: vec4<u32>, // width, height, selected tiles, selected rays
  limits: vec4<u32>, // event rows, active source slots, zero, zero
  tiles: array<vec4<u32>, 26>, // per tile: xy + ray range; native offset + retained count
  rays: array<vec4<u32>, 108>, // local linear lane, event first, event length, zero
};

struct WitnessEvent {
  header: vec4<u32>, // state bits, support coordinate, support bound, delta tau
  emitted: vec4<f32>, // premultiplier source RGB, T_before.r
  local: vec4<f32>, // after local self treatment RGB, T_before.g
  arrived: vec4<f32>, // actual term at accumulation, T_before.b
};

@group(0) @binding(12) var<uniform> witness: WitnessPlan;
var<workgroup> witness_valid: u32;

const WITNESS_NONE: u32 = 0xffffffffu;
const WITNESS_POINT_REJECT: u32 = 1u;
const WITNESS_AABB_REJECT: u32 = 2u;
const WITNESS_Q_REJECT: u32 = 3u;
const WITNESS_FAST_REJECT: u32 = 4u;
const WITNESS_VOLUME_REJECT: u32 = 5u;
const WITNESS_POINT: u32 = 6u;
const WITNESS_FAST: u32 = 7u;
const WITNESS_VOLUME: u32 = 8u;
const WITNESS_GENERIC: u32 = 9u;
const WITNESS_CLUSTER_REJECT: u32 = 10u;
const WITNESS_CLEAR_GATE: u32 = 16u;

fn validate_witness() -> bool {
  let w = witness.grid.x;
  let h = witness.grid.y;
  let groups = witness.grid.z;
  let rays = witness.grid.w;
  let event_count = witness.limits.x;
  let slots = witness.limits.y;
  if (w != h || (w != 448u && w != 1344u) ||
      obs.screen_cfg.x != f32(w) || obs.screen_cfg.y != f32(h) ||
      obs.screen_cfg.z != 0.0 || obs.reserved0.x != 0.0 ||
      obs.counts_pad.x != slots || obs.counts_pad.z != 2u || obs.counts_pad.w != 1u ||
      !(obs.flux_cfg.w > 0.5) || !(u_vol.cfg0.x >= 0.0 && u_vol.cfg0.x <= 0.001) ||
      groups == 0u || groups > 13u || rays == 0u || rays > 108u ||
      event_count == 0u || event_count > 95736u || slots == 0u || slots > 524288u ||
      witness.limits.z != 0u || witness.limits.w != 0u ||
      arrayLength(&fg_emission) != 2u*rays ||
      arrayLength(&fg_trans) != event_count ||
      arrayLength(&proj_prims) < slots) {
    return false;
  }
  let across = w / 16u;
  let tile_total = across * across;
  if (obs.tile_cfg.x != f32(across) || obs.tile_cfg.y != f32(across) ||
      obs.tile_cfg.z != f32(tile_total) ||
      arrayLength(&tile_offsets) < tile_total || arrayLength(&tile_caps) < tile_total ||
      arrayLength(&tile_counts_ro) < tile_total*2u) {
    return false;
  }

  var last_tile = WITNESS_NONE;
  var last_arena_end = 0u;
  var ray_cursor = 0u;
  var event_cursor = 0u;
  for (var g=0u; g<groups; g++) {
    let descriptor = witness.tiles[g*2u];
    let span = witness.tiles[g*2u+1u];
    if (descriptor.x >= across || descriptor.y >= across || descriptor.z != ray_cursor ||
        descriptor.w == 0u || descriptor.w > rays-ray_cursor || span.y == 0u ||
        span.y > 4096u || span.z != 0u || span.w != 0u) {
      return false;
    }
    let tile = descriptor.y * across + descriptor.x;
    if (last_tile != WITNESS_NONE && tile <= last_tile) {
      return false;
    }
    last_tile = tile;
    let packed = tile_caps[tile];
    let cap = packed & TILE_CAPACITY_MASK;
    let capacity_words = arrayLength(&tile_entries);
    let raw_multi = tile_counts_ro[2u*tile];
    let raw_single = tile_counts_ro[2u*tile+1u];
    if (raw_multi > slots || raw_single > slots || span.x != tile_offsets[tile] ||
        span.y != packed >> TILE_CAPACITY_BITS || span.y != raw_multi+raw_single ||
        cap > 4096u || span.y > cap || span.x > capacity_words || span.x < last_arena_end ||
        cap > capacity_words-span.x ||
        (tile+1u < tile_total && (span.x+cap > tile_offsets[tile+1u])) ||
        any(compute_tile_budgets(cap, raw_multi, raw_single) != vec2<u32>(raw_multi, raw_single))) {
      return false;
    }
    last_arena_end = span.x+cap;
    // Still read native arena only. A whole-plan gate prevents any workgroup from
    // tracing a malformed active slot and prevents conflicting output ranges.
    var previous = WITNESS_NONE;
    for (var k=0u; k<span.y; k++) {
      let entry = tile_entries[span.x+k];
      if ((entry & TILE_PRIM_INDEX_MASK) >= slots ||
          (entry >> TILE_PRIM_INDEX_BITS) > 8190u ||
          (previous != WITNESS_NONE && entry <= previous)) {
        return false;
      }
      previous = entry;
    }

    var previous_lane = WITNESS_NONE;
    for (var i=0u; i<descriptor.w; i++) {
      let ray_desc = witness.rays[ray_cursor];
      if (ray_desc.x >= 256u || (previous_lane != WITNESS_NONE && ray_desc.x <= previous_lane) ||
          ray_desc.y != event_cursor || ray_desc.z != span.y || ray_desc.w != 0u ||
          span.y > event_count-event_cursor) {
        return false;
      }
      previous_lane = ray_desc.x;
      ray_cursor += 1u;
      event_cursor += span.y;
    }
  }
  return ray_cursor == rays && event_cursor == event_count;
}

fn witness_event(
  ray_index: u32, rank: u32, state: u32, q_value: f32, bound: f32, dtau: f32,
  source: vec3<f32>, interior: vec3<f32>, delivered: vec3<f32>, incoming: vec3<f32>,
) {
  if (ray_index == WITNESS_NONE) {
    return;
  }
  let ray_desc = witness.rays[ray_index];
  if (rank >= ray_desc.z) {
    return;
  }
  fg_trans[ray_desc.y+rank] = WitnessEvent(
    vec4<u32>(state, bitcast<u32>(q_value), bitcast<u32>(bound), bitcast<u32>(dtau)),
    vec4<f32>(source, incoming.x), vec4<f32>(interior, incoming.y), vec4<f32>(delivered, incoming.z),
  );
}

fn witness_reject(ray_index: u32, rank: u32, state: u32, q_value: f32, bound: f32, incoming: vec3<f32>) {
  witness_event(ray_index, rank, state, q_value, bound, 0.0,
    vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), incoming);
}
