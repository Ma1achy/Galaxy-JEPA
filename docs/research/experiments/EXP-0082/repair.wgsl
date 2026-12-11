struct Tile {
  record_start: u32,
  n_records: u32,
  cursor: u32,
  capacity: u32,
  raw_multi: u32,
  raw_single: u32,
  write_start: u32,
  reserved: u32,
}

struct Record {
  rank: u32,
  sample_id: u32,
  slot: u32,
  pool: u32,
  depth: u32,
}

struct Cut {
  digits: array<u32, 9>,
  wanted: u32,
  remaining: u32,
  mode: u32,
}

// Cut states: 0 unresolved, 1 accept whole pool, 2 accept none, 3 resolved prefix.
@group(0) @binding(0) var<storage, read> tiles: array<Tile>;
@group(0) @binding(1) var<storage, read> records: array<Record>;
@group(0) @binding(2) var<storage, read_write> stock_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> telemetry: array<vec4<u32>>;

const TEST_MAX_CAP: u32 = 128u;
const SLOT_MASK: u32 = 0x7ffffu;
const N_DIGITS: u32 = 9u;
const SINGLE_LIMIT: u32 = 1024u;

var<workgroup> histogram: array<atomic<u32>, 512>;
var<workgroup> cut: array<Cut, 2>;
var<workgroup> choices: array<u32, 128>;
var<workgroup> choice_count: atomic<u32>;
var<workgroup> invalid: atomic<u32>;
var<workgroup> stop_rounds: u32;
var<workgroup> ready: u32;
var<workgroup> depth_sweeps: u32;
var<workgroup> route: u32;
var<workgroup> tile_uniform: Tile;

fn key_byte(r: Record, digit: u32) -> u32 {
  if (digit < 2u) {
    return (r.rank >> ((1u - digit) * 8u)) & 255u;
  }
  if (digit < 6u) {
    return (r.sample_id >> ((5u - digit) * 8u)) & 255u;
  }
  return (r.slot >> ((8u - digit) * 8u)) & 255u;
}

fn shares_prefix(r: Record, digit: u32) -> bool {
  for (var j = 0u; j < digit; j += 1u) {
    if (key_byte(r, j) != cut[r.pool].digits[j]) {
      return false;
    }
  }
  return true;
}

fn passes_cut(r: Record) -> bool {
  switch cut[r.pool].mode {
    case 1u: { return true; }
    case 3u: {
      for (var j = 0u; j < N_DIGITS; j += 1u) {
        let byte = key_byte(r, j);
        let threshold = cut[r.pool].digits[j];
        if (byte != threshold) {
          return byte < threshold;
        }
      }
      return true;
    }
    default: { return false; }
  }
}

fn allocate_cut(pool: u32, quota: u32, n: u32) {
  cut[pool].wanted = quota;
  cut[pool].remaining = quota;
  cut[pool].mode = select(select(0u, 1u, quota == n), 2u, quota == 0u);
}

fn close_histogram(pool: u32, digit: u32) {
  if (cut[pool].mode != 0u) {
    return;
  }
  var left = cut[pool].remaining;
  for (var b = 0u; b < 256u; b += 1u) {
    let n = atomicLoad(&histogram[pool * 256u + b]);
    if (left <= n) {
      cut[pool].digits[digit] = b;
      cut[pool].remaining = left;
      if (left == n) {
        for (var j = digit + 1u; j < N_DIGITS; j += 1u) {
          cut[pool].digits[j] = 255u;
        }
        cut[pool].mode = 3u;
      }
      return;
    }
    left -= n;
  }
  atomicOr(&invalid, 4u);
}

@compute @workgroup_size(64)
fn repair(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let id = wg.x;
  if (lane == 0u) {
    route = 4u;
    if (id < arrayLength(&tiles)) {
      let descriptor = tiles[id];
      tile_uniform = descriptor;
      let record_length = arrayLength(&records);
      let output_length = arrayLength(&stock_words);
      let valid_range = descriptor.record_start <= record_length &&
        descriptor.n_records <= record_length - min(descriptor.record_start, record_length);
      let valid_dst = descriptor.write_start <= output_length &&
        descriptor.capacity <= output_length - min(descriptor.write_start, output_length);
      route = 1u;
      if (descriptor.cursor <= descriptor.capacity) {
        route = 0u;
      } else if (descriptor.capacity > TEST_MAX_CAP) {
        route = 3u;
      } else if (!valid_range || !valid_dst || descriptor.capacity == 0u || descriptor.n_records != descriptor.cursor) {
        route = 2u;
      }
    }
  }
  let kind = workgroupUniformLoad(&route);
  if (kind != 1u) {
    if (lane == 0u && kind != 4u) {
      telemetry[id] = vec4<u32>(kind, u32(kind == 2u), 0u, 0u);
    }
    return;
  }
  let tile = workgroupUniformLoad(&tile_uniform);

  for (var digit = 0u; digit < N_DIGITS; digit += 1u) {
    for (var bin = lane; bin < 512u; bin += 64u) {
      atomicStore(&histogram[bin], 0u);
    }
    workgroupBarrier();

    for (var n = lane; n < tile.n_records; n += 64u) {
      let r = records[tile.record_start + n];
      if (r.pool > 1u || r.rank > 65535u || r.slot > SLOT_MASK || r.depth > 8191u) {
        atomicOr(&invalid, 2u);
        continue;
      }
      if (cut[r.pool].mode == 0u && shares_prefix(r, digit)) {
        atomicAdd(&histogram[r.pool * 256u + key_byte(r, digit)], 1u);
      }
    }
    workgroupBarrier();

    if (lane == 0u) {
      depth_sweeps = digit + 1u;
      if (digit == 0u) {
        var n0 = 0u;
        var n1 = 0u;
        for (var i = 0u; i < 256u; i += 1u) {
          n0 += atomicLoad(&histogram[i]);
          n1 += atomicLoad(&histogram[256u + i]);
        }
        if (n0 > tile.raw_multi || n1 > tile.raw_single || n0 + n1 != tile.cursor) {
          atomicOr(&invalid, 2u);
        }
        if (atomicLoad(&invalid) == 0u) {
          let m_reserved = min(tile.raw_single, min(SINGLE_LIMIT, tile.capacity >> 1u));
          let m_stock = min(tile.raw_multi, tile.capacity - m_reserved);
          let s_stock = min(tile.raw_single, min(tile.capacity - m_stock, SINGLE_LIMIT));
          let minimum_s = tile.capacity - min(tile.capacity, n0);
          let maximum_s = min(tile.capacity, n1);
          let quota_s = clamp(s_stock, minimum_s, maximum_s);
          allocate_cut(0u, tile.capacity - quota_s, n0);
          allocate_cut(1u, quota_s, n1);
        }
      }
      if (atomicLoad(&invalid) == 0u) {
        close_histogram(0u, digit);
        close_histogram(1u, digit);
      }
      stop_rounds = u32(atomicLoad(&invalid) != 0u || (cut[0].mode != 0u && cut[1].mode != 0u));
    }
    if (workgroupUniformLoad(&stop_rounds) != 0u) {
      break;
    }
  }

  if (lane == 0u) {
    if (cut[0].mode == 0u || cut[1].mode == 0u) {
      atomicOr(&invalid, 4u);
    }
    ready = u32(atomicLoad(&invalid) == 0u);
  }
  if (workgroupUniformLoad(&ready) == 0u) {
    if (lane == 0u) {
      telemetry[id] = vec4<u32>(2u, atomicLoad(&invalid), depth_sweeps, 0u);
    }
    return;
  }

  // Stage the selected words before verification. No global stock writes yet.
  for (var n = lane; n < tile.n_records; n += 64u) {
    let r = records[tile.record_start + n];
    if (passes_cut(r)) {
      let dst = atomicAdd(&choice_count, 1u);
      if (dst < tile.capacity) {
        choices[dst] = (min(r.depth, 8190u) << 19u) | r.slot;
      }
    }
  }
  workgroupBarrier();
  if (lane == 0u && atomicLoad(&choice_count) != tile.capacity) {
    atomicOr(&invalid, 8u);
  }

  // The deliberately small witness verifies physical-slot uniqueness.
  for (var i = lane; i < min(tile.capacity, atomicLoad(&choice_count)); i += 64u) {
    for (var j = 0u; j < i; j += 1u) {
      if ((choices[i] & SLOT_MASK) == (choices[j] & SLOT_MASK)) {
        atomicOr(&invalid, 16u);
      }
    }
  }
  workgroupBarrier();
  if (lane == 0u) {
    ready = u32(atomicLoad(&invalid) == 0u);
  }
  if (workgroupUniformLoad(&ready) == 0u) {
    if (lane == 0u) {
      telemetry[id] = vec4<u32>(2u, atomicLoad(&invalid), depth_sweeps, atomicLoad(&choice_count));
    }
    return;
  }

  for (var i = lane; i < tile.capacity; i += 64u) {
    stock_words[tile.write_start + i] = choices[i];
  }
  if (lane == 0u) {
    telemetry[id] = vec4<u32>(1u, cut[0].wanted, depth_sweeps, cut[1].wanted);
  }
}
