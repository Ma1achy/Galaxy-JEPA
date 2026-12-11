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
@group(0) @binding(0) var<storage, read> tiles: array<Tile>;
@group(0) @binding(2) var<storage, read_write> stock_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> telemetry: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> staged_words: array<u32>;
@group(0) @binding(5) var<storage, read_write> duplicate_flag: array<atomic<u32>>;

const SLOT_MASK: u32 = 0x7ffffu;
const PADDING: u32 = 0xffffffffu;
var<workgroup> sorted_words: array<u32, 4096>;

fn sort_network(n_pow2: u32, lane: u32) {
  let half_count = n_pow2 >> 1u;
  let chunks = (half_count + 255u) >> 8u;
  var k = 2u;
  while (k <= n_pow2) {
    var shift = k >> 1u;
    while (shift > 0u) {
      let low = shift - 1u;
      for (var p = 0u; p < chunks; p += 1u) {
        let pair = lane + p * 256u;
        if (pair < half_count) {
          let i = ((pair & ~low) << 1u) | (pair & low);
          let j = i + shift;
          let a = sorted_words[i];
          let b = sorted_words[j];
          let ascending = (i & k) == 0u;
          if ((a > b) == ascending) {
            sorted_words[i] = b;
            sorted_words[j] = a;
          }
        }
      }
      workgroupBarrier();
      shift >>= 1u;
    }
    k <<= 1u;
  }
}

@compute @workgroup_size(256)
fn validate_sort_commit(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let id = group.x;
  if (lane == 0u) {
    sorted_words[0] = 0u;
    if (id < arrayLength(&tiles) && telemetry[id].x == 4u) {
      let tile = tiles[id];
      var n_pow2 = 1u;
      while (n_pow2 < tile.capacity) {
        n_pow2 <<= 1u;
      }
      sorted_words[0] = tile.capacity;
      sorted_words[1] = tile.write_start;
      sorted_words[2] = n_pow2;
    }
  }
  let cap = workgroupUniformLoad(&sorted_words[0]);
  if (cap == 0u) {
    return;
  }
  let start = workgroupUniformLoad(&sorted_words[1]);
  let n_pow2 = workgroupUniformLoad(&sorted_words[2]);
  workgroupBarrier();

  // The slot-first permutation of each word is lossless, and the reserved
  // sentinel remains above every legitimate slot-first key.
  for (var i = lane; i < n_pow2; i += 256u) {
    if (i < cap) {
      let word = staged_words[start + i];
      sorted_words[i] = ((word & SLOT_MASK) << 13u) | (word >> 19u);
    } else {
      sorted_words[i] = PADDING;
    }
  }
  workgroupBarrier();
  sort_network(n_pow2, lane);
  for (var i = lane; i < cap; i += 256u) {
    if (i > 0u && (sorted_words[i - 1u] >> 13u) == (sorted_words[i] >> 13u)) {
      atomicOr(&duplicate_flag[id], 1u);
    }
  }
  storageBarrier();
  workgroupBarrier();
  if (lane == 0u) {
    sorted_words[0] = atomicLoad(&duplicate_flag[id]);
  }
  let duplicate = workgroupUniformLoad(&sorted_words[0]);
  if (duplicate != 0u) {
    if (lane == 0u) {
      telemetry[id] = vec4<u32>(2u, 16u, telemetry[id].z, cap);
    }
    return;
  }
  workgroupBarrier();

  // Produce the exact stock sorted depth/index representation in this
  // witness. Renderer integration could reuse its existing downstream sort.
  for (var i = lane; i < n_pow2; i += 256u) {
    if (i < cap) {
      sorted_words[i] = staged_words[start + i];
    } else {
      sorted_words[i] = PADDING;
    }
  }
  workgroupBarrier();
  sort_network(n_pow2, lane);
  for (var i = lane; i < cap; i += 256u) {
    stock_words[start + i] = sorted_words[i];
  }
  if (lane == 0u) {
    telemetry[id].x = 1u;
  }
}
