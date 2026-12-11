// Standalone routing for the exact-output scratch prototype. Run after the
// final allocator writes capacities and before either sort. The caller
// initializes header words [0,1,1,0, 0,1,1,0] and uses 0/16-byte indirect offsets.
struct RouterConfig {
  num_tiles: u32,
  reserved_word: u32,
  reserved: vec2<u32>,
}
struct JobBuffer {
  small_count: atomic<u32>,
  small_y: u32,
  small_z: u32,
  spare0: u32,
  large_count: atomic<u32>,
  large_y: u32,
  large_z: u32,
  spare1: u32,
  tile_ids: array<u32>,
}
@group(0) @binding(0) var<uniform> cfg: RouterConfig;
@group(0) @binding(1) var<storage, read> tile_caps: array<u32>;
@group(0) @binding(2) var<storage, read_write> jobs: JobBuffer;
@compute @workgroup_size(64)
fn route(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= cfg.num_tiles) { return; }
  if (tile_caps[id.x] <= 128u) {
    let j = atomicAdd(&jobs.small_count, 1u);
    jobs.tile_ids[j] = id.x;
  } else {
    let j = atomicAdd(&jobs.large_count, 1u);
    jobs.tile_ids[cfg.num_tiles - 1u - j] = id.x;
  }
}
