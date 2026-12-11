
@group(0) @binding(0) var<storage, read_write> outcomes: array<u32>;
var<workgroup> sh_any_alive: atomic<u32>;
var<workgroup> sh_alive_flag: u32;

@compute @workgroup_size(16,16,1)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  for (var trial = 0u; trial < 3u; trial++) {
    let pixel_alive = (group.x == 1u && trial < 2u) ||
      (group.x == 2u && tid == 255u && trial != 1u) ||
      (group.x == 3u && tid == 137u && trial == 1u) ||
      (group.x == 4u && tid < 128u && trial == 0u) ||
      (group.x == 5u && tid >= 128u && trial == 2u) ||
      (group.x == 6u && tid == 0u && trial == 2u) ||
      (group.x == 7u && tid % 7u == 0u && trial == 0u);
    if (pixel_alive) {
      atomicStore(&sh_any_alive, 1u);
    }
    workgroupBarrier();
    if (tid == 0u) {
      sh_alive_flag = atomicExchange(&sh_any_alive, 0u);
    }

    let outcome = workgroupUniformLoad(&sh_alive_flag);
    if (tid == 0u) {
      outcomes[group.x * 3u + trial] = outcome;
    }
    workgroupBarrier();
  }
}
