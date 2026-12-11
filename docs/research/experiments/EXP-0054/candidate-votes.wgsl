
@group(0) @binding(0) var<storage, read_write> outcomes: array<u32>;
var<workgroup> sh_alive_votes: array<u32, 256>;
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
    sh_alive_votes[tid] = u32(pixel_alive);
    workgroupBarrier();
    if (tid == 0u) {
      sh_alive_flag = 0u;
      for (var lane = 0u; lane < 256u; lane += 4u) {
        let votes = sh_alive_votes[lane] | sh_alive_votes[lane + 1u] |
          sh_alive_votes[lane + 2u] | sh_alive_votes[lane + 3u];
        if (votes != 0u) {
          sh_alive_flag = 1u;
          break;
        }
      }
    }

    let outcome = workgroupUniformLoad(&sh_alive_flag);
    if (tid == 0u) {
      outcomes[group.x * 3u + trial] = outcome;
    }
    workgroupBarrier();
  }
}
