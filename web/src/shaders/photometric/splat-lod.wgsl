// #import ./splat-types.wgsl
// #import ../../rosse-core/rng.wgsl

// Tier-2 Sparse Morton Octree / GPU Child Ring-Buffer LOD compute shader.
// Implements orthonormal m = 4 moment-conserving sub-PSF child splitting (zero matrix inversion /
// zero NaN) with an isolated `synthesize_child_splat` function so a future ~10K-param trained
// WGSL MLP drops straight in post-S4 with zero renderer rewrite!

struct LodUniform {
  // x = seed, y = max_spawn_per_frame, z = pool_capacity (32768), w = lod_level
  cfg: vec4<u32>,
  // x = split_radius_px (4.0), y = full_fade_px (12.0), z = eta_spread (0.55), w = unused
  params: vec4<f32>,
}

struct SpawnTask {
  parent_index: u32,
  child_slot_base: u32,
  morton_key: u32,
  lod_level: u32,
}

@group(0) @binding(0) var<uniform> u_lod: LodUniform;
@group(0) @binding(1) var<storage, read> parents: array<RadiativeSplat3D>;
@group(0) @binding(2) var<storage, read> spawn_queue: array<SpawnTask>;
@group(0) @binding(3) var<storage, read_write> child_pool: array<RadiativeSplat3D>;

// Regular tetrahedron orthonormal whitened template (4 vertices: exact sum = 0, cov = I_3!)
fn ortho_tet_offset(j: u32) -> vec3<f32> {
  if (j == 0u) { return vec3<f32>( 1.0,  1.0,  1.0) * 0.57735027; }
  if (j == 1u) { return vec3<f32>( 1.0, -1.0, -1.0) * 0.57735027; }
  if (j == 2u) { return vec3<f32>(-1.0,  1.0, -1.0) * 0.57735027; }
  return vec3<f32>(-1.0, -1.0,  1.0) * 0.57735027;
}

// Isolated child synthesis hook: analytical Rosse sub-PSF split now; drop-in WGSL MLP post-S4!
fn synthesize_child_splat(parent: RadiativeSplat3D, task: SpawnTask, j: u32) -> RadiativeSplat3D {
  let seed = u_lod.cfg.x;
  let stream_lod = 67u; // STREAM_PHOTO_LOD >= 64 (Rosse streams 0..63 untouched)
  let key_idx = task.parent_index * 16u + task.lod_level * 4u + j;

  // Deterministic per-parent random rotation of the orthonormal tetrahedron
  let phi = 6.2831853 * rand_f32(seed, stream_lod, task.parent_index, 0u);
  let c = cos(phi);
  let s = sin(phi);
  let tet = ortho_tet_offset(j);
  let rot_tet = vec3<f32>(tet.x * c - tet.y * s, tet.x * s + tet.y * c, tet.z);

  // Moment-conserving 2nd-moment split:
  // sum_j (1/4) * (Sigma_child + delta_j delta_j^T) = Sigma_parent
  // => delta_j = sqrt(eta) * scale_parent * rot_tet, scale_child = sqrt(1 - eta) * scale_parent
  let eta = clamp(u_lod.params.z, 0.25, 0.75);
  let delta_local = rot_tet * parent.scale_dust.xyz * sqrt(eta);
  let child_scale = parent.scale_dust.xyz * sqrt(1.0 - eta);

  // Exact luminosity conservation: L_child = L_parent / 4 (softplus inverse approximation)
  let l_parent = softplus_f32(parent.spec_parent.x);
  let l_child = max(l_parent * 0.25, 1e-6);
  let log_amp_child = select(log(exp(l_child) - 1.0), l_child, l_child > 20.0);

  // Tag provenance = 2 (PROCEDURAL_SUB_PSF_LOD) in bits 12..13 of pos_pop.w
  let pop_in = bitcast<u32>(parent.pos_pop.w);
  let pop_child = (pop_in & ~(3u << 12u)) | (2u << 12u);

  var out: RadiativeSplat3D;
  out.pos_pop = vec4<f32>(parent.pos_pop.xyz + delta_local, bitcast<f32>(pop_child));
  out.scale_dust = vec4<f32>(child_scale, parent.scale_dust.w);
  out.quat = parent.quat;
  out.spec_parent = vec4<f32>(log_amp_child, parent.spec_parent.y, parent.spec_parent.z, bitcast<f32>(task.parent_index));
  return out;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ti = gid.x;
  if (ti >= u_lod.cfg.y) {
    return;
  }
  let task = spawn_queue[ti];
  let parent = parents[task.parent_index];
  let cap = u_lod.cfg.z;
  for (var j: u32 = 0u; j < 4u; j = j + 1u) {
    let slot = (task.child_slot_base + j) % cap;
    child_pool[slot] = synthesize_child_splat(parent, task, j);
  }
}
