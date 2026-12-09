// #import ./splat-types.wgsl
// #import ../../rosse-core/rng.wgsl

// L0 -> L2 4-Ary Tetrahedral Splat Hierarchy GPU Compute Synthesizer.
// Reads parent splats from `all_splats[task.parent_global_index]` and writes 4 tetrahedral
// children into `all_splats[n_base + task.child_slot_base + j]`, rotating inside the parent's
// local quaternion frame R(q_p) and conserving multi-band luminosity and 3D centroid.

struct LodUniform {
  // x = seed, y = num_tasks, z = n_base, w = child_pool_capacity
  cfg: vec4<u32>,
  // x = eta_spread (0.58), y = f32(task_offset), zw = unused
  params: vec4<f32>,
}

struct SpawnTask {
  parent_global_index: u32,
  child_slot_base: u32,
  key32: u32,
  child_level: u32,
}

@group(0) @binding(0) var<uniform> u_lod: LodUniform;
@group(0) @binding(1) var<storage, read> spawn_queue: array<SpawnTask>;
@group(0) @binding(2) var<storage, read_write> all_splats: array<RadiativeSplat3D>;

const STREAM_PHOTO_LOD: u32 = 67u;

fn ortho_tet_offset(j: u32) -> vec3<f32> {
  if (j == 0u) { return vec3<f32>( 1.0,  1.0,  1.0) * 0.57735027; }
  if (j == 1u) { return vec3<f32>( 1.0, -1.0, -1.0) * 0.57735027; }
  if (j == 2u) { return vec3<f32>(-1.0,  1.0, -1.0) * 0.57735027; }
  return vec3<f32>(-1.0, -1.0,  1.0) * 0.57735027;
}

fn quat_to_mat3_lod(q_in: vec4<f32>) -> mat3x3<f32> {
  let q = normalize(q_in);
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z;
  let wx = w * x; let wy = w * y; let wz = w * z;
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
    vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
  );
}

fn inv_softplus_f32(y_in: f32) -> f32 {
  let y = max(y_in, 1e-6);
  if (y > 20.0) {
    return y;
  }
  return log(exp(y) - 1.0);
}

// Isolated child synthesis hook (analytical moment/flux-conserving split in S0; drop-in MLP later)
fn synthesize_child_splat(
  parent: RadiativeSplat3D,
  task: SpawnTask,
  j: u32,
  delta_gal: vec3<f32>,
  mean_shift: vec3<f32>,
  share: f32,
) -> RadiativeSplat3D {
  let eta = clamp(u_lod.params.x, 0.20, 0.80);
  let child_scale = parent.scale_dust.xyz * sqrt(1.0 - eta);
  let l_parent = softplus_f32(parent.spec_parent.x);
  let log_amp_child = inv_softplus_f32(l_parent * share);

  let pop_in = bitcast<u32>(parent.pos_pop.w);
  let lvl_bits = (min(task.child_level, 3u) & 3u) << 18u;
  let pop_child = (pop_in & ~((3u << 12u) | (3u << 18u))) | (2u << 12u) | lvl_bits;

  let u_hi = unpack2x16float(bitcast<u32>(parent.spec_parent.z));
  let tau_child = u_hi.x * (share / max(1.0 - eta, 0.20));
  let z_packed = select(
    parent.spec_parent.z,
    bitcast<f32>(pack2x16float(vec2<f32>(tau_child, min(u_hi.y * 1.12, 1.45)))),
    u_hi.x > 0.0 || u_hi.y > 0.0,
  );

  var out: RadiativeSplat3D;
  out.pos_pop = vec4<f32>(parent.pos_pop.xyz + (delta_gal - mean_shift), bitcast<f32>(pop_child));
  out.scale_dust = vec4<f32>(child_scale, parent.scale_dust.w);
  out.quat = parent.quat;
  out.spec_parent = vec4<f32>(
    log_amp_child,
    parent.spec_parent.y,
    z_packed,
    bitcast<f32>(task.key32 ^ (j * 2654435761u)),
  );
  return out;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ti = gid.x;
  if (ti >= u_lod.cfg.y) {
    return;
  }
  let task_offset = u32(u_lod.params.y);
  let task = spawn_queue[task_offset + ti];
  let parent = all_splats[task.parent_global_index];
  let seed = u_lod.cfg.x;
  let eta = clamp(u_lod.params.x, 0.20, 0.80);
  let sq_eta = sqrt(eta);

  let pop_u = bitcast<u32>(parent.pos_pop.w);
  let cls_id = pop_u & 0xffu;
  let comp = (pop_u >> 8u) & 0xfu;

  var c_var = 0.0;
  if (comp == 6u) {
    c_var = 0.85;
  } else if (comp == 4u || comp == 3u) {
    c_var = select(0.15, 0.40, cls_id == 1u);
  }

  var shares = vec4<f32>(1.0);
  for (var j: u32 = 0u; j < 4u; j = j + 1u) {
    shares[j] = 1.0 + c_var * (rand_f32(seed, STREAM_PHOTO_LOD, task.key32, 1u + j) - 0.5);
  }
  shares = shares / (shares.x + shares.y + shares.z + shares.w);

  let phi = 6.28318530718 * rand_f32(seed, STREAM_PHOTO_LOD, task.key32, 0u);
  let cp = cos(phi);
  let sp = sin(phi);
  let rq = quat_to_mat3_lod(parent.quat);

  var deltas: array<vec3<f32>, 4>;
  var mean_shift = vec3<f32>(0.0);
  for (var j: u32 = 0u; j < 4u; j = j + 1u) {
    let t = ortho_tet_offset(j);
    let d_loc = vec3<f32>(t.x * cp - t.y * sp, t.x * sp + t.y * cp, t.z) * parent.scale_dust.xyz * sq_eta;
    let d_gal = rq * d_loc;
    deltas[j] = d_gal;
    mean_shift += shares[j] * d_gal;
  }

  let n_base = u_lod.cfg.z;
  let cap = u_lod.cfg.w;
  for (var j: u32 = 0u; j < 4u; j = j + 1u) {
    let slot = (task.child_slot_base + j) % cap;
    all_splats[n_base + slot] = synthesize_child_splat(
      parent,
      task,
      j,
      deltas[j],
      mean_shift,
      shares[j],
    );
  }
}
