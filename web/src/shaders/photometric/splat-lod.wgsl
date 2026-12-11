// #import ./splat-types.wgsl
// #import ../../rosse-core/rng.wgsl

// L0 -> L4 four-child synthesis. The offsets have weighted mean zero and identity
// covariance before applying the parent's orientation and between-child variance.

struct LodUniform {
  // x = seed, y = num_tasks, z = n_base, w = child_pool_capacity
  cfg: vec4<u32>,
  // x = eta_spread (0.30), y = f32(task_offset), zw = unused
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

fn weighted_tet_offset(shares: vec4<f32>, j: u32) -> vec3<f32> {
  let left = shares.x + shares.y;
  let right = shares.z + shares.w;
  let is_left = j < 2u;
  let pair = select(right, left, is_left);
  let sign_in_pair = select(-1.0, 1.0, (j & 1u) == 0u);
  let inner = sign_in_pair * sqrt(0.5 * shares[j ^ 1u] / (shares[j] * pair));
  let between = select(-sqrt(left / right), sqrt(right / left), is_left);
  return vec3<f32>(between, inner, select(-inner, inner, is_left));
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
  let y = max(y_in, 1e-37);
  if (y > 20.0) {
    return y;
  }
  if (y < 0.01) {
    return log(y) + log(1.0 + y * (0.5 + y / 6.0));
  }
  return log(exp(y) - 1.0);
}

fn synthesize_child_splat(
  parent: RadiativeSplat3D,
  task: SpawnTask,
  j: u32,
  delta_gal: vec3<f32>,
  mean_shift: vec3<f32>,
  share: f32,
  scale_mult: vec3<f32>,
) -> RadiativeSplat3D {
  let pop_in = bitcast<u32>(parent.pos_pop.w);

  let p_sc = max(parent.scale_dust.xyz, vec3<f32>(1e-5));
  let child_scale = p_sc * scale_mult;
  // Exact projected optical-depth cross-section ratio (sx*sy*sz / s_min)_child / (sx*sy*sz / s_min)_parent
  let p_min = min(p_sc.x, min(p_sc.y, p_sc.z));
  let c_min = min(child_scale.x, min(child_scale.y, child_scale.z));
  let p_area = (p_sc.x * p_sc.y * p_sc.z) / max(p_min, 1e-6);
  let c_area = (child_scale.x * child_scale.y * child_scale.z) / max(c_min, 1e-6);
  let area_ratio = clamp(c_area / max(p_area, 1e-12), 0.25, 1.0);

  let l_parent = softplus_f32(parent.spec_parent.x);
  let log_amp_child = inv_softplus_f32(l_parent * share);

  let clvl = min(task.child_level, 7u);
  let lvl_lo = (clvl & 3u) << 18u;
  let lvl_hi = ((clvl >> 2u) & 1u) << 23u;
  let pop_child = (pop_in & ~((3u << 12u) | (3u << 18u) | (1u << 23u))) | (2u << 12u) | lvl_lo | lvl_hi;

  let u_hi = unpack2x16float(bitcast<u32>(parent.spec_parent.z));
  let tau_child = u_hi.x * (share / area_ratio);
  let z_packed = select(
    parent.spec_parent.z,
    bitcast<f32>(pack2x16float(vec2<f32>(tau_child, u_hi.y))),
    u_hi.x > 0.0,
  );

  var out: RadiativeSplat3D;
  out.pos_pop = vec4<f32>(parent.pos_pop.xyz + (delta_gal - mean_shift), bitcast<f32>(pop_child));
  out.scale_dust = vec4<f32>(child_scale, parent.scale_dust.w);
  out.quat = parent.quat;
  out.spec_parent = vec3<f32>(log_amp_child, parent.spec_parent.y, z_packed);
  out.seed_id = task.key32 ^ (j * 2654435761u);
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

  let pop_u = bitcast<u32>(parent.pos_pop.w);
  let cls_id = pop_u & 0xffu;
  let comp = (pop_u >> 8u) & 0xfu;
  let flags_in = (pop_u >> 14u) & 0x3ffffu;
  let arch = (flags_in >> 6u) & 7u;

  let eta_iso = clamp(u_lod.params.x, 0.14, 0.46);
  let eta_vec = select(
    vec3<f32>(eta_iso),
    vec3<f32>(0.42, 0.20, 0.20),
    arch == ARCHETYPE_FRACTAL_DUST,
  );
  let sq_eta = sqrt(eta_vec);
  let scale_mult = sqrt(vec3<f32>(1.0) - eta_vec);

  var c_var = 0.0;
  if (comp == 6u) {
    c_var = 0.65;
  } else if (comp == 4u || comp == 3u) {
    c_var = select(0.14, 0.34, cls_id == 1u);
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
    let t = weighted_tet_offset(shares, j);
    // Keep the anisotropic dust axes aligned with the parent cavity and dust lane.
    let rot_t = select(
      vec3<f32>(t.x * cp - t.y * sp, t.x * sp + t.y * cp, t.z),
      t,
      arch == ARCHETYPE_FRACTAL_DUST,
    );
    let d_loc = rot_t * parent.scale_dust.xyz * sq_eta;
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
      scale_mult,
    );
  }
}
