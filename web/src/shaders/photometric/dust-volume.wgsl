// Core-WebGPU 1 MB 3D Dust Volume Builder (128 x 128 x 8 rgba16float storage_3d).
// Packs 4 consecutive Z slices into RGBA channels of each voxel so r16float STORAGE_BINDING
// (optional texture-formats-tier1) is NEVER required!

struct DustBuildUniform {
  // x = tau_face_on, y = h_r_dust, z = h_z_dust, w = arm_strength
  p0: vec4<f32>,
  // x = arms (f32), y = pitch_deg, z = bar, w = bar_len
  p1: vec4<f32>,
  // x = bar_angle_rad, y = clumpiness, z = scaffold_only (0|1), w = unused
  p2: vec4<f32>,
  // x = bounds_xy, y = bounds_z, z = nx, w = nz (32 -> 8 rgba slices)
  dims: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_dust: DustBuildUniform;
@group(0) @binding(1) var dust_tex: texture_storage_3d<rgba16float, write>;

fn eval_dust_density(pos: vec3<f32>) -> f32 {
  let tau_face = u_dust.p0.x;
  if (tau_face <= 0.0) {
    return 0.0;
  }
  let hr = max(u_dust.p0.y, 0.25);
  let hz = max(u_dust.p0.z, 0.02);
  let arm_str = u_dust.p0.w;
  let arms = u_dust.p1.x;
  let pitch_rad = radians(clamp(u_dust.p1.y, 4.0, 65.0));
  let bar = u_dust.p1.z;
  let bar_len = u_dust.p1.w;
  let bar_ang = u_dust.p2.x;
  let clump = u_dust.p2.y;
  let scaffold_only = u_dust.p2.z > 0.5;

  let r = sqrt(pos.x * pos.x + pos.y * pos.y + 1e-6);
  let theta = atan2(pos.y, pos.x);
  let rho0 = tau_face / (2.0 * hz);

  let outer_taper = 1.0 / (1.0 + exp(-(3.8 - r) * 3.0));
  var rho = rho0 * exp(-r / hr) * exp(-abs(pos.z) / hz) * outer_taper;

  // Concave-side spiral dust shock lanes
  if (arms > 0.5 && arm_str > 0.0) {
    let cot_p = 1.0 / tan(pitch_rad);
    let r_safe = max(r, 0.25);
    let phase = arms * (theta - cot_p * log(r_safe) - 0.18);
    let wave = 0.5 * (1.0 + cos(phase));
    let ridge = wave * wave * wave * wave;
    let rg = (1.0 / (1.0 + exp(-(r - 0.35) * 6.0))) * (1.0 / (1.0 + exp(-(3.4 - r) * 2.5)));
    let lz = exp(-abs(pos.z) / (0.65 * hz));
    rho += (1.35 * arm_str * rho0) * ridge * rg * lz * exp(-r / (1.15 * hr));
  }

  // Leading-edge bar dust lanes
  if (bar > 0.15 && bar_len > 0.2) {
    let cb = cos(bar_ang);
    let sb = sin(bar_ang);
    let xb = pos.x * cb + pos.y * sb;
    let yb = -pos.x * sb + pos.y * cb;
    let along = (1.0 / (1.0 + exp(-(bar_len - abs(xb)) * 8.0))) * (1.0 / (1.0 + exp(-(abs(xb) - 0.12) * 12.0)));
    let sgn = select(-1.0, 1.0, xb >= 0.0);
    let y_off = 0.11 * bar_len * sgn;
    let w_lane = max(0.055 * bar_len, 0.03);
    let across = exp(-0.5 * pow((yb - y_off) / w_lane, 2.0));
    let bz = exp(-abs(pos.z) / (0.6 * hz));
    rho += (0.9 * bar * rho0) * along * across * bz;
  }

  if (!scaffold_only && clump > 0.0) {
    let m = 0.5 * sin(4.7 * pos.x + 2.3 * pos.y + 9.0 * pos.z) * cos(3.9 * pos.y - 5.1 * pos.x - 7.0 * pos.z)
          + 0.35 * sin(9.3 * pos.x - 8.1 * pos.y);
    rho *= clamp(1.0 + clump * m, 0.25, 2.2);
  }

  return max(rho, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(u_dust.dims.z);
  let nz = u32(u_dust.dims.w);
  let nz_packed = nz / 4u;
  if (gid.x >= nx || gid.y >= nx || gid.z >= nz_packed) {
    return;
  }

  let bxy = u_dust.dims.x;
  let bz = u_dust.dims.y;
  let fx = -bxy + (2.0 * bxy) * (f32(gid.x) / max(f32(nx - 1u), 1.0));
  let fy = -bxy + (2.0 * bxy) * (f32(gid.y) / max(f32(nx - 1u), 1.0));

  var packed = vec4<f32>(0.0);
  let base_z = gid.z * 4u;
  for (var c: u32 = 0u; c < 4u; c = c + 1u) {
    let zi = base_z + c;
    let fz = -bz + (2.0 * bz) * (f32(zi) / max(f32(nz - 1u), 1.0));
    packed[c] = eval_dust_density(vec3<f32>(fx, fy, fz));
  }

  textureStore(dust_tex, vec3<i32>(gid), packed);
}
